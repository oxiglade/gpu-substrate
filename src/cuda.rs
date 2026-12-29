use crate::{InvalidRange, View};
pub use cudarc::driver::sys;
use std::{
    ffi::{CStr, c_char, c_void},
    marker::PhantomData,
    ptr,
    sync::{Arc, OnceLock},
};

/// The driver's own status code, which may be newer than the ones `sys` lists.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DriverError(pub u32);

#[repr(transparent)]
struct Status(u32);

impl Status {
    fn result(self) -> Result<(), DriverError> {
        match self.0 {
            0 => Ok(()),
            code => Err(DriverError(code)),
        }
    }
}

#[derive(Debug)]
pub enum Error {
    MissingDriver,
    MissingSymbol(&'static str),
    WrongContext,
    InvalidArgument,
    Driver(DriverError),
    /// Waiting failed, so the GPU may still be using the storage.
    Undrained(DriverError),
}

impl From<DriverError> for Error {
    fn from(error: DriverError) -> Self {
        Self::Driver(error)
    }
}

macro_rules! driver {
    ($($name:ident($($arg:ty),*);)*) => {
        #[allow(non_snake_case)]
        struct Driver {
            $($name: unsafe extern "C" fn($($arg),*) -> Status,)*
        }

        impl Driver {
            /// `cudarc` looks each function up on first use, which allocates, and panics without it.
            fn load() -> Result<Self, Error> {
                if !unsafe { sys::is_culib_present() } {
                    return Err(Error::MissingDriver);
                }
                let library = unsafe { sys::culib() };
                Ok(Self {
                    $($name: *unsafe { library.get(stringify!($name)) }
                        .map_err(|_| Error::MissingSymbol(stringify!($name)))?,)*
                })
            }
        }
    };
}

driver! {
    cuInit(u32);
    cuDeviceGet(*mut sys::CUdevice, i32);
    cuDeviceGetAttribute(*mut i32, sys::CUdevice_attribute, sys::CUdevice);
    cuDevicePrimaryCtxRetain(*mut sys::CUcontext, sys::CUdevice);
    cuDevicePrimaryCtxRelease_v2(sys::CUdevice);
    cuCtxPushCurrent_v2(sys::CUcontext);
    cuCtxPopCurrent_v2(*mut sys::CUcontext);
    cuPointerGetAttribute(*mut c_void, sys::CUpointer_attribute, sys::CUdeviceptr);
    cuMemAlloc_v2(*mut sys::CUdeviceptr, usize);
    cuMemFree_v2(sys::CUdeviceptr);
    cuMemAllocHost_v2(*mut *mut c_void, usize);
    cuMemFreeHost(*mut c_void);
    cuMemcpyHtoD_v2(sys::CUdeviceptr, *const c_void, usize);
    cuMemcpyDtoH_v2(*mut c_void, sys::CUdeviceptr, usize);
    cuMemcpyDtoHAsync_v2(*mut c_void, sys::CUdeviceptr, usize, sys::CUstream);
    cuMemcpyDtoDAsync_v2(sys::CUdeviceptr, sys::CUdeviceptr, usize, sys::CUstream);
    cuMemsetD32Async(sys::CUdeviceptr, u32, usize, sys::CUstream);
    cuModuleLoadData(*mut sys::CUmodule, *const c_void);
    cuModuleGetFunction(*mut sys::CUfunction, sys::CUmodule, *const c_char);
    cuModuleUnload(sys::CUmodule);
    cuStreamCreate(*mut sys::CUstream, u32);
    cuStreamDestroy_v2(sys::CUstream);
    cuStreamGetCtx(sys::CUstream, *mut sys::CUcontext);
    cuStreamSynchronize(sys::CUstream);
    cuLaunchKernel(
        sys::CUfunction, u32, u32, u32, u32, u32, u32, u32, sys::CUstream,
        *mut *mut c_void, *mut *mut c_void
    );
}

/// A device's primary context, retained until this is dropped.
pub struct Context {
    driver: &'static Driver,
    device: sys::CUdevice,
    native: sys::CUcontext,
}

// SAFETY: The driver allows a context to be current on several threads at once.
unsafe impl Send for Context {}
unsafe impl Sync for Context {}

impl Context {
    pub fn new(ordinal: i32) -> Result<Arc<Self>, Error> {
        static DRIVER: OnceLock<Driver> = OnceLock::new();
        let driver = match DRIVER.get() {
            Some(driver) => driver,
            None => {
                let loaded = Driver::load()?;
                DRIVER.get_or_init(|| loaded)
            }
        };
        unsafe {
            (driver.cuInit)(0).result()?;
            let mut device = 0;
            (driver.cuDeviceGet)(&mut device, ordinal).result()?;
            let mut native = ptr::null_mut();
            (driver.cuDevicePrimaryCtxRetain)(&mut native, device).result()?;
            Ok(Arc::new(Self {
                driver,
                device,
                native,
            }))
        }
    }

    pub fn native(&self) -> sys::CUcontext {
        self.native
    }

    pub fn attribute(&self, attribute: sys::CUdevice_attribute) -> Result<i32, Error> {
        let mut value = 0;
        unsafe { (self.driver.cuDeviceGetAttribute)(&mut value, attribute, self.device).result()? };
        Ok(value)
    }

    /// Make this context current until the guard is dropped, which restores the thread's previous
    /// one. Drop guards in reverse order. Everything here does this itself. Use it around other
    /// libraries' calls.
    pub fn enter(&self) -> Result<Current<'_>, DriverError> {
        unsafe { (self.driver.cuCtxPushCurrent_v2)(self.native).result()? };
        Ok(Current(self, PhantomData))
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        let _ = unsafe { (self.driver.cuDevicePrimaryCtxRelease_v2)(self.device) };
    }
}

// The pointer keeps this on the thread that made it.
pub struct Current<'a>(&'a Context, PhantomData<*mut ()>);

impl Drop for Current<'_> {
    fn drop(&mut self) {
        let mut context = ptr::null_mut();
        let _ = unsafe { (self.0.driver.cuCtxPopCurrent_v2)(&mut context) };
    }
}

pub struct Buffer {
    context: Arc<Context>,
    ptr: sys::CUdeviceptr,
    size: usize,
    owned: bool,
}

impl Buffer {
    pub fn allocate(context: &Arc<Context>, size: usize) -> Result<Self, Error> {
        let _current = context.enter()?;
        let mut ptr = 0;
        unsafe { (context.driver.cuMemAlloc_v2)(&mut ptr, size).result()? };
        Ok(Self {
            context: context.clone(),
            ptr,
            size,
            owned: true,
        })
    }

    /// # Safety
    /// Keep the native allocation live and reserve `size` bytes for this borrow.
    pub unsafe fn import(
        context: &Arc<Context>,
        ptr: sys::CUdeviceptr,
        size: usize,
    ) -> Result<Self, Error> {
        let _current = context.enter()?;
        let mut owner: sys::CUcontext = ptr::null_mut();
        unsafe {
            (context.driver.cuPointerGetAttribute)(
                ptr::from_mut(&mut owner).cast(),
                sys::CUpointer_attribute::CU_POINTER_ATTRIBUTE_CONTEXT,
                ptr,
            )
            .result()?;
        }
        if owner != context.native {
            return Err(Error::WrongContext);
        }
        Ok(Self {
            context: context.clone(),
            ptr,
            size,
            owned: false,
        })
    }

    pub fn native(&self) -> sys::CUdeviceptr {
        self.ptr
    }

    pub fn view(
        &self,
        offset: u64,
        size: u64,
        alignment: u64,
    ) -> Result<View<'_, Self>, InvalidRange> {
        View::new(self, self.size as u64, offset, size, alignment)
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        if self.owned
            && let Ok(_current) = self.context.enter()
        {
            let _ = unsafe { (self.context.driver.cuMemFree_v2)(self.ptr) };
        }
    }
}

/// Copy host bytes to the device and wait for them to arrive.
///
/// # Safety
/// No unfinished GPU work may use `dst`.
pub unsafe fn upload(dst: View<'_, Buffer>, data: &[u8]) -> Result<(), Error> {
    if data.len() as u64 != dst.size {
        return Err(Error::InvalidArgument);
    }
    let _current = dst.buffer.context.enter()?;
    unsafe {
        let copied = (dst.buffer.context.driver.cuMemcpyHtoD_v2)(
            address(&dst),
            data.as_ptr().cast(),
            data.len(),
        )
        .result();
        // The driver may return once it has staged pageable memory, before the device has it.
        let waited = (dst.buffer.context.driver.cuStreamSynchronize)(ptr::null_mut()).result();
        waited.map_err(Error::Undrained)?;
        Ok(copied?)
    }
}

/// Copy device bytes to the host and wait for them. Work still running on a stream isn't waited for.
pub fn download(src: View<'_, Buffer>, out: &mut [u8]) -> Result<(), Error> {
    if out.len() as u64 != src.size {
        return Err(Error::InvalidArgument);
    }
    let _current = src.buffer.context.enter()?;
    unsafe {
        (src.buffer.context.driver.cuMemcpyDtoH_v2)(
            out.as_mut_ptr().cast(),
            address(&src),
            out.len(),
        )
        .result()?
    };
    Ok(())
}

fn address(view: &View<'_, Buffer>) -> sys::CUdeviceptr {
    view.buffer.ptr + view.offset
}

/// Page-locked host memory, which a stream can copy into while the CPU carries on.
pub struct HostBuffer {
    context: Arc<Context>,
    ptr: *mut u8,
    size: usize,
}

// SAFETY: This is plain host memory, and writes need `&mut`.
unsafe impl Send for HostBuffer {}
unsafe impl Sync for HostBuffer {}

impl HostBuffer {
    pub fn allocate(context: &Arc<Context>, size: usize) -> Result<Self, Error> {
        if size == 0 {
            return Err(Error::InvalidArgument);
        }
        let _current = context.enter()?;
        let mut ptr = ptr::null_mut();
        unsafe {
            (context.driver.cuMemAllocHost_v2)(&mut ptr, size).result()?;
            ptr.cast::<u8>().write_bytes(0, size);
        }
        Ok(Self {
            context: context.clone(),
            ptr: ptr.cast(),
            size,
        })
    }

    pub fn bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.size) }
    }
}

impl Drop for HostBuffer {
    fn drop(&mut self) {
        if let Ok(_current) = self.context.enter() {
            let _ = unsafe { (self.context.driver.cuMemFreeHost)(self.ptr.cast()) };
        }
    }
}

pub struct Module {
    context: Arc<Context>,
    native: sys::CUmodule,
}

// SAFETY: A loaded module is immutable, and the driver allows launches from any thread.
unsafe impl Send for Module {}
unsafe impl Sync for Module {}

impl Module {
    /// # Safety
    /// `ptx` must be PTX text. The driver would read a binary image past the end of the string.
    pub unsafe fn load(context: &Arc<Context>, ptx: &CStr) -> Result<Arc<Self>, Error> {
        let _current = context.enter()?;
        let mut native = ptr::null_mut();
        unsafe { (context.driver.cuModuleLoadData)(&mut native, ptx.as_ptr().cast()).result()? };
        Ok(Arc::new(Self {
            context: context.clone(),
            native,
        }))
    }

    pub fn pipeline(self: &Arc<Self>, entry: &CStr) -> Result<Pipeline, Error> {
        let _current = self.context.enter()?;
        let mut native = ptr::null_mut();
        unsafe {
            (self.context.driver.cuModuleGetFunction)(&mut native, self.native, entry.as_ptr())
                .result()?
        };
        Ok(Pipeline {
            _module: self.clone(),
            native,
        })
    }
}

impl Drop for Module {
    fn drop(&mut self) {
        if let Ok(_current) = self.context.enter() {
            let _ = unsafe { (self.context.driver.cuModuleUnload)(self.native) };
        }
    }
}

pub struct Pipeline {
    _module: Arc<Module>,
    native: sys::CUfunction,
}

// SAFETY: See `Module`, which this keeps loaded.
unsafe impl Send for Pipeline {}
unsafe impl Sync for Pipeline {}

impl Pipeline {
    pub fn native(&self) -> sys::CUfunction {
        self.native
    }
}

pub struct Stream {
    context: Arc<Context>,
    native: sys::CUstream,
    owned: bool,
}

// SAFETY: The driver allows a stream to be used from any thread.
unsafe impl Send for Stream {}

impl Stream {
    /// A stream that doesn't synchronize with the context's default stream.
    pub fn new(context: &Arc<Context>) -> Result<Self, Error> {
        let _current = context.enter()?;
        let mut native = ptr::null_mut();
        let flags = sys::CUstream_flags::CU_STREAM_NON_BLOCKING as u32;
        unsafe { (context.driver.cuStreamCreate)(&mut native, flags).result()? };
        Ok(Self {
            context: context.clone(),
            native,
            owned: true,
        })
    }

    /// # Safety
    /// Keep the native stream live for as long as this is.
    pub unsafe fn import(context: &Arc<Context>, native: sys::CUstream) -> Result<Self, Error> {
        let _current = context.enter()?;
        let mut owner = ptr::null_mut();
        unsafe { (context.driver.cuStreamGetCtx)(native, &mut owner).result()? };
        if owner != context.native {
            return Err(Error::WrongContext);
        }
        Ok(Self {
            context: context.clone(),
            native,
            owned: false,
        })
    }

    pub fn native(&self) -> sys::CUstream {
        self.native
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        if self.owned
            && let Ok(_current) = self.context.enter()
        {
            let _ = unsafe { (self.context.driver.cuStreamDestroy_v2)(self.native) };
        }
    }
}

/// Every argument is one kernel parameter. `Null` is a null device pointer.
pub enum Arg<'a, 's> {
    Buffer(View<'a, Buffer>),
    Bytes(&'s [u8]),
    Null,
}

pub struct Batch<'a> {
    stream: &'a Stream,
    waited: bool,
}

impl<'a> Batch<'a> {
    /// # Safety
    /// Match the function ABI (including scalar byte lengths), bounds and hazards. Everything must
    /// belong to the stream's context. If the scope's wait fails, don't touch or free the storage.
    pub unsafe fn launch<const N: usize>(
        &mut self,
        pipeline: &'a Pipeline,
        args: [Arg<'a, '_>; N],
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared: u32,
    ) -> Result<(), Error> {
        let mut addresses = [0u64; N];
        let mut params = [ptr::null_mut::<c_void>(); N];
        for ((arg, address), param) in args.iter().zip(&mut addresses).zip(&mut params) {
            *param = match arg {
                Arg::Bytes(bytes) => bytes.as_ptr().cast_mut().cast(),
                Arg::Buffer(view) => {
                    *address = self::address(view);
                    ptr::from_mut(address).cast()
                }
                Arg::Null => ptr::from_mut(address).cast(),
            };
        }
        unsafe {
            (self.stream.context.driver.cuLaunchKernel)(
                pipeline.native,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                shared,
                self.stream.native,
                params.as_mut_ptr(),
                ptr::null_mut(),
            )
            .result()?;
        }
        Ok(())
    }

    /// # Safety
    /// As for [`Batch::launch`], and the ranges must not overlap.
    pub unsafe fn copy(
        &mut self,
        src: View<'a, Buffer>,
        dst: View<'a, Buffer>,
    ) -> Result<(), Error> {
        if src.size != dst.size {
            return Err(Error::InvalidArgument);
        }
        let (to, from) = (address(&dst), address(&src));
        unsafe {
            (self.stream.context.driver.cuMemcpyDtoDAsync_v2)(
                to,
                from,
                src.size as usize,
                self.stream.native,
            )
            .result()?
        };
        Ok(())
    }

    /// Fill a range with one 32-bit word. Its offset and size must be multiples of four.
    ///
    /// # Safety
    /// As for [`Batch::launch`].
    pub unsafe fn fill(&mut self, dst: View<'a, Buffer>, word: u32) -> Result<(), Error> {
        let start = address(&dst);
        if !start.is_multiple_of(4) || !dst.size.is_multiple_of(4) {
            return Err(Error::InvalidArgument);
        }
        let words = dst.size as usize / 4;
        unsafe {
            (self.stream.context.driver.cuMemsetD32Async)(start, word, words, self.stream.native)
                .result()?
        };
        Ok(())
    }

    /// Copy to the start of `dst`, which can be read once the scope ends.
    ///
    /// # Safety
    /// As for [`Batch::launch`], including `dst`.
    pub unsafe fn read(
        &mut self,
        src: View<'a, Buffer>,
        dst: &'a mut HostBuffer,
    ) -> Result<(), Error> {
        if src.size > dst.size as u64 {
            return Err(Error::InvalidArgument);
        }
        let (size, stream) = (src.size as usize, self.stream.native);
        unsafe {
            (self.stream.context.driver.cuMemcpyDtoHAsync_v2)(
                dst.ptr.cast(),
                address(&src),
                size,
                stream,
            )
            .result()?
        };
        Ok(())
    }

    fn wait(&mut self) -> Result<(), DriverError> {
        self.waited = true;
        // The callback may have changed the current context, which decides what a null stream means.
        let _current = self.stream.context.enter()?;
        unsafe { (self.stream.context.driver.cuStreamSynchronize)(self.stream.native).result() }
    }
}

impl Drop for Batch<'_> {
    fn drop(&mut self) {
        // Only a panic gets here first. It would free storage that the GPU may still be using.
        if !self.waited && self.wait().is_err() {
            std::process::abort();
        }
    }
}

/// Run work on the stream, which starts at once, and wait for all of it before returning, whatever
/// the callback returned. That includes work other libraries put on the stream inside the callback,
/// where the stream's context is current.
///
/// Returns the callback's result and the wait's. If the wait failed, the GPU may still be using the
/// borrowed storage. After a panic there is nowhere to report that, so the process aborts.
///
/// Reporting a failed wait hasn't been tested against a real GPU fault.
pub fn scope<'a, T>(
    stream: &'a Stream,
    record: impl FnOnce(&mut Batch<'a>) -> T,
) -> Result<(T, Result<(), DriverError>), Error> {
    let _current = stream.context.enter()?;
    let mut batch = Batch {
        stream,
        waited: false,
    };
    let work = record(&mut batch);
    let waited = batch.wait();
    Ok((work, waited))
}
