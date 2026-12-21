use crate::{InvalidRange, View};
use cudarc::driver::{CudaContext, CudaFunction, DriverError, result, sys};
use cudarc::nvrtc::Ptx;
use std::{ffi::c_void, ptr, sync::Arc};

#[derive(Debug)]
pub enum Error {
    WrongContext,
    Driver(DriverError),
}

impl From<DriverError> for Error {
    fn from(error: DriverError) -> Self {
        Self::Driver(error)
    }
}

pub struct Buffer {
    context: Arc<CudaContext>,
    ptr: sys::CUdeviceptr,
    size: usize,
    owned: bool,
}

impl Buffer {
    pub fn allocate(context: &Arc<CudaContext>, size: usize) -> Result<Self, Error> {
        context.bind_to_thread()?;
        let ptr = unsafe { result::malloc_sync(size)? };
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
        context: &Arc<CudaContext>,
        ptr: sys::CUdeviceptr,
        size: usize,
    ) -> Result<Self, Error> {
        context.bind_to_thread()?;
        let mut owner: sys::CUcontext = ptr::null_mut();
        unsafe {
            sys::cuPointerGetAttribute(
                ptr::from_mut(&mut owner).cast(),
                sys::CUpointer_attribute::CU_POINTER_ATTRIBUTE_CONTEXT,
                ptr,
            )
            .result()?;
        }
        if owner != context.cu_ctx() {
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
        if self.owned && self.context.bind_to_thread().is_ok() {
            let _ = unsafe { result::free_sync(self.ptr) };
        }
    }
}

pub struct Pipeline {
    context: Arc<CudaContext>,
    function: CudaFunction,
}

impl Pipeline {
    pub fn native(&self) -> sys::CUfunction {
        self.function.cu_function()
    }
}

pub fn prepare(context: &Arc<CudaContext>, ptx: Ptx, entry: &str) -> Result<Pipeline, Error> {
    let function = context.load_module(ptx)?.load_function(entry)?;
    Ok(Pipeline {
        context: context.clone(),
        function,
    })
}

pub enum Arg<'a, 's> {
    Buffer(View<'a, Buffer>),
    Bytes(&'s [u8]),
}

pub struct Batch<'a> {
    context: &'a CudaContext,
    stream: sys::CUstream,
    pending: bool,
}

impl<'a> Batch<'a> {
    /// # Safety
    /// Match the function ABI (including scalar byte lengths), bounds and hazards.
    pub unsafe fn launch<const N: usize>(
        &mut self,
        pipeline: &'a Pipeline,
        args: [Arg<'a, '_>; N],
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared: u32,
    ) -> Result<(), Error> {
        if self.context.cu_ctx() != pipeline.context.cu_ctx() {
            return Err(Error::WrongContext);
        }
        let mut addresses = [0u64; N];
        let mut params = [ptr::null_mut::<c_void>(); N];
        for (i, arg) in args.iter().enumerate() {
            params[i] = match arg {
                Arg::Buffer(view) => {
                    if self.context.cu_ctx() != view.buffer.context.cu_ctx() {
                        return Err(Error::WrongContext);
                    }
                    addresses[i] = view.buffer.ptr + view.offset;
                    ptr::from_mut(&mut addresses[i]).cast()
                }
                Arg::Bytes(bytes) => bytes.as_ptr().cast_mut().cast(),
            };
        }
        self.pending = true;
        unsafe {
            result::launch_kernel(
                pipeline.function.cu_function(),
                grid,
                block,
                shared,
                self.stream,
                &mut params,
            )?;
        }
        Ok(())
    }

    pub fn wait(&mut self) -> Result<(), Error> {
        unsafe {
            result::stream::synchronize(self.stream)?;
        }
        self.pending = false;
        Ok(())
    }
}

impl Drop for Batch<'_> {
    fn drop(&mut self) {
        if self.pending {
            let _ = self.wait();
        }
    }
}

/// Each launch submits immediately. Drain outstanding work even on an early return.
/// # Safety
/// Keep the stream live and its context current throughout the callback. Do not capture it.
pub unsafe fn scope<'a>(
    context: &'a CudaContext,
    stream: sys::CUstream,
    record: impl FnOnce(&mut Batch<'a>) -> Result<(), Error>,
) -> Result<(), Error> {
    context.bind_to_thread()?;
    let mut owner = ptr::null_mut();
    unsafe {
        sys::cuStreamGetCtx(stream, &mut owner).result()?;
    }
    if owner != context.cu_ctx() {
        return Err(Error::WrongContext);
    }
    let mut batch = Batch {
        context,
        stream,
        pending: false,
    };
    let result = record(&mut batch);
    if batch.pending {
        batch.wait()?;
    }
    result
}
