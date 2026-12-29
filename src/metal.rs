use crate::{InvalidRange, View};
use objc2::{
    rc::{Retained, autoreleasepool},
    runtime::ProtocolObject,
};
use objc2_foundation::{NSError, NSString};
use objc2_metal::*;
use std::ptr::NonNull;
use std::time::Duration;

pub type Device = ProtocolObject<dyn MTLDevice>;
pub type Encoder = ProtocolObject<dyn MTLComputeCommandEncoder>;
pub type Command = ProtocolObject<dyn MTLCommandBuffer>;
pub type Pipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

#[derive(Debug, PartialEq, Eq)]
pub struct DeviceInfo {
    pub name: String,
    pub registry_id: u64,
}

pub fn device_info(device: &Device) -> DeviceInfo {
    DeviceInfo {
        name: device.name().to_string(),
        registry_id: device.registryID(),
    }
}

/// Reads completed GPU timestamps without waiting or submitting work.
pub fn gpu_duration(command: &Command) -> Option<Duration> {
    if command.status() != MTLCommandBufferStatus::Completed {
        return None;
    }
    let start = command.GPUStartTime();
    let end = command.GPUEndTime();
    (start > 0.0 && end > start).then(|| Duration::from_secs_f64(end - start))
}

#[derive(Debug)]
pub enum Error {
    Allocation,
    WrongDevice,
    MissingFunction,
    InvalidArgument,
    AlreadySubmitted,
    WindowFull,
    Native(Retained<NSError>),
    Incomplete(MTLCommandBufferStatus),
}

pub struct Buffer {
    native: Retained<ProtocolObject<dyn MTLBuffer>>,
    size: usize,
}

// SAFETY: Metal buffers may be used from any thread, and host writes need `&mut`.
unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

impl Buffer {
    pub fn allocate(
        device: &Device,
        size: usize,
        options: MTLResourceOptions,
    ) -> Result<Self, Error> {
        if size > device.maxBufferLength() {
            return Err(Error::Allocation);
        }
        device
            .newBufferWithLength_options(size, options)
            .map(|native| Self { native, size })
            .ok_or(Error::Allocation)
    }

    /// # Safety
    /// Keep any external backing alive and exclude other host/GPU access while borrowed.
    pub unsafe fn import(buffer: &ProtocolObject<dyn MTLBuffer>) -> Self {
        Self {
            native: unsafe { Retained::retain(buffer as *const _ as *mut _).unwrap() },
            size: buffer.length(),
        }
    }

    pub fn native(&self) -> &ProtocolObject<dyn MTLBuffer> {
        &self.native
    }

    pub fn view(
        &self,
        offset: u64,
        size: u64,
        alignment: u64,
    ) -> Result<View<'_, Self>, InvalidRange> {
        View::new(self, self.size as u64, offset, size, alignment)
    }

    pub fn contents(&self) -> Option<&[u8]> {
        if self.native.storageMode() != MTLStorageMode::Shared {
            return None;
        }
        Some(unsafe {
            std::slice::from_raw_parts(self.native.contents().as_ptr().cast(), self.size)
        })
    }

    pub fn shared(&mut self) -> Option<&mut [u8]> {
        if self.native.storageMode() != MTLStorageMode::Shared {
            return None;
        }
        Some(unsafe {
            std::slice::from_raw_parts_mut(self.native.contents().as_ptr().cast(), self.size)
        })
    }
}

pub struct Library(Retained<ProtocolObject<dyn MTLLibrary>>);

impl Library {
    pub fn compile(
        device: &Device,
        source: &NSString,
        options: &MTLCompileOptions,
    ) -> Result<Self, Error> {
        device
            .newLibraryWithSource_options_error(source, Some(options))
            .map(Self)
            .map_err(Error::Native)
    }

    pub fn pipeline(&self, entry: &NSString) -> Result<Pipeline, Error> {
        let function = self
            .0
            .newFunctionWithName(entry)
            .ok_or(Error::MissingFunction)?;
        self.0
            .device()
            .newComputePipelineStateWithFunction_error(&function)
            .map_err(Error::Native)
    }
}

/// Buffers, bytes and `Skip` take buffer slots in order. Threadgroup memory has its own slots.
pub enum Arg<'a, 's> {
    Buffer(View<'a, Buffer>),
    Bytes(&'s [u8]),
    Skip,
    Threadgroup(usize),
}

#[derive(Debug, Clone, Copy)]
pub enum Grid {
    Threads(MTLSize),
    Threadgroups(MTLSize),
}

/// # Safety
/// Match the shader ABI, access bounds, hazards and device launch limits. Everything must belong to
/// the encoder's device, and the encoder must still be open. Until the work finishes, hold no
/// [`Buffer::contents`] slice of a buffer it writes, and don't write any buffer it uses.
pub unsafe fn dispatch(
    encoder: &Encoder,
    pipeline: &Pipeline,
    args: &[Arg<'_, '_>],
    grid: Grid,
    group: MTLSize,
) -> Result<(), Error> {
    for arg in args {
        if let Arg::Bytes(b) = arg
            && (b.is_empty() || b.len() > 4096)
        {
            return Err(Error::InvalidArgument);
        }
    }
    encoder.setComputePipelineState(pipeline);
    let (mut slot, mut memory) = (0, 0);
    for arg in args {
        unsafe {
            match arg {
                Arg::Buffer(v) => encoder.setBuffer_offset_atIndex(
                    Some(v.buffer.native()),
                    v.offset as usize,
                    slot,
                ),
                Arg::Bytes(b) => {
                    encoder.setBytes_length_atIndex(NonNull::from(&b[0]).cast(), b.len(), slot)
                }
                Arg::Skip => (),
                Arg::Threadgroup(bytes) => {
                    encoder.setThreadgroupMemoryLength_atIndex(*bytes, memory);
                    memory += 1;
                    continue;
                }
            }
        }
        slot += 1;
    }
    match grid {
        Grid::Threads(n) => encoder.dispatchThreads_threadsPerThreadgroup(n, group),
        Grid::Threadgroups(n) => encoder.dispatchThreadgroups_threadsPerThreadgroup(n, group),
    }
    Ok(())
}

pub struct Batch<'a> {
    command: &'a Command,
    encoder: &'a Encoder,
    submitted: bool,
}

impl<'a> Batch<'a> {
    /// # Safety
    /// See [`dispatch`].
    pub unsafe fn dispatch(
        &mut self,
        pipeline: &'a Pipeline,
        args: &[Arg<'a, '_>],
        grid: Grid,
        group: MTLSize,
    ) -> Result<(), Error> {
        if self.submitted {
            return Err(Error::AlreadySubmitted);
        }
        unsafe { dispatch(self.encoder, pipeline, args, grid, group) }
    }

    pub fn submit(&mut self) -> Result<(), Error> {
        if self.submitted {
            return Err(Error::AlreadySubmitted);
        }
        self.encoder.endEncoding();
        self.command.commit();
        self.submitted = true;
        Ok(())
    }
}

impl Drop for Batch<'_> {
    fn drop(&mut self) {
        if self.submitted {
            self.command.waitUntilCompleted();
        }
    }
}

/// Submit explicitly inside `record`. Returning closes the borrow and waits if submitted.
///
/// ```compile_fail,E0502
/// use gpu_substrate::metal::*;
/// use objc2_metal::MTLSize;
/// fn overwrite<'a>(batch: &mut Batch<'a>, p: &'a Pipeline, b: &'a mut Buffer, size: MTLSize) {
///     unsafe { batch.dispatch(p, &[Arg::Buffer(b.view(0, 4, 4).unwrap())], Grid::Threads(size), size).unwrap() };
///     b.shared().unwrap().fill(0);
/// }
/// ```
/// # Safety
/// Supply the live encoder of this command. Do not separately commit or reuse the command.
pub unsafe fn scope<'a>(
    command: &'a Command,
    encoder: &'a Encoder,
    record: impl FnOnce(&mut Batch<'a>) -> Result<(), Error>,
) -> Result<(), Error> {
    if !std::ptr::eq(&*command.device(), &*encoder.device()) {
        return Err(Error::WrongDevice);
    }
    let mut batch = Batch {
        command,
        encoder,
        submitted: false,
    };
    let result = record(&mut batch);
    let submitted = batch.submitted;
    drop(batch);
    if submitted && command.status() != MTLCommandBufferStatus::Completed {
        return Err(command_error(command));
    }
    result
}

/// The first run that failed. Later runs on the queue may have read what it left unwritten.
///
/// Tested with a command buffer that macOS timed out, but not with a kernel fault.
#[derive(Debug)]
pub struct Failure {
    pub run: u64,
    pub error: Error,
}

/// A command queue whose runs finish in the background. Runs are numbered from 1.
///
/// A run that shares a command buffer with others fails with them, and [`Failure`] names the first.
/// Dropping the queue waits for its work.
pub struct Queue {
    native: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    // One entry per run, so runs that share a command buffer repeat it.
    runs: Vec<Retained<Command>>,
    window: usize,
    open: bool,
    finished: u64,
}

// SAFETY: Its command buffers are reached only through `&mut self`, and callers of `run` and
// `defer` promise not to keep them.
unsafe impl Send for Queue {}

impl Queue {
    /// Reserve room for `window` runs between waits, so that recording doesn't allocate in Rust.
    pub fn new(device: &Device, window: usize) -> Result<Self, Error> {
        if window == 0 {
            return Err(Error::InvalidArgument);
        }
        let native = device
            .newCommandQueueWithMaxCommandBufferCount(window.max(64))
            .ok_or(Error::Allocation)?;
        Ok(Self {
            native,
            runs: Vec::with_capacity(window),
            window,
            open: false,
            finished: 0,
        })
    }

    pub fn native(&self) -> &ProtocolObject<dyn MTLCommandQueue> {
        &self.native
    }

    /// Runs up to this number have finished, whether or not they failed.
    pub fn finished(&self) -> u64 {
        self.finished
    }

    pub fn pending(&self) -> usize {
        self.runs.len()
    }

    /// Submit anything deferred, then record a command buffer and submit it. Returns the run's number,
    /// or [`Error::WindowFull`] until the caller waits. A failed recording is never submitted.
    ///
    /// # Safety
    /// End every encoder before returning, even on an error or panic. Don't commit the command or
    /// use it after returning. Until the run finishes, hold no host slice of storage it writes, and
    /// don't write any it reads. Metal keeps the bound resources alive.
    pub unsafe fn run<E: From<Error>>(
        &mut self,
        record: impl FnOnce(&Command) -> Result<(), E>,
    ) -> Result<u64, E> {
        self.submit();
        self.record(record)?;
        self.runs.last().unwrap().commit();
        Ok(self.finished + self.runs.len() as u64)
    }

    /// Record into the command buffer left open by the last `defer`, or a new one, without submitting it.
    ///
    /// # Safety
    /// As for [`Queue::run`]. If recording fails after another deferred run, dispatches it already
    /// encoded still execute.
    pub unsafe fn defer<E: From<Error>>(
        &mut self,
        record: impl FnOnce(&Command) -> Result<(), E>,
    ) -> Result<u64, E> {
        self.record(record)?;
        self.open = true;
        Ok(self.finished + self.runs.len() as u64)
    }

    fn record<E: From<Error>>(
        &mut self,
        record: impl FnOnce(&Command) -> Result<(), E>,
    ) -> Result<(), E> {
        if self.runs.len() == self.window {
            return Err(Error::WindowFull.into());
        }
        let open = self.runs.last().filter(|_| self.open).cloned();
        // Metal autoreleases encoders, and a Rust thread has no pool of its own.
        autoreleasepool(|_| {
            let command = match open {
                Some(command) => command,
                None => self.native.commandBuffer().ok_or(Error::Allocation)?,
            };
            record(&command)?;
            self.runs.push(command);
            Ok(())
        })
    }

    /// Submit the deferred runs without waiting.
    pub fn submit(&mut self) {
        if std::mem::take(&mut self.open) {
            self.runs.last().unwrap().commit();
        }
    }

    /// Submit the deferred runs and wait for everything on the queue.
    pub fn wait(&mut self) -> Result<(), Failure> {
        self.submit();
        // Waiting for the last one first wakes this thread once instead of once per command.
        if let Some(last) = self.runs.last() {
            last.waitUntilCompleted();
        }
        let mut failure = None;
        for (i, command) in self.runs.iter().enumerate() {
            if command.status() < MTLCommandBufferStatus::Completed {
                command.waitUntilCompleted();
            }
            if failure.is_none() && command.status() != MTLCommandBufferStatus::Completed {
                failure = Some(Failure {
                    run: self.finished + i as u64 + 1,
                    error: command_error(command),
                });
            }
        }
        self.finished += self.runs.len() as u64;
        self.runs.clear();
        failure.map_or(Ok(()), Err)
    }
}

impl Drop for Queue {
    fn drop(&mut self) {
        let _ = self.wait();
    }
}

fn command_error(command: &Command) -> Error {
    command
        .error()
        .map(Error::Native)
        .unwrap_or_else(|| Error::Incomplete(command.status()))
}
