use crate::{InvalidRange, View};
use objc2::{rc::Retained, runtime::ProtocolObject};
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
    Native(Retained<NSError>),
    Incomplete(MTLCommandBufferStatus),
}

pub struct Buffer(Retained<ProtocolObject<dyn MTLBuffer>>);

impl Buffer {
    pub fn allocate(
        device: &Device,
        size: usize,
        options: MTLResourceOptions,
    ) -> Result<Self, Error> {
        device
            .newBufferWithLength_options(size, options)
            .map(Self)
            .ok_or(Error::Allocation)
    }

    /// # Safety
    /// Keep any external backing alive and exclude other host/GPU access while borrowed.
    pub unsafe fn import(buffer: &ProtocolObject<dyn MTLBuffer>) -> Self {
        Self(unsafe { Retained::retain(buffer as *const _ as *mut _).unwrap() })
    }

    pub fn native(&self) -> &ProtocolObject<dyn MTLBuffer> {
        &self.0
    }

    pub fn view(
        &self,
        offset: u64,
        size: u64,
        alignment: u64,
    ) -> Result<View<'_, Self>, InvalidRange> {
        View::new(self, self.0.length() as u64, offset, size, alignment)
    }

    pub fn shared(&mut self) -> Option<&mut [u8]> {
        if self.0.storageMode() != MTLStorageMode::Shared {
            return None;
        }
        Some(unsafe {
            std::slice::from_raw_parts_mut(self.0.contents().as_ptr().cast(), self.0.length())
        })
    }
}

pub fn prepare(
    device: &Device,
    source: &NSString,
    entry: &NSString,
    options: &MTLCompileOptions,
) -> Result<Pipeline, Error> {
    let library = device
        .newLibraryWithSource_options_error(source, Some(options))
        .map_err(Error::Native)?;
    let function = library
        .newFunctionWithName(entry)
        .ok_or(Error::MissingFunction)?;
    device
        .newComputePipelineStateWithFunction_error(&function)
        .map_err(Error::Native)
}

pub enum Arg<'a, 's> {
    Buffer(View<'a, Buffer>),
    Bytes(&'s [u8]),
}

pub struct Batch<'a> {
    command: &'a Command,
    encoder: &'a Encoder,
    submitted: bool,
}

impl<'a> Batch<'a> {
    /// # Safety
    /// Match the shader ABI, access bounds, hazards and device launch limits.
    pub unsafe fn dispatch(
        &mut self,
        pipeline: &'a Pipeline,
        args: &[Arg<'a, '_>],
        threads: MTLSize,
        group: MTLSize,
    ) -> Result<(), Error> {
        if self.submitted {
            return Err(Error::AlreadySubmitted);
        }
        let device = self.command.device();
        if !std::ptr::eq(&*device, &*pipeline.device()) {
            return Err(Error::WrongDevice);
        }
        for arg in args {
            match arg {
                Arg::Buffer(v) if !std::ptr::eq(&*device, &*v.buffer.0.device()) => {
                    return Err(Error::WrongDevice);
                }
                Arg::Bytes(b) if b.is_empty() || b.len() > 4096 => {
                    return Err(Error::InvalidArgument);
                }
                _ => (),
            }
        }
        self.encoder.setComputePipelineState(pipeline);
        for (index, arg) in args.iter().enumerate() {
            unsafe {
                match arg {
                    Arg::Buffer(v) => self.encoder.setBuffer_offset_atIndex(
                        Some(v.buffer.native()),
                        v.offset as usize,
                        index,
                    ),
                    Arg::Bytes(b) => self.encoder.setBytes_length_atIndex(
                        NonNull::from(&b[0]).cast(),
                        b.len(),
                        index,
                    ),
                }
            }
        }
        self.encoder
            .dispatchThreads_threadsPerThreadgroup(threads, group);
        Ok(())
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
///     unsafe { batch.dispatch(p, &[Arg::Buffer(b.view(0, 4, 4).unwrap())], size, size).unwrap() };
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
        return Err(command
            .error()
            .map(Error::Native)
            .unwrap_or_else(|| Error::Incomplete(command.status())));
    }
    result
}
