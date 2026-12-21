use crate::{InvalidRange, View};
use ash::{Device, vk};

#[derive(Debug)]
pub enum Error {
    WrongDevice,
    Native(vk::Result),
    AlreadySubmitted,
}

impl From<vk::Result> for Error {
    fn from(error: vk::Result) -> Self {
        Self::Native(error)
    }
}

pub struct Buffer<'d> {
    device: &'d Device,
    buffer: vk::Buffer,
    size: u64,
    memory: Option<vk::DeviceMemory>,
}

impl<'d> Buffer<'d> {
    /// # Safety
    /// Keep the device alive and choose a compatible memory type for this buffer.
    pub unsafe fn allocate(
        device: &'d Device,
        info: &vk::BufferCreateInfo<'_>,
        choose: impl FnOnce(vk::MemoryRequirements) -> Result<u32, vk::Result>,
    ) -> Result<Self, Error> {
        unsafe {
            let buffer = device.create_buffer(info, None)?;
            let mut owned = Self {
                device,
                buffer,
                size: info.size,
                memory: Some(vk::DeviceMemory::null()),
            };
            let requirements = device.get_buffer_memory_requirements(buffer);
            let allocation = vk::MemoryAllocateInfo::default()
                .allocation_size(requirements.size)
                .memory_type_index(choose(requirements)?);
            let memory = device.allocate_memory(&allocation, None)?;
            owned.memory = Some(memory);
            device.bind_buffer_memory(buffer, memory, 0)?;
            Ok(owned)
        }
    }

    /// # Safety
    /// Keep the bound buffer of `size` bytes on `device` live through its last use.
    pub unsafe fn import(device: &'d Device, buffer: vk::Buffer, size: u64) -> Self {
        Self {
            device,
            buffer,
            size,
            memory: None,
        }
    }

    pub fn native(&self) -> vk::Buffer {
        self.buffer
    }
    pub fn memory(&self) -> Option<vk::DeviceMemory> {
        self.memory
    }
    pub fn view(
        &self,
        offset: u64,
        size: u64,
        alignment: u64,
    ) -> Result<View<'_, Self>, InvalidRange> {
        View::new(self, self.size, offset, size, alignment)
    }
}

impl Drop for Buffer<'_> {
    fn drop(&mut self) {
        if let Some(memory) = self.memory {
            unsafe {
                self.device.destroy_buffer(self.buffer, None);
                self.device.free_memory(memory, None);
            }
        }
    }
}

pub struct Pipeline<'d> {
    device: &'d Device,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
}

/// # Safety
/// Supply a valid compute descriptor and cache on this device. Keep the layout live.
pub unsafe fn prepare<'d>(
    device: &'d Device,
    cache: vk::PipelineCache,
    info: &vk::ComputePipelineCreateInfo<'_>,
) -> Result<Pipeline<'d>, Error> {
    let pipelines =
        unsafe { device.create_compute_pipelines(cache, std::slice::from_ref(info), None) }
            .map_err(|(_, err)| Error::Native(err))?;
    Ok(Pipeline {
        device,
        layout: info.layout,
        pipeline: pipelines[0],
    })
}

impl Drop for Pipeline<'_> {
    fn drop(&mut self) {
        unsafe { self.device.destroy_pipeline(self.pipeline, None) };
    }
}

pub struct Batch<'a> {
    device: &'a Device,
    cmd: vk::CommandBuffer,
    fence: Option<vk::Fence>,
}

impl<'a> Batch<'a> {
    /// # Safety
    /// Reserve a distinct, idle set per recorded dispatch. Set 0 must contain consecutive
    /// storage buffers, with any compute push constants starting at byte zero.
    /// Supply the correct device alignment, workgroup limits and pipeline barriers.
    pub unsafe fn dispatch<const N: usize>(
        &mut self,
        pipeline: &'a Pipeline<'a>,
        set: vk::DescriptorSet,
        buffers: [View<'a, Buffer<'a>>; N],
        constants: &[u8],
        [x, y, z]: [u32; 3],
    ) -> Result<(), Error> {
        if self.fence.is_some() {
            return Err(Error::AlreadySubmitted);
        }
        let d = self.device;
        if pipeline.device.handle() != d.handle()
            || buffers
                .iter()
                .any(|v| v.buffer.device.handle() != d.handle())
        {
            return Err(Error::WrongDevice);
        }
        let infos = buffers.map(|v| {
            vk::DescriptorBufferInfo::default()
                .buffer(v.buffer.buffer)
                .offset(v.offset)
                .range(v.size)
        });
        let writes: [_; N] = std::array::from_fn(|i| {
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(i as u32)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&infos[i]))
        });
        unsafe {
            d.update_descriptor_sets(&writes, &[]);
            d.cmd_bind_pipeline(self.cmd, vk::PipelineBindPoint::COMPUTE, pipeline.pipeline);
            d.cmd_bind_descriptor_sets(
                self.cmd,
                vk::PipelineBindPoint::COMPUTE,
                pipeline.layout,
                0,
                &[set],
                &[],
            );
            if !constants.is_empty() {
                d.cmd_push_constants(
                    self.cmd,
                    pipeline.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    constants,
                );
            }
            d.cmd_dispatch(self.cmd, x, y, z);
        }
        Ok(())
    }

    /// # Safety
    /// Supply an externally synchronized queue and fresh unsignalled fence on this device.
    pub unsafe fn submit(&mut self, queue: vk::Queue, fence: vk::Fence) -> Result<(), Error> {
        if self.fence.is_some() {
            return Err(Error::AlreadySubmitted);
        }
        unsafe {
            self.device.end_command_buffer(self.cmd)?;
            self.device.queue_submit(
                queue,
                &[vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&self.cmd))],
                fence,
            )?;
        }
        self.fence = Some(fence);
        Ok(())
    }

    fn complete(&mut self) -> Result<(), Error> {
        if let Some(fence) = self.fence.take()
            && let Err(err) = unsafe { self.device.wait_for_fences(&[fence], true, u64::MAX) }
        {
            // A failed host wait need not mean the GPU has stopped using borrowed storage.
            if err != vk::Result::ERROR_DEVICE_LOST {
                while !matches!(
                    unsafe { self.device.get_fence_status(fence) },
                    Ok(true) | Err(vk::Result::ERROR_DEVICE_LOST)
                ) {
                    std::thread::yield_now();
                }
            }
            return Err(Error::Native(err));
        }
        Ok(())
    }
}

impl Drop for Batch<'_> {
    fn drop(&mut self) {
        let _ = self.complete();
    }
}

/// # Safety
/// Supply a recording primary command buffer on this device and never resubmit it.
/// Keep all raw handles live until the scope returns, including on failure.
pub unsafe fn scope<'a>(
    device: &'a Device,
    cmd: vk::CommandBuffer,
    record: impl FnOnce(&mut Batch<'a>) -> Result<(), Error>,
) -> Result<(), Error> {
    let mut batch = Batch {
        device,
        cmd,
        fence: None,
    };
    let result = record(&mut batch);
    batch.complete()?;
    result
}
