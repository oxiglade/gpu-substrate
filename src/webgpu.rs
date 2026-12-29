use crate::{InvalidRange, View};
use std::{cell::OnceCell, rc::Rc};
use wasm_bindgen::{JsCast, JsValue};
use wasm_bindgen_futures::spawn_local;
use web_sys::{
    js_sys::{Reflect, Uint8Array, global},
    *,
};

const MAP_READ: u32 = 1;
const COPY_DST: u32 = 8;

pub struct Device {
    device: GpuDevice,
    lost: Rc<OnceCell<JsValue>>,
}

pub struct Buffer {
    device: GpuDevice,
    native: GpuBuffer,
}

impl Buffer {
    pub fn native(&self) -> &GpuBuffer {
        &self.native
    }
    pub fn view(
        &self,
        offset: u64,
        size: u64,
        alignment: u64,
    ) -> Result<View<'_, Self>, InvalidRange> {
        View::new(self, self.native.size() as u64, offset, size, alignment)
    }
}

pub struct Pipeline {
    device: GpuDevice,
    native: GpuComputePipeline,
}

pub struct Group {
    device: GpuDevice,
    native: GpuBindGroup,
}

impl Device {
    /// Ask the browser for a device. It refuses limits and features that the adapter lacks.
    pub async fn request(info: &GpuDeviceDescriptor) -> Result<Self, JsValue> {
        // Workers have a navigator too, but no window.
        let navigator = Reflect::get(&global(), &"navigator".into())?;
        let gpu = Reflect::get(&navigator, &"gpu".into())?;
        if gpu.is_undefined() {
            return Err("this browser has no WebGPU".into());
        }
        let adapter = gpu.unchecked_into::<Gpu>().request_adapter().await?;
        let adapter = adapter.into_option().ok_or("no WebGPU adapter")?;
        let new = Self::new(adapter.request_device_with_descriptor(info).await?);
        let (event, lost) = (new.device.lost(), new.lost.clone());
        spawn_local(async move {
            let _ = lost.set(event.await.map(Into::into).unwrap_or_else(|e| e));
        });
        Ok(new)
    }

    /// Use a device another page or library owns. Its owner watches the `lost` promise, because
    /// [`Self::submit`] can't report the loss: a callback here would keep this page in memory as
    /// long as the device lives.
    pub fn new(device: GpuDevice) -> Self {
        Self {
            device,
            lost: Rc::default(),
        }
    }

    pub fn native(&self) -> &GpuDevice {
        &self.device
    }

    pub fn allocate(&self, info: &GpuBufferDescriptor) -> Result<Buffer, JsValue> {
        Ok(self.import(self.device.create_buffer(info)?))
    }

    /// WebGPU validates the owner of external handles when creating the group.
    pub fn import(&self, native: GpuBuffer) -> Buffer {
        Buffer {
            device: self.device.clone(),
            native,
        }
    }

    pub async fn prepare(&self, info: &GpuComputePipelineDescriptor) -> Result<Pipeline, JsValue> {
        let native = self.device.create_compute_pipeline_async(info).await?;
        Ok(Pipeline {
            device: self.device.clone(),
            native,
        })
    }

    /// Submit one compute pass now. The future reports its errors, and needs no wait otherwise.
    pub fn run(
        &self,
        record: impl FnOnce(&GpuComputePassEncoder) -> Result<(), JsValue>,
    ) -> impl Future<Output = Result<(), JsValue>> {
        self.submit(|| {
            let encoder = self.device.create_command_encoder();
            let pass = encoder.begin_compute_pass();
            record(&pass)?;
            pass.end();
            Ok(encoder.finish())
        })
    }

    /// Copy a range out now, after the work submitted so far. The buffer needs `COPY_SRC` usage, and
    /// the range multiples of four bytes.
    pub fn read(&self, from: View<'_, Buffer>) -> impl Future<Output = Result<Vec<u8>, JsValue>> {
        let to = Rc::new(OnceCell::new());
        let staging = to.clone();
        let copied = self.submit(move || {
            if from.buffer.device != self.device {
                return Err("foreign buffer".into());
            }
            let (offset, size) = (from.offset as f64, from.size as f64);
            let info = GpuBufferDescriptor::new_with_f64(size, MAP_READ | COPY_DST);
            let to = self.device.create_buffer(&info)?;
            let encoder = self.device.create_command_encoder();
            encoder.copy_buffer_to_buffer_with_f64_and_f64_and_f64(
                from.buffer.native(),
                offset,
                &to,
                0.,
                size,
            )?;
            let _ = staging.set(to);
            Ok(encoder.finish())
        });
        async move {
            copied.await?;
            let to: &GpuBuffer = to.get().unwrap();
            to.map_async(MAP_READ).await?;
            let bytes = Uint8Array::new(&to.get_mapped_range()?.into()).to_vec();
            to.destroy();
            Ok(bytes)
        }
    }

    /// Pop all scopes before yielding so other work on this device cannot enter them.
    pub fn submit(
        &self,
        record: impl FnOnce() -> Result<GpuCommandBuffer, JsValue>,
    ) -> impl Future<Output = Result<(), JsValue>> {
        let d = &self.device;
        for filter in [
            GpuErrorFilter::Internal,
            GpuErrorFilter::Validation,
            // Popped first, because using a buffer that didn't fit is a validation error too.
            GpuErrorFilter::OutOfMemory,
        ] {
            d.push_error_scope(filter);
        }
        let queue = d.queue();
        let recorded = record().map(|cmd| {
            queue.submit(&[cmd]);
            queue.on_submitted_work_done()
        });
        let errors = [
            d.pop_error_scope(),
            d.pop_error_scope(),
            d.pop_error_scope(),
        ];
        async move {
            recorded?.await?;
            for error in errors {
                let error: JsValue = error.await?.into();
                if !error.is_null() {
                    return Err(error);
                }
            }
            if let Some(reason) = self.lost.get() {
                return Err(reason.clone());
            }
            Ok(())
        }
    }
}

impl Pipeline {
    /// Reserve immutable bind groups before recording. Use uniform slots for scalars.
    pub fn group(&self, buffers: &[View<'_, Buffer>]) -> Result<Group, JsValue> {
        let mut entries = Vec::with_capacity(buffers.len());
        for (binding, v) in buffers.iter().enumerate() {
            if v.buffer.device != self.device {
                return Err("foreign buffer".into());
            }
            let resource = GpuBufferBinding::new(v.buffer.native());
            resource.set_offset_f64(v.offset as f64);
            resource.set_size_f64(v.size as f64);
            entries.push(GpuBindGroupEntry::new_with_gpu_buffer_binding(
                binding as u32,
                &resource,
            ));
        }
        let info = GpuBindGroupDescriptor::new(&entries, &self.native.get_bind_group_layout(0));
        let native = self.device.create_bind_group(&info);
        Ok(Group {
            device: self.device.clone(),
            native,
        })
    }

    pub fn dispatch(
        &self,
        pass: &GpuComputePassEncoder,
        group: &Group,
        offsets: &[u32],
        [x, y, z]: [u32; 3],
    ) -> Result<(), JsValue> {
        if self.device != group.device {
            return Err("foreign bind group".into());
        }
        pass.set_pipeline(&self.native);
        pass.set_bind_group_with_u32_slice_and_u32_and_dynamic_offsets_data_length(
            0,
            Some(&group.native),
            offsets,
            0,
            offsets.len() as u32,
        )?;
        pass.dispatch_workgroups_with_workgroup_count_y_and_workgroup_count_z(x, y, z);
        Ok(())
    }
}
