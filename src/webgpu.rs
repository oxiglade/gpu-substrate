use crate::{InvalidRange, View};
use std::{cell::OnceCell, rc::Rc};
use wasm_bindgen::JsValue;
use web_sys::*;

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
    pub fn new(device: GpuDevice) -> Self {
        let lost = Rc::new(OnceCell::new());
        let status = lost.clone();
        let event = device.lost();
        wasm_bindgen_futures::spawn_local(async move {
            let _ = status.set(event.await.map(Into::into).unwrap_or_else(|e| e));
        });
        Self { device, lost }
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

    /// Pop all scopes before yielding so other work on this device cannot enter them.
    pub fn submit(
        &self,
        record: impl FnOnce() -> Result<GpuCommandBuffer, JsValue>,
    ) -> impl Future<Output = Result<(), JsValue>> {
        let d = &self.device;
        for filter in [
            GpuErrorFilter::Internal,
            GpuErrorFilter::OutOfMemory,
            GpuErrorFilter::Validation,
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
