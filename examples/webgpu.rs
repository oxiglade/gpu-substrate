#![cfg(target_arch = "wasm32")]
use gpu_substrate::webgpu::*;
use wasm_bindgen::prelude::*;
use web_sys::*;

#[wasm_bindgen]
pub struct Kernels {
    gpu: Device,
    add: Pipeline,
    consume: Pipeline,
}

#[wasm_bindgen]
pub struct Bank {
    producer: Group,
    consumer: Group,
    y: GpuBuffer,
    z: GpuBuffer,
}

#[wasm_bindgen]
pub async fn prepare(
    device: GpuDevice,
    add: GpuComputePipelineDescriptor,
    consume: GpuComputePipelineDescriptor,
) -> Result<Kernels, JsValue> {
    let gpu = Device::new(device);
    let add = gpu.prepare(&add).await?;
    let consume = gpu.prepare(&consume).await?;
    Ok(Kernels { gpu, add, consume })
}

#[wasm_bindgen]
impl Kernels {
    pub fn bank(
        &self,
        x: GpuBuffer,
        y: GpuBuffer,
        z: GpuBuffer,
        scalar: GpuBuffer,
    ) -> Result<Bank, JsValue> {
        let [x, y, z, scalar] = [x, y, z, scalar].map(|b| self.gpu.import(b));
        let bind = |p: &Pipeline, a: &Buffer, b: &Buffer| {
            p.group(&[
                a.view(0, 1548, 256).unwrap(),
                b.view(0, 1548, 256).unwrap(),
                scalar.view(0, 4, 256).unwrap(),
            ])
        };
        Ok(Bank {
            producer: bind(&self.add, &x, &y)?,
            consumer: bind(&self.consume, &y, &z)?,
            y: y.native().clone(),
            z: z.native().clone(),
        })
    }

    pub async fn run(
        &self,
        bank: &Bank,
        encoder: GpuCommandEncoder,
        read: GpuBuffer,
        offset: u32,
        n: u32,
    ) -> Result<(), JsValue> {
        self.gpu
            .submit(|| {
                let pass = encoder.begin_compute_pass();
                let grid = [n.div_ceil(128), 1, 1];
                let offsets = [offset, offset];
                self.add.dispatch(&pass, &bank.producer, &offsets, grid)?;
                self.consume
                    .dispatch(&pass, &bank.consumer, &offsets, grid)?;
                pass.end();
                for (dst, b) in [(0, &bank.y), (2560, &bank.z)] {
                    encoder
                        .copy_buffer_to_buffer_with_u32_and_u32_and_u32(b, 0, &read, dst, 2560)?;
                }
                Ok(encoder.finish())
            })
            .await
    }
}
