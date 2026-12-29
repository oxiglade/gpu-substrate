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
pub struct Gpu(Device);

#[wasm_bindgen]
pub async fn request(info: GpuDeviceDescriptor) -> Result<Gpu, JsValue> {
    Ok(Gpu(Device::request(&info).await?))
}

#[wasm_bindgen]
pub fn borrow(device: GpuDevice) -> Gpu {
    Gpu(Device::new(device))
}

#[wasm_bindgen]
impl Gpu {
    pub fn device(&self) -> GpuDevice {
        self.0.native().clone()
    }

    pub async fn prepare(
        self,
        add: GpuComputePipelineDescriptor,
        consume: GpuComputePipelineDescriptor,
    ) -> Result<Kernels, JsValue> {
        let gpu = self.0;
        let add = gpu.prepare(&add).await?;
        let consume = gpu.prepare(&consume).await?;
        Ok(Kernels { gpu, add, consume })
    }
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

    /// Read, consume again and read the result, waiting for the last read first.
    pub async fn consume(&self, bank: &Bank, offset: u32, n: u32) -> Result<Vec<u8>, JsValue> {
        let z = self.gpu.import(bank.z.clone());
        let view = || z.view(offset.into(), 4 * u64::from(n), 4).unwrap();
        let before = self.gpu.read(view());
        let run = self.gpu.run(|pass| {
            let grid = [n.div_ceil(128), 1, 1];
            self.consume
                .dispatch(pass, &bank.consumer, &[offset, offset], grid)
        });
        let after = self.gpu.read(view()).await;
        run.await?;
        Ok([before.await?, after?].concat())
    }

    pub async fn read(&self, bank: &Bank, size: u32) -> Result<Vec<u8>, JsValue> {
        let z = self.gpu.import(bank.z.clone());
        self.gpu.read(z.view(0, size.into(), 1).unwrap()).await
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
