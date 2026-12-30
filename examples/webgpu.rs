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
pub async fn request(info: GpuDeviceDescriptor, optional: Vec<String>) -> Result<Gpu, JsValue> {
    let optional: Vec<_> = optional.iter().map(String::as_str).collect();
    Ok(Gpu(Device::request(&info, &optional).await?))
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

    /// Compile these together, and return how each ended and whether it was retried.
    pub async fn compile(&self, infos: Vec<GpuComputePipelineDescriptor>) -> Vec<String> {
        let compile = |info: GpuComputePipelineDescriptor| {
            let start =
                move |d: &GpuDevice| d.create_compute_pipeline_async(&info).unchecked_into();
            self.0.compile(start)
        };
        let mut ended = vec![];
        for compiling in infos.into_iter().map(compile).collect::<Vec<_>>() {
            let end = match compiling.ready().await {
                Ok(_) => "ok".into(),
                Err(error) => reason(&error).unwrap_or("lost".into()),
            };
            ended.push(format!("{end} {}", compiling.retried()));
        }
        ended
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
        let [x, y, z, scalar] = [x, y, z, scalar].map(Buffer::from);
        let bind = |p: &Pipeline, a: &Buffer, b: &Buffer| {
            let views = [
                a.view(0, 1548, 256).unwrap(),
                b.view(0, 1548, 256).unwrap(),
                scalar.view(0, 4, 256).unwrap(),
            ];
            self.gpu.group(p, &views)
        };
        Ok(Bank {
            producer: bind(&self.add, &x, &y),
            consumer: bind(&self.consume, &y, &z),
            y: y.native().clone(),
            z: z.native().clone(),
        })
    }

    /// Read, consume again and read the result, waiting for the last read first.
    pub async fn consume(&self, bank: &Bank, offset: u32, n: u32) -> Result<Vec<u8>, JsValue> {
        let z = Buffer::from(bank.z.clone());
        let view = || z.view(offset.into(), 4 * u64::from(n), 4).unwrap();
        let before = self.gpu.read(view());
        let run = self.gpu.run(|pass| {
            let grid = [n.div_ceil(128), 1, 1];
            let offsets = [offset, offset];
            dispatch(pass, &self.consume, Some(&bank.consumer), &offsets, grid)
        });
        let after = self.gpu.read(view()).await;
        run.await?;
        Ok([before.await?, after?].concat())
    }

    pub async fn read(&self, bank: &Bank, size: u32) -> Result<Vec<u8>, JsValue> {
        let z = Buffer::from(bank.z.clone());
        self.gpu.read(z.view(0, size.into(), 1).unwrap()).await
    }

    /// Time three passes with room for two, before and after the first times are read and the next
    /// are dropped. Passes that run during a read aren't timed.
    pub async fn times(&self, bank: &Bank) -> Result<Vec<u64>, JsValue> {
        let timer = &Timer::new(&self.gpu, 2)?;
        let batch = || {
            let run = self.gpu.submit(|| {
                let encoder = self.gpu.native().create_command_encoder();
                timer.start();
                for _ in 0..3 {
                    let info = GpuComputePassDescriptor::new();
                    if let Some(times) = timer.pass() {
                        info.set_timestamp_writes(times.unchecked_ref());
                    }
                    let pass = encoder.begin_compute_pass_with_descriptor(&info);
                    let group = Some(&bank.producer);
                    dispatch(&pass, &self.add, group, &[0, 0], [1, 1, 1])?;
                    pass.end();
                }
                timer.resolve(&encoder)?;
                Ok(encoder.finish())
            });
            (run, timer.read())
        };
        let ((first, times), (second, none)) = (batch(), batch());
        if none.is_some() {
            return Err("timed passes during a read".into());
        }
        first.await?;
        second.await?;
        let before = times.ok_or("not timed")?.await.ok_or("no times")?;
        let (dropped, _) = batch();
        dropped.await?;
        let (third, times) = batch();
        third.await?;
        let after = times.ok_or("not timed again")?.await.ok_or("no times")?;
        Ok([before, after].concat())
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
                dispatch(&pass, &self.add, Some(&bank.producer), &offsets, grid)?;
                dispatch(&pass, &self.consume, Some(&bank.consumer), &offsets, grid)?;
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
