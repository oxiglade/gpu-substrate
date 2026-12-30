use crate::{InvalidRange, View};
use std::{
    cell::{Cell, OnceCell},
    rc::Rc,
};
use wasm_bindgen::{JsCast, JsValue};
use wasm_bindgen_futures::{JsFuture, future_to_promise, spawn_local};
use web_sys::{
    js_sys::{BigUint64Array, Object, Promise, Reflect, Uint8Array, global},
    *,
};

const MAP_READ: u32 = 1;
const COPY_SRC: u32 = 4;
const COPY_DST: u32 = 8;
const QUERY_RESOLVE: u32 = 512;

pub type Pipeline = GpuComputePipeline;
pub type Group = GpuBindGroup;

pub struct Device {
    device: GpuDevice,
    queue: GpuQueue,
    lost: Rc<OnceCell<JsValue>>,
}

/// WebGPU itself rejects a buffer from another device.
pub struct Buffer(GpuBuffer);

impl From<GpuBuffer> for Buffer {
    fn from(native: GpuBuffer) -> Self {
        Self(native)
    }
}

impl Buffer {
    pub fn native(&self) -> &GpuBuffer {
        &self.0
    }
    pub fn view(
        &self,
        offset: u64,
        size: u64,
        alignment: u64,
    ) -> Result<View<'_, Self>, InvalidRange> {
        View::new(self, self.0.size() as u64, offset, size, alignment)
    }
}

impl Device {
    /// Ask the browser for a device, adding the `optional` features that the adapter has. The browser
    /// refuses limits and required features that the adapter lacks.
    pub async fn request(info: &GpuDeviceDescriptor, optional: &[&str]) -> Result<Self, JsValue> {
        // Workers have a navigator too, but no window.
        let navigator = Reflect::get(&global(), &"navigator".into())?;
        let gpu = Reflect::get(&navigator, &"gpu".into())?;
        if gpu.is_undefined() {
            return Err("this browser has no WebGPU".into());
        }
        let adapter = gpu.unchecked_into::<Gpu>().request_adapter().await?;
        let adapter = adapter.into_option().ok_or("no WebGPU adapter")?;
        let supported = adapter.features();
        let optional = optional.iter().filter(|name| supported.has(name));
        let mut features = info.get_required_features().map_or(vec![], |f| f.to_vec());
        features.extend(optional.map(|&f| f.into()));
        let info: GpuDeviceDescriptor = Object::assign(&Object::new(), info).unchecked_into();
        info.set_required_features(&features);
        let new = Self::new(adapter.request_device_with_descriptor(&info).await?);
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
            queue: device.queue(),
            device,
            lost: Rc::default(),
        }
    }

    pub fn native(&self) -> &GpuDevice {
        &self.device
    }

    /// Why the device was lost, if it came from [`Self::request`].
    pub fn lost(&self) -> Option<&GpuDeviceLostInfo> {
        self.lost.get().map(JsCast::unchecked_ref)
    }

    pub fn allocate(&self, info: &GpuBufferDescriptor) -> Result<Buffer, JsValue> {
        Ok(Buffer(self.device.create_buffer(info)?))
    }

    /// Takes effect after the work submitted so far. The buffer needs `COPY_DST` usage, and the
    /// offset and length multiples of four.
    pub fn write(&self, to: &Buffer, offset: u64, bytes: &[u8]) -> Result<(), JsValue> {
        let queue = &self.queue;
        queue.write_buffer_with_f64_and_u8_slice(&to.0, offset as f64, bytes)
    }

    /// Reserve immutable bind groups before recording. Use uniform slots for scalars.
    pub fn group(&self, pipeline: &Pipeline, buffers: &[View<'_, Buffer>]) -> Group {
        let entry = |(binding, v): (usize, &View<'_, Buffer>)| {
            let resource = GpuBufferBinding::new(v.buffer.native());
            resource.set_offset_f64(v.offset as f64);
            resource.set_size_f64(v.size as f64);
            GpuBindGroupEntry::new_with_gpu_buffer_binding(binding as u32, &resource)
        };
        let entries: Vec<_> = buffers.iter().enumerate().map(entry).collect();
        let info = GpuBindGroupDescriptor::new(&entries, &pipeline.get_bind_group_layout(0));
        self.device.create_bind_group(&info)
    }

    /// Leave `info` unchanged until this ends, because a retry reads it again.
    pub async fn prepare(&self, info: &GpuComputePipelineDescriptor) -> Result<Pipeline, JsValue> {
        let info = info.clone();
        let compiling =
            self.compile(move |d| d.create_compute_pipeline_async(&info).unchecked_into());
        Ok(compiling.ready().await?.unchecked_into())
    }

    /// Start compiling a pipeline now. `start` runs again if another shader's crash took it down.
    pub fn compile(&self, start: impl Fn(&GpuDevice) -> Promise + 'static) -> Compiling {
        let device = self.device.clone();
        let first = start(&device);
        let retried = Rc::new(Cell::new(false));
        Compiling {
            pipeline: future_to_promise(compile(device, first, start, retried.clone())),
            retried,
        }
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
        let recorded = record().map(|cmd| {
            self.queue.submit(&[cmd]);
            self.queue.on_submitted_work_done()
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

/// Times passes on a device that has the `timestamp-query` feature.
pub struct Timer {
    queries: GpuQuerySet,
    resolved: GpuBuffer,
    readable: GpuBuffer,
    /// Whether `readable` still waits for earlier work.
    reading: Rc<Cell<bool>>,
    capacity: u32,
    /// How many passes have been timed since `start`, or none if they aren't timed.
    timed: Cell<Option<u32>>,
}

impl Timer {
    pub fn new(device: &Device, capacity: u32) -> Result<Self, JsValue> {
        let (device, count) = (device.native(), 2 * capacity);
        let buffer = |usage| device.create_buffer(&GpuBufferDescriptor::new(8 * count, usage));
        let info = GpuQuerySetDescriptor::new(count, GpuQueryType::Timestamp);
        Ok(Self {
            queries: device.create_query_set(&info)?,
            resolved: buffer(QUERY_RESOLVE | COPY_SRC)?,
            readable: buffer(MAP_READ | COPY_DST)?,
            reading: Rc::default(),
            capacity,
            timed: Cell::default(),
        })
    }

    /// Time the passes from here to `resolve`, unless earlier times are still being read.
    pub fn start(&self) {
        self.timed.set((!self.reading.get()).then_some(0));
    }

    /// What the next pass writes, up to `capacity` passes. A compute pass takes the same dictionary.
    pub fn pass(&self) -> Option<GpuRenderPassTimestampWrites> {
        let timed = self.timed.get().filter(|&n| n < self.capacity)?;
        let writes = GpuRenderPassTimestampWrites::new(&self.queries);
        writes.set_beginning_of_pass_write_index(2 * timed);
        writes.set_end_of_pass_write_index(2 * timed + 1);
        self.timed.set(Some(timed + 1));
        Some(writes)
    }

    /// Record this after the last pass. Submit it, then call `read`.
    pub fn resolve(&self, encoder: &GpuCommandEncoder) -> Result<(), JsValue> {
        let Some(timed) = self.timed.get().filter(|&n| n > 0) else {
            return Ok(());
        };
        let (from, to, size) = (&self.resolved, &self.readable, 16 * timed);
        encoder.resolve_query_set_with_u32(&self.queries, 0, 2 * timed, from, 0);
        // Only Chrome has the form without offsets.
        encoder.copy_buffer_to_buffer_with_u32_and_u32_and_u32(from, 0, to, 0, size)
    }

    /// When each pass started and ended, in nanoseconds, or nothing if the device is gone. They are
    /// wrong if the submission failed. No other work is timed until this future ends or is dropped.
    pub fn read(&self) -> Option<impl Future<Output = Option<Vec<u64>>> + use<>> {
        let timed = self.timed.take().filter(|&n| n > 0)?;
        self.reading.set(true);
        let mapped = JsFuture::from(self.readable.map_async(MAP_READ));
        let reading = Reading(self.readable.clone(), self.reading.clone());
        Some(async move {
            mapped.await.ok()?;
            let buffer = &reading.0;
            let times = buffer
                .get_mapped_range_with_u32_and_u32(0, 16 * timed)
                .ok()?;
            Some(BigUint64Array::new(&times).to_vec())
        })
    }
}

struct Reading(GpuBuffer, Rc<Cell<bool>>);

impl Drop for Reading {
    fn drop(&mut self) {
        self.0.unmap();
        self.1.set(false);
    }
}

impl Drop for Timer {
    fn drop(&mut self) {
        self.queries.destroy();
        self.resolved.destroy();
        self.readable.destroy();
    }
}

/// A pipeline that compiles in the background.
#[derive(Clone)]
pub struct Compiling {
    pipeline: Promise,
    retried: Rc<Cell<bool>>,
}

impl Compiling {
    pub fn ready(&self) -> JsFuture {
        self.pipeline.clone().into()
    }

    pub fn retried(&self) -> bool {
        self.retried.get()
    }
}

/// Record one dispatch. `offsets` move the group's dynamic bindings.
pub fn dispatch(
    pass: &GpuComputePassEncoder,
    pipeline: &Pipeline,
    group: Option<&Group>,
    offsets: &[u32],
    [x, y, z]: [u32; 3],
) -> Result<(), JsValue> {
    pass.set_pipeline(pipeline);
    if offsets.is_empty() {
        pass.set_bind_group(0, group);
    } else {
        pass.set_bind_group_with_u32_slice_and_u32_and_dynamic_offsets_data_length(
            0,
            group,
            offsets,
            0,
            offsets.len() as u32,
        )?;
    }
    pass.dispatch_workgroups_with_workgroup_count_y_and_workgroup_count_z(x, y, z);
    Ok(())
}

// The browser has one shader compiler for all its devices, so they share these. Another WebAssembly
// module has its own, so neither sees the other's crashes.
thread_local! {
    static COMPILING: Cell<u32> = const { Cell::new(0) };
    static CRASHES: Cell<u32> = const { Cell::new(0) };
    static FAILED_RETRIES: Cell<u32> = const { Cell::new(0) };
}

type Compiled = Result<JsValue, JsValue>;

/// Retry `first` once if it failed together with another pipeline. One shader that crashes Apple's
/// compiler takes down the others compiling with it, and those compile when tried alone. A shader
/// that crashes by itself crashes every time, and each attempt takes seconds.
async fn compile(
    device: GpuDevice,
    first: Promise,
    start: impl Fn(&GpuDevice) -> Promise,
    retried: Rc<Cell<bool>>,
) -> Compiled {
    let before = CRASHES.get();
    let error = match attempt(first).await {
        Err(error) if crashed(&error) => error,
        result => return result,
    };
    // Pipelines that fail together are rejected a few milliseconds apart.
    sleep().await?;
    let together = CRASHES.get() - before > 1;
    loop {
        check(&device).await?;
        if !together || FAILED_RETRIES.get() >= 2 {
            return Err(error);
        }
        // Another crash would take down whatever else is compiling.
        if COMPILING.get() == 0 {
            break;
        }
        sleep().await?;
    }
    retried.set(true);
    let result = attempt(start(&device)).await;
    if result.as_ref().is_err_and(crashed) {
        FAILED_RETRIES.set(FAILED_RETRIES.get() + 1);
    }
    check(&device).await?;
    result
}

async fn attempt(compiling: Promise) -> Compiled {
    COMPILING.set(COMPILING.get() + 1);
    let result = JsFuture::from(compiling).await;
    COMPILING.set(COMPILING.get() - 1);
    if result.as_ref().is_err_and(crashed) {
        CRASHES.set(CRASHES.get() + 1);
    }
    result
}

/// Why a pipeline failed: `validation` for a wrong shader, or `internal` for a crashed compiler.
pub fn reason(error: &JsValue) -> Option<String> {
    Reflect::get(error, &"reason".into()).ok()?.as_string()
}

fn crashed(error: &JsValue) -> bool {
    reason(error).as_deref() == Some("internal")
}

/// Fails if `device` is lost. Chrome reports every pipeline as compiled on a lost device, but no
/// browser maps its buffers. Waiting for `lost` would keep this page in memory as long as the
/// device lives.
async fn check(device: &GpuDevice) -> Result<(), JsValue> {
    device.push_error_scope(GpuErrorFilter::OutOfMemory);
    // Safari reports mapping a lost device's buffer as a validation error too.
    device.push_error_scope(GpuErrorFilter::Validation);
    let buffer = device.create_buffer(&GpuBufferDescriptor::new(4, MAP_READ));
    let mapping = buffer.map(|b| (b.map_async(MAP_READ), b));
    let (invalid, full) = (device.pop_error_scope(), device.pop_error_scope());
    let (mapped, buffer) = mapping?;
    let mapped = JsFuture::from(mapped).await;
    buffer.destroy();
    let _ = invalid.await;
    let full = full.await.is_ok_and(|error| !error.is_null());
    if mapped.is_ok() || full {
        return Ok(());
    }
    Err("the device was lost".into())
}

async fn sleep() -> Compiled {
    let wait = Promise::new(&mut |resolve, _| {
        // Workers have the same function.
        let window: Window = global().unchecked_into();
        let _ = window.set_timeout_with_callback_and_timeout_and_arguments_0(&resolve, 50);
    });
    JsFuture::from(wait).await
}
