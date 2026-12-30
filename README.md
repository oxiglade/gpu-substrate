# gpu-substrate

`gpu-substrate` lets compute and graphics use the same GPU buffers. It has no default dependencies. Enable the backend you use. Each consumer pins its own Git revision and decides what to allocate, launch, copy, retry and wait for.

| Feature | Prepare once | Bind and submit |
| --- | --- | --- |
| `metal` | MSL and `MTLCompileOptions` as a `Library`, then one pipeline for each entry point | Pass buffers, inline bytes and skipped slots in order on a compute encoder, with threadgroup memory in its own slots. `dispatch` takes exact threads or whole threadgroups. `Queue` submits runs without waiting. |
| `cuda` | PTX as a `Module` on a `Context`, then one pipeline for each entry point | `launch` submits immediately to the `Stream` with explicit grid, block and shared memory sizes. Pass device ranges, null pointers and scalar bytes in parameter order. `copy`, `fill` and `read` join the same stream. |
| `vulkan` | Native compute descriptor, layout and optional cache | Reserve a separate set 0 per outstanding dispatch. `dispatch` updates consecutive storage bindings and pushes bytes at offset zero. `submit` ends the command buffer and submits it with your fence. |
| `webgpu` | Browser compute descriptor, then one immutable group per buffer combination | Select a group and dynamic offsets on an open pass. Use a reserved uniform slot for scalars. `Device::run` records one pass, submits it and returns a completion future. `Device::submit` does the same with your encoder. `Device::write` and `Device::read` copy bytes in and out. `Device::compile` compiles any pipeline in the background and tries again if another shader crashed the browser's compiler, and `prepare` uses it. `Timer` measures passes on a device with the `timestamp-query` feature. |
| `wgpu` | `Gpu::prepare` binds WGSL and a fixed group | The original `Gpu`, `Dispatch` and `wgpu` exports remain available with this feature. `encode` opens its own pass. |

`Buffer::view(offset, size, alignment)` checks a nonempty byte range against capacity and checks the starting offset. Supply the alignment required by the device and shader. Metal and CUDA pass addresses, so the kernel must respect the declared extent. The caller also makes sure that everything in a dispatch belongs to one device, and owns alias checks, barriers and synchronization with other queues. An unsafe import requires the true device, extent and backing lifetime. Never free, remap or overwrite an imported allocation while the GPU uses it.

On Metal, CUDA and Vulkan, put all dependent work in one `scope`, including native consumers. Nothing submits on scope exit. Leaving the scope waits for outstanding submissions, even after an early error or panic, before releasing the Rust borrows. CUDA waits at the end even if only another library used the stream, and returns the wait's result beside the callback's. If that wait failed, the GPU may still be using the storage, and after a panic the process aborts. Metal's `shared()` and `contents()` borrow shared storage in place. Raw commands outside these bindings remain the caller's responsibility. WebGPU retains submitted resources and reports validation, memory and internal errors through the future. It reports device loss only for a device from `Device::request`. For a device passed to `Device::new`, its owner watches the `lost` promise.

## Submit Metal work without waiting

`metal::Queue` holds a fixed number of runs between waits. `run` submits a command buffer at once. `defer` adds to an open one, which the next `run`, `submit` or `wait` submits.

```rust
let mut queue = Queue::new(&device, 64)?;
let first = unsafe { queue.run(|command| encode(command, &a))? };
let second = unsafe { queue.defer(|command| encode(command, &b))? };
if let Err(failure) = queue.wait() {
    // Runs before `failure.run` finished. Treat what later runs wrote as invalid.
}
```

The callback gets the native command buffer, so it can create its own encoders, signal an event or pass the command to Objective-C. The borrow checker can't see unfinished runs, so don't read or write their storage from the host until `wait` returns. Runs that share a command buffer fail together, and `Failure` names the first. When the window is full, `run` and `defer` return `Error::WindowFull` and the caller decides when to wait.

On CUDA, `Context::new` returns an error if there is no driver, and every call restores the thread's previous context. `Context::enter` does the same around calls to other libraries, such as cuBLAS.

## Test and time in a browser

`browser/test.mjs` opens pages in Chrome on its software graphics driver, collects the errors that no error scope caught, and checks that the browser frees a closed page. It needs `playwright-core`, installed where you run the test. `browser/bench.mjs` needs only Node. It serves a folder, opens it in any browser and returns the JSON the page posts back. `browser/webkit.m` opens Safari's engine for it.

A crate that depends on this one already has these files, at the revision it pins. `cargo metadata` prints the path.

## What hasn't been tested

No test has seen a kernel fault on a real GPU yet. On Metal, `a_failed_run` checks `Failure` against a command buffer that macOS timed out, not one whose kernel faulted. On CUDA, the error that `scope` returns from its wait has only been checked with a simulated driver. `kernel_fault` causes a real fault, so CI doesn't run it.

## Save compiled shaders

The `store` feature keeps compiled shaders and kernels on disk, so that a program doesn't compile them again the next time it starts. It works on Linux and doesn't touch the GPU: the caller decides what to save and what identifies it.

```rust
let store = Store::open("my-library/kernels-v1")?;
let key = Key::new(&[source, options, compiler_version, device]);
let kernel = match store.read(&key) {
    Some(kernel) => kernel,
    None => {
        let kernel = compile()?;
        let _ = store.write(&key, &kernel);
        kernel
    }
};
```

Put everything that affects the compiled code in the key, including the device and the driver. `read` returns `None` for a file that is missing, damaged or could have been written by another user, and the next `write` replaces it. Each entry is its own file of up to 16 MiB. Opening a directory that holds more than 256 MiB deletes the entries that have gone unused the longest.

## Run the handoff checks

The tests compare both buffers bit for bit after the consumer, including guards and the inactive tail. They use independent FP32 kernels, width 129 and 1, 3, then 1 rows. They do not run Tensil or oxyrhi.

```sh
cargo test
cargo test --release --features metal --test metal -- --ignored --test-threads=1
cargo test --release --features cuda --test cuda rebind -- --ignored
cargo test --release --features cuda --test cuda stream_work -- --ignored
cargo test --release --features cuda --test cuda kernel_fault -- --ignored
cargo test --features vulkan --test vulkan -- --ignored
```

`kernel_fault` writes to a null address on purpose, so run it only on a machine you can restart. Metal needs an Apple GPU and macOS 15 or later for the math options in the test. CUDA uses NVRTC 12.6 and a compute 6.1 target. To compile separately, run the CUDA command with `offline_ptx` instead of `rebind`, then set `REBIND_PTX` to the absolute path of `target/rebind.ptx` on the GPU host. Vulkan needs `glslangValidator` and a host-coherent memory type.

For browser WebGPU, install the `wasm32-unknown-unknown` Rust target and the `wasm-bindgen` CLI matching `Cargo.lock`. Serve `target/browser` on a secure origin or localhost and open `rebind.html`.

```sh
RUSTFLAGS='--cfg=web_sys_unstable_apis' cargo build --target wasm32-unknown-unknown --features webgpu --example webgpu
wasm-bindgen --target web --out-dir target/browser target/wasm32-unknown-unknown/debug/examples/webgpu.wasm
cp examples/rebind.html target/browser/
```
