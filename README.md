# gpu-substrate

`gpu-substrate` lets compute and graphics use the same GPU buffers. It has no default dependencies. Enable the backend you use. Each consumer pins its own Git revision and decides what to allocate, launch, copy, retry and wait for.

| Feature | Prepare once | Bind and submit |
| --- | --- | --- |
| `metal` | MSL, entry point and `MTLCompileOptions` | Pass buffers and inline bytes in slot order on an existing compute encoder. `dispatch` takes exact thread and group sizes. `submit` ends that encoder and commits its command. |
| `cuda` | PTX and entry point on a `CudaContext` | `launch` submits immediately to the supplied stream with explicit grid, block and shared memory sizes. Pass device ranges and scalar bytes in parameter order. |
| `vulkan` | Native compute descriptor, layout and optional cache | Reserve a separate set 0 per outstanding dispatch. `dispatch` updates consecutive storage bindings and pushes bytes at offset zero. `submit` ends the command buffer and submits it with your fence. |
| `webgpu` | Browser compute descriptor, then one immutable group per buffer combination | Select a group and dynamic offsets on an open pass. Use a reserved uniform slot for scalars. `Device::run` records one pass, submits it and returns a completion future. `Device::submit` does the same with your encoder. `Device::write` and `Device::read` copy bytes in and out. `Device::compile` compiles any pipeline in the background and tries again if another shader crashed the browser's compiler, and `prepare` uses it. |
| `wgpu` | `Gpu::prepare` binds WGSL and a fixed group | The original `Gpu`, `Dispatch` and `wgpu` exports remain available with this feature. `encode` opens its own pass. |

`Buffer::view(offset, size, alignment)` checks a nonempty byte range against capacity and checks the starting offset. Supply the alignment required by the device and shader. Metal and CUDA pass addresses, so the kernel must respect the declared extent. The caller owns alias checks, barriers and synchronization with other queues. An unsafe import requires the true device, extent and backing lifetime. Never free, remap or overwrite an imported allocation while the GPU uses it.

On Metal, CUDA and Vulkan, put all dependent work in one `scope`, including native consumers. Nothing submits on scope exit. Leaving the scope waits for outstanding submissions, even after an early error or panic, before releasing the Rust borrows. CUDA also allows an explicit `wait` inside the scope. Metal's `shared()` takes an exclusive borrow of shared storage and never stages it. Raw commands outside these bindings remain the caller's responsibility. WebGPU retains submitted resources and reports validation, memory and internal errors through the future. It reports device loss only for a device from `Device::request`. For a device passed to `Device::new`, its owner watches the `lost` promise.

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
cargo test --release --features metal --test metal -- --ignored
cargo test --release --features cuda --test cuda rebind -- --ignored
cargo test --features vulkan --test vulkan -- --ignored
```

Metal needs an Apple GPU and macOS 15 or later for the math options in the test. CUDA uses NVRTC 12.6 and a compute 6.1 target. To compile separately, run the CUDA command with `offline_ptx` instead of `rebind`, then set `REBIND_PTX` to the absolute path of `target/rebind.ptx` on the GPU host. Vulkan needs `glslangValidator` and a host-coherent memory type.

For browser WebGPU, install the `wasm32-unknown-unknown` Rust target and the `wasm-bindgen` CLI matching `Cargo.lock`. Serve `target/browser` on a secure origin or localhost and open `rebind.html`.

```sh
RUSTFLAGS='--cfg=web_sys_unstable_apis' cargo build --target wasm32-unknown-unknown --features webgpu --example webgpu
wasm-bindgen --target web --out-dir target/browser target/wasm32-unknown-unknown/debug/examples/webgpu.wasm
cp examples/rebind.html target/browser/
```
