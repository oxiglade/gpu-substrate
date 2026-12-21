# gpu-substrate

`gpu-substrate` lets compute and graphics use the same GPU buffers. It currently uses wgpu for Metal and browser WebGPU. It has no dependency on Tensil or OxyRHI.

Use `Gpu::request` for a headless device, or pass an existing device and its queue to `Gpu`. `Gpu::prepare` binds buffers in order to group 0 of a WGSL compute shader. `Dispatch::encode` records the compute pass on the caller's command encoder. The caller can bind the output in a render pass before submitting the encoder.

Pin a tested Git revision in each consumer. This lets one project try a new dispatch path while another stays on its current revision. Keep tensor operators and render pipelines in the consumers.
