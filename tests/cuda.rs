#![cfg(all(feature = "cuda", not(target_arch = "wasm32")))]
mod common;
use common::*;
use cudarc::{
    driver::{CudaContext, result},
    nvrtc::{CompileOptions, Ptx, compile_ptx_with_opts},
};
use gpu_substrate::cuda::*;
use std::ptr;

const SOURCE: &str = r#"
extern "C" __global__ void broadcast(const float *x, float *y, unsigned w, unsigned n) {
    unsigned i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i<n) y[i]=x[i]+x[i%w];
}
extern "C" __global__ void consume(const float *x, float *y, unsigned n) {
    unsigned i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i<n) y[i]=2*x[i];
}"#;

fn compile() -> Ptx {
    compile_ptx_with_opts(
        SOURCE,
        CompileOptions {
            fmad: Some(false),
            arch: Some("compute_61"),
            ..Default::default()
        },
    )
    .unwrap()
}

#[test]
#[ignore = "requires NVRTC on the build host"]
fn offline_ptx() {
    std::fs::write("target/rebind.ptx", compile().to_src()).unwrap();
}

#[test]
#[ignore = "requires CUDA and either NVRTC or REBIND_PTX"]
fn rebind() {
    let ctx = CudaContext::new(0).unwrap();
    println!("{}", ctx.name().unwrap());
    let stream = ctx.new_stream().unwrap();
    let s = stream.cu_stream();
    let ptx = std::env::var_os("REBIND_PTX").map_or_else(compile, Ptx::from_file);
    let add = prepare(&ctx, ptx.clone(), "broadcast").unwrap();
    let consumer = prepare(&ctx, ptx, "consume").unwrap();
    unsafe {
        let inputs: [_; 2] = std::array::from_fn(|_| Buffer::allocate(&ctx, BYTES).unwrap());
        let banks: [[Buffer; 3]; 2] = std::array::from_fn(|bank| {
            std::array::from_fn(|j| {
                let b = if j == 0 {
                    Buffer::import(&ctx, inputs[bank].native(), BYTES).unwrap()
                } else {
                    Buffer::allocate(&ctx, BYTES).unwrap()
                };
                let data = if j == 0 { input(bank) } else { GUARD };
                result::memcpy_htod_sync(b.native(), &data).unwrap();
                b
            })
        });
        ctx.synchronize().unwrap();
        let mut expected = [[GUARD; 2]; 2];
        let block = (128, 1, 1);
        let early = scope(&ctx, s, |batch| {
            let x = &banks[0][0];
            batch.launch(
                &add,
                [
                    Arg::Buffer(x.view(0, 4, 4).unwrap()),
                    Arg::Buffer(banks[0][1].view(0, 4, 4).unwrap()),
                    Arg::Bytes(&1u32.to_ne_bytes()),
                    Arg::Bytes(&0u32.to_ne_bytes()),
                ],
                (1, 1, 1),
                block,
                0,
            )?;
            Err(Error::WrongContext)
        });
        assert!(matches!(early, Err(Error::WrongContext)));
        for (bank, start, n) in RUNS {
            let [x, y, z] = &banks[bank];
            let offset = (start * 4) as u64;
            let size = (n * 4) as u64;
            let mut live = n as u32;
            let grid = (live.div_ceil(128), 1, 1);
            let before = allocations();
            scope(&ctx, s, |batch| {
                batch.launch(
                    &add,
                    [
                        Arg::Buffer(x.view(offset, size, 256).unwrap()),
                        Arg::Buffer(y.view(offset, size, 256).unwrap()),
                        Arg::Bytes(&129u32.to_ne_bytes()),
                        Arg::Bytes(&live.to_ne_bytes()),
                    ],
                    grid,
                    block,
                    0,
                )?;
                let mut src = y.native() + offset;
                let mut dst = z.native() + offset;
                result::launch_kernel(
                    consumer.native(),
                    grid,
                    block,
                    0,
                    s,
                    &mut [
                        ptr::from_mut(&mut src).cast(),
                        ptr::from_mut(&mut dst).cast(),
                        ptr::from_mut(&mut live).cast(),
                    ],
                )?;
                batch.wait()
            })
            .unwrap();
            let count = allocations() - before;
            reference(&mut expected[bank], bank, start, n);
            for (b, want) in [y, z].into_iter().zip(&expected[bank]) {
                let mut got = [0u32; WORDS];
                result::memcpy_dtoh_sync(&mut got, b.native()).unwrap();
                assert_eq!(got, want.map(f32::to_bits));
            }
            println!("{n} active, {grid:?}, offset {offset}, guards OK, {count} Rust allocations");
            assert_eq!(count, 0);
        }
    }
}
