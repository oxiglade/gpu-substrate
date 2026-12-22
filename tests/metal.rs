#![cfg(all(feature = "metal", target_vendor = "apple"))]
mod common;
use common::*;
use gpu_substrate::metal::*;
use objc2_foundation::NSString;
use objc2_metal::*;

const SOURCE: &str = "#include <metal_stdlib>
using namespace metal;
kernel void broadcast(device const float *x [[buffer(0)]], device float *y [[buffer(1)]], constant uint &w [[buffer(2)]], uint i [[thread_position_in_grid]]) { y[i]=x[i]+x[i%w]; }
kernel void consume(device const float *x [[buffer(0)]], device float *y [[buffer(1)]], uint i [[thread_position_in_grid]]) { y[i]=2*x[i]; }";

#[test]
#[ignore = "requires Apple GPU"]
fn rebind() {
    objc2::rc::autoreleasepool(|_| unsafe {
        let d = MTLCreateSystemDefaultDevice().unwrap();
        let info = device_info(&d);
        println!("{info:?}");
        let q = d.newCommandQueue().unwrap();
        let opts = MTLCompileOptions::new();
        opts.setMathMode(MTLMathMode::Safe);
        opts.setMathFloatingPointFunctions(MTLMathFloatingPointFunctions::Precise);
        let compile = |name| {
            prepare(
                &d,
                &NSString::from_str(SOURCE),
                &NSString::from_str(name),
                &opts,
            )
            .unwrap()
        };
        let add = compile("broadcast");
        let consumer = compile("consume");
        let mut banks: [[Buffer; 3]; 2] = std::array::from_fn(|bank| {
            std::array::from_fn(|j| {
                let mut b = if j == 0 {
                    Buffer::import(
                        &d.newBufferWithLength_options(
                            BYTES,
                            MTLResourceOptions::StorageModeShared,
                        )
                        .unwrap(),
                    )
                } else {
                    Buffer::allocate(&d, BYTES, MTLResourceOptions::StorageModeShared).unwrap()
                };
                let data = if j == 0 { input(bank) } else { GUARD };
                b.shared()
                    .unwrap()
                    .copy_from_slice(std::slice::from_raw_parts(data.as_ptr().cast(), BYTES));
                b
            })
        });
        let mut expected = [[GUARD; 2]; 2];
        for (bank, start, n) in RUNS {
            let [x, y, z] = &mut banks[bank];
            let ptr = z.shared().unwrap().as_ptr();
            let command = q.commandBuffer().unwrap();
            assert_eq!(device_info(&command.device()), info);
            assert_eq!(gpu_duration(&command), None);
            let enc = command.computeCommandEncoder().unwrap();
            let size = |width| MTLSize {
                width,
                height: 1,
                depth: 1,
            };
            let before = allocations();
            let result = scope(&command, &enc, |batch| {
                batch.dispatch(
                    &add,
                    &[
                        Arg::Buffer(x.view((start * 4) as _, (n * 4) as _, 256).unwrap()),
                        Arg::Buffer(y.view((start * 4) as _, (n * 4) as _, 256).unwrap()),
                        Arg::Bytes(&129u32.to_ne_bytes()),
                    ],
                    size(n),
                    size(128),
                )?;
                enc.memoryBarrierWithScope(MTLBarrierScope::Buffers);
                enc.setComputePipelineState(&consumer);
                enc.setBuffer_offset_atIndex(Some(y.native()), start * 4, 0);
                enc.setBuffer_offset_atIndex(Some(z.native()), start * 4, 1);
                enc.dispatchThreads_threadsPerThreadgroup(size(n), size(128));
                batch.submit()?;
                if n == 387 {
                    batch.submit()?;
                }
                Ok(())
            });
            let count = allocations() - before;
            if n == 387 {
                assert!(matches!(result, Err(Error::AlreadySubmitted)));
            } else {
                result.unwrap();
            }
            assert_eq!(command.status(), MTLCommandBufferStatus::Completed);
            println!("GPU duration: {:?}", gpu_duration(&command));
            assert_eq!(ptr, z.shared().unwrap().as_ptr());
            reference(&mut expected[bank], bank, start, n);
            for (b, want) in [y, z].into_iter().zip(&expected[bank]) {
                assert_eq!(
                    b.shared().unwrap(),
                    std::slice::from_raw_parts(want.as_ptr().cast::<u8>(), BYTES)
                );
            }
            println!(
                "{n} threads, offset {}, guards and pointer OK, {count} Rust allocations",
                start * 4
            );
            assert_eq!(count, 0);
        }
    });
}
