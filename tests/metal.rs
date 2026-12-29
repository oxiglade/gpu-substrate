#![cfg(all(feature = "metal", target_vendor = "apple"))]
mod common;
use common::*;
use gpu_substrate::metal::*;
use objc2::rc::autoreleasepool;
use objc2_foundation::NSString;
use objc2_metal::*;

const SOURCE: &str = "#include <metal_stdlib>
using namespace metal;
kernel void broadcast(device const float *x [[buffer(0)]], device float *y [[buffer(1)]], constant uint &w [[buffer(2)]], uint i [[thread_position_in_grid]]) { y[i]=x[i]+x[i%w]; }
kernel void consume(device const float *x [[buffer(0)]], device float *y [[buffer(1)]], uint i [[thread_position_in_grid]]) { y[i]=2*x[i]; }
kernel void step(device uint *x [[buffer(0)]], constant uint2 &k [[buffer(1)]], uint i [[thread_position_in_grid]]) { x[i]=x[i]*k.x+k.y; }
kernel void slots(device uint *out [[buffer(0)]], constant uint &add [[buffer(2)]], threadgroup uint *a [[threadgroup(0)]], threadgroup uint *b [[threadgroup(1)]], uint t [[thread_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {
    a[t]=t; b[t]=g*100;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[g*8+t]=a[7-t]+b[7-t]+add;
}
kernel void spin(device atomic_uint *x [[buffer(0)]]) { while (atomic_load_explicit(x, memory_order_relaxed) != 1) atomic_fetch_add_explicit(x, 2, memory_order_relaxed); }";

fn size(width: usize) -> MTLSize {
    MTLSize {
        width,
        height: 1,
        depth: 1,
    }
}

fn library(d: &Device) -> Library {
    let opts = MTLCompileOptions::new();
    opts.setMathMode(MTLMathMode::Safe);
    opts.setMathFloatingPointFunctions(MTLMathFloatingPointFunctions::Precise);
    Library::compile(d, &NSString::from_str(SOURCE), &opts).unwrap()
}

fn shared(d: &Device, words: &[u32]) -> Buffer {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_ne_bytes()).collect();
    let mut b = Buffer::allocate(d, bytes.len(), MTLResourceOptions::StorageModeShared).unwrap();
    b.shared().unwrap().copy_from_slice(&bytes);
    b
}

fn words(b: &Buffer) -> Vec<u32> {
    let bytes = b.contents().unwrap().chunks_exact(4);
    bytes
        .map(|w| u32::from_ne_bytes(w.try_into().unwrap()))
        .collect()
}

/// x = x * by + add, for the first `n` words. The order of two steps changes the result.
unsafe fn step(c: &Command, p: &Pipeline, x: &Buffer, n: usize, by: u32, add: u32) {
    let enc = c.computeCommandEncoder().unwrap();
    let k: Vec<u8> = [by, add].iter().flat_map(|w| w.to_ne_bytes()).collect();
    let args = [
        Arg::Buffer(x.view(0, n as u64 * 4, 4).unwrap()),
        Arg::Bytes(&k),
    ];
    unsafe { dispatch(&enc, p, &args, Grid::Threads(size(n)), size(1)).unwrap() };
    enc.endEncoding();
}

#[test]
#[ignore = "requires Apple GPU"]
fn rebind() {
    autoreleasepool(|_| unsafe {
        let d = MTLCreateSystemDefaultDevice().unwrap();
        let info = device_info(&d);
        println!("{info:?}");
        let q = d.newCommandQueue().unwrap();
        let library = library(&d);
        let add = library.pipeline(&NSString::from_str("broadcast")).unwrap();
        let consumer = library.pipeline(&NSString::from_str("consume")).unwrap();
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
            let before = allocations();
            let result = scope(&command, &enc, |batch| {
                batch.dispatch(
                    &add,
                    &[
                        Arg::Buffer(x.view((start * 4) as _, (n * 4) as _, 256).unwrap()),
                        Arg::Buffer(y.view((start * 4) as _, (n * 4) as _, 256).unwrap()),
                        Arg::Bytes(&129u32.to_ne_bytes()),
                    ],
                    Grid::Threads(size(n)),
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

#[test]
#[ignore = "requires Apple GPU"]
fn slots_and_threadgroups() {
    autoreleasepool(|_| unsafe {
        let d = MTLCreateSystemDefaultDevice().unwrap();
        let library = library(&d);
        let p = library.pipeline(&NSString::from_str("slots")).unwrap();
        assert!(matches!(
            library.pipeline(&NSString::from_str("absent")),
            Err(Error::MissingFunction)
        ));
        let out = shared(&d, &[7; 32]);
        let mut q = Queue::new(&d, 1).unwrap();
        q.run(|c| {
            let enc = c.computeCommandEncoder().unwrap();
            let args = [
                Arg::Threadgroup(32),
                Arg::Buffer(out.view(16, 96, 4).unwrap()),
                Arg::Skip,
                Arg::Bytes(&5u32.to_ne_bytes()),
                Arg::Threadgroup(32),
            ];
            let done = dispatch(&enc, &p, &args, Grid::Threadgroups(size(3)), size(8));
            enc.endEncoding();
            done
        })
        .unwrap();
        q.wait().unwrap();
        let mut want = [7; 32];
        for (i, w) in want[4..28].iter_mut().enumerate() {
            *w = (7 - i % 8 + i / 8 * 100 + 5) as u32;
        }
        assert_eq!(words(&out), want);
    });
}

#[test]
#[ignore = "requires Apple GPU"]
fn queue_runs_in_order_without_waiting() {
    autoreleasepool(|_| unsafe {
        let d = MTLCreateSystemDefaultDevice().unwrap();
        let p = library(&d).pipeline(&NSString::from_str("step")).unwrap();
        let x = shared(&d, &[1, 2, 3, 4]);
        let mut q = Queue::new(&d, 5).unwrap();
        let mut commands = Vec::new();
        let mut note = |c: &Command| commands.push(std::ptr::from_ref(c) as usize);

        assert_eq!(
            q.run(|c| {
                note(c);
                step(c, &p, &x, 3, 2, 1);
                Ok(())
            })
            .unwrap(),
            1
        );
        assert_eq!(
            q.defer(|c| {
                note(c);
                step(c, &p, &x, 3, 3, 0);
                Ok(())
            })
            .unwrap(),
            2
        );
        assert_eq!(
            q.defer(|c| {
                note(c);
                step(c, &p, &x, 3, 1, 5);
                Ok(())
            })
            .unwrap(),
            3
        );
        // This submits the open command buffer, but its own is dropped with what it recorded.
        let failed = q.run(|c| {
            step(c, &p, &x, 4, 0, 0);
            Err(Error::InvalidArgument)
        });
        assert!(matches!(failed, Err(Error::InvalidArgument)));
        assert_eq!(
            q.run(|c| {
                note(c);
                step(c, &p, &x, 3, 10, 0);
                Ok(())
            })
            .unwrap(),
            4
        );
        assert_eq!(
            q.defer(|c| {
                note(c);
                step(c, &p, &x, 3, 1, 1);
                Ok(())
            })
            .unwrap(),
            5
        );
        assert!(matches!(q.run(|_| unreachable!()), Err(Error::WindowFull)));
        assert_eq!((q.pending(), q.finished()), (5, 0));
        assert_eq!(commands[1], commands[2]);
        assert_ne!(commands[0], commands[1]);
        assert_ne!(commands[2], commands[3]);
        assert_ne!(commands[3], commands[4]);

        std::thread::scope(|s| s.spawn(|| q.wait().unwrap()).join().unwrap());
        assert_eq!((q.pending(), q.finished()), (0, 5));
        assert_eq!(words(&x), [141, 201, 261, 4]);

        let before = allocations();
        for i in 0..5 {
            let bind = |c: &Command| {
                let enc = c.computeCommandEncoder().unwrap();
                let args = [
                    Arg::Buffer(x.view(0, 4, 4).unwrap()),
                    Arg::Bytes(&[1, 0, 0, 0, 1, 0, 0, 0]),
                ];
                let done = dispatch(&enc, &p, &args, Grid::Threads(size(1)), size(1));
                enc.endEncoding();
                done
            };
            assert_eq!(
                if i % 2 == 0 {
                    q.run(bind)
                } else {
                    q.defer(bind)
                }
                .unwrap(),
                6 + i
            );
        }
        q.wait().unwrap();
        assert_eq!(allocations() - before, 0);
        assert_eq!(words(&x), [146, 201, 261, 4]);

        q.defer(|c| {
            step(c, &p, &x, 4, 0, 9);
            Ok(())
        })
        .unwrap();
        drop(q);
        assert_eq!(words(&x), [9; 4]);
    });
}

#[test]
#[ignore = "hangs an Apple GPU until the system stops it"]
fn a_failed_run_is_named_and_earlier_results_survive() {
    autoreleasepool(|_| unsafe {
        let d = MTLCreateSystemDefaultDevice().unwrap();
        let library = library(&d);
        let p = library.pipeline(&NSString::from_str("step")).unwrap();
        let spin = library.pipeline(&NSString::from_str("spin")).unwrap();
        let (x, y, flag) = (shared(&d, &[1; 4]), shared(&d, &[1; 4]), shared(&d, &[0]));
        let mut q = Queue::new(&d, 8).unwrap();
        q.run(|c| {
            step(c, &p, &x, 4, 2, 1);
            Ok(())
        })
        .unwrap();
        q.wait().unwrap();
        assert_eq!(
            q.run(|c| {
                step(c, &p, &x, 4, 2, 1);
                Ok(())
            })
            .unwrap(),
            2
        );
        assert_eq!(
            q.defer(|c| {
                step(c, &p, &y, 4, 2, 1);
                Ok(())
            })
            .unwrap(),
            3
        );
        let hang = q.defer(|c| {
            let enc = c.computeCommandEncoder().unwrap();
            let args = [Arg::Buffer(flag.view(0, 4, 4).unwrap())];
            let done = dispatch(&enc, &spin, &args, Grid::Threads(size(1)), size(1));
            enc.endEncoding();
            done
        });
        assert_eq!(hang.unwrap(), 4);
        assert_eq!(
            q.run(|c| {
                step(c, &p, &y, 4, 2, 1);
                Ok(())
            })
            .unwrap(),
            5
        );
        let failure = q.wait().unwrap_err();
        println!("{failure:?}");
        // Run 3 didn't fail itself, but it shares a command buffer with run 4.
        assert_eq!(failure.run, 3);
        assert_eq!((q.pending(), q.finished()), (0, 5));
        assert_eq!(words(&x), [7; 4]);
    });
}
