#![cfg(all(feature = "metal", target_vendor = "apple"))]
use gpu_substrate::metal::*;
use objc2::rc::autoreleasepool;
use objc2_foundation::NSString;
use objc2_metal::*;
use std::{ptr::NonNull, time::Instant};

const N: usize = 400;
fn size(width: usize) -> MTLSize {
    MTLSize {
        width,
        height: 1,
        depth: 1,
    }
}
fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

#[test]
#[ignore]
fn cost() {
    let d = MTLCreateSystemDefaultDevice().unwrap();
    println!("{:?}", device_info(&d));
    let src = NSString::from_str(
        "kernel void k(device uint *a [[buffer(0)]], device uint *b [[buffer(1)]], device uint *c [[buffer(2)]], device uint *e [[buffer(3)]], constant uint4 &s [[buffer(4)]], uint i [[thread_position_in_grid]]) { a[i]=b[i]+c[i]+e[i]+s.x; }",
    );
    let p = Library::compile(&d, &src, &MTLCompileOptions::new())
        .unwrap()
        .pipeline(&NSString::from_str("k"))
        .unwrap();
    let b: [Buffer; 4] = std::array::from_fn(|_| {
        Buffer::allocate(&d, 256, MTLResourceOptions::StorageModeShared).unwrap()
    });
    let s = [1u8; 16];
    // 0: objc2 directly. 1: dispatch(). 2: dispatch() plus the per-argument owner checks it had before.
    let encode = |enc: &Encoder, kind: usize| unsafe {
        let t = Instant::now();
        for _ in 0..N {
            if kind == 0 {
                enc.setComputePipelineState(&p);
                for (i, b) in b.iter().enumerate() {
                    enc.setBuffer_offset_atIndex(Some(b.native()), 0, i);
                }
                enc.setBytes_length_atIndex(NonNull::from(&s[0]).cast(), 16, 4);
                enc.dispatchThreads_threadsPerThreadgroup(size(4), size(4));
                continue;
            }
            if kind == 2 {
                assert!(std::ptr::eq(&*d, &*p.device()));
                for b in &b {
                    assert!(std::ptr::eq(&*d, &*b.native().device()));
                }
            }
            let v = |i: usize| Arg::Buffer(b[i].view(0, 256, 4).unwrap());
            dispatch(
                enc,
                &p,
                &[v(0), v(1), v(2), v(3), Arg::Bytes(&s)],
                Grid::Threads(size(4)),
                size(4),
            )
            .unwrap();
        }
        t.elapsed().as_nanos() as f64 / N as f64
    };
    let q = d.newCommandQueue().unwrap();
    let mut times = [const { Vec::new() }; 3];
    for round in 0..303 {
        for k in 0..3 {
            let kind = (round + k) % 3;
            autoreleasepool(|_| {
                let c = q.commandBuffer().unwrap();
                let enc = c.computeCommandEncoder().unwrap();
                times[kind].push(encode(&enc, kind));
                enc.endEncoding();
                c.commit();
                c.waitUntilCompleted();
            });
        }
    }
    let [raw, new, old] = times.map(median);
    println!(
        "ns per dispatch, 4 buffers and 16 bytes: objc2 {raw:.1}, dispatch {new:.1}, with owner checks {old:.1}"
    );

    let mut queue = Queue::new(&d, 64).unwrap();
    let one = |c: &Command| unsafe {
        let enc = c.computeCommandEncoder().unwrap();
        let v = |i: usize| Arg::Buffer(b[i].view(0, 256, 4).unwrap());
        let r = dispatch(
            &enc,
            &p,
            &[v(0), v(1), v(2), v(3), Arg::Bytes(&s)],
            Grid::Threads(size(4)),
            size(4),
        );
        enc.endEncoding();
        r
    };
    let mut submit = [const { Vec::new() }; 2];
    let mut whole = [const { Vec::new() }; 2];
    for round in 0..200 {
        for k in 0..2 {
            let kind = (round + k) % 2;
            let t = Instant::now();
            if kind == 0 {
                let mut held = Vec::with_capacity(64);
                for _ in 0..64 {
                    autoreleasepool(|_| {
                        let c = q.commandBuffer().unwrap();
                        one(&c).unwrap();
                        c.commit();
                        held.push(c);
                    });
                }
                submit[0].push(t.elapsed().as_nanos() as f64 / 64.);
                held[63].waitUntilCompleted();
                assert!(
                    held.iter()
                        .all(|c| c.status() == MTLCommandBufferStatus::Completed)
                );
            } else {
                for _ in 0..64 {
                    unsafe { queue.run(one) }.unwrap();
                }
                submit[1].push(t.elapsed().as_nanos() as f64 / 64.);
                queue.wait().unwrap();
            }
            whole[kind].push(t.elapsed().as_nanos() as f64 / 64.);
        }
    }
    let [a, b2] = submit.map(median);
    let [c, e] = whole.map(median);
    println!(
        "ns per run, 64 runs: submit objc2 {a:.0}, Queue {b2:.0}; with the wait objc2 {c:.0}, Queue {e:.0}"
    );
}
