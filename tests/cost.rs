#![cfg(all(feature = "metal", target_vendor = "apple"))]
use gpu_substrate::metal::*;
use objc2::rc::autoreleasepool;
use objc2_foundation::NSString;
use objc2_metal::*;
use std::time::{Duration, Instant};

#[test]
#[ignore]
fn cost() {
    let d = MTLCreateSystemDefaultDevice().unwrap();
    println!(
        "{:?} max {}",
        device_info(&d),
        d.recommendedMaxWorkingSetSize()
    );
    let src = NSString::from_str(
        "#include <metal_stdlib>
using namespace metal;
kernel void fault(constant ulong &a [[buffer(0)]], uint i [[thread_position_in_grid]]) { *reinterpret_cast<device uint*>(a + ulong(i)*65536) = 1; }
kernel void load(constant ulong &a [[buffer(0)]], device uint *o [[buffer(1)]], uint i [[thread_position_in_grid]]) { o[0] = *reinterpret_cast<device uint*>(a + ulong(i)*65536); }
kernel void spin(device atomic_uint *x [[buffer(0)]]) { while (atomic_load_explicit(x, memory_order_relaxed) != 1) atomic_fetch_add_explicit(x, 2, memory_order_relaxed); }",
    );
    let lib = Library::compile(&d, &src, &MTLCompileOptions::new()).unwrap();
    let size = |width| MTLSize {
        width,
        height: 1,
        depth: 1,
    };
    let out = Buffer::allocate(&d, 64, MTLResourceOptions::StorageModeShared).unwrap();
    for (name, address) in [
        ("fault", 0u64),
        ("fault", 0x10_0000),
        ("fault", 0xdead_beef_0000),
        ("load", 0),
        ("load", 0xdead_beef_0000),
        ("spin", 0),
    ] {
        autoreleasepool(|_| unsafe {
            let p = lib.pipeline(&NSString::from_str(name)).unwrap();
            let q = d.newCommandQueue().unwrap();
            let c = q.commandBuffer().unwrap();
            let e = c.computeCommandEncoder().unwrap();
            let o = || Arg::Buffer(out.view(0, 64, 4).unwrap());
            let a = address.to_ne_bytes();
            let args = if name == "spin" {
                [o(), Arg::Skip]
            } else {
                [Arg::Bytes(&a), o()]
            };
            dispatch(&e, &p, &args, Grid::Threads(size(64)), size(32)).unwrap();
            e.endEncoding();
            c.commit();
            let t = Instant::now();
            while c.status() < MTLCommandBufferStatus::Completed
                && t.elapsed() < Duration::from_secs(40)
            {
                std::thread::sleep(Duration::from_millis(1));
            }
            println!(
                "PROBE {name} {address:#x}: {:?} after {:?}, {:?}",
                c.status(),
                t.elapsed(),
                c.error()
            );
        });
    }
    std::process::exit(0);
}
