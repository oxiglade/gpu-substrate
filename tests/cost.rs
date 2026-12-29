#![cfg(all(feature = "metal", target_vendor = "apple"))]
use gpu_substrate::metal::*;
use objc2::rc::autoreleasepool;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::*;
use std::time::{Duration, Instant};

#[test]
#[ignore]
fn cost() {
    let d = MTLCreateSystemDefaultDevice().unwrap();
    println!(
        "MAX buffer {} working set {}",
        d.maxBufferLength(),
        d.recommendedMaxWorkingSetSize()
    );
    let src = NSString::from_str(
        "#include <metal_stdlib>
using namespace metal;
kernel void touch(device uint *o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i*4096] = i; }",
    );
    let lib = Library::compile(&d, &src, &MTLCompileOptions::new()).unwrap();
    let p = lib.pipeline(&NSString::from_str("touch")).unwrap();
    let size = |width| MTLSize {
        width,
        height: 1,
        depth: 1,
    };
    let each = d.maxBufferLength().min(4 << 30) / 65536 * 65536;
    for count in [1, 2, 4, 8, 16] {
        autoreleasepool(|_| unsafe {
            let buffers: Vec<_> = (0..count)
                .map(|_| Buffer::allocate(&d, each, MTLResourceOptions::StorageModePrivate))
                .collect();
            println!(
                "ALLOCATED {} of {count} x {each}",
                buffers.iter().filter(|b| b.is_ok()).count()
            );
            let q = d.newCommandQueue().unwrap();
            let c = q.commandBuffer().unwrap();
            let e = c.computeCommandEncoder().unwrap();
            for b in buffers.iter().flatten() {
                let r: &ProtocolObject<dyn MTLResource> = ProtocolObject::from_ref(b.native());
                e.useResource_usage(r, MTLResourceUsage::Write);
                let args = [Arg::Buffer(b.view(0, each as u64, 4).unwrap())];
                dispatch(&e, &p, &args, Grid::Threads(size(4)), size(4)).unwrap();
            }
            e.endEncoding();
            c.commit();
            let t = Instant::now();
            while c.status() < MTLCommandBufferStatus::Completed
                && t.elapsed() < Duration::from_secs(20)
            {
                std::thread::sleep(Duration::from_millis(1));
            }
            println!(
                "PROBE {count}: {:?} after {:?}, {:?}",
                c.status(),
                t.elapsed(),
                c.error()
            );
        });
    }
}
