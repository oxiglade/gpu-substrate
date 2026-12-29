#![cfg(all(feature = "metal", target_vendor = "apple"))]
use gpu_substrate::metal::*;
use objc2_metal::*;
use std::time::{Duration, Instant};

#[test]
#[ignore = "waits for a Metal timeout"]
fn unsignalled_event() {
    let d = MTLCreateSystemDefaultDevice().unwrap();
    println!("PROBE {:?}", device_info(&d));
    let q = d.newCommandQueue().unwrap();
    let event = d.newSharedEvent().unwrap();
    let blocked = q.commandBuffer().unwrap();
    blocked.encodeWaitForEvent_value(event.as_ref(), 1);
    blocked.commit();
    let later = q.commandBuffer().unwrap();
    later.commit();
    let start = Instant::now();
    while blocked.status() < MTLCommandBufferStatus::Completed
        && start.elapsed() < Duration::from_secs(150)
    {
        std::thread::sleep(Duration::from_millis(100));
    }
    println!(
        "PROBE after {:?}: {:?} {:?}",
        start.elapsed(),
        blocked.status(),
        blocked.error()
    );
    event.setSignaledValue(1);
    blocked.waitUntilCompleted();
    later.waitUntilCompleted();
    println!(
        "PROBE signalled: {:?} {:?}, later {:?} {:?}",
        blocked.status(),
        blocked.error(),
        later.status(),
        later.error()
    );
}
