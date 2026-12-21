use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

struct Count;
#[global_allocator]
static ALLOC: Count = Count;
static CALLS: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Count {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        CALLS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

pub fn allocations() -> usize {
    CALLS.load(Ordering::Relaxed)
}

pub const WORDS: usize = 640;
pub const BYTES: usize = WORDS * 4;
pub const RUNS: [(usize, usize, usize); 3] = [(0, 64, 129), (1, 128, 387), (1, 64, 129)];
pub const GUARD: [f32; WORDS] = [-9999.; WORDS];

pub fn input(bank: usize) -> [f32; WORDS] {
    std::array::from_fn(|i| (i + bank * 1000) as f32 - 200.)
}

pub fn reference(expected: &mut [[f32; WORDS]; 2], bank: usize, start: usize, n: usize) {
    let data = input(bank);
    for i in 0..n {
        let x = data[start + i] + data[start + i % 129];
        expected[0][start + i] = x;
        expected[1][start + i] = x * 2.;
    }
}
