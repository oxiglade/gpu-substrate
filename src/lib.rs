#[cfg(feature = "wgpu")]
mod portable;
#[cfg(feature = "wgpu")]
pub use portable::*;

#[cfg(all(feature = "cuda", not(target_arch = "wasm32")))]
pub mod cuda;
#[cfg(all(feature = "metal", target_vendor = "apple"))]
pub mod metal;
#[cfg(all(feature = "store", target_os = "linux"))]
pub mod store;
#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
pub mod vulkan;
#[cfg(all(feature = "webgpu", target_arch = "wasm32"))]
pub mod webgpu;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InvalidRange;

#[derive(Debug, Clone, Copy)]
pub struct View<'a, B> {
    buffer: &'a B,
    offset: u64,
    size: u64,
}

impl<'a, B> View<'a, B> {
    #[cfg(any(
        test,
        all(any(feature = "cuda", feature = "vulkan"), not(target_arch = "wasm32")),
        all(feature = "webgpu", target_arch = "wasm32"),
        all(feature = "metal", target_vendor = "apple")
    ))]
    fn new(
        buffer: &'a B,
        capacity: u64,
        offset: u64,
        size: u64,
        alignment: u64,
    ) -> Result<Self, InvalidRange> {
        if size == 0
            || alignment == 0
            || !offset.is_multiple_of(alignment)
            || offset.checked_add(size).is_none_or(|end| end > capacity)
        {
            return Err(InvalidRange);
        }
        Ok(Self {
            buffer,
            offset,
            size,
        })
    }

    pub fn buffer(&self) -> &'a B {
        self.buffer
    }
    pub fn offset(&self) -> u64 {
        self.offset
    }
    pub fn size(&self) -> u64 {
        self.size
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn byte_ranges() {
        assert!(View::new(&(), 12, 4, 8, 4).is_ok());
        for (offset, size, align) in [(0, 0, 4), (1, 4, 4), (4, 9, 4), (4, u64::MAX, 4), (0, 1, 0)]
        {
            assert!(View::new(&(), 12, offset, size, align).is_err());
        }
    }
}
