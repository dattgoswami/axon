//! Bump allocator for quantized KV cache byte storage.
//!
//! Mirrors the safety model and API of `axon_cache::arena::KvArena`, but
//! operates on raw `u8` bytes rather than `f32` slots.
//!
//! The slot contents are opaque byte blobs — format is defined by
//! `axon_quant::slot` and written/read by the inference engine layer.
//!
//! # Safety model (identical to KvArena)
//!
//! - Single contiguous heap allocation, 64-byte aligned.
//! - `next: AtomicUsize` provides thread-safe bump allocation.
//! - `QuantizedKvSlot` borrows its bytes from the arena with a lifetime.
//! - `reset()` is caller-responsible: call only when all slots are dropped.

use axon_core::error::InferenceError;
use std::alloc::Layout;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Pre-allocated byte buffer for quantized KV cache data.
pub struct QuantizedKvArena {
    // SAFETY: buf is non-null, 64-byte aligned, valid for `capacity_bytes`.
    buf: *mut u8,
    capacity_bytes: usize,
    next: AtomicUsize,
    layout: Layout,
}

// SAFETY: QuantizedKvArena owns buf exclusively.
// AtomicUsize makes bump allocation thread-safe.
// No two QuantizedKvSlots share a byte range (disjoint by construction).
unsafe impl Send for QuantizedKvArena {}
unsafe impl Sync for QuantizedKvArena {}

impl QuantizedKvArena {
    /// Allocate a new arena with `capacity_bytes`, 64-byte aligned.
    ///
    /// # Panics
    /// Panics if `capacity_bytes == 0` or the allocator returns null.
    pub fn new(capacity_bytes: usize) -> Self {
        assert!(capacity_bytes > 0, "QuantizedKvArena capacity must be > 0");
        let layout = Layout::from_size_align(capacity_bytes, 64).expect("invalid layout");
        // SAFETY: layout is non-zero.
        let buf = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!buf.is_null(), "QuantizedKvArena: allocation failed");
        QuantizedKvArena {
            buf,
            capacity_bytes,
            next: AtomicUsize::new(0),
            layout,
        }
    }

    /// Allocate `byte_count` contiguous bytes. Returns a `QuantizedKvSlot`, or
    /// `InferenceError::ArenaFull` if capacity is exhausted.
    pub fn allocate(&self, byte_count: usize) -> Result<QuantizedKvSlot<'_>, InferenceError> {
        let start = self.next.fetch_add(byte_count, Ordering::Relaxed);
        if start + byte_count > self.capacity_bytes {
            self.next.fetch_sub(byte_count, Ordering::Relaxed);
            return Err(InferenceError::ArenaFull {
                requested: byte_count,
                capacity: self.capacity_bytes,
            });
        }
        // SAFETY: start + byte_count <= capacity (checked above); buf is valid.
        let ptr = unsafe { self.buf.add(start) };
        Ok(QuantizedKvSlot {
            ptr,
            total_bytes: byte_count,
            _marker: PhantomData,
        })
    }

    /// Reset the bump pointer to 0.
    ///
    /// # Safety requirement (caller responsibility)
    /// All `QuantizedKvSlot`s from the previous round must be dropped first.
    pub fn reset(&self) {
        self.next.store(0, Ordering::Relaxed);
    }

    pub fn utilization(&self) -> f64 {
        let used = self.next.load(Ordering::Relaxed).min(self.capacity_bytes);
        used as f64 / self.capacity_bytes as f64
    }

    pub fn capacity_bytes(&self) -> usize {
        self.capacity_bytes
    }
}

impl Drop for QuantizedKvArena {
    fn drop(&mut self) {
        // SAFETY: buf was allocated with this exact layout; Drop runs once.
        unsafe { std::alloc::dealloc(self.buf, self.layout) }
    }
}

/// A borrowed, non-overlapping raw byte view into a `QuantizedKvArena`.
///
/// Lifetime `'a` ties the slot to the arena that owns the backing buffer.
/// The slot is intentionally `!Send` (raw pointer without a lock).
pub struct QuantizedKvSlot<'a> {
    ptr: *mut u8,
    total_bytes: usize,
    _marker: PhantomData<&'a mut u8>,
}

impl<'a> QuantizedKvSlot<'a> {
    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: ptr is valid for total_bytes bytes; we hold unique access via &mut self.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.total_bytes) }
    }

    pub fn as_bytes(&self) -> &[u8] {
        // SAFETY: ptr is valid for total_bytes; initialized to zero by alloc_zeroed.
        unsafe { std::slice::from_raw_parts(self.ptr, self.total_bytes) }
    }

    pub fn len(&self) -> usize {
        self.total_bytes
    }

    pub fn is_empty(&self) -> bool {
        self.total_bytes == 0
    }
}

impl<'a> std::fmt::Debug for QuantizedKvSlot<'a> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QuantizedKvSlot")
            .field("total_bytes", &self.total_bytes)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocate_and_write() {
        let arena = QuantizedKvArena::new(256);
        let mut slot = arena.allocate(72).unwrap();
        let b = slot.as_bytes_mut();
        b[0] = 0xFF;
        b[71] = 0xAB;
        assert_eq!(slot.as_bytes()[0], 0xFF);
        assert_eq!(slot.as_bytes()[71], 0xAB);
    }

    #[test]
    fn disjoint_slots() {
        let arena = QuantizedKvArena::new(256);
        let mut a = arena.allocate(72).unwrap();
        let mut b = arena.allocate(72).unwrap();
        a.as_bytes_mut()[0] = 1;
        b.as_bytes_mut()[0] = 2;
        assert_eq!(a.as_bytes()[0], 1);
        assert_eq!(b.as_bytes()[0], 2);
    }

    #[test]
    fn arena_full_error() {
        let arena = QuantizedKvArena::new(64);
        let _slot = arena.allocate(64).unwrap();
        let err = arena.allocate(1).unwrap_err();
        assert!(matches!(err, InferenceError::ArenaFull { .. }));
    }

    #[test]
    fn reset_allows_reuse() {
        let arena = QuantizedKvArena::new(64);
        let slot = arena.allocate(64).unwrap();
        drop(slot);
        arena.reset();
        let _s = arena.allocate(64).unwrap(); // must succeed
    }

    #[test]
    fn utilization_tracking() {
        let arena = QuantizedKvArena::new(200);
        let _s = arena.allocate(100).unwrap();
        let u = arena.utilization();
        assert!((u - 0.5).abs() < 1e-9, "utilization={u}");
    }
}
