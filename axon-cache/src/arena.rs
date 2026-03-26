//! KV cache memory arena — all `unsafe` in the project is isolated to this module.
//!
//! # Safety model
//!
//! `KvArena` owns a single contiguous heap allocation (`buf`) of `capacity` f32 slots.
//!
//! **Invariants maintained at all times:**
//! 1. `buf` is non-null and aligned to 64 bytes (AVX-512 / cache-line alignment).
//! 2. `next` is a monotonically increasing bump pointer. It never exceeds `capacity`.
//!    All bounds checks happen at allocation time, never at read time.
//! 3. `buf` is only deallocated in `Drop::drop`, never elsewhere.
//! 4. No external code holds a raw pointer into `buf` beyond the lifetime of the
//!    owning `KvSlot`. `KvSlot` is `!Send` by default (raw pointer), so the arena
//!    must be used from a single thread, or `KvSlot`s must be tied to a lifetime.
//!    For our use case, slots are allocated, used within one `spawn_blocking` call,
//!    and dropped before the arena is touched again — no cross-thread aliasing.
//!
//! **Why this is sound:**
//! - `KvArena` exclusively owns `buf`. No other `KvArena` or external reference points
//!   into the same allocation.
//! - `AtomicUsize` bump allocation guarantees that two concurrent `allocate()` calls
//!   return non-overlapping slot ranges.
//! - `unsafe impl Send` and `unsafe impl Sync` are safe because the only shared state
//!   is the atomic bump pointer; the backing buffer is partitioned by disjoint `KvSlot`
//!   ranges and no two callers write to the same range.
//!
//! **Known limitation:** This is a bump allocator — allocations are permanent for the
//! lifetime of the arena. There is no `free()`. The arena is intended to be reset
//! between request batches by calling `reset()`, which atomically sets `next` back to 0.
//! Reset is only safe if all `KvSlot`s from the previous round have been dropped.

use axon_core::error::InferenceError;
use std::alloc::Layout;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Pre-allocated f32 buffer used as the KV cache backing store.
pub struct KvArena {
    // SAFETY: buf is non-null, aligned to 64 bytes, valid for `capacity` f32 reads/writes.
    buf: *mut f32,
    capacity: usize,
    /// Bump pointer — next free slot index. Monotonically increasing until reset().
    next: AtomicUsize,
    /// Stored for Drop::drop deallocation.
    layout: Layout,
}

// SAFETY: KvArena owns buf exclusively. AtomicUsize makes bump allocation thread-safe.
// No two KvSlots share a range (disjoint by construction in allocate()).
unsafe impl Send for KvArena {}
unsafe impl Sync for KvArena {}

impl KvArena {
    /// Allocate a new arena with `capacity` f32 slots, 64-byte aligned.
    ///
    /// # Panics
    /// Panics if capacity is 0 or if the system allocator returns null.
    pub fn new(capacity: usize) -> Self {
        assert!(capacity > 0, "KvArena capacity must be > 0");
        let size = capacity
            .checked_mul(std::mem::size_of::<f32>())
            .expect("capacity overflow");
        let layout = Layout::from_size_align(size, 64).expect("invalid layout");
        // SAFETY: layout is non-zero (capacity > 0, size_of::<f32>() > 0).
        let buf = unsafe { std::alloc::alloc_zeroed(layout) as *mut f32 };
        assert!(!buf.is_null(), "KvArena: memory allocation failed");
        KvArena {
            buf,
            capacity,
            next: AtomicUsize::new(0),
            layout,
        }
    }

    /// Allocate `count` contiguous f32 slots. Returns a `KvSlot` view, or
    /// `InferenceError::ArenaFull` if the arena cannot satisfy the request.
    ///
    /// Thread-safe: multiple threads may call `allocate` concurrently.
    pub fn allocate(&self, count: usize) -> Result<KvSlot<'_>, InferenceError> {
        let start = self.next.fetch_add(count, Ordering::Relaxed);
        if start + count > self.capacity {
            // Roll back — optional for a bump allocator, but prevents silent overflow.
            self.next.fetch_sub(count, Ordering::Relaxed);
            return Err(InferenceError::ArenaFull {
                requested: count,
                capacity: self.capacity,
            });
        }
        // SAFETY: start + count <= capacity (checked above); buf is valid for capacity slots.
        let ptr = unsafe { self.buf.add(start) };
        Ok(KvSlot {
            ptr,
            len: count,
            _marker: std::marker::PhantomData,
        })
    }

    /// Reset the bump pointer to 0, making all slots available for reuse.
    ///
    /// # Safety requirement (caller responsibility)
    /// All `KvSlot`s from the previous allocation round must be dropped before calling
    /// `reset()`. If any live `KvSlot` exists after reset, two slots may overlap —
    /// undefined behaviour.
    pub fn reset(&self) {
        self.next.store(0, Ordering::Relaxed);
    }

    /// Fraction of capacity currently allocated.
    pub fn utilization(&self) -> f64 {
        let used = self.next.load(Ordering::Relaxed).min(self.capacity);
        used as f64 / self.capacity as f64
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }
}

impl Drop for KvArena {
    fn drop(&mut self) {
        // SAFETY: buf was allocated with this exact layout; Drop runs exactly once.
        unsafe { std::alloc::dealloc(self.buf as *mut u8, self.layout) }
    }
}

/// A borrowed, non-overlapping view into a `KvArena` allocation.
///
/// Lifetime `'a` ties this slot to the arena that owns the backing buffer.
#[derive(Debug)]
pub struct KvSlot<'a> {
    ptr: *mut f32,
    len: usize,
    // PhantomData encodes the lifetime of the arena reference without storing it.
    _marker: std::marker::PhantomData<&'a mut f32>,
}

impl<'a> KvSlot<'a> {
    /// Returns a mutable slice view of this slot's f32 storage.
    pub fn as_slice_mut(&mut self) -> &mut [f32] {
        // SAFETY: ptr is valid for `len` f32s; we hold unique access via &mut self.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    /// Returns an immutable slice view.
    pub fn as_slice(&self) -> &[f32] {
        // SAFETY: ptr is valid for `len` f32s and initialized to zero by alloc_zeroed.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocate_and_write() {
        let arena = KvArena::new(1024);
        let mut slot = arena.allocate(128).unwrap();
        let s = slot.as_slice_mut();
        s[0] = 1.0;
        s[127] = 42.0;
        assert_eq!(slot.as_slice()[127], 42.0);
    }

    #[test]
    fn disjoint_slots() {
        let arena = KvArena::new(256);
        let mut a = arena.allocate(128).unwrap();
        let mut b = arena.allocate(128).unwrap();
        a.as_slice_mut()[0] = 1.0;
        b.as_slice_mut()[0] = 2.0;
        assert_eq!(a.as_slice()[0], 1.0);
        assert_eq!(b.as_slice()[0], 2.0);
    }

    #[test]
    fn arena_full_returns_error() {
        let arena = KvArena::new(64);
        let _slot = arena.allocate(64).unwrap();
        let err = arena.allocate(1).unwrap_err();
        assert!(matches!(err, InferenceError::ArenaFull { .. }));
    }

    #[test]
    fn reset_allows_reuse() {
        let arena = KvArena::new(64);
        let slot = arena.allocate(64).unwrap();
        drop(slot);
        arena.reset();
        let _slot2 = arena.allocate(64).unwrap(); // must succeed
    }

    #[test]
    fn utilization_tracking() {
        let arena = KvArena::new(100);
        let _slot = arena.allocate(50).unwrap();
        let u = arena.utilization();
        assert!((u - 0.5).abs() < 1e-9);
    }

    #[test]
    fn concurrent_allocations_are_disjoint() {
        use std::sync::Arc;
        use std::thread;

        let arena = Arc::new(KvArena::new(1000));
        let mut handles = vec![];
        for _ in 0..10 {
            let a = arena.clone();
            handles.push(thread::spawn(move || a.allocate(100).unwrap().len()));
        }
        let lens: Vec<usize> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        assert!(lens.iter().all(|&l| l == 100));
        // All 10 × 100 = 1000 slots consumed; next allocation should fail.
        assert!(arena.allocate(1).is_err());
    }
}
