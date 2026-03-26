use std::sync::atomic::{AtomicU64, Ordering};

/// Lock-free atomic metrics store.
///
/// `Ordering::Relaxed` is used throughout because these counters are
/// independent of each other — no memory-ordering relationship needs to be
/// established between, say, `requests_total` and `tokens_generated`. We are
/// only reading/writing single integers, not using the counter as a guard to
/// unlock access to other memory.  `SeqCst` would add unnecessary fence
/// instructions on x86 (where TSO makes `Relaxed` almost free) and real cost
/// on ARM.
#[derive(Debug, Default)]
pub struct MetricsStore {
    pub requests_total: AtomicU64,
    pub requests_active: AtomicU64,
    pub tokens_generated: AtomicU64,
    pub batches_dispatched: AtomicU64,
    pub batch_size_sum: AtomicU64, // divide by batches_dispatched for mean
}

/// Point-in-time snapshot — all fields are plain u64 for easy serialization.
#[derive(Debug, Clone, serde::Serialize)]
pub struct MetricsSnapshot {
    pub requests_total: u64,
    pub requests_active: u64,
    pub tokens_generated: u64,
    pub batches_dispatched: u64,
    pub mean_batch_size: f64,
}

impl MetricsStore {
    pub fn snapshot(&self) -> MetricsSnapshot {
        let batches = self.batches_dispatched.load(Ordering::Relaxed);
        let batch_sum = self.batch_size_sum.load(Ordering::Relaxed);
        MetricsSnapshot {
            requests_total: self.requests_total.load(Ordering::Relaxed),
            requests_active: self.requests_active.load(Ordering::Relaxed),
            tokens_generated: self.tokens_generated.load(Ordering::Relaxed),
            batches_dispatched: batches,
            mean_batch_size: if batches == 0 {
                0.0
            } else {
                batch_sum as f64 / batches as f64
            },
        }
    }

    pub fn inc_requests(&self) {
        self.requests_total.fetch_add(1, Ordering::Relaxed);
        self.requests_active.fetch_add(1, Ordering::Relaxed);
    }

    pub fn dec_active(&self) {
        self.requests_active.fetch_sub(1, Ordering::Relaxed);
    }

    pub fn record_batch(&self, size: u64) {
        self.batches_dispatched.fetch_add(1, Ordering::Relaxed);
        self.batch_size_sum.fetch_add(size, Ordering::Relaxed);
    }

    pub fn add_tokens(&self, count: u64) {
        self.tokens_generated.fetch_add(count, Ordering::Relaxed);
    }
}
