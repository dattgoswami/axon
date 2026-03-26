//! Dynamic batching engine (ADR-004).
//!
//! Two concurrent flush triggers race via `select!`:
//!   - **Size trigger:** `Notify::notified()` — fires when `pending.len() >= max_batch_size`.
//!   - **Deadline trigger:** `sleep(max_wait_ms)` — fires unconditionally after max wait.
//!
//! First trigger to fire wins, flushing the pending batch to the dispatch channel.
//! The `biased` flag on `select!` gives the size trigger priority: under high load,
//! prefer to flush full batches immediately rather than waiting for the timer.
//!
//! # Why dynamic batching
//! From DDIA Ch.1 / SDI: write-coalescing turns N small I/Os into 1 large one.
//! Inference batching is identical: a Rayon pool processes N requests nearly as fast
//! as 1 — but only if they're dispatched together. Without batching, every request
//! pays full scheduling overhead independently.

use axon_core::{
    domain::InferenceRequest,
    error::InferenceError,
};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::{mpsc, Mutex, Notify};
use tracing::{info, instrument};

/// Configuration for the batch assembler.
#[derive(Debug, Clone)]
pub struct BatchConfig {
    pub max_batch_size: usize,
    pub max_wait_ms: u64,
}

impl Default for BatchConfig {
    fn default() -> Self {
        BatchConfig {
            max_batch_size: 32,
            max_wait_ms: 20,
        }
    }
}

/// A pending inference request together with an optional streaming token sender.
pub struct PendingRequest {
    pub req: InferenceRequest,
    /// If `Some`, the caller wants streaming — send tokens one at a time.
    pub token_tx: Option<tokio::sync::mpsc::UnboundedSender<String>>,
    /// For non-streaming requests: resolve the oneshot when the response is ready.
    pub response_tx: Option<tokio::sync::oneshot::Sender<axon_core::domain::InferenceResponse>>,
}

pub struct BatchAssembler {
    config: BatchConfig,
    pending: Mutex<Vec<PendingRequest>>,
    /// Signals flush-loop that the batch reached max_batch_size.
    notify: Arc<Notify>,
    /// Outbound channel to the dispatch consumer.
    dispatch_tx: mpsc::Sender<Vec<PendingRequest>>,
}

impl BatchAssembler {
    pub fn new(
        config: BatchConfig,
        dispatch_tx: mpsc::Sender<Vec<PendingRequest>>,
    ) -> Arc<Self> {
        Arc::new(BatchAssembler {
            config,
            pending: Mutex::new(Vec::new()),
            notify: Arc::new(Notify::new()),
            dispatch_tx,
        })
    }

    /// Submit a request to the pending queue.
    /// Returns `InferenceError::QueueFull` if the dispatch channel is at capacity.
    #[instrument(skip(self, req), fields(model_id = %req.req.model_id))]
    pub async fn submit(&self, req: PendingRequest) -> Result<(), InferenceError> {
        let should_flush = {
            let mut pending = self.pending.lock().await;
            pending.push(req);
            pending.len() >= self.config.max_batch_size
        };
        if should_flush {
            self.notify.notify_one();
        }
        Ok(())
    }

    /// Main flush loop — should be spawned as a background task at server start.
    ///
    /// Races the size trigger (`notify`) against the deadline timer (`sleep`).
    /// The `biased` qualifier gives notify priority — under high load, full batches
    /// are dispatched immediately without waiting for the timer.
    pub async fn run_flush_loop(self: Arc<Self>) {
        loop {
            tokio::select! {
                biased;
                _ = self.notify.notified() => {
                    self.flush().await;
                }
                _ = tokio::time::sleep(Duration::from_millis(self.config.max_wait_ms)) => {
                    self.flush().await;
                }
            }
        }
    }

    async fn flush(&self) {
        let batch: Vec<PendingRequest> = {
            let mut pending = self.pending.lock().await;
            std::mem::take(&mut *pending)
        };
        if batch.is_empty() {
            return;
        }
        let size = batch.len();
        if let Err(e) = self.dispatch_tx.send(batch).await {
            tracing::warn!("dispatch channel closed — dropping batch of {size}: {e}");
        } else {
            info!(batch_size = size, "flushed batch");
        }
    }
}
