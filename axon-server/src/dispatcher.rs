//! Dispatch consumer: reads batches from `BatchAssembler`, runs inference,
//! and routes responses back to waiting handlers.
//!
//! Streaming path: when `token_tx` is `Some`, simulate per-token delivery by
//! sending each "token" individually before the bulk response.
//!
//! Non-streaming path: when `response_tx` is `Some`, send the full
//! `InferenceResponse` via oneshot.

use axon_batch::assembler::PendingRequest;
use axon_core::metrics::MetricsStore;
use axon_worker::pool::WorkerPool;
use std::sync::Arc;
use tokio::sync::mpsc;
use tracing::{info, warn};

/// Spawn the dispatch consumer loop as a background task.
pub async fn run_dispatch_loop(
    mut dispatch_rx: mpsc::Receiver<Vec<PendingRequest>>,
    worker_pool: Arc<WorkerPool>,
    metrics: Arc<MetricsStore>,
) {
    while let Some(batch) = dispatch_rx.recv().await {
        let size = batch.len() as u64;
        metrics.record_batch(size);

        let reqs: Vec<_> = batch.iter().map(|p| p.req.clone()).collect();

        // Dispatch the entire batch to Rayon workers.
        match worker_pool.dispatch_batch(reqs).await {
            Ok(responses) => {
                for (pending, response) in batch.into_iter().zip(responses.into_iter()) {
                    if let Some(tx) = pending.token_tx {
                        // Streaming: simulate per-token delivery.
                        let tokens = response.tokens_generated;
                        for i in 0..tokens {
                            let token = format!("token_{i} ");
                            if tx.send(token).is_err() {
                                break; // client disconnected
                            }
                        }
                    } else if let Some(tx) = pending.response_tx {
                        let _ = tx.send(response);
                    }
                }
            }
            Err(e) => {
                warn!(error = %e, "batch dispatch failed — dropping batch of {size}");
                // Respond with errors to all waiting handlers.
                for pending in batch {
                    if let Some(tx) = pending.response_tx {
                        // Drop tx — handler will see a closed channel and return 504.
                        drop(tx);
                    }
                }
            }
        }
    }

    info!("dispatch loop exited — channel closed");
}
