use axum::{extract::State, http::StatusCode, response::IntoResponse};
use std::sync::Arc;

use crate::state::AppState;

/// GET /v1/metrics — Prometheus text format exposition.
pub async fn metrics_handler(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let snap = state.metrics.snapshot();
    let arena_util = state.kv_arena.utilization();

    let body = format!(
        "# HELP axon_requests_total Total inference requests received\n\
         # TYPE axon_requests_total counter\n\
         axon_requests_total {}\n\
         # HELP axon_requests_active Currently in-flight inference requests\n\
         # TYPE axon_requests_active gauge\n\
         axon_requests_active {}\n\
         # HELP axon_tokens_generated_total Total tokens generated\n\
         # TYPE axon_tokens_generated_total counter\n\
         axon_tokens_generated_total {}\n\
         # HELP axon_batches_dispatched_total Total batches dispatched to worker pool\n\
         # TYPE axon_batches_dispatched_total counter\n\
         axon_batches_dispatched_total {}\n\
         # HELP axon_mean_batch_size Mean batch size across all dispatched batches\n\
         # TYPE axon_mean_batch_size gauge\n\
         axon_mean_batch_size {:.4}\n\
         # HELP axon_arena_utilization_ratio KV cache slots used / capacity\n\
         # TYPE axon_arena_utilization_ratio gauge\n\
         axon_arena_utilization_ratio {:.6}\n",
        snap.requests_total,
        snap.requests_active,
        snap.tokens_generated,
        snap.batches_dispatched,
        snap.mean_batch_size,
        arena_util,
    );

    (
        StatusCode::OK,
        [(
            axum::http::header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        body,
    )
}
