//! POST /v1/generate/stream — SSE token streaming (ADR-007).
//!
//! Flow:
//!   1. Create an unbounded per-request channel (tx, rx).
//!   2. Submit to BatchAssembler with `token_tx = Some(tx)`.
//!   3. Worker calls `tx.send(token)` per simulated token.
//!   4. Wrap `rx` in `UnboundedReceiverStream`, return as `Sse<impl Stream>`.
//!
//! Why unbounded channel per-request: the worker sends tokens at its own pace;
//! the client reads at its own pace. A bounded channel would block the worker on
//! a slow client. The channel is dropped when the stream is consumed.

use axum::{
    extract::State,
    http::StatusCode,
    response::{
        sse::{Event, KeepAlive, Sse},
        IntoResponse, Response,
    },
    Json,
};
use axon_batch::assembler::PendingRequest;
use axon_core::domain::InferenceRequest;
use futures::stream::StreamExt;
use std::convert::Infallible;
use std::sync::Arc;
use tokio_stream::wrappers::UnboundedReceiverStream;
use tracing::instrument;

use crate::state::AppState;

#[instrument(skip(state, body))]
pub async fn stream_handler(
    State(state): State<Arc<AppState>>,
    Json(body): Json<InferenceRequest>,
) -> Response {
    // Verify model is loaded.
    {
        let registry = state.model_registry.read().await;
        if !registry.contains_key(&body.model_id) {
            return (
                StatusCode::NOT_FOUND,
                Json(serde_json::json!({"error": format!("model '{}' not loaded", body.model_id)})),
            )
                .into_response();
        }
    }

    state.metrics.inc_requests();

    let (token_tx, token_rx) = tokio::sync::mpsc::unbounded_channel::<String>();

    let pending = PendingRequest {
        req: body,
        token_tx: Some(token_tx),
        response_tx: None,
    };

    if state.assembler.submit(pending).await.is_err() {
        state.metrics.dec_active();
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({"error": "server overloaded"})),
        )
            .into_response();
    }

    let metrics = state.metrics.clone();
    let stream = UnboundedReceiverStream::new(token_rx)
        .map(move |token| {
            metrics.add_tokens(1);
            Ok::<Event, Infallible>(Event::default().data(token))
        });

    // Decrement active when stream is fully consumed.
    let active_metrics = state.metrics.clone();
    let stream = stream.chain(futures::stream::once(async move {
        active_metrics.dec_active();
        Ok::<Event, Infallible>(Event::default().event("done").data(""))
    }));

    Sse::new(stream)
        .keep_alive(KeepAlive::default())
        .into_response()
}
