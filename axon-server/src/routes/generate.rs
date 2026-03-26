//! POST /v1/generate — synchronous inference (non-streaming).
//!
//! Flow:
//!   1. Validate request fields (proc-macro generated `validate()`).
//!   2. Check rate limit for the requested model.
//!   3. Create a oneshot channel for the response.
//!   4. Submit to BatchAssembler (bounded channel — 503 on full).
//!   5. Race the oneshot receiver against the configured timeout via `select!`.

use axum::{
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use axon_batch::assembler::PendingRequest;
use axon_core::domain::{InferenceRequest, InferenceResponse};
use axon_macros::Validated;
use std::sync::{atomic::{AtomicU64, Ordering}, Arc};
use std::time::Duration;
use tracing::instrument;

use crate::state::AppState;

/// Validated wrapper around `InferenceRequest` — the derive macro generates `validate()`.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, Validated)]
pub struct ValidatedInferenceRequest {
    pub id: uuid::Uuid,
    pub model_id: axon_core::domain::ModelId,
    #[validate(min_len = 1, max_len = 32768)]
    pub prompt: String,
    #[validate(min = 1, max = 4096)]
    pub max_tokens: u32,
    #[validate(min = 0.0, max = 2.0)]
    pub temperature: f32,
    pub stream: bool,
}

impl From<ValidatedInferenceRequest> for InferenceRequest {
    fn from(v: ValidatedInferenceRequest) -> Self {
        InferenceRequest {
            id: v.id,
            model_id: v.model_id,
            prompt: v.prompt,
            max_tokens: v.max_tokens,
            temperature: v.temperature,
            stream: v.stream,
        }
    }
}

#[instrument(skip(state, body), fields(model_id = %body.model_id))]
pub async fn generate_handler(
    State(state): State<Arc<AppState>>,
    Json(body): Json<ValidatedInferenceRequest>,
) -> Response {
    // Compile-time validated at struct level; runtime check here.
    if let Err(e) = body.validate() {
        return (StatusCode::UNPROCESSABLE_ENTITY, Json(serde_json::json!({"error": e})))
            .into_response();
    }

    // Check model is loaded, then apply rate limit if configured.
    {
        let registry = state.model_registry.read().await;
        match registry.get(&body.model_id) {
            None => {
                return (
                    StatusCode::NOT_FOUND,
                    Json(serde_json::json!({"error": format!("model '{}' not loaded", body.model_id)})),
                )
                    .into_response();
            }
            Some(cfg) if cfg.max_rps > 0 => {
                let counter = state
                    .rate_counters
                    .entry(body.model_id.clone())
                    .or_insert_with(|| AtomicU64::new(0));
                let current = counter.fetch_add(1, Ordering::Relaxed);
                if current >= cfg.max_rps {
                    counter.fetch_sub(1, Ordering::Relaxed);
                    return (
                        StatusCode::TOO_MANY_REQUESTS,
                        Json(serde_json::json!({"error": "rate limit exceeded"})),
                    )
                        .into_response();
                }
            }
            Some(_) => {}
        }
    }

    state.metrics.inc_requests();

    let req: InferenceRequest = body.into();
    let (response_tx, response_rx) = tokio::sync::oneshot::channel::<InferenceResponse>();

    let pending = PendingRequest {
        req,
        token_tx: None,
        response_tx: Some(response_tx),
    };

    // Submit to the batch assembler; returns error when dispatch channel is full.
    if state.assembler.submit(pending).await.is_err() {
        state.metrics.dec_active();
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            [(axum::http::header::RETRY_AFTER, "1")],
            Json(serde_json::json!({"error": "server overloaded — retry after 1s"})),
        )
            .into_response();
    }

    let timeout_ms = state.config.server.request_timeout_ms;

    // Race the inference response against the configured timeout (select! + sleep).
    let result = tokio::select! {
        res = response_rx => {
            res.map_err(|_| "worker dropped response channel".to_string())
        }
        _ = tokio::time::sleep(Duration::from_millis(timeout_ms)) => {
            Err(format!("inference timed out after {timeout_ms}ms"))
        }
    };

    state.metrics.dec_active();

    match result {
        Ok(resp) => {
            state.metrics.add_tokens(resp.tokens_generated as u64);
            (StatusCode::OK, Json(resp)).into_response()
        }
        Err(e) => (
            StatusCode::GATEWAY_TIMEOUT,
            Json(serde_json::json!({"error": e})),
        )
            .into_response(),
    }
}
