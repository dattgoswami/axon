use axum::{extract::State, http::StatusCode, Json};
use std::sync::Arc;

use crate::state::AppState;

#[derive(serde::Serialize)]
pub struct HealthResponse {
    pub status: &'static str,
    pub models_loaded: usize,
    pub requests_total: u64,
    pub requests_active: u64,
}

pub async fn health_handler(
    State(state): State<Arc<AppState>>,
) -> (StatusCode, Json<HealthResponse>) {
    let models_loaded = state.model_registry.read().await.len();
    let snap = state.metrics.snapshot();
    (
        StatusCode::OK,
        Json(HealthResponse {
            status: "ok",
            models_loaded,
            requests_total: snap.requests_total,
            requests_active: snap.requests_active,
        }),
    )
}
