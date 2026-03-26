use axum::{extract::State, http::StatusCode, Json};
use axon_core::domain::ModelConfig;
use std::sync::{atomic::AtomicU64, Arc};

use crate::state::AppState;

/// GET /v1/models — read-lock the registry, return all configs.
/// Many concurrent readers are allowed simultaneously (ADR-005, RwLock).
pub async fn list_models(
    State(state): State<Arc<AppState>>,
) -> Json<Vec<ModelConfig>> {
    let registry = state.model_registry.read().await;
    Json(registry.values().cloned().collect())
}

/// POST /v1/models/load — exclusive write lock, insert new model config.
pub async fn load_model(
    State(state): State<Arc<AppState>>,
    Json(config): Json<ModelConfig>,
) -> StatusCode {
    let id = config.id.clone();
    {
        let mut registry = state.model_registry.write().await;
        registry.insert(id.clone(), config);
    }
    // Initialise per-model rate counter.
    state
        .rate_counters
        .entry(id)
        .or_insert_with(|| AtomicU64::new(0));
    StatusCode::CREATED
}
