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

/// POST /v1/models/load — register a model config and initialise its engine.
///
/// The engine init (including any model download) runs on a blocking thread to
/// avoid stalling the async runtime during potentially long downloads.
pub async fn load_model(
    State(state): State<Arc<AppState>>,
    Json(config): Json<ModelConfig>,
) -> StatusCode {
    let id = config.id.clone();

    // Register the config so routes can inspect it immediately.
    {
        let mut registry = state.model_registry.write().await;
        registry.insert(id.clone(), config.clone());
    }

    // Initialise the inference engine (downloads weights if needed).
    // spawn_blocking keeps model loading off the Tokio async thread pool.
    let pool = state.worker_pool.clone();
    let arena = state.kv_arena.clone();
    #[cfg(feature = "kv-quant")]
    let quant_arena = state.quant_arena.clone();
    tokio::task::spawn_blocking(move || {
        #[cfg(not(feature = "kv-quant"))]
        pool.add_engine(config, arena);
        #[cfg(feature = "kv-quant")]
        pool.add_engine(config, arena, quant_arena);
    });

    // Initialise per-model rate counter.
    state
        .rate_counters
        .entry(id)
        .or_insert_with(|| AtomicU64::new(0));

    StatusCode::CREATED
}
