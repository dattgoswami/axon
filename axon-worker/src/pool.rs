//! Worker pool: Tokio → spawn_blocking → Rayon bridge (ADR-006).
//!
//! Two separate thread pools:
//!   - Tokio async pool: HTTP I/O, channel sends, timers.
//!   - Rayon CPU pool:   batch matrix multiply.
//!
//! `spawn_blocking` moves CPU work off the Tokio pool, preventing inference
//! from stalling the async runtime on Tokio threads.

use axon_cache::arena::KvArena;
use axon_core::{
    domain::{InferenceRequest, InferenceResponse, ModelConfig, ModelId},
    error::InferenceError,
};

#[cfg(feature = "kv-quant")]
use axon_quant::arena::QuantizedKvArena;
use rayon::ThreadPool;
use std::collections::HashMap;
use std::sync::Arc;
use tracing::instrument;

use crate::engine::InferenceEngine;

pub struct WorkerPool {
    engines: Arc<std::sync::RwLock<HashMap<ModelId, InferenceEngine>>>,
    rayon_pool: Arc<ThreadPool>,
}

impl WorkerPool {
    /// Build a new pool from the given model configs.
    ///
    /// Rayon thread pool is sized to `num_cpus` by default.
    #[cfg(not(feature = "kv-quant"))]
    pub fn new(configs: Vec<ModelConfig>, kv_arena: Arc<KvArena>) -> Result<Self, InferenceError> {
        Self::build(configs, kv_arena)
    }

    #[cfg(feature = "kv-quant")]
    pub fn new(
        configs: Vec<ModelConfig>,
        kv_arena: Arc<KvArena>,
        quant_arena: Arc<QuantizedKvArena>,
    ) -> Result<Self, InferenceError> {
        let engines: HashMap<ModelId, InferenceEngine> = configs
            .into_iter()
            .map(|cfg| {
                let id = cfg.id.clone();
                let engine = InferenceEngine::new(cfg, kv_arena.clone(), quant_arena.clone());
                (id, engine)
            })
            .collect();
        let num_threads = num_cpus::get();
        let rayon_pool = rayon::ThreadPoolBuilder::new()
            .num_threads(num_threads)
            .thread_name(|i| format!("axon-worker-{i}"))
            .build()
            .map_err(|e| InferenceError::Validation(format!("failed to build rayon pool: {e}")))?;
        Ok(WorkerPool {
            engines: Arc::new(std::sync::RwLock::new(engines)),
            rayon_pool: Arc::new(rayon_pool),
        })
    }

    #[cfg(not(feature = "kv-quant"))]
    fn build(configs: Vec<ModelConfig>, kv_arena: Arc<KvArena>) -> Result<Self, InferenceError> {
        let num_threads = num_cpus::get();
        let rayon_pool = rayon::ThreadPoolBuilder::new()
            .num_threads(num_threads)
            .thread_name(|i| format!("axon-worker-{i}"))
            .build()
            .map_err(|e| {
                InferenceError::Validation(format!("failed to build rayon pool: {e}"))
            })?;

        let engines: HashMap<ModelId, InferenceEngine> = configs
            .into_iter()
            .map(|cfg| {
                let id = cfg.id.clone();
                let engine = InferenceEngine::new(cfg, kv_arena.clone());
                (id, engine)
            })
            .collect();

        Ok(WorkerPool {
            engines: Arc::new(std::sync::RwLock::new(engines)),
            rayon_pool: Arc::new(rayon_pool),
        })
    }

    /// Load an additional model at runtime (called from POST /v1/models/load).
    #[cfg(not(feature = "kv-quant"))]
    pub fn add_engine(&self, config: ModelConfig, kv_arena: Arc<KvArena>) {
        let id = config.id.clone();
        let engine = InferenceEngine::new(config, kv_arena);
        self.engines.write().unwrap().insert(id, engine);
    }

    #[cfg(feature = "kv-quant")]
    pub fn add_engine(
        &self,
        config: ModelConfig,
        kv_arena: Arc<KvArena>,
        quant_arena: Arc<QuantizedKvArena>,
    ) {
        let id = config.id.clone();
        let engine = InferenceEngine::new(config, kv_arena, quant_arena);
        self.engines.write().unwrap().insert(id, engine);
    }

    /// Dispatch a batch of requests to the Rayon pool via `spawn_blocking`.
    ///
    /// Returns `Vec<InferenceResponse>` in the same order as the input batch.
    #[instrument(skip(self, batch), fields(batch_size = batch.len()))]
    pub async fn dispatch_batch(
        &self,
        batch: Vec<InferenceRequest>,
    ) -> Result<Vec<InferenceResponse>, InferenceError> {
        // Take a read snapshot — clone only the configs we need for this batch.
        // We snapshot to avoid holding the RwLock across the spawn_blocking boundary.
        let engines_arc = self.engines.clone();
        let pool = self.rayon_pool.clone();

        // Move the batch and engines into a blocking thread. Rayon then fans out
        // across CPU cores via par_iter — work-stealing keeps all cores busy.
        let handle = tokio::task::spawn_blocking(move || {
            let engines = engines_arc.read().unwrap();
            pool.install(|| {
                use rayon::prelude::*;
                batch
                    .par_iter()
                    .map(|req| {
                        engines
                            .get(&req.model_id)
                            .ok_or_else(|| InferenceError::ModelNotFound(req.model_id.clone()))
                            .map(|engine| engine.compute(req))
                    })
                    .collect::<Result<Vec<_>, _>>()
            })
        });
        handle.await.map_err(|e| InferenceError::WorkerPanic(e.to_string()))?
    }

    pub fn has_model(&self, id: &ModelId) -> bool {
        self.engines.read().unwrap().contains_key(id)
    }
}
