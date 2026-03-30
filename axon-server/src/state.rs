use axon_batch::assembler::BatchAssembler;
use axon_cache::arena::KvArena;
use axon_core::{
    domain::{ModelConfig, ModelId},
    metrics::MetricsStore,
};
use axon_worker::pool::WorkerPool;
use dashmap::DashMap;
use std::collections::HashMap;
use std::sync::{atomic::AtomicU64, Arc};
use tokio::sync::RwLock;

use crate::config::AppConfig;

/// All shared server state — injected into route handlers via `State<Arc<AppState>>`.
pub struct AppState {
    /// Read-heavy, write-rare (ADR-005).
    /// `tokio::sync::RwLock` (not std::sync) — async-aware to avoid holding a guard
    /// across an `.await` point, which would deadlock on an async runtime.
    pub model_registry: Arc<RwLock<HashMap<ModelId, ModelConfig>>>,

    /// Batch assembler — handlers call `assembler.submit(pending).await`.
    /// Capacity checked inside submit; when overloaded, returns Err (→ 503).
    pub assembler: Arc<BatchAssembler>,

    /// Lock-free atomic counters (ADR-002 / Phase 2).
    pub metrics: Arc<MetricsStore>,

    /// KV cache arena shared by all workers (ADR-008).
    pub kv_arena: Arc<KvArena>,

    /// Per-model request counters for rate limiting.
    pub rate_counters: Arc<DashMap<ModelId, AtomicU64>>,

    /// App-level configuration.
    pub config: AppConfig,

    /// Worker pool — exposed so `POST /v1/models/load` can create a real engine
    /// at runtime rather than just updating the config registry.
    pub worker_pool: Arc<WorkerPool>,

    /// Quantized KV cache arena (only present when compiled with --features kv-quant).
    #[cfg(feature = "kv-quant")]
    pub quant_arena: Arc<axon_quant::arena::QuantizedKvArena>,
}

impl AppState {
    #[cfg(not(feature = "kv-quant"))]
    pub fn new(
        config: AppConfig,
        assembler: Arc<BatchAssembler>,
        kv_arena: Arc<KvArena>,
        worker_pool: Arc<WorkerPool>,
    ) -> Self {
        AppState {
            model_registry: Arc::new(RwLock::new(HashMap::new())),
            assembler,
            metrics: Arc::new(MetricsStore::default()),
            kv_arena,
            rate_counters: Arc::new(DashMap::new()),
            config,
            worker_pool,
        }
    }

    #[cfg(feature = "kv-quant")]
    pub fn new(
        config: AppConfig,
        assembler: Arc<BatchAssembler>,
        kv_arena: Arc<KvArena>,
        quant_arena: Arc<axon_quant::arena::QuantizedKvArena>,
        worker_pool: Arc<WorkerPool>,
    ) -> Self {
        AppState {
            model_registry: Arc::new(RwLock::new(HashMap::new())),
            assembler,
            metrics: Arc::new(MetricsStore::default()),
            kv_arena,
            quant_arena,
            rate_counters: Arc::new(DashMap::new()),
            config,
            worker_pool,
        }
    }
}
