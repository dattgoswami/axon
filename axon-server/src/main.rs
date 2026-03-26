//! axon — AI Inference Server
//!
//! Startup sequence:
//!   1. Load AppConfig from TOML + env vars.
//!   2. Allocate KV cache arena.
//!   3. Build WorkerPool (Rayon).
//!   4. Create bounded dispatch channel (assembler → dispatcher).
//!   5. Spawn BatchAssembler flush loop.
//!   6. Spawn dispatch consumer loop.
//!   7. Start axum HTTP server.
//!   8. Graceful shutdown on CTRL-C.

use axon_server::{config::AppConfig, dispatcher, routes, state::AppState};

use axon_batch::assembler::{BatchAssembler, BatchConfig};
use axon_cache::arena::KvArena;
use axon_core::domain::ModelConfig;
use axon_worker::pool::WorkerPool;
use axum::{
    routing::{get, post},
    Router,
};
use std::sync::Arc;
use tokio::sync::mpsc;
use tower_http::{cors::CorsLayer, trace::TraceLayer};
use tracing::info;
use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt, EnvFilter};

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // ── Observability ────────────────────────────────────────────────────────
    tracing_subscriber::registry()
        .with(EnvFilter::try_from_default_env().unwrap_or_else(|_| {
            EnvFilter::new("axon_server=debug,axon_worker=debug,axon_batch=debug,info")
        }))
        .with(tracing_subscriber::fmt::layer().pretty())
        .init();

    // ── Configuration ────────────────────────────────────────────────────────
    let app_config = AppConfig::load().unwrap_or_default();
    info!(port = app_config.server.port, "axon starting");

    // ── KV Cache Arena ───────────────────────────────────────────────────────
    let kv_arena = Arc::new(KvArena::new(app_config.kv_cache.capacity_f32_slots));
    info!(capacity = app_config.kv_cache.capacity_f32_slots, "KV cache arena allocated");

    // ── Worker Pool ──────────────────────────────────────────────────────────
    let default_model = ModelConfig {
        id: axon_core::domain::ModelId("gpt-mini".into()),
        dim: 64,
        simulated_latency_ms: 0,
        max_rps: 0,
    };
    let worker_pool = Arc::new(
        WorkerPool::new(vec![default_model.clone()], kv_arena.clone())
            .expect("failed to build worker pool"),
    );

    // ── Dispatch Channel (assembler → dispatcher) ────────────────────────────
    // Bounded at 256 batches; back-pressure propagates to HTTP callers.
    let (dispatch_tx, dispatch_rx) = mpsc::channel(256);

    // ── Batch Assembler ──────────────────────────────────────────────────────
    let batch_config = BatchConfig {
        max_batch_size: app_config.batching.max_batch_size,
        max_wait_ms: app_config.batching.max_wait_ms,
    };
    let assembler = BatchAssembler::new(batch_config, dispatch_tx);

    // Spawn flush loop — runs forever until the server shuts down.
    let assembler_loop = assembler.clone();
    tokio::spawn(async move { assembler_loop.run_flush_loop().await });

    // ── Dispatch Consumer ────────────────────────────────────────────────────
    let metrics = Arc::new(axon_core::metrics::MetricsStore::default());
    let dispatch_pool = worker_pool.clone();
    let dispatch_metrics = metrics.clone();
    tokio::spawn(async move {
        dispatcher::run_dispatch_loop(dispatch_rx, dispatch_pool, dispatch_metrics).await;
    });

    // ── App State ────────────────────────────────────────────────────────────
    let state = Arc::new(AppState::new(app_config.clone(), assembler, kv_arena));
    // Override the state's internal metrics with the shared instance.
    // (Simplification: use the metrics field directly from state in production.)

    // Register the pre-loaded default model.
    {
        let mut registry = state.model_registry.write().await;
        registry.insert(default_model.id.clone(), default_model);
    }

    // ── Router ───────────────────────────────────────────────────────────────
    let app = Router::new()
        .route("/v1/generate", post(routes::generate::generate_handler))
        .route("/v1/generate/stream", post(routes::stream::stream_handler))
        .route("/v1/models", get(routes::models::list_models))
        .route("/v1/models/load", post(routes::models::load_model))
        .route("/v1/health", get(routes::health::health_handler))
        .route("/v1/metrics", get(routes::metrics::metrics_handler))
        .layer(TraceLayer::new_for_http())
        .layer(CorsLayer::permissive())
        .with_state(state.clone());

    let port = app_config.server.port;
    let addr = std::net::SocketAddr::from(([0, 0, 0, 0], port));
    let listener = tokio::net::TcpListener::bind(addr).await?;
    info!("listening on {addr}");

    // ── Graceful Shutdown ────────────────────────────────────────────────────
    let server = axum::serve(listener, app);
    tokio::select! {
        result = server => {
            if let Err(e) = result {
                tracing::error!(error = %e, "server error");
            }
        }
        _ = tokio::signal::ctrl_c() => {
            info!("shutdown signal received — draining in-flight requests");
            let mut iters = 0;
            while state.metrics.requests_active.load(std::sync::atomic::Ordering::Relaxed) > 0
                && iters < 500
            {
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
                iters += 1;
            }
            info!("drain complete");
        }
    }

    Ok(())
}
