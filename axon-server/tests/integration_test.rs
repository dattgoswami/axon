//! Integration tests — spin up the full server in-process and exercise the HTTP API.

use axon_batch::assembler::{BatchAssembler, BatchConfig};
use axon_cache::arena::KvArena;
use axon_core::domain::{InferenceResponse, ModelConfig, ModelId};
use axon_worker::pool::WorkerPool;
use axon_server::dispatcher;
use axon_server::routes;
use axon_server::state::AppState;
use axon_server::config::AppConfig;
use axum::{routing::{get, post}, Router};
use std::sync::Arc;
use tokio::sync::mpsc;
use uuid::Uuid;

async fn spawn_test_server() -> (String, tokio::task::JoinHandle<()>) {
    let kv_arena = Arc::new(KvArena::new(1 << 18));
    let default_model = ModelConfig {
        id: ModelId("test".into()),
        dim: 32,
        simulated_latency_ms: 0,
        max_rps: 0,
        device: "simulation".into(),
        ..Default::default()
    };
    #[cfg(feature = "kv-quant")]
    let quant_arena = std::sync::Arc::new(axon_quant::arena::QuantizedKvArena::new(1 << 20));

    #[cfg(not(feature = "kv-quant"))]
    let worker_pool = Arc::new(
        WorkerPool::new(vec![default_model.clone()], kv_arena.clone()).unwrap(),
    );
    #[cfg(feature = "kv-quant")]
    let worker_pool = Arc::new(
        WorkerPool::new(vec![default_model.clone()], kv_arena.clone(), quant_arena.clone()).unwrap(),
    );

    let (dispatch_tx, dispatch_rx) = mpsc::channel(256);
    let batch_config = BatchConfig { max_batch_size: 4, max_wait_ms: 5 };
    let assembler = BatchAssembler::new(batch_config, dispatch_tx);

    let assembler_loop = assembler.clone();
    tokio::spawn(async move { assembler_loop.run_flush_loop().await });

    let metrics = Arc::new(axon_core::metrics::MetricsStore::default());
    let dispatch_pool = worker_pool.clone();
    let dispatch_metrics = metrics.clone();
    tokio::spawn(async move {
        dispatcher::run_dispatch_loop(dispatch_rx, dispatch_pool, dispatch_metrics).await;
    });

    let config = AppConfig::default();
    #[cfg(not(feature = "kv-quant"))]
    let state = Arc::new(AppState::new(config, assembler, kv_arena, worker_pool.clone()));
    #[cfg(feature = "kv-quant")]
    let state = Arc::new(AppState::new(config, assembler, kv_arena, quant_arena, worker_pool.clone()));
    {
        let mut registry = state.model_registry.write().await;
        registry.insert(default_model.id.clone(), default_model);
    }

    let app = Router::new()
        .route("/v1/generate", post(routes::generate::generate_handler))
        .route("/v1/generate/stream", post(routes::stream::stream_handler))
        .route("/v1/models", get(routes::models::list_models))
        .route("/v1/models/load", post(routes::models::load_model))
        .route("/v1/health", get(routes::health::health_handler))
        .route("/v1/metrics", get(routes::metrics::metrics_handler))
        .with_state(state);

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let url = format!("http://{addr}");
    let handle = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    (url, handle)
}

#[tokio::test]
async fn test_health_returns_ok() {
    let (url, _handle) = spawn_test_server().await;
    let resp = reqwest::get(format!("{url}/v1/health")).await.unwrap();
    assert_eq!(resp.status(), 200);
    let body: serde_json::Value = resp.json().await.unwrap();
    assert_eq!(body["status"], "ok");
}

#[tokio::test]
async fn test_generate_roundtrip() {
    let (url, _handle) = spawn_test_server().await;
    let client = reqwest::Client::new();

    let resp = client
        .post(format!("{url}/v1/generate"))
        .json(&serde_json::json!({
            "id": Uuid::new_v4(),
            "model_id": "test",
            "prompt": "hello world",
            "max_tokens": 5,
            "temperature": 1.0,
            "stream": false
        }))
        .send()
        .await
        .unwrap();

    assert_eq!(resp.status(), 200);
    let body: InferenceResponse = resp.json().await.unwrap();
    assert_eq!(body.tokens_generated, 5);
    assert!(body.latency_ms < 10_000);
}

#[tokio::test]
async fn test_model_not_found_returns_404() {
    let (url, _handle) = spawn_test_server().await;
    let client = reqwest::Client::new();

    let resp = client
        .post(format!("{url}/v1/generate"))
        .json(&serde_json::json!({
            "id": Uuid::new_v4(),
            "model_id": "nonexistent-model",
            "prompt": "hello",
            "max_tokens": 5,
            "temperature": 1.0,
            "stream": false
        }))
        .send()
        .await
        .unwrap();

    assert_eq!(resp.status(), 404);
}

#[tokio::test]
async fn test_validation_rejects_bad_max_tokens() {
    let (url, _handle) = spawn_test_server().await;
    let client = reqwest::Client::new();

    let resp = client
        .post(format!("{url}/v1/generate"))
        .json(&serde_json::json!({
            "id": Uuid::new_v4(),
            "model_id": "test",
            "prompt": "hi",
            "max_tokens": 9999,
            "temperature": 1.0,
            "stream": false
        }))
        .send()
        .await
        .unwrap();

    assert_eq!(resp.status(), 422);
}

#[tokio::test]
async fn test_load_model_and_list() {
    let (url, _handle) = spawn_test_server().await;
    let client = reqwest::Client::new();

    client
        .post(format!("{url}/v1/models/load"))
        .json(&ModelConfig {
            id: ModelId("new-model".into()),
            dim: 16,
            simulated_latency_ms: 0,
            max_rps: 0,
            device: "simulation".into(),
            ..Default::default()
        })
        .send()
        .await
        .unwrap();

    let models: Vec<ModelConfig> = client
        .get(format!("{url}/v1/models"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();

    assert!(models.iter().any(|m| m.id == ModelId("new-model".into())));
}

#[tokio::test]
async fn test_metrics_endpoint_returns_prometheus_text() {
    let (url, _handle) = spawn_test_server().await;
    let resp = reqwest::get(format!("{url}/v1/metrics")).await.unwrap();
    assert_eq!(resp.status(), 200);
    let body = resp.text().await.unwrap();
    assert!(body.contains("axon_requests_total"));
}
