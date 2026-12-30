use axon_cache::arena::KvArena;
use axon_core::domain::{InferenceRequest, ModelConfig, ModelId};
use axon_worker::pool::WorkerPool;
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use std::sync::Arc;
use tokio::runtime::Runtime;
use uuid::Uuid;

fn make_batch(size: usize, dim: usize) -> Vec<InferenceRequest> {
    (0..size)
        .map(|i| InferenceRequest {
            id: Uuid::new_v4(),
            model_id: ModelId(format!("bench-{dim}")),
            prompt: format!("hello {i}"),
            max_tokens: 10,
            temperature: 1.0,
            stream: false,
        })
        .collect()
}

fn bench_batch_throughput(c: &mut Criterion) {
    let rt = Runtime::new().unwrap();
    let arena = Arc::new(KvArena::new(1 << 20)); // 4MB

    let mut group = c.benchmark_group("batch_throughput");

    for &batch_size in &[1usize, 8, 32, 128] {
        let config = ModelConfig {
            id: ModelId(format!("bench-{}", 128)),
            dim: 128,
            simulated_latency_ms: 0,
            max_rps: 0,
            device: "simulation".into(),
            ..Default::default()
        };
        let pool = Arc::new(
            WorkerPool::new(vec![config], arena.clone()).unwrap(),
        );
        let batch = make_batch(batch_size, 128);

        group.bench_with_input(
            BenchmarkId::new("rayon_dispatch_dim128", batch_size),
            &batch_size,
            |b, _| {
                b.to_async(&rt).iter(|| {
                    let pool = pool.clone();
                    let batch = batch.clone();
                    async move { pool.dispatch_batch(batch).await.unwrap() }
                });
            },
        );
    }

    group.finish();
}

criterion_group!(benches, bench_batch_throughput);
criterion_main!(benches);
