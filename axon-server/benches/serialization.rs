use axon_core::domain::{
    BlockchainInferencePayload, InferenceRequest, ModelId, WorkerMessage,
};
use axon_core::serialization::{bincode_decode, bincode_encode, borsh_decode, borsh_encode};
use criterion::{criterion_group, criterion_main, Criterion};
use uuid::Uuid;

fn sample_request() -> InferenceRequest {
    InferenceRequest {
        id: Uuid::new_v4(),
        model_id: ModelId("gpt-mini".into()),
        prompt: "the quick brown fox jumps over the lazy dog".into(),
        max_tokens: 100,
        temperature: 0.9,
        stream: false,
    }
}

fn bench_serialization(c: &mut Criterion) {
    let req = sample_request();

    c.bench_function("serde_json_encode", |b| {
        b.iter(|| serde_json::to_string(&req).unwrap())
    });

    let json = serde_json::to_string(&req).unwrap();
    c.bench_function("serde_json_decode", |b| {
        b.iter(|| serde_json::from_str::<InferenceRequest>(&json).unwrap())
    });

    let msg = WorkerMessage::BatchReady(vec![req.clone()]);
    c.bench_function("bincode_encode", |b| {
        b.iter(|| bincode_encode(&msg).unwrap())
    });

    let bin_bytes = bincode_encode(&msg).unwrap();
    c.bench_function("bincode_decode", |b| {
        b.iter(|| bincode_decode(&bin_bytes).unwrap())
    });

    let payload = BlockchainInferencePayload::from_request(&req);
    c.bench_function("borsh_encode", |b| {
        b.iter(|| borsh_encode(&payload).unwrap())
    });

    let borsh_bytes = borsh_encode(&payload).unwrap();
    c.bench_function("borsh_decode", |b| {
        b.iter(|| borsh_decode(&borsh_bytes).unwrap())
    });
}

criterion_group!(benches, bench_serialization);
criterion_main!(benches);
