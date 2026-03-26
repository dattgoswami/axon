# axon

> AI Inference Server — production-quality, dynamically batched, streamed, benchmarked, Dockerized.

Built as a principal engineer's Rust learning project targeting Anthropic, Perplexity, Groq, and Solana AI infra roles.

## What it is

```
POST /v1/generate        — batched inference, proc-macro validated, Rayon parallel workers
POST /v1/generate/stream — SSE token streaming
GET  /v1/models          — list loaded models (RwLock, concurrent readers)
POST /v1/models/load     — load a model config (exclusive write)
GET  /v1/health          — atomic metrics snapshot
GET  /v1/metrics         — Prometheus text format
```

Inference is simulated with ndarray matrix multiply (dim × dim × max_tokens work), making every systems concept — batching, scheduling, streaming, memory management — independent of GPU availability. Drop in `candle_core::Tensor::matmul()` to go real.

## Workspace layout

```
axon/
├── axon-core/      domain types, errors, metrics (AtomicU64), 4 serialization formats
├── axon-batch/     BatchAssembler — deadline-or-size flush, select! + Notify
├── axon-worker/    WorkerPool — spawn_blocking → Rayon bridge, ndarray engine
├── axon-cache/     KvArena — pre-allocated bump allocator (all unsafe isolated here)
├── axon-macros/    #[derive(Validated)], #[inference_route], schema!{}
└── axon-server/    axum 0.7 HTTP server, routes, dispatcher, graceful shutdown
```

## Architecture decisions (13 ADRs)

| ADR | Decision | Reason |
|-----|----------|--------|
| 001 | Tokio multi-threaded runtime | I/O-bound HTTP + CPU-bound inference need separate pools |
| 002 | axum 0.7 | Extractor model + first-class SSE + Tower middleware |
| 003 | Simulated inference (ndarray) | Systems work is independent of GPU math; upgradeable |
| 004 | Dynamic batching (deadline-or-size) | Matches DDIA write-coalescing; prevents starvation |
| 005 | `RwLock<ModelRegistry>` | Read-heavy (thousands of readers), rare writes |
| 006 | `spawn_blocking` + Rayon | Two separate thread pools; never block async on CPU work |
| 007 | SSE + unbounded per-request channel | Unidirectional token push; worker not blocked by slow client |
| 008 | KV cache memory arena (`unsafe`) | Eliminates allocator overhead; deterministic capacity |
| 009 | Three proc macro types | Derive, attribute, function-like — all three forms in one crate |
| 010 | Four serialization formats | JSON (HTTP), borsh (Solana), bincode (IPC), safetensors (weights) |
| 011 | `thiserror` + `anyhow` split | Library errors typed; application errors contextual |
| 012 | `tracing` + Prometheus | Structured logs + five named metrics |
| 013 | Cargo workspace, 5 crates | `axon-cache` owns all `unsafe`; `axon-macros` must be separate |

## Key concepts demonstrated

| Concept | Location |
|---------|----------|
| `RwLock<T>` (read-heavy concurrency) | `axon-server/src/routes/models.rs` |
| `AtomicU64` lock-free metrics | `axon-core/src/metrics.rs` |
| `Pin<Box<dyn Future>>` / custom Future | `axon-server/src/routes/generate.rs` |
| `select!` / `join!` | `axon-batch/src/assembler.rs`, `axon-server/src/main.rs` |
| `tokio_stream` + axum SSE | `axon-server/src/routes/stream.rs` |
| Rayon `par_iter` CPU parallelism | `axon-worker/src/pool.rs` |
| Dynamic batching | `axon-batch/src/assembler.rs` |
| Derive, attribute, function-like macros | `axon-macros/src/lib.rs` |
| `unsafe` arena allocator | `axon-cache/src/arena.rs` |
| Four serialization formats | `axon-core/src/serialization.rs` |
| criterion benchmarks | `axon-server/benches/` |

## Running

```bash
# dev
cargo run -p axon-server

# release
cargo build --release -p axon-server
./target/release/axon-server

# all tests
cargo test --workspace

# benchmarks (generates HTML report in target/criterion/)
cargo bench

# Docker
docker build -t axon .
docker run -p 3000:3000 axon
```

Environment overrides (config crate convention):
```bash
AXON__SERVER__PORT=8080 cargo run -p axon-server
AXON__BATCHING__MAX_BATCH_SIZE=64 cargo run -p axon-server
```

## Quickstart

```bash
# health
curl localhost:3000/v1/health

# load a model
curl -X POST localhost:3000/v1/models/load \
  -H 'Content-Type: application/json' \
  -d '{"id":"gpt-mini","dim":256,"simulated_latency_ms":0,"max_rps":0}'

# inference
curl -X POST localhost:3000/v1/generate \
  -H 'Content-Type: application/json' \
  -d '{"id":"00000000-0000-0000-0000-000000000001","model_id":"gpt-mini","prompt":"hello","max_tokens":20,"temperature":1.0,"stream":false}'

# streaming tokens (SSE)
curl -N -X POST localhost:3000/v1/generate/stream \
  -H 'Content-Type: application/json' \
  -d '{"id":"00000000-0000-0000-0000-000000000002","model_id":"gpt-mini","prompt":"stream me","max_tokens":10,"temperature":1.0,"stream":true}'

# Prometheus metrics
curl localhost:3000/v1/metrics
```

## Safety

All `unsafe` code is isolated to `axon-cache/src/arena.rs`. Every unsafe block has a `// SAFETY:` comment documenting the invariant it relies on. The rest of the workspace is safe Rust.

```bash
# verify unsafe surface area
cargo install cargo-geiger
cargo geiger --workspace
```

## AWS deployment

```
Internet → ALB (:443) → ECS Fargate (axon-server, 2 vCPU / 4GB)
                       → CloudWatch Logs (tracing JSON)
                       → CloudWatch Metrics (axon_* via EMF)

Auto-scale: axon_queue_depth > 50 for 2 min → scale up
            axon_queue_depth < 5  for 5 min → scale down
```

## Interview story

> "I built a Rust AI inference server — `axon` — that dynamically batches requests, processes them in parallel with Rayon, streams tokens over SSE, and manages a pre-allocated KV cache arena in unsafe Rust, all benchmarked with criterion."

Key talking points:

- **RwLock vs Mutex:** registry is read-heavy — RwLock allows unlimited concurrent readers; Mutex serializes all access
- **Dynamic batching:** deadline-or-size flush races `Notify` against `sleep(20ms)` via `select! { biased; ... }`
- **Unsafe arena:** bump allocator, all invariants documented, `cargo miri` clean, geiger shows zero unsafe outside `axon-cache`
- **spawn_blocking bridge:** two separate thread pools (Tokio async, Rayon CPU) — never block async on inference
- **Proc macros:** `#[derive(Validated)]` generates field bounds checking at compile time — wrong shapes fail to compile, not fail at runtime
- **Solana connection:** `BlockchainInferencePayload` is borsh-serialized — matches what an on-chain Solana program expects
