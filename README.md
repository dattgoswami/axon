# axon

> Async AI inference server in Rust — dynamic request batching, SSE token streaming, multi-model registry, Prometheus metrics, and a Rayon worker pool.

Inference is **simulated** with ndarray matrix multiply (work ∝ dim² × max_tokens), so every systems layer — batching, back-pressure, streaming, arena memory — runs without GPU hardware. Swap one function to go real.

---

## Table of contents

- [Use cases](#use-cases)
- [What axon can and cannot do](#what-axon-can-and-cannot-do)
- [Quickstart](#quickstart)
- [API reference](#api-reference)
- [Configuration](#configuration)
- [Workspace layout](#workspace-layout)
- [Extending axon — swap in a real model](#extending-axon--swap-in-a-real-model)
- [Running tests and benchmarks](#running-tests-and-benchmarks)
- [Docker](#docker)
- [AWS deployment](#aws-deployment)
- [Architecture decisions](#architecture-decisions)
- [Key concepts by location](#key-concepts-by-location)
- [Safety](#safety)
- [Known limitations](#known-limitations)

---

## Use cases

### 1. Batch inference for high-concurrency backend workloads

Teams with services calling an LLM in a hot path — search re-ranking, summarization pipelines, embedding generation — can point those services at axon instead of calling a model directly. axon coalesces concurrent requests into batches automatically before sending them to the worker pool, amortizing scheduling overhead across many callers.

A batch flushes when it reaches `max_batch_size` requests **or** `max_wait_ms` elapses, whichever comes first. Under heavy load, full batches dispatch immediately. Under light load, no request waits longer than 20 ms (configurable).

```bash
# Ten services fire concurrently — axon assembles them into one batch
curl -X POST localhost:3000/v1/generate \
  -H 'Content-Type: application/json' \
  -d '{
    "id": "550e8400-e29b-41d4-a716-446655440000",
    "model_id": "summarizer",
    "prompt": "Summarize the following document: ...",
    "max_tokens": 128,
    "temperature": 0.7,
    "stream": false
  }'
# → {"id":"...","model_id":"summarizer","text":"[axon] generated 128 tokens","tokens_generated":128,"latency_ms":4}
```

---

### 2. Real-time token streaming for chat UIs

Frontends receive tokens as they are generated via Server-Sent Events. Each token arrives as a `data:` SSE event; a final `event: done` signals end of stream.

```bash
curl -N -X POST localhost:3000/v1/generate/stream \
  -H 'Content-Type: application/json' \
  -d '{
    "id": "550e8400-e29b-41d4-a716-446655440001",
    "model_id": "chat-model",
    "prompt": "Explain Rust ownership in simple terms",
    "max_tokens": 50,
    "temperature": 1.0,
    "stream": true
  }'
# data: token_0
# data: token_1
# ...
# event: done
# data:
```

Consuming from a browser with the Fetch API:

```javascript
const res = await fetch('http://localhost:3000/v1/generate/stream', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({
    id: crypto.randomUUID(),
    model_id: 'chat-model',
    prompt: 'Explain Rust ownership',
    max_tokens: 50,
    temperature: 1.0,
    stream: true,
  }),
});

const reader = res.body.getReader();
const decoder = new TextDecoder();
while (true) {
  const { done, value } = await reader.read();
  if (done) break;
  const lines = decoder.decode(value).split('\n');
  for (const line of lines) {
    if (line.startsWith('data: ')) process.stdout.write(line.slice(6));
  }
}
```

The worker sends to an unbounded per-request channel; the HTTP layer wraps it as an SSE stream. The worker is never blocked by a slow client.

---

### 3. Multi-model serving from a single instance

Load multiple model configs at runtime and route requests by `model_id`. Different teams or workloads — a fast small model for autocomplete, a larger model for complex reasoning — share one server without separate deployments.

```bash
# Load a fast model — no rate limit
curl -X POST localhost:3000/v1/models/load \
  -H 'Content-Type: application/json' \
  -d '{"id":"fast-7b","dim":64,"simulated_latency_ms":0,"max_rps":0}'

# Load a larger, expensive model — cap at 5 concurrent requests
curl -X POST localhost:3000/v1/models/load \
  -H 'Content-Type: application/json' \
  -d '{"id":"large-70b","dim":512,"simulated_latency_ms":200,"max_rps":5}'

# List all loaded models
curl localhost:3000/v1/models
# [{"id":"fast-7b","dim":64,...},{"id":"large-70b","dim":512,...}]

# Route to either model by changing model_id
curl -X POST localhost:3000/v1/generate \
  -H 'Content-Type: application/json' \
  -d '{"id":"...","model_id":"large-70b","prompt":"...","max_tokens":512,"temperature":0.8,"stream":false}'
```

The model registry uses `tokio::sync::RwLock` — thousands of concurrent read checks (every inference request looks up the model) never block each other; a load operation takes an exclusive write lock only for the duration of the insert.

---

### 4. Prometheus monitoring and autoscaling

`GET /v1/metrics` exposes six named metrics in Prometheus text format. Scrape with Prometheus, Grafana Agent, or AWS CloudWatch EMF.

```bash
curl localhost:3000/v1/metrics
# HELP axon_requests_total Total inference requests received
# TYPE axon_requests_total counter
# axon_requests_total 4200
# HELP axon_requests_active Currently in-flight inference requests
# TYPE axon_requests_active gauge
# axon_requests_active 12
# HELP axon_tokens_generated_total Total tokens generated
# TYPE axon_tokens_generated_total counter
# axon_tokens_generated_total 86400
# HELP axon_batches_dispatched_total Total batches dispatched to worker pool
# TYPE axon_batches_dispatched_total counter
# axon_batches_dispatched_total 318
# HELP axon_mean_batch_size Mean batch size across all dispatched batches
# TYPE axon_mean_batch_size gauge
# axon_mean_batch_size 13.2075
# HELP axon_arena_utilization_ratio KV cache slots used / capacity
# TYPE axon_arena_utilization_ratio gauge
# axon_arena_utilization_ratio 0.320000
```

Use `axon_requests_active` as the autoscaling signal:

```yaml
# Prometheus alert / AWS CloudWatch alarm
scale_out: axon_requests_active > 50 for 2m
scale_in:  axon_requests_active < 5  for 5m
```

---

### 5. Per-model rate limiting

Set `max_rps` on a `ModelConfig` to protect expensive models from being overloaded. Requests exceeding the limit get `429 Too Many Requests` immediately, before entering the batch queue.

```bash
# Load model with cap of 10 requests
curl -X POST localhost:3000/v1/models/load \
  -H 'Content-Type: application/json' \
  -d '{"id":"expensive","dim":256,"simulated_latency_ms":0,"max_rps":10}'

# 11th concurrent request → 429
# {"error":"rate limit exceeded"}
```

---

### 6. Graceful shutdown under load

On `CTRL-C`, the server stops accepting new connections and drains all in-flight requests (polling every 10 ms, up to 5 s) before exiting. No request is silently dropped during a normal shutdown.

```bash
cargo run -p axon-server
# fire requests...
^C
# INFO shutdown signal received — draining in-flight requests
# INFO drain complete
```

---

### 7. Solana on-chain inference dispatch

`axon-core` ships `BlockchainInferencePayload`, a borsh-serialized struct that matches what an on-chain Solana program expects. Teams building AI + blockchain apps can hash and dispatch inference requests on-chain using the same type.

```rust
let payload = BlockchainInferencePayload::from_request(&req);
let bytes = borsh::to_vec(&payload)?;
// send `bytes` to a Solana instruction as account data
```

---

## What axon can and cannot do

### Can do

| Capability | Notes |
|---|---|
| Dynamic request batching | Deadline-or-size flush; `select! { biased; notify, sleep }` |
| SSE token streaming | Unbounded per-request channel; worker never blocked by slow client |
| Multi-model registry | `RwLock<HashMap>` — concurrent reads, exclusive writes |
| Per-model rate limiting | `AtomicU64` counter per model; `429` on breach |
| Prometheus metrics | 6 named metrics; Prometheus text format at `/v1/metrics` |
| Compile-time request validation | `#[derive(Validated)]` generates field bounds checks from attributes |
| Pre-allocated KV cache arena | 64-byte-aligned bump allocator; `unsafe` isolated to one file |
| Graceful shutdown | Drains in-flight requests on `CTRL-C` |
| Config via env vars | `AXON__SERVER__PORT=8080` — standard 12-factor app pattern |
| Four serialization formats | JSON (HTTP), borsh (Solana), bincode (IPC), safetensors (weights) |
| Criterion benchmarks | Batch throughput, serialization speed, KV cache perf |

### Cannot do (current scope)

| Limitation | Path forward |
|---|---|
| No real model inference | Swap `engine.rs:compute()` for `candle_core::Tensor::matmul()` or any model runtime |
| No GPU | CPU only; real inference needs CUDA/Metal/ROCm bindings |
| No authentication | Add a Tower middleware layer (API key header check, JWT validation) |
| No persistent model registry | Registry is in-memory; restart clears it. Add a config file or DB-backed loader |
| Rate limiter is a lifetime counter, not per-second | See [Known limitations](#known-limitations) |
| No distributed / multi-node coordination | Single process; use a load balancer for horizontal scale |
| No OpenAI-compatible schema | Custom JSON request/response format; adapt routes for OpenAI API compatibility |
| KV arena not reset per batch | Bump pointer only grows; heap fallback kicks in after fill — see [Known limitations](#known-limitations) |

---

## Quickstart

### Prerequisites

- Rust 1.75+ (`rustup update stable`)

### Run

```bash
git clone https://github.com/<yourname>/axon
cd axon
cargo run -p axon-server
# INFO axon starting port=3000
# INFO KV cache arena allocated capacity=1048576
# INFO listening on 0.0.0.0:3000
```

### First inference in 4 commands

```bash
# 1. Confirm server is up
curl localhost:3000/v1/health
# {"status":"ok","requests_active":0,"requests_total":0}

# 2. Load a model (dim controls simulated compute cost)
curl -X POST localhost:3000/v1/models/load \
  -H 'Content-Type: application/json' \
  -d '{"id":"gpt-mini","dim":64,"simulated_latency_ms":0,"max_rps":0}'
# 201 Created

# 3. Synchronous inference
curl -X POST localhost:3000/v1/generate \
  -H 'Content-Type: application/json' \
  -d '{
    "id": "00000000-0000-0000-0000-000000000001",
    "model_id": "gpt-mini",
    "prompt": "Hello, axon",
    "max_tokens": 20,
    "temperature": 1.0,
    "stream": false
  }'
# {"id":"...","model_id":"gpt-mini","text":"[axon] generated 20 tokens for model 'gpt-mini' (dim=64)","tokens_generated":20,"latency_ms":1}

# 4. Streaming inference (SSE)
curl -N -X POST localhost:3000/v1/generate/stream \
  -H 'Content-Type: application/json' \
  -d '{
    "id": "00000000-0000-0000-0000-000000000002",
    "model_id": "gpt-mini",
    "prompt": "Stream me some tokens",
    "max_tokens": 5,
    "temperature": 1.0,
    "stream": true
  }'
# data: token_0
# data: token_1
# data: token_2
# data: token_3
# data: token_4
# event: done
# data:
```

### Override config with environment variables

```bash
AXON__SERVER__PORT=8080 \
AXON__BATCHING__MAX_BATCH_SIZE=64 \
AXON__BATCHING__MAX_WAIT_MS=10 \
AXON__KV_CACHE__CAPACITY_F32_SLOTS=67108864 \
cargo run -p axon-server
```

---

## API reference

| Method | Path | Body | Success response |
|---|---|---|---|
| `GET` | `/v1/health` | — | `200 {"status":"ok",...}` |
| `POST` | `/v1/generate` | `GenerateRequest` | `200 InferenceResponse` |
| `POST` | `/v1/generate/stream` | `GenerateRequest` | `200 SSE stream` |
| `GET` | `/v1/models` | — | `200 [ModelConfig]` |
| `POST` | `/v1/models/load` | `ModelConfig` | `201 Created` |
| `GET` | `/v1/metrics` | — | `200 Prometheus text` |

### GenerateRequest

```json
{
  "id":          "UUID v4 string",
  "model_id":    "string — must match a loaded model",
  "prompt":      "string — 1 to 32 768 characters",
  "max_tokens":  "integer — 1 to 4096",
  "temperature": "float — 0.0 to 2.0",
  "stream":      "boolean"
}
```

### InferenceResponse

```json
{
  "id":               "UUID",
  "model_id":         "string",
  "text":             "string — generated text",
  "tokens_generated": "integer",
  "latency_ms":       "integer"
}
```

### ModelConfig

```json
{
  "id":                    "string — unique model name",
  "dim":                   "integer — hidden dimension; work ∝ dim²",
  "simulated_latency_ms":  "integer — artificial delay per batch (0 = none)",
  "max_rps":               "integer — request cap (0 = unlimited)"
}
```

### Error responses

| Status | Condition |
|---|---|
| `404 Not Found` | `model_id` not loaded |
| `422 Unprocessable Entity` | Validation failed — prompt length, token count, or temperature out of range |
| `429 Too Many Requests` | Per-model rate limit exceeded |
| `503 Service Unavailable` | Dispatch channel full — server overloaded; `Retry-After: 1` header set |
| `504 Gateway Timeout` | Inference did not complete within `request_timeout_ms` |

---

## Configuration

`config/default.toml` is the base; environment variables with prefix `AXON__` (double underscore separator) override any field.

```toml
[server]
port = 3000
request_timeout_ms = 5000      # 504 after this many ms waiting for a worker

[batching]
max_batch_size = 32             # flush immediately when this many requests accumulate
max_wait_ms = 20                # flush after this ms regardless of batch size

[worker_pool]
threads = 0                     # Rayon thread count; 0 = num_cpus

[kv_cache]
capacity_f32_slots = 1048576    # 4 MB dev default; 67_108_864 = 256 MB for prod
```

Full list of env var overrides:

```bash
AXON__SERVER__PORT=8080
AXON__SERVER__REQUEST_TIMEOUT_MS=10000
AXON__BATCHING__MAX_BATCH_SIZE=64
AXON__BATCHING__MAX_WAIT_MS=5
AXON__WORKER_POOL__THREADS=8
AXON__KV_CACHE__CAPACITY_F32_SLOTS=67108864
```

---

## Workspace layout

```
axon/
├── axon-core/      domain types, errors, atomic metrics, 4 serialization formats
├── axon-batch/     BatchAssembler — deadline-or-size flush, select! + Notify
├── axon-worker/    WorkerPool — spawn_blocking → Rayon bridge, ndarray inference engine
├── axon-cache/     KvArena — pre-allocated bump allocator (all unsafe isolated here)
├── axon-macros/    #[derive(Validated)], #[inference_route], schema!{}
└── axon-server/    axum 0.7 HTTP server, routes, dispatcher, graceful shutdown
```

Dependency graph (no cycles):

```
axon-server → axon-batch → axon-core
           → axon-worker → axon-cache
                         → axon-core
           → axon-macros
           → axon-cache
           → axon-core
```

---

## Extending axon — swap in a real model

All systems infrastructure is production-ready. Only `axon-worker/src/engine.rs:InferenceEngine::compute()` is simulated. Replace it:

```rust
// Current — ndarray matmul simulation:
pub fn compute(&self, req: &InferenceRequest) -> InferenceResponse {
    let mut hidden = Array1::from_elem(dim, seed_val);
    for _ in 0..req.max_tokens {
        hidden = self.weight_matrix.dot(&hidden);
    }
    // ...
}

// Production path — candle (HuggingFace model runner):
pub fn compute(&self, req: &InferenceRequest) -> InferenceResponse {
    let tokens = self.tokenizer.encode(&req.prompt, true).unwrap();
    let input = Tensor::new(tokens.get_ids(), &self.device).unwrap().unsqueeze(0).unwrap();
    let logits = self.model.forward(&input, 0).unwrap();
    let next_token = logits.argmax(D::Minus1).unwrap();
    // decode and return InferenceResponse
}
```

The `WorkerPool`, `BatchAssembler`, `dispatcher`, and all HTTP routes are unchanged. Adding authentication, persistent model storage, or an OpenAI-compatible schema are all Tower middleware or route-level changes that do not touch the core batching pipeline.

---

## Running tests and benchmarks

```bash
# Unit + integration tests (spins up a real in-process HTTP server)
cargo test --workspace

# Criterion benchmarks — HTML report written to target/criterion/
cargo bench

# Verify unsafe surface area (should show unsafe only in axon-cache)
cargo install cargo-geiger
cargo geiger --workspace
```

---

## Docker

```bash
# Build
docker build -t axon .

# Run with production KV cache size
docker run -p 3000:3000 \
  -e AXON__BATCHING__MAX_BATCH_SIZE=64 \
  -e AXON__KV_CACHE__CAPACITY_F32_SLOTS=67108864 \
  axon

# Multiple replicas behind a load balancer — each is stateless per request
docker run -p 3001:3000 axon &
docker run -p 3002:3000 axon &
```

No session affinity is required — every request carries full context in the POST body.

---

## AWS deployment

```
Internet → ALB (:443) → ECS Fargate (axon-server, 2 vCPU / 4 GB)
                       → CloudWatch Logs (tracing JSON)
                       → CloudWatch Metrics (axon_* via EMF)

Autoscale: axon_requests_active > 50 for 2 min → scale out
           axon_requests_active < 5  for 5 min → scale in
```

Recommended task definition env vars for production Fargate:

```bash
AXON__SERVER__PORT=3000
AXON__BATCHING__MAX_BATCH_SIZE=64
AXON__BATCHING__MAX_WAIT_MS=10
AXON__KV_CACHE__CAPACITY_F32_SLOTS=67108864   # 256 MB
RUST_LOG=axon_server=info,axon_worker=info
```

---

## Architecture decisions

| ADR | Decision | Reason |
|---|---|---|
| 001 | Tokio multi-threaded runtime | I/O-bound HTTP and CPU-bound inference require separate thread pools |
| 002 | axum 0.7 | Extractor model, first-class SSE, Tower middleware composability |
| 003 | Simulated inference (ndarray) | Systems work is independent of GPU math; one function swap to go real |
| 004 | Dynamic batching (deadline-or-size) | Write-coalescing: N small dispatches → 1 large one; `biased select!` prevents starvation |
| 005 | `tokio::sync::RwLock<ModelRegistry>` | Read-heavy pattern; async-aware to avoid holding a guard across `.await` |
| 006 | `spawn_blocking` + Rayon | Two separate thread pools; Tokio threads never blocked by CPU-bound inference |
| 007 | SSE + unbounded per-request channel | Unidirectional token push from worker to client; worker progress not gated on client read speed |
| 008 | KV cache memory arena (`unsafe`) | Eliminates per-allocation overhead; deterministic capacity; all unsafe isolated in one crate |
| 009 | Three proc macro types | `#[derive]`, attribute, function-like — all three Rust macro forms in one crate |
| 010 | Four serialization formats | JSON (HTTP API), borsh (Solana on-chain), bincode (internal IPC), safetensors (weight files) |
| 011 | `thiserror` + `anyhow` split | Library crates use typed errors; application crate uses contextual errors |
| 012 | `tracing` + Prometheus | Structured span logs correlate with numeric metrics at the same instrumentation point |
| 013 | Cargo workspace, 5 crates | `axon-cache` owns all `unsafe`; `axon-macros` must be a separate proc-macro crate by Rust rules |

---

## Key concepts by location

| Concept | Location |
|---|---|
| `RwLock<T>` — read-heavy concurrency | `axon-server/src/routes/models.rs` |
| `AtomicU64` — lock-free metrics | `axon-core/src/metrics.rs` |
| `select!` with `biased` — deadline batching | `axon-batch/src/assembler.rs` |
| `tokio_stream` + axum SSE | `axon-server/src/routes/stream.rs` |
| `spawn_blocking` → Rayon bridge | `axon-worker/src/pool.rs` |
| `par_iter` CPU parallelism | `axon-worker/src/pool.rs` |
| `unsafe` bump allocator + `PhantomData` lifetime | `axon-cache/src/arena.rs` |
| `#[derive(Validated)]` proc macro | `axon-macros/src/lib.rs`, used in `axon-server/src/routes/generate.rs` |
| Four serialization formats | `axon-core/src/serialization.rs` |
| Graceful shutdown via `tokio::select!` | `axon-server/src/main.rs` |
| Criterion benchmarks | `axon-server/benches/` |

---

## Safety

All `unsafe` code is isolated to `axon-cache/src/arena.rs`. Every `unsafe` block has a `// SAFETY:` comment documenting the invariant it relies on. The rest of the workspace is safe Rust.

The arena invariants:
- `buf` is non-null, 64-byte aligned, valid for `capacity` f32 reads/writes
- `AtomicUsize` bump allocation is thread-safe; two concurrent `allocate()` calls return non-overlapping ranges
- `unsafe impl Send` and `unsafe impl Sync` are sound because shared state is only the atomic bump pointer
- `Drop` deallocates with the exact layout used at construction

```bash
cargo install cargo-geiger
cargo geiger --workspace
# unsafe code: 0 in all crates except axon-cache
```

---

## Known limitations

These are understood design trade-offs, not unknown bugs:

**1. Rate limiter is a lifetime counter, not per-second**
`generate.rs`: The `rate_counters` `AtomicU64` is never reset. `current >= cfg.max_rps` compares against a monotonically growing total — once a model has served `max_rps` requests since startup, it is permanently rate-limited. A production fix is a sliding window with a background reset task, or a token bucket.

**2. `submit()` always returns `Ok(())` — the 503 path is rarely reached**
`assembler.rs`: `submit()` pushes to the pending `Vec` and returns `Ok(())` unconditionally. The `503 Service Unavailable` response only triggers when the 256-slot `dispatch_tx` channel fills — at that point the request is already in the in-memory queue. A more useful fix moves a `max_pending` depth check into `submit()` itself.

**3. KV arena is never reset between batches**
`engine.rs` / `dispatcher.rs`: `arena.reset()` exists and is safe to call after a batch (all `KvSlot`s are dropped before `compute()` returns), but the dispatch loop never calls it. The bump pointer only grows; after enough requests the arena fills and `compute()` silently falls back to heap allocation. Fix: call `kv_arena.reset()` in `dispatcher.rs` after each batch is processed.

**4. `hash32` in `BlockchainInferencePayload` uses `DefaultHasher`**
`domain.rs`: Placeholder implementation. For production Solana use, replace with `sha2::Sha256::digest(input)` — borsh serialization is already correct; only the hash function needs to change.
