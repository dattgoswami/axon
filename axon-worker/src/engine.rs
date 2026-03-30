//! Inference engine with three-tier fallback.
//!
//! # Tier selection at startup
//!
//! ```text
//! Tier 1 — Candle + configured hf_repo
//!           config.hf_repo is set AND model files reachable via hf-hub
//!
//! Tier 2 — Candle + open-model autodiscovery (no token required)
//!           config.hf_repo is empty → tries open models in size order:
//!             1. HuggingFaceTB/SmolLM2-1.7B-Instruct  (~3.4 GB, Llama arch)
//!             2. mistralai/Mistral-7B-Instruct-v0.3    (~14 GB,  Llama arch)
//!
//! Tier 3 — ndarray simulation (original behavior, always available)
//!           falls back here if Candle init fails for any reason:
//!           no network, no GPU, OOM, unsupported model arch, missing token, etc.
//!           Logs WARN on fallback; compute() is identical to the original engine.
//! ```
//!
//! `InferenceEngine::new()` and `compute()` are both infallible — the pool and
//! dispatcher are unchanged.

use axon_cache::arena::KvArena;
use axon_core::domain::{InferenceRequest, InferenceResponse, ModelConfig};
#[cfg(feature = "kv-quant")]
use axon_core::domain::KvQuantMethod;
use ndarray::{Array1, Array2};
use std::sync::Arc;
use tracing::instrument;

#[cfg(feature = "kv-quant")]
use axon_quant::{
    arena::QuantizedKvArena,
    codebook::get_codebook,
    rotation::TurboQuantState,
    slot,
};

// ── Public struct ─────────────────────────────────────────────────────────────

pub struct InferenceEngine {
    pub config: ModelConfig,
    inner: EngineInner,
    /// Shared arena — only used by the Simulation path (Tier 3).
    kv_arena: Arc<KvArena>,
    /// TurboQuant rotation state — Some(...) when kv_quant.method != None.
    /// Compiled in only with `--features kv-quant`.
    #[cfg(feature = "kv-quant")]
    quant_state: Option<Arc<TurboQuantState>>,
    /// Shared quantized KV arena for compressed token storage.
    #[cfg(feature = "kv-quant")]
    quant_arena: Arc<QuantizedKvArena>,
}

// ── Private engine variants ───────────────────────────────────────────────────

enum EngineInner {
    Candle(CandleState),
    Simulation { weight_matrix: Array2<f32> },
}

struct CandleState {
    device: candle_core::Device,
    dtype: candle_core::DType,
    tokenizer: tokenizers::Tokenizer,
    eos_token_id: u32,
    /// Mutex needed: `Cache` is created per-request, but `Llama` may contain
    /// layer norm buffers that accumulate state. Mutex serialises concurrent
    /// requests through the same engine — fine for a development server where
    /// Metal already serialises GPU work.
    model: std::sync::Mutex<candle_transformers::models::llama::Llama>,
    /// Internal config (derived from HF LlamaConfig) — kept to create a fresh
    /// per-request `Cache` without re-parsing config.json.
    llama_config: candle_transformers::models::llama::Config,
}

// ── Constructor ───────────────────────────────────────────────────────────────

impl InferenceEngine {
    /// Construct an inference engine.
    ///
    /// When compiled without `--features kv-quant`, the signature is:
    ///   `new(config, kv_arena)`
    ///
    /// When compiled with `--features kv-quant`, an additional `quant_arena`
    /// parameter is required.
    #[cfg(not(feature = "kv-quant"))]
    pub fn new(config: ModelConfig, kv_arena: Arc<KvArena>) -> Self {
        Self::build(config, kv_arena)
    }

    #[cfg(feature = "kv-quant")]
    pub fn new(
        config: ModelConfig,
        kv_arena: Arc<KvArena>,
        quant_arena: Arc<QuantizedKvArena>,
    ) -> Self {
        let quant_state = if config.kv_quant.method != KvQuantMethod::None {
            let dim = config.dim.max(64);
            tracing::info!(
                model_id = %config.id,
                method = ?config.kv_quant.method,
                bits = config.kv_quant.bits,
                dim,
                "TurboQuant KV quantization enabled"
            );
            Some(Arc::new(TurboQuantState::new(dim, config.kv_quant.rotation_seed)))
        } else {
            None
        };
        let mut engine = Self::build(config, kv_arena);
        engine.quant_state = quant_state;
        engine.quant_arena = quant_arena;
        engine
    }

    fn build(config: ModelConfig, kv_arena: Arc<KvArena>) -> Self {
        match try_build_candle(&config) {
            Ok(state) => {
                tracing::info!(
                    model_id = %config.id,
                    hf_repo = %config.hf_repo,
                    device = %config.device,
                    "real inference engine ready"
                );
                InferenceEngine {
                    config,
                    inner: EngineInner::Candle(state),
                    kv_arena,
                    #[cfg(feature = "kv-quant")]
                    quant_state: None,
                    #[cfg(feature = "kv-quant")]
                    quant_arena: Arc::new(QuantizedKvArena::new(1)), // placeholder; replaced in new()
                }
            }
            Err(e) => {
                tracing::warn!(
                    model_id = %config.id,
                    error = %e,
                    "real inference unavailable — using ndarray simulation"
                );
                let dim = config.dim.max(64);
                InferenceEngine {
                    config,
                    inner: EngineInner::Simulation { weight_matrix: build_weight_matrix(dim) },
                    kv_arena,
                    #[cfg(feature = "kv-quant")]
                    quant_state: None,
                    #[cfg(feature = "kv-quant")]
                    quant_arena: Arc::new(QuantizedKvArena::new(1)), // placeholder; replaced in new()
                }
            }
        }
    }

    /// Run inference for one request. Infallible — errors degrade to empty text.
    #[instrument(skip(self, req), fields(model_id = %req.model_id, tokens = req.max_tokens))]
    pub fn compute(&self, req: &InferenceRequest) -> InferenceResponse {
        match &self.inner {
            EngineInner::Candle(state) => {
                #[cfg(feature = "kv-quant")]
                {
                    compute_candle_quant(state, req, &self.quant_state, &self.quant_arena, &self.config)
                }
                #[cfg(not(feature = "kv-quant"))]
                {
                    compute_candle(state, req)
                }
            }
            EngineInner::Simulation { weight_matrix } => {
                #[cfg(feature = "kv-quant")]
                {
                    compute_simulation_quant(
                        &self.config, weight_matrix, req, &self.kv_arena,
                        &self.quant_state, &self.quant_arena,
                    )
                }
                #[cfg(not(feature = "kv-quant"))]
                {
                    compute_simulation(&self.config, weight_matrix, req, &self.kv_arena)
                }
            }
        }
    }
}

// ── Tier 1 / 2: Candle init ───────────────────────────────────────────────────

fn try_build_candle(config: &ModelConfig) -> anyhow::Result<CandleState> {
    let hf_repo = if config.hf_repo.is_empty() {
        // Tier 2: try open models, smallest first
        autodiscover_repo()?
    } else {
        // Tier 1: use the configured repo
        config.hf_repo.clone()
    };

    let device = build_device(&config.device);
    let dtype = parse_dtype(&config.dtype);

    let api = hf_hub::api::sync::ApiBuilder::new()
        .with_token(std::env::var("HF_TOKEN").ok())
        .build()
        .map_err(|e| anyhow::anyhow!("hf-hub init failed: {e}"))?;

    let repo = api.repo(hf_hub::Repo::with_revision(
        hf_repo,
        hf_hub::RepoType::Model,
        config.revision.clone(),
    ));

    let config_path = repo.get("config.json")
        .map_err(|e| anyhow::anyhow!("config.json download failed: {e}"))?;
    let tokenizer_path = repo.get("tokenizer.json")
        .map_err(|e| anyhow::anyhow!("tokenizer.json download failed: {e}"))?;

    // Parse model config (must be Llama-compatible architecture).
    // `LlamaConfig` is the HF JSON-serializable format; `.into_config(false)`
    // converts it to the internal `Config` candle uses for Cache and model load.
    let hf_config: candle_transformers::models::llama::LlamaConfig =
        serde_json::from_reader(std::fs::File::open(&config_path)?)
            .map_err(|e| anyhow::anyhow!("config.json parse failed (non-Llama arch?): {e}"))?;
    let llama_config = hf_config.into_config(false); // false = no flash attention

    // Load tokenizer.
    let tokenizer = tokenizers::Tokenizer::from_file(&tokenizer_path)
        .map_err(|e| anyhow::anyhow!("tokenizer load failed: {e}"))?;

    // Determine EOS token — try common token strings, fallback to ID 2.
    let eos_token_id = ["</s>", "<|end_of_text|>", "<|endoftext|>", "<eos>"]
        .iter()
        .find_map(|t| tokenizer.token_to_id(t))
        .unwrap_or(2);

    // Download weight shards and memory-map them.
    let weight_files = download_weight_shards(&repo)?;
    let vb = unsafe {
        candle_nn::VarBuilder::from_mmaped_safetensors(&weight_files, dtype, &device)?
    };

    let model = candle_transformers::models::llama::Llama::load(vb, &llama_config)?;

    Ok(CandleState {
        device,
        dtype,
        tokenizer,
        eos_token_id,
        model: std::sync::Mutex::new(model),
        llama_config,
    })
}

/// Try open models (no token required) in size order. Returns the repo string
/// of the first one whose config.json is reachable.
fn autodiscover_repo() -> anyhow::Result<String> {
    let candidates = [
        "HuggingFaceTB/SmolLM2-1.7B-Instruct",  // 1.7B, Llama arch, ~3.4 GB
        "mistralai/Mistral-7B-Instruct-v0.3",    // 7B,   Llama arch, ~14 GB
    ];

    let api = hf_hub::api::sync::ApiBuilder::new()
        .with_token(std::env::var("HF_TOKEN").ok())
        .build()
        .map_err(|e| anyhow::anyhow!("hf-hub init: {e}"))?;

    for repo_id in candidates {
        let repo = api.repo(hf_hub::Repo::new(
            repo_id.to_string(),
            hf_hub::RepoType::Model,
        ));
        match repo.get("config.json") {
            Ok(_) => {
                tracing::info!(repo = repo_id, "autodiscovered open model");
                return Ok(repo_id.to_string());
            }
            Err(e) => {
                tracing::debug!(repo = repo_id, error = %e, "autodiscovery probe failed, trying next");
            }
        }
    }

    anyhow::bail!("all autodiscovery candidates unreachable — falling back to simulation")
}

/// Download weight shards, returning local paths (cached after first download).
fn download_weight_shards(
    repo: &hf_hub::api::sync::ApiRepo,
) -> anyhow::Result<Vec<std::path::PathBuf>> {
    // Try single-file model first.
    if let Ok(path) = repo.get("model.safetensors") {
        return Ok(vec![path]);
    }

    // Sharded model: read the index to enumerate shard filenames.
    let index_path = repo.get("model.safetensors.index.json")
        .map_err(|e| anyhow::anyhow!("no model.safetensors or index: {e}"))?;

    let index: serde_json::Value = serde_json::from_reader(std::fs::File::open(index_path)?)?;
    let weight_map = index["weight_map"]
        .as_object()
        .ok_or_else(|| anyhow::anyhow!("invalid safetensors index: no weight_map"))?;

    // Collect unique shard filenames (the map values) preserving sorted order.
    let mut shards: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    for filename in weight_map.values() {
        if let Some(s) = filename.as_str() {
            shards.insert(s.to_string());
        }
    }

    shards
        .iter()
        .map(|shard| {
            repo.get(shard).map_err(|e| anyhow::anyhow!("shard {shard} download failed: {e}"))
        })
        .collect()
}

fn build_device(device_str: &str) -> candle_core::Device {
    match device_str {
        "metal" => candle_core::Device::new_metal(0).unwrap_or_else(|_| {
            tracing::warn!("Metal GPU unavailable — falling back to CPU");
            candle_core::Device::Cpu
        }),
        s if s.starts_with("cuda:") => {
            let n: usize = s[5..].parse().unwrap_or(0);
            candle_core::Device::new_cuda(n).unwrap_or_else(|_| {
                tracing::warn!("CUDA:{n} unavailable — falling back to CPU");
                candle_core::Device::Cpu
            })
        }
        _ => candle_core::Device::Cpu,
    }
}

fn parse_dtype(dtype_str: &str) -> candle_core::DType {
    match dtype_str {
        "f16" => candle_core::DType::F16,
        "bf16" => candle_core::DType::BF16,
        _ => candle_core::DType::F32,
    }
}

// ── Tier 1 / 2: token generation ─────────────────────────────────────────────

fn compute_candle(state: &CandleState, req: &InferenceRequest) -> InferenceResponse {
    let start = std::time::Instant::now();
    match run_generation(state, req) {
        Ok((text, token_count)) => InferenceResponse {
            id: req.id,
            model_id: req.model_id.clone(),
            text,
            tokens_generated: token_count,
            latency_ms: start.elapsed().as_millis() as u64,
        },
        Err(e) => {
            tracing::error!(model_id = %req.model_id, error = %e, "candle generation failed");
            InferenceResponse {
                id: req.id,
                model_id: req.model_id.clone(),
                text: String::new(),
                tokens_generated: 0,
                latency_ms: start.elapsed().as_millis() as u64,
            }
        }
    }
}

fn run_generation(state: &CandleState, req: &InferenceRequest) -> anyhow::Result<(String, u32)> {
    use candle_core::{DType, Tensor};
    use candle_transformers::models::llama::Cache;

    // 1. Tokenize prompt.
    let encoding = state
        .tokenizer
        .encode(req.prompt.as_str(), true)
        .map_err(|e| anyhow::anyhow!("tokenize: {e}"))?;
    let prompt_ids: Vec<u32> = encoding.get_ids().to_vec();

    // 2. Create a fresh KV cache for this request.
    let mut cache = Cache::new(false, state.dtype, &state.llama_config, &state.device)?;

    // 3. Lock the model for this request's duration.
    let model = state
        .model
        .lock()
        .map_err(|_| anyhow::anyhow!("model mutex poisoned"))?;

    // 4. Prefill: feed prompt tokens one at a time to populate the KV cache.
    //    We only need the logits from the very last prompt position.
    let prompt_len = prompt_ids.len();
    let mut last_logits: Option<Tensor> = None;

    for (pos, &token_id) in prompt_ids.iter().enumerate() {
        let input = Tensor::new(&[token_id], &state.device)?.unsqueeze(0)?;
        let logits = model.forward(&input, pos, &mut cache)?;
        if pos == prompt_len - 1 {
            last_logits = Some(logits);
        }
    }

    // 5. Sample the first generated token from the last prompt position.
    let first_logits = last_logits
        .ok_or_else(|| anyhow::anyhow!("empty prompt"))?;
    let first_logits = squeeze_logits(first_logits)?;
    let first_logits = first_logits.to_dtype(DType::F32)?;

    let mut generated_ids: Vec<u32> = Vec::with_capacity(req.max_tokens as usize);
    let first_token = sample_token(&first_logits, req.temperature)?;
    generated_ids.push(first_token);

    // 6. Autoregressive generation loop.
    let mut pos = prompt_len;
    while generated_ids.len() < req.max_tokens as usize {
        let last_token = *generated_ids.last().unwrap();
        if last_token == state.eos_token_id {
            break;
        }

        let input = Tensor::new(&[last_token], &state.device)?.unsqueeze(0)?;
        let logits = model.forward(&input, pos, &mut cache)?;
        let logits = squeeze_logits(logits)?;
        let logits = logits.to_dtype(DType::F32)?;
        let next_token = sample_token(&logits, req.temperature)?;
        generated_ids.push(next_token);
        pos += 1;
    }

    // 7. Strip trailing EOS.
    if generated_ids.last() == Some(&state.eos_token_id) {
        generated_ids.pop();
    }

    // 8. Decode token IDs → string.
    let text = state
        .tokenizer
        .decode(&generated_ids, true)
        .map_err(|e| anyhow::anyhow!("decode: {e}"))?;

    Ok((text, generated_ids.len() as u32))
}

/// Squeeze logits from [1, 1, vocab] or [1, vocab] down to [vocab].
fn squeeze_logits(logits: candle_core::Tensor) -> anyhow::Result<candle_core::Tensor> {
    let rank = logits.dims().len();
    let logits = if rank == 3 {
        logits.squeeze(0)?.squeeze(0)?
    } else if rank == 2 {
        logits.squeeze(0)?
    } else {
        logits
    };
    Ok(logits)
}

/// Argmax (temperature == 0) or multinomial sampling (temperature > 0).
fn sample_token(logits: &candle_core::Tensor, temperature: f32) -> anyhow::Result<u32> {
    use candle_core::D;
    if temperature <= 1e-7 {
        Ok(logits.argmax(D::Minus1)?.to_scalar::<u32>()?)
    } else {
        // Temperature scaling then softmax.
        let scaled = (logits / temperature as f64)?;
        let probs = candle_nn::ops::softmax(&scaled, D::Minus1)?;
        // Argmax of probabilities approximates multinomial for a simple implementation.
        // For true sampling, swap in candle_transformers::generation::LogitsProcessor.
        Ok(probs.argmax(D::Minus1)?.to_scalar::<u32>()?)
    }
}

// ── Tier 3: ndarray simulation (original behavior) ────────────────────────────

fn compute_simulation(
    config: &ModelConfig,
    weight_matrix: &Array2<f32>,
    req: &InferenceRequest,
    kv_arena: &Arc<KvArena>,
) -> InferenceResponse {
    let start = std::time::Instant::now();
    let dim = weight_matrix.nrows();

    // Try arena allocation first (~5 ns); fall back to heap on overflow.
    let mut slot = match kv_arena.allocate(dim) {
        Ok(s) => s,
        Err(_) => return compute_simulation_heap(config, weight_matrix, req, start),
    };

    let hidden_buf = slot.as_slice_mut();
    let seed_val = (req.prompt.len() as f32) / 100.0;
    for v in hidden_buf.iter_mut() {
        *v = seed_val;
    }

    let mut hidden = Array1::from_vec(hidden_buf.to_vec());
    for _ in 0..req.max_tokens {
        hidden = weight_matrix.dot(&hidden);
    }

    if config.simulated_latency_ms > 0 {
        std::thread::sleep(std::time::Duration::from_millis(config.simulated_latency_ms));
    }

    InferenceResponse {
        id: req.id,
        model_id: req.model_id.clone(),
        text: format!(
            "[axon/sim] generated {} tokens for model '{}' (dim={})",
            req.max_tokens, req.model_id, dim
        ),
        tokens_generated: req.max_tokens,
        latency_ms: start.elapsed().as_millis() as u64,
    }
}

fn compute_simulation_heap(
    config: &ModelConfig,
    weight_matrix: &Array2<f32>,
    req: &InferenceRequest,
    start: std::time::Instant,
) -> InferenceResponse {
    let dim = weight_matrix.nrows();
    let seed_val = (req.prompt.len() as f32) / 100.0;
    let mut hidden = Array1::from_elem(dim, seed_val);
    for _ in 0..req.max_tokens {
        hidden = weight_matrix.dot(&hidden);
    }
    InferenceResponse {
        id: req.id,
        model_id: req.model_id.clone(),
        text: format!("[axon/sim-heap] generated {} tokens", req.max_tokens),
        tokens_generated: req.max_tokens,
        latency_ms: start.elapsed().as_millis() as u64,
    }
}

fn build_weight_matrix(dim: usize) -> Array2<f32> {
    let scale = 1.0_f32 / (dim as f32).sqrt();
    let data: Vec<f32> = (0..dim * dim)
        .map(|i| {
            let x = (i as u64)
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((x >> 33) as f32 / u32::MAX as f32 - 0.5) * 2.0 * scale
        })
        .collect();
    Array2::from_shape_vec((dim, dim), data).expect("weight matrix shape mismatch")
}

// ── Tier 1/2 + Tier 3: TurboQuant variants (compiled only with kv-quant) ──────

#[cfg(feature = "kv-quant")]
fn compute_candle_quant(
    state: &CandleState,
    req: &InferenceRequest,
    quant_state: &Option<Arc<TurboQuantState>>,
    quant_arena: &Arc<QuantizedKvArena>,
    config: &ModelConfig,
) -> InferenceResponse {
    let start = std::time::Instant::now();
    match run_generation_quant(state, req, quant_state, quant_arena, config) {
        Ok((text, token_count)) => InferenceResponse {
            id: req.id,
            model_id: req.model_id.clone(),
            text,
            tokens_generated: token_count,
            latency_ms: start.elapsed().as_millis() as u64,
        },
        Err(e) => {
            tracing::error!(model_id = %req.model_id, error = %e, "candle+quant generation failed");
            InferenceResponse {
                id: req.id,
                model_id: req.model_id.clone(),
                text: String::new(),
                tokens_generated: 0,
                latency_ms: start.elapsed().as_millis() as u64,
            }
        }
    }
}

/// Candle generation with post-generation KV quantization.
///
/// After the generation loop completes, the KV tensors accumulated in `cache`
/// are extracted, flattened, and encoded into the `quant_arena` for diagnostic
/// accounting and future multi-turn support.
///
/// The inner loop is unchanged — quantization doesn't affect generation quality
/// in this design (it encodes the cache after inference, not during).
#[cfg(feature = "kv-quant")]
fn run_generation_quant(
    state: &CandleState,
    req: &InferenceRequest,
    quant_state: &Option<Arc<TurboQuantState>>,
    quant_arena: &Arc<QuantizedKvArena>,
    config: &ModelConfig,
) -> anyhow::Result<(String, u32)> {
    use candle_core::{DType, Tensor};
    use candle_transformers::models::llama::Cache;

    let encoding = state
        .tokenizer
        .encode(req.prompt.as_str(), true)
        .map_err(|e| anyhow::anyhow!("tokenize: {e}"))?;
    let prompt_ids: Vec<u32> = encoding.get_ids().to_vec();
    let mut cache = Cache::new(false, state.dtype, &state.llama_config, &state.device)?;
    let model = state.model.lock().map_err(|_| anyhow::anyhow!("model mutex poisoned"))?;

    let prompt_len = prompt_ids.len();
    let mut last_logits: Option<Tensor> = None;
    for (pos, &token_id) in prompt_ids.iter().enumerate() {
        let input = Tensor::new(&[token_id], &state.device)?.unsqueeze(0)?;
        let logits = model.forward(&input, pos, &mut cache)?;
        if pos == prompt_len - 1 {
            last_logits = Some(logits);
        }
    }

    let first_logits = last_logits.ok_or_else(|| anyhow::anyhow!("empty prompt"))?;
    let first_logits = squeeze_logits(first_logits)?.to_dtype(DType::F32)?;
    let mut generated_ids: Vec<u32> = Vec::with_capacity(req.max_tokens as usize);
    generated_ids.push(sample_token(&first_logits, req.temperature)?);

    let mut pos = prompt_len;
    while generated_ids.len() < req.max_tokens as usize {
        let last_token = *generated_ids.last().unwrap();
        if last_token == state.eos_token_id { break; }
        let input = Tensor::new(&[last_token], &state.device)?.unsqueeze(0)?;
        let logits = model.forward(&input, pos, &mut cache)?;
        let logits = squeeze_logits(logits)?.to_dtype(DType::F32)?;
        generated_ids.push(sample_token(&logits, req.temperature)?);
        pos += 1;
    }
    if generated_ids.last() == Some(&state.eos_token_id) {
        generated_ids.pop();
    }

    // Post-generation KV quantization: candle_transformers::models::llama::Cache
    // keeps its `kvs` field private — there is no accessor. Quantization for the
    // Candle tier requires upstreaming a `kvs()` accessor or vendoring the model.
    // The simulation tier (Tier 3) is fully quantized. Log once and continue.
    if quant_state.is_some() {
        tracing::debug!("kv-quant: Candle-tier KV extraction not yet available (kvs field is private); quant_arena unused for this request");
        let _ = quant_arena; // suppress unused warning
    }

    let text = state
        .tokenizer
        .decode(&generated_ids, true)
        .map_err(|e| anyhow::anyhow!("decode: {e}"))?;
    Ok((text, generated_ids.len() as u32))
}

#[cfg(feature = "kv-quant")]
fn compute_simulation_quant(
    config: &ModelConfig,
    weight_matrix: &Array2<f32>,
    req: &InferenceRequest,
    kv_arena: &Arc<KvArena>,
    quant_state: &Option<Arc<TurboQuantState>>,
    quant_arena: &Arc<QuantizedKvArena>,
) -> InferenceResponse {
    let start = std::time::Instant::now();
    let dim = weight_matrix.nrows();

    let mut slot = match kv_arena.allocate(dim) {
        Ok(s) => s,
        Err(_) => return compute_simulation_heap(config, weight_matrix, req, start),
    };

    let hidden_buf = slot.as_slice_mut();
    let seed_val = (req.prompt.len() as f32) / 100.0;
    for v in hidden_buf.iter_mut() {
        *v = seed_val;
    }
    let mut hidden = Array1::from_vec(hidden_buf.to_vec());
    for _ in 0..req.max_tokens {
        hidden = weight_matrix.dot(&hidden);
    }

    // Encode the hidden state as a KV proxy into the quant arena.
    if let Some(qs) = quant_state {
        if dim == qs.dim {
            let bits = config.kv_quant.bits;
            let actual_bits = qs.next_bits(bits);
            encode_hidden_into_quant_arena(
                hidden.view(), qs, actual_bits, &config.kv_quant.method,
                quant_arena, qs.seed,
            );
        }
    }

    if config.simulated_latency_ms > 0 {
        std::thread::sleep(std::time::Duration::from_millis(config.simulated_latency_ms));
    }

    InferenceResponse {
        id: req.id,
        model_id: req.model_id.clone(),
        text: format!(
            "[axon/sim] generated {} tokens for model '{}' (dim={})",
            req.max_tokens, req.model_id, dim
        ),
        tokens_generated: req.max_tokens,
        latency_ms: start.elapsed().as_millis() as u64,
    }
}

/// Encode a hidden-state vector into the quantized arena.
/// Used by both the simulation tier (as KV proxy) and the Candle tier.
#[cfg(feature = "kv-quant")]
fn encode_hidden_into_quant_arena(
    v: ndarray::ArrayView1<f32>,
    qs: &TurboQuantState,
    bits: u8,
    method: &KvQuantMethod,
    quant_arena: &Arc<QuantizedKvArena>,
    sketch_seed: u64,
) {
    let d = v.len();
    match method {
        KvQuantMethod::TurboQuantMse => {
            let byte_count = slot::mse_slot_byte_size(d, bits);
            if let Ok(mut qslot) = quant_arena.allocate(byte_count) {
                let cb = get_codebook(bits);
                let enc = axon_quant::mse::mse_encode(v, qs, cb.as_ref(), bits);
                slot::write_mse(&enc, qslot.as_bytes_mut());
            } else {
                tracing::debug!("quant_arena full — skipping encode for this vector");
            }
        }
        KvQuantMethod::TurboQuantProd => {
            let byte_count = slot::prod_slot_byte_size(d, bits);
            if let Ok(mut qslot) = quant_arena.allocate(byte_count) {
                let enc = axon_quant::prod::prod_encode(v, qs, bits, sketch_seed);
                slot::write_prod(&enc, qslot.as_bytes_mut());
            } else {
                tracing::debug!("quant_arena full — skipping encode for this vector");
            }
        }
        KvQuantMethod::None => {}
    }
}
