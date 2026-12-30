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
//!           config.device is "simulation" → used directly, nothing is downloaded.
//!           Otherwise falls back here if Candle init fails for any reason:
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

/// `ModelConfig::device` value that selects the simulation tier outright, so
/// tests, benches and offline demos never touch the network.
pub const SIMULATION_DEVICE: &str = "simulation";

// ── Private engine variants ───────────────────────────────────────────────────

enum EngineInner {
    Candle(CandleState),
    Simulation { weight_matrix: Array2<f32> },
}

impl EngineInner {
    fn simulation(config: &ModelConfig) -> Self {
        EngineInner::Simulation { weight_matrix: build_weight_matrix(config.dim.max(64)) }
    }
}

struct CandleState {
    device: candle_core::Device,
    dtype: candle_core::DType,
    tokenizer: tokenizers::Tokenizer,
    /// Tokens that end generation. Some models declare more than one.
    eos_token_ids: Vec<u32>,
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
        let inner = if config.device == SIMULATION_DEVICE {
            tracing::info!(model_id = %config.id, "simulation requested — no model will be loaded");
            EngineInner::simulation(&config)
        } else {
            match try_build_candle(&config) {
                Ok(state) => {
                    tracing::info!(
                        model_id = %config.id,
                        hf_repo = %config.hf_repo,
                        device = %config.device,
                        "real inference engine ready"
                    );
                    EngineInner::Candle(state)
                }
                Err(e) => {
                    tracing::warn!(
                        model_id = %config.id,
                        error = %e,
                        "real inference unavailable — using ndarray simulation"
                    );
                    EngineInner::simulation(&config)
                }
            }
        };
        InferenceEngine {
            config,
            inner,
            kv_arena,
            #[cfg(feature = "kv-quant")]
            quant_state: None,
            #[cfg(feature = "kv-quant")]
            quant_arena: Arc::new(QuantizedKvArena::new(1)), // placeholder; replaced in new()
        }
    }

    /// True when responses come from a loaded model rather than the simulation.
    pub fn is_real(&self) -> bool {
        matches!(self.inner, EngineInner::Candle(_))
    }

    /// Run inference for one request. Infallible — errors degrade to empty text.
    #[instrument(skip(self, req), fields(model_id = %req.model_id, tokens = req.max_tokens))]
    pub fn compute(&self, req: &InferenceRequest) -> InferenceResponse {
        match &self.inner {
            EngineInner::Candle(state) => {
                // Quantizing this tier's KV cache needs access to candle's private
                // `Cache::kvs`, so only the simulation tier uses the quant arena.
                #[cfg(feature = "kv-quant")]
                if self.quant_state.is_some() {
                    tracing::debug!("kv-quant has no effect on the Candle tier");
                }
                compute_candle(state, req)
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

    let eos_token_ids = eos_token_ids(&llama_config, &tokenizer);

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
        eos_token_ids,
        model: std::sync::Mutex::new(model),
        llama_config,
    })
}

/// End-of-sequence tokens: the model's `config.json` is authoritative. Guessing
/// from token names is only for configs that omit it, because a vocabulary can
/// contain several EOS-like names (SmolLM2 has `<|endoftext|>` = 0 but ends
/// replies with `<|im_end|>` = 2).
fn eos_token_ids(
    config: &candle_transformers::models::llama::Config,
    tokenizer: &tokenizers::Tokenizer,
) -> Vec<u32> {
    use candle_transformers::models::llama::LlamaEosToks;
    match &config.eos_token_id {
        Some(LlamaEosToks::Single(id)) => vec![*id],
        Some(LlamaEosToks::Multiple(ids)) => ids.clone(),
        None => ["</s>", "<|end_of_text|>", "<|endoftext|>", "<eos>"]
            .iter()
            .find_map(|t| tokenizer.token_to_id(t))
            .into_iter()
            .collect(),
    }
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
    use candle_core::Tensor;
    use candle_transformers::{generation::LogitsProcessor, models::llama::Cache};

    // 1. Tokenize prompt.
    let encoding = state
        .tokenizer
        .encode(req.prompt.as_str(), true)
        .map_err(|e| anyhow::anyhow!("tokenize: {e}"))?;
    let prompt_ids = encoding.get_ids();
    anyhow::ensure!(!prompt_ids.is_empty(), "empty prompt");

    // 2. Create a fresh KV cache for this request. It must be enabled: the
    //    decode loop below feeds one token at a time, so without the cache the
    //    model would see only that token and none of the context before it.
    let mut cache = Cache::new(true, state.dtype, &state.llama_config, &state.device)?;

    // 3. Greedy at temperature 0, otherwise sample. Seeded from the request ID,
    //    so resending a request reproduces its output.
    let mut sampler = LogitsProcessor::new(
        req.id.as_u128() as u64,
        (req.temperature > 0.0).then_some(f64::from(req.temperature)),
        None,
    );

    // 4. Lock the model for this request's duration.
    let model = state
        .model
        .lock()
        .map_err(|_| anyhow::anyhow!("model mutex poisoned"))?;

    // 5. Prefill with the whole prompt, then decode one token at a time.
    //    `forward` returns [1, vocab] logits for the last position it was given.
    let max_tokens = req.max_tokens as usize;
    let mut generated_ids: Vec<u32> = Vec::with_capacity(max_tokens);
    let mut input = Tensor::new(prompt_ids, &state.device)?.unsqueeze(0)?;
    let mut pos = 0;
    while generated_ids.len() < max_tokens {
        let logits = model.forward(&input, pos, &mut cache)?.squeeze(0)?;
        pos += input.dim(1)?;
        let next_token = sampler.sample(&logits)?;
        if state.eos_token_ids.contains(&next_token) {
            break;
        }
        generated_ids.push(next_token);
        input = Tensor::new(&[next_token], &state.device)?.unsqueeze(0)?;
    }

    // 6. Decode token IDs → string.
    let text = state
        .tokenizer
        .decode(&generated_ids, true)
        .map_err(|e| anyhow::anyhow!("decode: {e}"))?;

    Ok((text, generated_ids.len() as u32))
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
/// Used by the simulation tier, as a KV proxy.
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
