use serde::Deserialize;

#[derive(Debug, Deserialize, Clone)]
pub struct ServerConfig {
    pub port: u16,
    pub request_timeout_ms: u64,
}

impl Default for ServerConfig {
    fn default() -> Self {
        ServerConfig { port: 3000, request_timeout_ms: 5000 }
    }
}

#[derive(Debug, Deserialize, Clone)]
pub struct BatchingConfig {
    pub max_batch_size: usize,
    pub max_wait_ms: u64,
}

impl Default for BatchingConfig {
    fn default() -> Self {
        BatchingConfig { max_batch_size: 32, max_wait_ms: 20 }
    }
}

#[derive(Debug, Deserialize, Clone)]
pub struct WorkerPoolConfig {
    /// 0 = num_cpus
    pub threads: usize,
}

impl Default for WorkerPoolConfig {
    fn default() -> Self {
        WorkerPoolConfig { threads: 0 }
    }
}

#[derive(Debug, Deserialize, Clone)]
pub struct KvCacheConfig {
    /// Total f32 slots — 67_108_864 = 256 MB
    pub capacity_f32_slots: usize,
    /// Quantized arena capacity in bytes (0 = auto: same byte budget as f32 arena).
    /// Only used when compiled with `--features kv-quant`.
    #[serde(default)]
    pub quant_capacity_bytes: usize,
}

impl Default for KvCacheConfig {
    fn default() -> Self {
        KvCacheConfig {
            capacity_f32_slots: 1 << 26, // 256 MB
            quant_capacity_bytes: 0,
        }
    }
}

/// Global KV quantization defaults.
/// Per-model overrides go in `[[models]]` → `[kv_quant]`.
/// Only active when compiled with `--features kv-quant`.
#[derive(Debug, Deserialize, Clone, Default)]
pub struct KvQuantizationConfig {
    /// Enable TurboQuant globally (default: false — no quantization).
    #[serde(default)]
    pub enabled: bool,
    /// Default bit width for models that don't set kv_quant.bits explicitly.
    #[serde(default = "default_global_bits")]
    pub bits: u8,
}

fn default_global_bits() -> u8 { 4 }

#[derive(Debug, Deserialize, Clone, Default)]
pub struct AppConfig {
    #[serde(default)]
    pub server: ServerConfig,
    #[serde(default)]
    pub batching: BatchingConfig,
    #[serde(default)]
    pub worker_pool: WorkerPoolConfig,
    #[serde(default)]
    pub kv_cache: KvCacheConfig,
    /// Global quantization config. Only active with `--features kv-quant`.
    #[serde(default)]
    pub kv_quantization: KvQuantizationConfig,
    /// Pre-loaded models declared in config/default.toml `[[models]]` sections.
    /// Empty = engine autodiscovers an open model, then falls back to simulation.
    #[serde(default)]
    pub models: Vec<axon_core::domain::ModelConfig>,
}

impl AppConfig {
    pub fn load() -> anyhow::Result<Self> {
        let cfg = config::Config::builder()
            .add_source(
                config::File::with_name("config/default")
                    .required(false),
            )
            .add_source(
                config::Environment::with_prefix("AXON")
                    .separator("__")
                    .try_parsing(true),
            )
            .build()?;

        Ok(cfg.try_deserialize().unwrap_or_default())
    }
}
