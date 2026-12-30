use serde::{Deserialize, Serialize};
use uuid::Uuid;

/// Newtype for model identifiers. Serializes as a plain string.
#[derive(Debug, Clone, Hash, Eq, PartialEq, Default)]
pub struct ModelId(pub String);

impl std::fmt::Display for ModelId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl Serialize for ModelId {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.0)
    }
}

impl<'de> Deserialize<'de> for ModelId {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        Ok(ModelId(s))
    }
}


/// A request sent to the inference engine.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InferenceRequest {
    pub id: Uuid,
    pub model_id: ModelId,
    pub prompt: String,
    /// Number of tokens to generate. Valid range: 1..=4096.
    pub max_tokens: u32,
    /// Sampling temperature. Valid range: 0.0..=2.0.
    pub temperature: f32,
    /// Whether to stream tokens via SSE.
    pub stream: bool,
}

/// A completed inference response.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InferenceResponse {
    pub id: Uuid,
    pub model_id: ModelId,
    pub text: String,
    pub tokens_generated: u32,
    pub latency_ms: u64,
}

/// KV cache quantization method for a model.
///
/// `None`           — no quantization (default, identical to current behaviour).
/// `TurboQuantMse`  — MSE-optimal; 7-9× compression, ~zero quality loss at b=4.
/// `TurboQuantProd` — Inner-product-optimal (unbiased attention); 2.8× compression.
#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum KvQuantMethod {
    #[default]
    None,
    TurboQuantMse,
    TurboQuantProd,
}

/// Per-model KV cache quantization configuration.
///
/// All fields have serde defaults so existing configs load without changes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KvQuantConfig {
    /// Quantization method. Default: `None` (no quantization).
    #[serde(default)]
    pub method: KvQuantMethod,
    /// Bit width: 1..=4. Default 4.
    /// Set config_bits=4 to enable 3.5-bit alternating (matches paper's
    /// quality-neutral result). Set 3 for fixed 3-bit, etc.
    #[serde(default = "default_quant_bits")]
    pub bits: u8,
    /// Seed for rotation matrix generation. Same seed → same matrix across restarts.
    #[serde(default = "default_quant_seed")]
    pub rotation_seed: u64,
}

fn default_quant_bits() -> u8 { 4 }
fn default_quant_seed() -> u64 { 0xDEAD_BEEF_CAFE_BABE }

impl Default for KvQuantConfig {
    fn default() -> Self {
        KvQuantConfig {
            method: KvQuantMethod::None,
            bits: default_quant_bits(),
            rotation_seed: default_quant_seed(),
        }
    }
}

/// Configuration for a model loaded into the registry.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConfig {
    pub id: ModelId,
    /// Hidden dimension — controls compute cost in simulation (work ∝ dim²).
    #[serde(default)]
    pub dim: usize,
    /// Extra artificial delay per batch (simulation only; set 0 for real models).
    #[serde(default)]
    pub simulated_latency_ms: u64,
    /// Maximum requests per second for this model (0 = unlimited).
    #[serde(default)]
    pub max_rps: u64,

    // ── Candle / HuggingFace fields ──────────────────────────────────────────
    /// HuggingFace repo, e.g. "HuggingFaceTB/SmolLM2-1.7B-Instruct".
    /// Empty string = autodiscover an open model, then fall back to simulation.
    #[serde(default)]
    pub hf_repo: String,
    /// Git revision / tag. Defaults to "main".
    #[serde(default = "default_revision")]
    pub revision: String,
    /// Weight dtype: "f16", "bf16", "f32". Defaults to "f16".
    #[serde(default = "default_dtype")]
    pub dtype: String,
    /// Compute device: "metal" (Apple Silicon), "cpu", "cuda:N", or
    /// "simulation" to skip model loading entirely.
    /// Defaults to "metal" on macOS, "cpu" elsewhere.
    #[serde(default = "default_device")]
    pub device: String,

    // ── KV cache quantization ────────────────────────────────────────────────
    /// TurboQuant configuration. Default: no quantization.
    /// Only active when compiled with `--features kv-quant`.
    #[serde(default)]
    pub kv_quant: KvQuantConfig,
}

/// Same values as the serde defaults above. A derived `Default` would leave
/// `revision`, `dtype` and `device` empty, which Hugging Face answers with 404.
impl Default for ModelConfig {
    fn default() -> Self {
        ModelConfig {
            id: ModelId::default(),
            dim: 0,
            simulated_latency_ms: 0,
            max_rps: 0,
            hf_repo: String::new(),
            revision: default_revision(),
            dtype: default_dtype(),
            device: default_device(),
            kv_quant: KvQuantConfig::default(),
        }
    }
}

fn default_revision() -> String { "main".to_string() }
fn default_dtype() -> String { "f16".to_string() }
fn default_device() -> String {
    #[cfg(target_os = "macos")]
    { "metal".to_string() }
    #[cfg(not(target_os = "macos"))]
    { "cpu".to_string() }
}

/// Newtype for (rows, cols) token dimensions. Serializes as `[rows, cols]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenDimensions(pub usize, pub usize);

impl Serialize for TokenDimensions {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeSeq;
        let mut seq = serializer.serialize_seq(Some(2))?;
        seq.serialize_element(&self.0)?;
        seq.serialize_element(&self.1)?;
        seq.end()
    }
}

struct TokenDimensionsVisitor;

impl<'de> serde::de::Visitor<'de> for TokenDimensionsVisitor {
    type Value = TokenDimensions;

    fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "a two-element array [rows, cols]")
    }

    fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        let rows = seq
            .next_element()?
            .ok_or_else(|| serde::de::Error::invalid_length(0, &self))?;
        let cols = seq
            .next_element()?
            .ok_or_else(|| serde::de::Error::invalid_length(1, &self))?;
        Ok(TokenDimensions(rows, cols))
    }
}

impl<'de> Deserialize<'de> for TokenDimensions {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_seq(TokenDimensionsVisitor)
    }
}

/// Internal worker IPC message — bincode-serialized for compact wire format.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum WorkerMessage {
    BatchReady(Vec<InferenceRequest>),
    Shutdown,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rust_and_config_file_defaults_agree() {
        let from_file: ModelConfig = serde_json::from_str(r#"{"id": ""}"#).unwrap();
        assert_eq!(
            serde_json::to_value(ModelConfig::default()).unwrap(),
            serde_json::to_value(from_file).unwrap(),
        );
        assert_eq!(ModelConfig::default().revision, "main");
    }
}
