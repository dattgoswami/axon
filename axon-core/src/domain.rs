use serde::{Deserialize, Serialize};
use uuid::Uuid;

/// Newtype for model identifiers. Serializes as a plain string.
#[derive(Debug, Clone, Hash, Eq, PartialEq)]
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

/// Configuration for a model loaded into the registry.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConfig {
    pub id: ModelId,
    /// Hidden dimension — controls compute cost (work ∝ dim²).
    pub dim: usize,
    /// Extra artificial delay per batch (for latency simulation).
    pub simulated_latency_ms: u64,
    /// Maximum requests per second for this model (0 = unlimited).
    pub max_rps: u64,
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
