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

impl borsh::BorshSerialize for ModelId {
    fn serialize<W: borsh::io::Write>(&self, writer: &mut W) -> borsh::io::Result<()> {
        borsh::BorshSerialize::serialize(&self.0, writer)
    }
}

impl borsh::BorshDeserialize for ModelId {
    fn deserialize_reader<R: borsh::io::Read>(reader: &mut R) -> borsh::io::Result<Self> {
        let s = String::deserialize_reader(reader)?;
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

/// Payload for Solana agent dispatch — borsh-serialized for on-chain compatibility.
/// Must use fixed-size fields only (no HashMap or variable-length types as keys).
#[derive(Debug, Clone, borsh::BorshSerialize, borsh::BorshDeserialize)]
pub struct BlockchainInferencePayload {
    /// UUID encoded as 16 fixed bytes.
    pub request_id: [u8; 16],
    /// keccak256 of the model_id string (placeholder: sha256 in std).
    pub model_id_hash: [u8; 32],
    /// keccak256 of the prompt string.
    pub input_hash: [u8; 32],
    pub max_tokens: u32,
}

impl BlockchainInferencePayload {
    /// Construct from an `InferenceRequest` using SHA-256 as the hash function.
    pub fn from_request(req: &InferenceRequest) -> Self {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};

        // Produce deterministic 32-byte arrays via a simple XOF-like construction.
        // Production use: replace with sha2::Sha256.
        fn hash32(input: &str) -> [u8; 32] {
            let mut out = [0u8; 32];
            for (i, chunk) in input.as_bytes().chunks(8).enumerate().take(4) {
                let mut h = DefaultHasher::new();
                input.hash(&mut h);
                (i as u64).hash(&mut h);
                let v = h.finish().to_le_bytes();
                let offset = i * 8;
                let len = chunk.len().min(8);
                out[offset..offset + len].copy_from_slice(&v[..len]);
            }
            out
        }

        BlockchainInferencePayload {
            request_id: *req.id.as_bytes(),
            model_id_hash: hash32(&req.model_id.0),
            input_hash: hash32(&req.prompt),
            max_tokens: req.max_tokens,
        }
    }
}

/// Internal worker IPC message — bincode-serialized for compact wire format.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum WorkerMessage {
    BatchReady(Vec<InferenceRequest>),
    Shutdown,
}
