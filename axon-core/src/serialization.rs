/// Serialization utilities and codec tests for the two wire formats used by axon.
///
/// | Format  | Crate      | Boundary                        |
/// |---------|------------|---------------------------------|
/// | JSON    | serde_json | HTTP request/response API layer |
/// | bincode | bincode    | Internal worker-to-worker IPC   |

use crate::domain::{InferenceRequest, WorkerMessage};

/// Round-trip an `InferenceRequest` through JSON.
pub fn json_roundtrip(req: &InferenceRequest) -> Result<InferenceRequest, serde_json::Error> {
    let s = serde_json::to_string(req)?;
    serde_json::from_str(&s)
}

/// Encode a `WorkerMessage` as bincode bytes (compact, Rust-native IPC).
pub fn bincode_encode(msg: &WorkerMessage) -> Result<Vec<u8>, bincode::Error> {
    bincode::serialize(msg)
}

/// Decode a `WorkerMessage` from bincode bytes.
pub fn bincode_decode(bytes: &[u8]) -> Result<WorkerMessage, bincode::Error> {
    bincode::deserialize(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::{InferenceRequest, ModelId, TokenDimensions};
    use uuid::Uuid;

    fn sample_request() -> InferenceRequest {
        InferenceRequest {
            id: Uuid::nil(),
            model_id: ModelId("gpt-mini".into()),
            prompt: "hello world".into(),
            max_tokens: 42,
            temperature: 0.7,
            stream: false,
        }
    }

    #[test]
    fn json_roundtrip_preserves_fields() {
        let req = sample_request();
        let rt = json_roundtrip(&req).unwrap();
        assert_eq!(rt.id, req.id);
        assert_eq!(rt.model_id, req.model_id);
        assert_eq!(rt.prompt, req.prompt);
        assert_eq!(rt.max_tokens, req.max_tokens);
    }

    #[test]
    fn model_id_serializes_as_plain_string() {
        let id = ModelId("gpt-mini".into());
        let json = serde_json::to_string(&id).unwrap();
        assert_eq!(json, r#""gpt-mini""#);
        let rt: ModelId = serde_json::from_str(&json).unwrap();
        assert_eq!(rt, id);
    }

    #[test]
    fn token_dimensions_serializes_as_array() {
        let dims = TokenDimensions(512, 768);
        let json = serde_json::to_string(&dims).unwrap();
        assert_eq!(json, "[512,768]");
        let rt: TokenDimensions = serde_json::from_str(&json).unwrap();
        assert_eq!(rt, dims);
    }

    #[test]
    fn bincode_roundtrip() {
        let msg = WorkerMessage::BatchReady(vec![sample_request()]);
        let bytes = bincode_encode(&msg).unwrap();
        let rt = bincode_decode(&bytes).unwrap();
        if let WorkerMessage::BatchReady(batch) = rt {
            assert_eq!(batch.len(), 1);
            assert_eq!(batch[0].max_tokens, 42);
        } else {
            panic!("unexpected variant");
        }
    }
}
