//! Loads a real model from Hugging Face, so these are ignored by default:
//!
//!     cargo test --release -p axon-worker --test real_model -- --ignored
//!
//! The first run downloads SmolLM2-135M-Instruct (~270 MB, no token needed).
#![cfg(not(feature = "kv-quant"))]

use axon_cache::arena::KvArena;
use axon_core::domain::{InferenceRequest, InferenceResponse, ModelConfig, ModelId};
use axon_worker::engine::InferenceEngine;
use std::sync::{Arc, OnceLock};

const MODEL: &str = "HuggingFaceTB/SmolLM2-135M-Instruct";

fn generate(prompt: &str, max_tokens: u32, temperature: f32, seed: u128) -> InferenceResponse {
    static ENGINE: OnceLock<InferenceEngine> = OnceLock::new();
    let engine = ENGINE.get_or_init(|| {
        let config = ModelConfig {
            id: ModelId("smollm2-135m".into()),
            hf_repo: MODEL.into(),
            dtype: "f32".into(),
            device: "cpu".into(),
            ..Default::default()
        };
        let engine = InferenceEngine::new(config, Arc::new(KvArena::new(1 << 10)));
        assert!(engine.is_real(), "{MODEL} did not load; the engine fell back to simulation");
        engine
    });
    engine.compute(&InferenceRequest {
        id: uuid::Uuid::from_u128(seed),
        model_id: ModelId("smollm2-135m".into()),
        prompt: prompt.into(),
        max_tokens,
        temperature,
        stream: false,
    })
}

#[test]
#[ignore = "downloads a model"]
fn decoding_remembers_everything_before_the_last_token() {
    // The first new token comes from the prompt pass. Later ones are decoded one
    // token at a time, so they are only right if the KV cache is really in use.
    let days = generate("Monday, Tuesday, Wednesday,", 8, 0.0, 1);
    assert!(days.text.contains("Thursday, Friday, Saturday, Sunday"), "got {:?}", days.text);
}

#[test]
#[ignore = "downloads a model"]
fn generation_stops_at_the_models_own_eos_token() {
    let prompt = "<|im_start|>user\nSay hello.<|im_end|>\n<|im_start|>assistant\n";
    let reply = generate(prompt, 200, 0.0, 1);
    assert!(reply.tokens_generated > 0);
    assert!(reply.tokens_generated < 200, "never stopped: {:?}", reply.text);
}

#[test]
#[ignore = "downloads a model"]
fn temperature_samples_and_is_reproducible_per_request_id() {
    let prompt = "Once upon a time";
    let first = generate(prompt, 24, 1.0, 1).text;
    assert_eq!(first, generate(prompt, 24, 1.0, 1).text);
    assert_ne!(first, generate(prompt, 24, 1.0, 2).text);
}
