//! Simulated inference engine using ndarray matrix multiplication.
//!
//! # Design rationale (ADR-003)
//! Real inference requires GPU kernels and gigabyte model downloads. The systems
//! work — batching, scheduling, memory management, streaming — is independent of
//! the actual math. We simulate inference with a dim×dim matrix multiply repeated
//! `max_tokens` times. Work ∝ dim² × max_tokens, matching real model scaling.
//!
//! **Upgrade path:** Replace `compute()` with `candle_core::Tensor::matmul()`.
//! The `WorkerPool` interface is unchanged.

use axon_cache::arena::KvArena;
use axon_core::domain::{InferenceRequest, InferenceResponse, ModelConfig};
use ndarray::{Array1, Array2};
use std::sync::Arc;
use tracing::instrument;

pub struct InferenceEngine {
    pub config: ModelConfig,
    /// dim × dim weight matrix — initialized with deterministic pseudo-random values.
    weight_matrix: Array2<f32>,
    /// Shared KV cache arena.
    kv_arena: Arc<KvArena>,
}

impl InferenceEngine {
    pub fn new(config: ModelConfig, kv_arena: Arc<KvArena>) -> Self {
        let dim = config.dim;
        // Fill with small values to prevent float overflow during repeated matmul.
        let scale = 1.0_f32 / (dim as f32).sqrt();
        let data: Vec<f32> = (0..dim * dim)
            .map(|i| {
                // Deterministic "random" via a simple LCG — no external dep needed.
                let x = (i as u64).wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((x >> 33) as f32 / u32::MAX as f32 - 0.5) * 2.0 * scale
            })
            .collect();
        let weight_matrix = Array2::from_shape_vec((dim, dim), data)
            .expect("weight matrix shape mismatch");
        InferenceEngine { config, weight_matrix, kv_arena }
    }

    /// Run simulated inference for one request.
    ///
    /// Work: `max_tokens` × dim² floating-point multiplications.
    /// Memory: allocates `dim` f32 slots from the KV arena for the hidden state.
    #[instrument(skip(self, req), fields(model_id = %req.model_id, tokens = req.max_tokens))]
    pub fn compute(&self, req: &InferenceRequest) -> InferenceResponse {
        let start = std::time::Instant::now();
        let dim = self.config.dim;

        // Allocate hidden state from arena — ~5 ns vs ~50 ns for Box::new.
        let mut slot = match self.kv_arena.allocate(dim) {
            Ok(s) => s,
            Err(_) => {
                // Arena full: fall back to heap allocation rather than failing.
                // In production, reject the request with ArenaFull error instead.
                return self.compute_heap(req, start);
            }
        };

        // Initialise hidden state from prompt length (deterministic, not random).
        let hidden_buf = slot.as_slice_mut();
        let seed_val = (req.prompt.len() as f32) / 100.0;
        for v in hidden_buf.iter_mut() {
            *v = seed_val;
        }

        // Simulate token generation loop — each step is one matmul.
        let mut hidden = Array1::from_vec(hidden_buf.to_vec());
        for _ in 0..req.max_tokens {
            hidden = self.weight_matrix.dot(&hidden);
        }

        // Optional artificial latency (config-driven for benchmarking).
        if self.config.simulated_latency_ms > 0 {
            std::thread::sleep(std::time::Duration::from_millis(
                self.config.simulated_latency_ms,
            ));
        }

        InferenceResponse {
            id: req.id,
            model_id: req.model_id.clone(),
            text: format!(
                "[axon] generated {} tokens for model '{}' (dim={})",
                req.max_tokens, req.model_id, dim
            ),
            tokens_generated: req.max_tokens,
            latency_ms: start.elapsed().as_millis() as u64,
        }
    }

    fn compute_heap(&self, req: &InferenceRequest, start: std::time::Instant) -> InferenceResponse {
        let dim = self.config.dim;
        let seed_val = (req.prompt.len() as f32) / 100.0;
        let mut hidden = Array1::from_elem(dim, seed_val);
        for _ in 0..req.max_tokens {
            hidden = self.weight_matrix.dot(&hidden);
        }
        InferenceResponse {
            id: req.id,
            model_id: req.model_id.clone(),
            text: format!("[axon/heap] generated {} tokens", req.max_tokens),
            tokens_generated: req.max_tokens,
            latency_ms: start.elapsed().as_millis() as u64,
        }
    }
}
