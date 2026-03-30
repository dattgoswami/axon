//! TurboQuant — near-optimal online vector quantization for KV cache compression.
//!
//! Based on: "TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate"
//! (Zandieh, Daliri, Hadian, Mirrokni — Google Research / NYU, arXiv 2504.19874)
//!
//! # Algorithm summary
//!
//! **TurboQuant_mse** (MSE-optimal):
//! - Random rotation Π spreads energy uniformly → per-coord ~ N(0, 1/d)
//! - Per-coordinate scalar quantization using precomputed Lloyd-Max codebooks
//! - Distortion: D_mse ≤ √(3π/2) · (1/4^b) — at b=4: ~0.009
//!
//! **TurboQuant_prod** (inner-product-optimal, unbiased attention):
//! - MSE-encode at b-1 bits, then QJL sketch on residual
//! - E[⟨y, decode(x)⟩] = ⟨y, x⟩ exactly — preserves attention softmax
//!
//! # Usage
//!
//! ```ignore
//! use axon_quant::{rotation::TurboQuantState, mse, codebook};
//!
//! let state = TurboQuantState::new(128, 0xDEAD_BEEF);
//! let cb = codebook::get_codebook(4); // 4-bit
//! let enc = mse::mse_encode(vec.view(), &state, cb.as_ref(), 4);
//! let dec = mse::mse_decode(&enc, &state, cb.as_ref());
//! ```

pub mod arena;
pub mod codebook;
pub mod error;
pub mod mse;
pub mod pack;
pub mod prod;
pub mod rotation;
pub mod slot;
