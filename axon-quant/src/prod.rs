//! Inner-product-optimal TurboQuant encoder/decoder.
//!
//! Preserves inner products (and therefore attention softmax scores) by using
//! a two-stage approach (Algorithm 2 in the paper):
//!   Stage 1: MSE encode at b-1 bits.
//!   Stage 2: QJL sketch of the residual with a random Gaussian matrix S.
//!
//! Result: E[⟨y, decode(x)⟩] = ⟨y, x⟩  (exactly unbiased)
//!
//! Distortion bound (Theorem 2):
//!   D_prod ≤ √(3π² · ‖y‖²) / d · (1/4^b)
//!   b=4: ~0.047/d,  b=3: ~0.18/d,  b=2: ~0.56/d
//!
//! # S matrix regeneration
//!
//! The d×d Gaussian matrix S is regenerated from `sketch_seed` at both
//! encode and decode time. This avoids storing d² floats (~64 KB for d=128).
//! Cost: ~50 µs for d=128 — acceptable at inference time.

use crate::{
    codebook::get_codebook,
    mse::{self, MseEncoded},
    rotation::TurboQuantState,
};
use ndarray::{Array1, Array2, ArrayView1};
use rand::SeedableRng;
use rand_chacha::ChaCha20Rng;
use rand_distr::{Distribution, Normal};

/// Encoded KV vector (inner-product-optimal, unbiased).
pub struct ProdEncoded {
    /// MSE encoding at `bits - 1` bits.
    pub mse_part: MseEncoded,
    /// sign(S·r): one i8 ∈ {-1, +1} per dimension.
    pub qjl_sketch: Vec<i8>,
    /// ‖r‖₂ where r = x - x̃_mse.
    pub residual_norm: f32,
    /// Total bit width (MSE uses bits-1, QJL uses 1 bit equivalent per coord).
    pub bits: u8,
}

/// Encode for inner-product preservation.
///
/// `bits` must be ≥ 2. The MSE stage uses `bits - 1` bits; the QJL stage
/// provides 1 additional bit-equivalent per coordinate for bias correction.
///
/// `sketch_seed`: seed for the S matrix; must match at decode time.
/// Recommend: `state.seed ^ layer_index` to keep per-layer independence.
///
/// # Panics
/// Panics if `bits < 2` or `x.len() != state.dim`.
pub fn prod_encode(
    x: ArrayView1<f32>,
    state: &TurboQuantState,
    bits: u8,
    sketch_seed: u64,
) -> ProdEncoded {
    assert!(bits >= 2, "prod_encode: bits={bits} must be ≥ 2");
    let d = x.len();

    let mse_bits = bits - 1;
    let mse_cb = get_codebook(mse_bits);

    // Stage 1: MSE encode at b-1 bits
    let mse_enc = mse::mse_encode(x, state, mse_cb.as_ref(), mse_bits);

    // Decode to compute residual
    let x_mse = mse::mse_decode(&mse_enc, state, mse_cb.as_ref());

    // Residual r = x - x̃_mse
    let r = &x.to_owned() - &x_mse;
    let residual_norm = r.dot(&r).sqrt();

    // Stage 2: QJL sketch — sign(S·r)
    let qjl_sketch = if residual_norm > 1e-10_f32 {
        let s = sketch_matrix(d, sketch_seed);
        let sr = s.dot(&r);
        sr.iter().map(|&v| if v >= 0.0 { 1i8 } else { -1i8 }).collect()
    } else {
        vec![0i8; d]
    };

    ProdEncoded { mse_part: mse_enc, qjl_sketch, residual_norm, bits }
}

/// Decode an inner-product-encoded vector.
///
/// Returns: x̃_mse + √(π/2)/d · ‖r‖₂ · S^T · qjl
/// This is unbiased: E[⟨y, result⟩] = ⟨y, x⟩.
pub fn prod_decode(
    enc: &ProdEncoded,
    state: &TurboQuantState,
    sketch_seed: u64,
) -> Array1<f32> {
    let mse_bits = enc.bits - 1;
    let mse_cb = get_codebook(mse_bits);
    let x_mse = mse::mse_decode(&enc.mse_part, state, mse_cb.as_ref());
    let d = x_mse.len();

    if enc.residual_norm < 1e-10_f32 || enc.qjl_sketch.iter().all(|&s| s == 0) {
        return x_mse;
    }

    // Regenerate S from the same seed — deterministic, so no storage needed.
    let s = sketch_matrix(d, sketch_seed);

    // correction = √(π/2) / d · ‖r‖₂ · S^T · qjl
    let qjl_f32: Array1<f32> = Array1::from_iter(enc.qjl_sketch.iter().map(|&v| v as f32));
    let scale = (std::f32::consts::PI / 2.0_f32).sqrt() / d as f32 * enc.residual_norm;
    let correction = s.t().dot(&qjl_f32) * scale;

    x_mse + correction
}

/// Generate a d×d matrix S with i.i.d. N(0,1) entries from `seed`.
///
/// This is regenerated at both encode and decode time to avoid storing d² floats.
pub fn sketch_matrix(d: usize, seed: u64) -> Array2<f32> {
    let mut rng = ChaCha20Rng::seed_from_u64(seed);
    let normal = Normal::new(0.0_f32, 1.0_f32).unwrap();
    let data: Vec<f32> = (0..d * d).map(|_| normal.sample(&mut rng)).collect();
    Array2::from_shape_vec((d, d), data).expect("shape mismatch")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rotation::TurboQuantState;
    use ndarray::Array1;

    fn unit_norm_vec(d: usize, seed: u64) -> Array1<f32> {
        let v: Array1<f32> = Array1::from_iter((0..d).map(|i| {
            let x = (i as u64)
                .wrapping_mul(6364136223846793005u64)
                .wrapping_add(seed)
                ^ 0xCAFEBABE;
            ((x >> 32) as f32 / u32::MAX as f32) * 2.0 - 1.0
        }));
        let norm = v.dot(&v).sqrt();
        v / norm
    }

    #[test]
    fn unbiased_inner_product_b4() {
        // E[⟨q, decode(encode(x))⟩] ≈ ⟨q, x⟩ over many random (x, q) pairs.
        let d = 128;
        let state = TurboQuantState::new(d, 0xABCD1234);
        let n_samples = 200;
        let mut total_bias_sq = 0.0f64;

        for i in 0..n_samples {
            let x = unit_norm_vec(d, i as u64);
            let q = unit_norm_vec(d, i as u64 + 10000);
            let true_ip: f32 = x.dot(&q);

            let enc = prod_encode(x.view(), &state, 4, 0xDEAD);
            let xhat = prod_decode(&enc, &state, 0xDEAD);
            let approx_ip: f32 = xhat.dot(&q);

            total_bias_sq += (true_ip - approx_ip) as f64 * (true_ip - approx_ip) as f64;
        }

        let rmse = (total_bias_sq / n_samples as f64).sqrt();
        // RMSE of inner product error should be small at b=4, d=128
        // Theoretical: D_prod ≈ 0.047/d = 0.047/128 ≈ 0.00037 per sample
        // Allow generous 0.1 for small-sample statistical noise
        assert!(
            rmse < 0.1,
            "inner product RMSE = {rmse:.6}, expected < 0.1 at b=4, d={d}"
        );
    }

    #[test]
    fn decode_encode_shape_preserved() {
        let d = 64;
        let state = TurboQuantState::new(d, 99);
        let x = unit_norm_vec(d, 0);
        let enc = prod_encode(x.view(), &state, 3, 42);
        let xhat = prod_decode(&enc, &state, 42);
        assert_eq!(xhat.len(), d);
    }

    #[test]
    fn sketch_matrix_deterministic() {
        let s1 = sketch_matrix(16, 42);
        let s2 = sketch_matrix(16, 42);
        assert_eq!(s1, s2);
    }

    #[test]
    fn sketch_matrix_different_seeds() {
        let s1 = sketch_matrix(16, 42);
        let s2 = sketch_matrix(16, 43);
        assert_ne!(s1, s2);
    }
}
