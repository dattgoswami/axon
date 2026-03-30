//! MSE-optimal TurboQuant encoder/decoder.
//!
//! Minimises ‖x - x̃‖² using the three-step pipeline:
//!   1. Rotate: y = Π·x                 (spreads energy, y_j ~ N(0, 1/d))
//!   2. Scalar quantize per coordinate: idx_j = argmin_k |y_j·√d - c_k|
//!   3. Pack indices
//!
//! Distortion bound (Theorem 1 in paper):
//!   D_mse ≤ √(3π/2) · (1/4^b)
//!   b=4: ~0.009,  b=3: ~0.03,  b=2: ~0.117
//!
//! Note: MSE quantizer introduces a bias for inner products (factor 2/π at b=1).
//! Use [`crate::prod`] when unbiased attention scores are required.

use crate::{codebook::Codebook, pack, rotation::TurboQuantState};
use ndarray::{Array1, ArrayView1};

/// Encoded KV vector (MSE-optimal).
pub struct MseEncoded {
    /// Bit-packed centroid indices. Length = `packed_byte_len(dim, bits)`.
    pub packed_indices: Vec<u8>,
    pub bits: u8,
    pub dim: usize,
}

/// Encode vector `x` using the MSE-optimal TurboQuant.
///
/// `cb` must be the codebook for `bits` (use `codebook::get_codebook(bits)`).
///
/// # Panics
/// Panics if `x.len() != state.dim`.
pub fn mse_encode(
    x: ArrayView1<f32>,
    state: &TurboQuantState,
    cb: &dyn Codebook,
    bits: u8,
) -> MseEncoded {
    assert_eq!(
        x.len(), state.dim,
        "mse_encode: x.len()={} but state.dim={}",
        x.len(), state.dim
    );
    let d = x.len();
    let scale = (d as f32).sqrt();

    // Step 1: rotate  y = Π·x
    let y = state.rotate(x);

    // Step 2: per-coordinate quantize — compare y_j * √d against N(0,1) centroids
    let indices: Vec<u8> = y.iter()
        .map(|&yj| cb.quantize(yj * scale) as u8)
        .collect();

    // Step 3: bit-pack
    MseEncoded {
        packed_indices: pack::pack_bits(&indices, bits),
        bits,
        dim: d,
    }
}

/// Decode an MSE-encoded vector back to the original space.
pub fn mse_decode(
    enc: &MseEncoded,
    state: &TurboQuantState,
    cb: &dyn Codebook,
) -> Array1<f32> {
    let d = enc.dim;
    let scale = (d as f32).sqrt();

    // Step 1: unpack
    let indices = pack::unpack_bits(&enc.packed_indices, enc.bits, d);

    // Step 2: dequantize into the rotated space (N(0,1) centroid / √d)
    let y_hat: Array1<f32> = Array1::from_iter(
        indices.iter().map(|&k| cb.dequantize(k as usize) / scale),
    );

    // Step 3: unrotate  x̃ = Π^T·ỹ
    state.unrotate(y_hat.view())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codebook::get_codebook;
    use crate::rotation::TurboQuantState;
    use ndarray::Array1;

    fn unit_norm_vec(d: usize, seed: u64) -> Array1<f32> {
        // Deterministic pseudo-random unit-norm vector.
        let v: Array1<f32> = Array1::from_iter((0..d).map(|i| {
            let x = (i as u64)
                .wrapping_mul(6364136223846793005u64)
                .wrapping_add(seed)
                ^ 0xDEADBEEF;
            ((x >> 32) as f32 / u32::MAX as f32) * 2.0 - 1.0
        }));
        let norm = v.dot(&v).sqrt();
        v / norm
    }

    #[test]
    fn encode_decode_b4() {
        let d = 128;
        let state = TurboQuantState::new(d, 42);
        let cb = get_codebook(4);
        let x = unit_norm_vec(d, 0);

        let enc = mse_encode(x.view(), &state, cb.as_ref(), 4);
        let xhat = mse_decode(&enc, &state, cb.as_ref());

        let mse: f32 = (&x - &xhat).mapv(|v| v * v).sum();
        // Theoretical bound at b=4: √(3π/2) / 4^4 ≈ 0.009
        assert!(
            mse < 0.05,
            "MSE={mse:.6} exceeds relaxed bound 0.05 at b=4"
        );
    }

    #[test]
    fn encode_decode_b3() {
        let d = 128;
        let state = TurboQuantState::new(d, 7);
        let cb = get_codebook(3);
        let x = unit_norm_vec(d, 1);

        let enc = mse_encode(x.view(), &state, cb.as_ref(), 3);
        let xhat = mse_decode(&enc, &state, cb.as_ref());

        let mse: f32 = (&x - &xhat).mapv(|v| v * v).sum();
        // Theoretical bound at b=3: √(3π/2) / 4^3 ≈ 0.035
        assert!(mse < 0.20, "MSE={mse:.6} exceeds relaxed bound 0.20 at b=3");
    }

    #[test]
    fn encode_decode_b2() {
        let d = 64;
        let state = TurboQuantState::new(d, 13);
        let cb = get_codebook(2);
        let x = unit_norm_vec(d, 2);

        let enc = mse_encode(x.view(), &state, cb.as_ref(), 2);
        let xhat = mse_decode(&enc, &state, cb.as_ref());

        let mse: f32 = (&x - &xhat).mapv(|v| v * v).sum();
        assert!(mse < 0.50, "MSE={mse:.6} exceeds relaxed bound 0.50 at b=2");
    }

    #[test]
    fn mse_decreases_with_more_bits() {
        let d = 128;
        let state = TurboQuantState::new(d, 42);
        let x = unit_norm_vec(d, 3);

        let mse2 = {
            let cb = get_codebook(2);
            let enc = mse_encode(x.view(), &state, cb.as_ref(), 2);
            let xhat = mse_decode(&enc, &state, cb.as_ref());
            (&x - &xhat).mapv(|v| v * v).sum()
        };
        let mse4 = {
            let cb = get_codebook(4);
            let enc = mse_encode(x.view(), &state, cb.as_ref(), 4);
            let xhat = mse_decode(&enc, &state, cb.as_ref());
            (&x - &xhat).mapv(|v| v * v).sum()
        };
        assert!(mse4 < mse2, "4-bit MSE ({mse4}) should be less than 2-bit MSE ({mse2})");
    }
}
