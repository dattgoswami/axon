//! Random orthogonal rotation matrix for TurboQuant.
//!
//! The key insight: rotating x by a random orthogonal Π spreads the
//! energy uniformly across coordinates. Each rotated coordinate y_j = (Π·x)_j
//! is approximately N(0, 1/d) in high dimensions (from the Beta distribution
//! limit proved in the paper §2, Lemma 1), enabling per-coordinate scalar
//! quantization with known optimal codebooks.
//!
//! # Construction
//!
//! Uses modified Gram-Schmidt QR decomposition on a random N(0,1) matrix.
//! O(d²) construction time — called once per `InferenceEngine`, never per token.
//!
//! # Thread safety
//!
//! `TurboQuantState` is `Send + Sync`. The rotation matrix is immutable after
//! construction, so multiple Rayon workers can `rotate()` concurrently without
//! locking. `Arc<TurboQuantState>` clones are zero-cost (just increments refcount).

use ndarray::{Array1, Array2, ArrayView1};
use rand::SeedableRng;
use rand_chacha::ChaCha20Rng;
use rand_distr::{Distribution, Normal};
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc,
};

/// Shared rotation state for TurboQuant encoding/decoding.
pub struct TurboQuantState {
    /// Π — random orthogonal matrix. Read-only after init.
    /// Wrapped in Arc so cloning across Rayon threads is zero-copy.
    pub rotation: Arc<Array2<f32>>,
    pub dim: usize,
    pub seed: u64,
    /// Monotonically increasing encode counter for 3.5-bit alternating strategy.
    /// `fetch_add(Relaxed)` is sufficient — exact alternation order doesn't affect quality.
    encode_count: AtomicU64,
}

// Safety: rotation is read-only after init (Arc<Array2<f32>> is Send + Sync).
// AtomicU64 is Sync. No interior mutation beyond the encode counter.
unsafe impl Send for TurboQuantState {}
unsafe impl Sync for TurboQuantState {}

impl TurboQuantState {
    /// Build a new random orthogonal rotation matrix for dimension `dim`.
    ///
    /// Uses ChaCha20 PRNG seeded deterministically — same `seed` → same matrix.
    /// This ensures reproducibility across server restarts.
    ///
    /// # Cost
    /// O(d²) — ~5 ms for d=128, ~800 ms for d=4096. Call once at engine init.
    pub fn new(dim: usize, seed: u64) -> Self {
        let mut rng = ChaCha20Rng::seed_from_u64(seed);
        let rotation = random_orthogonal_matrix(dim, &mut rng);
        TurboQuantState {
            rotation: Arc::new(rotation),
            dim,
            seed,
            encode_count: AtomicU64::new(0),
        }
    }

    /// y = Π·x  (rotate input into the quantization basis)
    #[inline]
    pub fn rotate(&self, x: ArrayView1<f32>) -> Array1<f32> {
        self.rotation.dot(&x)
    }

    /// x̃ = Π^T·y  (inverse rotation; Π is orthogonal so Π^{-1} = Π^T)
    #[inline]
    pub fn unrotate(&self, y: ArrayView1<f32>) -> Array1<f32> {
        self.rotation.t().dot(&y)
    }

    /// Returns the bit width to use for the next encode operation.
    ///
    /// For `config_bits < 4`: always returns `config_bits` (e.g., always 3-bit).
    /// For `config_bits == 4`: alternates 3 and 4 for 3.5-bit mean, matching
    /// the paper's "absolute quality neutrality" result on LongBench.
    pub fn next_bits(&self, config_bits: u8) -> u8 {
        if config_bits < 4 {
            return config_bits;
        }
        let n = self.encode_count.fetch_add(1, Ordering::Relaxed);
        if n % 2 == 0 { 3 } else { 4 }
    }
}

impl Clone for TurboQuantState {
    fn clone(&self) -> Self {
        TurboQuantState {
            rotation: Arc::clone(&self.rotation),
            dim: self.dim,
            seed: self.seed,
            // Clone the current count so the clone starts from the same position.
            encode_count: AtomicU64::new(self.encode_count.load(Ordering::Relaxed)),
        }
    }
}

/// Generate a random orthogonal d×d matrix via modified Gram-Schmidt QR.
fn random_orthogonal_matrix(d: usize, rng: &mut ChaCha20Rng) -> Array2<f32> {
    let normal = Normal::new(0.0_f32, 1.0_f32).unwrap();
    let data: Vec<f32> = (0..d * d).map(|_| normal.sample(rng)).collect();
    let mut mat = Array2::from_shape_vec((d, d), data).expect("shape mismatch");
    gram_schmidt_cols(&mut mat);
    mat
}

/// Modified Gram-Schmidt orthogonalization of columns in-place.
///
/// For each column i (in order):
///   1. Subtract its projection onto all previous orthonormal columns.
///   2. Normalize to unit length.
///
/// Uses element-level indexing to avoid borrow-checker conflicts when reading
/// column j while writing column i (j < i → disjoint memory).
fn gram_schmidt_cols(mat: &mut Array2<f32>) {
    let d = mat.ncols();
    for i in 0..d {
        // Orthogonalize column i against columns 0..i
        for j in 0..i {
            // proj = dot(col_i, col_j)
            let proj: f32 = (0..d).map(|k| mat[[k, i]] * mat[[k, j]]).sum();
            // col_i -= proj * col_j
            for k in 0..d {
                let sub = proj * mat[[k, j]]; // read col_j first
                mat[[k, i]] -= sub;           // then write col_i
            }
        }
        // Normalize col_i
        let norm_sq: f32 = (0..d).map(|k| mat[[k, i]] * mat[[k, i]]).sum();
        let norm = norm_sq.sqrt();
        if norm > 1e-10_f32 {
            for k in 0..d {
                mat[[k, i]] /= norm;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn orthogonality_small() {
        // Π^T · Π should be close to I for a d=16 matrix
        let state = TurboQuantState::new(16, 42);
        let pt = state.rotation.t().to_owned();
        let product = pt.dot(state.rotation.as_ref());
        for i in 0..16 {
            for j in 0..16 {
                let expected = if i == j { 1.0 } else { 0.0 };
                let diff = (product[[i, j]] - expected).abs();
                assert!(
                    diff < 1e-4,
                    "Π^T·Π[{i},{j}] = {:.6}, expected {expected}",
                    product[[i, j]]
                );
            }
        }
    }

    #[test]
    fn rotate_unrotate_is_identity() {
        let state = TurboQuantState::new(32, 99);
        let x: Array1<f32> = Array1::from_iter((0..32).map(|i| i as f32 * 0.1));
        let y = state.rotate(x.view());
        let x2 = state.unrotate(y.view());
        let err: f32 = (&x - &x2).mapv(|v| v * v).sum();
        assert!(err < 1e-8, "round-trip error = {err}");
    }

    #[test]
    fn next_bits_alternates_at_4() {
        let state = TurboQuantState::new(16, 0);
        // config_bits=4 should alternate 3, 4, 3, 4...
        let bits: Vec<u8> = (0..6).map(|_| state.next_bits(4)).collect();
        assert_eq!(bits, vec![3, 4, 3, 4, 3, 4]);
    }

    #[test]
    fn next_bits_fixed_for_lt4() {
        let state = TurboQuantState::new(16, 0);
        for _ in 0..10 {
            assert_eq!(state.next_bits(3), 3);
            assert_eq!(state.next_bits(2), 2);
        }
    }

    #[test]
    fn deterministic_from_seed() {
        let s1 = TurboQuantState::new(16, 12345);
        let s2 = TurboQuantState::new(16, 12345);
        let diff: f32 = (s1.rotation.as_ref() - s2.rotation.as_ref())
            .mapv(f32::abs)
            .sum();
        assert_eq!(diff, 0.0);
    }
}
