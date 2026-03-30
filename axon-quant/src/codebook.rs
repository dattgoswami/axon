//! Lloyd-Max optimal scalar quantizer codebooks for Gaussian N(0,1).
//!
//! At encode time: compare `y_j * √d` against these centroids (scales to N(0,1)).
//! At decode time: divide centroid by `√d` to recover the N(0, 1/d)-scale value.
//!
//! Centroid values from the standard Lloyd-Max solution for Gaussian quantization
//! (Max, 1960; verified against the TurboQuant paper §3.1 for b=1 and b=2).

/// b=1 (2 centroids): ±√(2/π) ≈ ±0.7979
pub const CENTROIDS_B1: [f32; 2] = [-0.7979, 0.7979];

/// b=2 (4 centroids)
pub const CENTROIDS_B2: [f32; 4] = [-1.5104, -0.4528, 0.4528, 1.5104];

/// b=3 (8 centroids)
pub const CENTROIDS_B3: [f32; 8] = [
    -2.1520, -1.3439, -0.7560, -0.2451,
     0.2451,  0.7560,  1.3439,  2.1520,
];

/// b=4 (16 centroids)
pub const CENTROIDS_B4: [f32; 16] = [
    -2.7326, -2.0690, -1.6180, -1.2562,
    -0.9424, -0.6568, -0.3880, -0.1284,
     0.1284,  0.3880,  0.6568,  0.9424,
     1.2562,  1.6180,  2.0690,  2.7326,
];

/// Scalar quantizer codebook interface.
///
/// Centroids represent the N(0,1) scale. At encode time the caller passes
/// `y_j * sqrt(d)` as the argument; at decode time, divide the result by `sqrt(d)`.
pub trait Codebook: Send + Sync {
    fn bits(&self) -> u8;
    fn centroids(&self) -> &'static [f32];

    /// Index of the nearest centroid to `y_scaled` = y_j * √d.
    /// Binary search: O(b) comparisons (b ≤ 4 → at most 4 steps).
    fn quantize(&self, y_scaled: f32) -> usize {
        let c = self.centroids();
        let n = c.len();
        // Binary search returns insertion point; then compare neighbors.
        let pos = c.partition_point(|&x| x < y_scaled);
        if pos == 0 {
            return 0;
        }
        if pos == n {
            return n - 1;
        }
        let d_left = y_scaled - c[pos - 1]; // always ≥ 0
        let d_right = c[pos] - y_scaled;    // always ≥ 0
        if d_left <= d_right { pos - 1 } else { pos }
    }

    /// N(0,1)-scale centroid value at index `k`.
    fn dequantize(&self, k: usize) -> f32 {
        let c = self.centroids();
        c[k.min(c.len() - 1)]
    }
}

pub struct Cb1;
pub struct Cb2;
pub struct Cb3;
pub struct Cb4;

impl Codebook for Cb1 {
    fn bits(&self) -> u8 { 1 }
    fn centroids(&self) -> &'static [f32] { &CENTROIDS_B1 }
}
impl Codebook for Cb2 {
    fn bits(&self) -> u8 { 2 }
    fn centroids(&self) -> &'static [f32] { &CENTROIDS_B2 }
}
impl Codebook for Cb3 {
    fn bits(&self) -> u8 { 3 }
    fn centroids(&self) -> &'static [f32] { &CENTROIDS_B3 }
}
impl Codebook for Cb4 {
    fn bits(&self) -> u8 { 4 }
    fn centroids(&self) -> &'static [f32] { &CENTROIDS_B4 }
}

/// Dispatch a boxed codebook by bit width (1..=4).
///
/// # Panics
/// Panics if `bits` is outside 1..=4 — this is a programmer error.
pub fn get_codebook(bits: u8) -> Box<dyn Codebook> {
    match bits {
        1 => Box::new(Cb1),
        2 => Box::new(Cb2),
        3 => Box::new(Cb3),
        4 => Box::new(Cb4),
        _ => panic!("get_codebook: unsupported bit width {bits}; must be 1..=4"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantize_returns_nearest_centroid_b2() {
        let cb = Cb2;
        // 0.0 is equidistant between -0.4528 and 0.4528 — should go right (index 2)
        let idx = cb.quantize(0.0);
        assert!(idx == 1 || idx == 2, "idx={idx}");
        // Large positive should go to rightmost centroid
        assert_eq!(cb.quantize(10.0), 3);
        // Large negative should go to leftmost centroid
        assert_eq!(cb.quantize(-10.0), 0);
    }

    #[test]
    fn dequantize_round_trip_b4() {
        let cb = Cb4;
        for k in 0..16usize {
            let v = cb.dequantize(k);
            let k2 = cb.quantize(v);
            assert_eq!(k, k2, "round-trip failed for k={k}");
        }
    }

    #[test]
    fn get_codebook_all_widths() {
        for bits in 1u8..=4 {
            let cb = get_codebook(bits);
            assert_eq!(cb.bits(), bits);
            assert_eq!(cb.centroids().len(), 1 << bits);
        }
    }

    #[test]
    fn centroids_are_sorted() {
        for bits in 1u8..=4 {
            let cb = get_codebook(bits);
            let c = cb.centroids();
            for w in c.windows(2) {
                assert!(w[0] < w[1], "centroids not sorted at bits={bits}");
            }
        }
    }
}
