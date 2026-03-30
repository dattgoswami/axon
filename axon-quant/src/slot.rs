//! Byte-level serialization of quantized KV vectors into/from raw slot bytes.
//!
//! The slot byte format is defined here and shared between the engine's
//! encode (write) and decode (read) paths.
//!
//! # Layout
//!
//! ```text
//! Offset  Size  Field
//! 0       1     method: u8  (0 = MSE, 1 = Prod)
//! 1       1     bits: u8    (total bit width, e.g. 4)
//! 2       2     dim: u16 LE (vector dimension, e.g. 128)
//! 4       4     residual_norm: f32 LE  (0.0 for MSE)
//! 8       N     packed_indices  (N = packed_byte_len(dim, bits) for MSE;
//!                                N = packed_byte_len(dim, bits-1) for Prod)
//! 8+N     dim   qjl_sketch  (one i8 per coord, only present for Prod)
//! ```

use crate::{
    mse::MseEncoded,
    pack::packed_byte_len,
    prod::ProdEncoded,
};

/// Byte size for an MSE-encoded slot of dimension `dim` at `bits` bits.
#[inline]
pub fn mse_slot_byte_size(dim: usize, bits: u8) -> usize {
    8 + packed_byte_len(dim, bits)
}

/// Byte size for a Prod-encoded slot of dimension `dim` at total `bits` bits.
#[inline]
pub fn prod_slot_byte_size(dim: usize, bits: u8) -> usize {
    let mse_bits = bits.saturating_sub(1).max(1);
    8 + packed_byte_len(dim, mse_bits) + dim
}

/// Write an `MseEncoded` into a raw byte buffer.
///
/// `buf.len()` must equal `mse_slot_byte_size(enc.dim, enc.bits)`.
pub fn write_mse(enc: &MseEncoded, buf: &mut [u8]) {
    buf[0] = 0; // method = MSE
    buf[1] = enc.bits;
    buf[2..4].copy_from_slice(&(enc.dim as u16).to_le_bytes());
    buf[4..8].copy_from_slice(&0.0f32.to_le_bytes());
    let n = enc.packed_indices.len();
    buf[8..8 + n].copy_from_slice(&enc.packed_indices);
}

/// Read an `MseEncoded` from a raw byte buffer.
pub fn read_mse(buf: &[u8]) -> MseEncoded {
    let bits = buf[1];
    let dim = u16::from_le_bytes([buf[2], buf[3]]) as usize;
    let n = packed_byte_len(dim, bits);
    MseEncoded {
        packed_indices: buf[8..8 + n].to_vec(),
        bits,
        dim,
    }
}

/// Write a `ProdEncoded` into a raw byte buffer.
///
/// `buf.len()` must equal `prod_slot_byte_size(enc.mse_part.dim, enc.bits)`.
pub fn write_prod(enc: &ProdEncoded, buf: &mut [u8]) {
    let dim = enc.mse_part.dim;
    buf[0] = 1; // method = Prod
    buf[1] = enc.bits;
    buf[2..4].copy_from_slice(&(dim as u16).to_le_bytes());
    buf[4..8].copy_from_slice(&enc.residual_norm.to_le_bytes());
    let n = enc.mse_part.packed_indices.len();
    buf[8..8 + n].copy_from_slice(&enc.mse_part.packed_indices);
    let sketch_start = 8 + n;
    for (i, &s) in enc.qjl_sketch.iter().enumerate() {
        buf[sketch_start + i] = s as u8; // i8 bit pattern stored in u8
    }
}

/// Read a `ProdEncoded` from a raw byte buffer.
pub fn read_prod(buf: &[u8]) -> ProdEncoded {
    let bits = buf[1];
    let dim = u16::from_le_bytes([buf[2], buf[3]]) as usize;
    let residual_norm = f32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]);
    let mse_bits = bits.saturating_sub(1).max(1);
    let n = packed_byte_len(dim, mse_bits);
    let packed = buf[8..8 + n].to_vec();
    let sketch_start = 8 + n;
    let qjl_sketch: Vec<i8> = buf[sketch_start..sketch_start + dim]
        .iter()
        .map(|&b| b as i8) // reinterpret bit pattern: u8 → i8
        .collect();
    ProdEncoded {
        mse_part: MseEncoded { packed_indices: packed, bits: mse_bits, dim },
        qjl_sketch,
        residual_norm,
        bits,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mse_slot_size_b4_d128() {
        // 8 header + 64 packed = 72
        assert_eq!(mse_slot_byte_size(128, 4), 72);
    }

    #[test]
    fn mse_slot_size_b3_d128() {
        // 8 header + 48 packed = 56
        assert_eq!(mse_slot_byte_size(128, 3), 56);
    }

    #[test]
    fn prod_slot_size_b4_d128() {
        // 8 header + 48 packed (3-bit MSE) + 128 qjl = 184
        assert_eq!(prod_slot_byte_size(128, 4), 184);
    }

    #[test]
    fn write_read_mse_roundtrip() {
        let enc = MseEncoded {
            packed_indices: vec![0xAB, 0xCD, 0xEF],
            bits: 3,
            dim: 8,
        };
        let sz = mse_slot_byte_size(8, 3);
        let mut buf = vec![0u8; sz];
        write_mse(&enc, &mut buf);

        let dec = read_mse(&buf);
        assert_eq!(dec.bits, enc.bits);
        assert_eq!(dec.dim, enc.dim);
        assert_eq!(dec.packed_indices, enc.packed_indices);
    }

    #[test]
    fn write_read_prod_roundtrip() {
        let enc = ProdEncoded {
            mse_part: MseEncoded {
                packed_indices: vec![0x12, 0x34],
                bits: 2,
                dim: 8,
            },
            qjl_sketch: vec![-1i8, 1, -1, 1, 1, -1, -1, 1],
            residual_norm: 0.5_f32,
            bits: 3,
        };
        let sz = prod_slot_byte_size(8, 3);
        let mut buf = vec![0u8; sz];
        write_prod(&enc, &mut buf);

        let dec = read_prod(&buf);
        assert_eq!(dec.bits, enc.bits);
        assert_eq!(dec.mse_part.dim, enc.mse_part.dim);
        assert_eq!(dec.qjl_sketch, enc.qjl_sketch);
        assert!((dec.residual_norm - enc.residual_norm).abs() < 1e-6);
    }
}
