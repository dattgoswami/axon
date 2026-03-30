//! Bit-packing utilities for quantized indices.
//!
//! Packs `b`-bit indices (b ≤ 4) tightly into a byte array, MSB-first.
//! Round-trip: `unpack_bits(pack_bits(indices, b), b, indices.len()) == indices`.

/// Compute the number of bytes needed to store `n` indices at `bits` bits each.
#[inline]
pub const fn packed_byte_len(n: usize, bits: u8) -> usize {
    (n * bits as usize + 7) / 8
}

/// Pack `indices` (each 0..2^bits) into a tightly-packed byte array, MSB-first.
///
/// Indices are written high-bit first across byte boundaries.
pub fn pack_bits(indices: &[u8], bits: u8) -> Vec<u8> {
    let bits = bits as usize;
    let byte_count = packed_byte_len(indices.len(), bits as u8);
    let mut out = vec![0u8; byte_count];
    let mut bit_pos = 0usize; // global bit cursor (0 = MSB of byte 0)

    for &idx in indices {
        let mut remaining = bits; // bits of `idx` left to write
        // Process from the high bits of `idx` downward.
        while remaining > 0 {
            let byte = bit_pos / 8;
            let bit_in_byte = bit_pos % 8; // 0 = MSB of this byte
            let space = 8 - bit_in_byte;   // bits available in current byte
            let take = remaining.min(space);

            // Extract the `take` most-significant remaining bits of `idx`.
            // `remaining - take` is how many bits of `idx` come after this chunk.
            let shift_down = remaining - take;
            let mask = ((1u16 << take) - 1) as u8;
            let val = ((idx >> shift_down) as u8) & mask;

            // Place them at `bit_in_byte` position (space-take bits from the LSB).
            out[byte] |= val << (space - take);

            bit_pos += take;
            remaining -= take;
        }
    }
    out
}

/// Unpack `count` indices from a packed byte array.
pub fn unpack_bits(packed: &[u8], bits: u8, count: usize) -> Vec<u8> {
    let bits = bits as usize;
    let mut out = Vec::with_capacity(count);
    let mut bit_pos = 0usize;

    for _ in 0..count {
        let mut val = 0u8;
        let mut remaining = bits;

        while remaining > 0 {
            let byte = bit_pos / 8;
            let bit_in_byte = bit_pos % 8;
            let space = 8 - bit_in_byte;
            let take = remaining.min(space);

            let mask = ((1u16 << take) - 1) as u8;
            let extracted = (packed[byte] >> (space - take)) & mask;
            val = (val << take) | extracted;

            bit_pos += take;
            remaining -= take;
        }
        out.push(val);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_byte_len_exact() {
        assert_eq!(packed_byte_len(8, 1), 1);
        assert_eq!(packed_byte_len(4, 2), 1);
        assert_eq!(packed_byte_len(3, 3), 2); // 9 bits → 2 bytes
        assert_eq!(packed_byte_len(2, 4), 1);
        assert_eq!(packed_byte_len(128, 4), 64);
        assert_eq!(packed_byte_len(128, 3), 48);
    }

    #[test]
    fn round_trip_bits1() {
        let indices = vec![0u8, 1, 0, 1, 1, 0, 1, 0];
        let packed = pack_bits(&indices, 1);
        let unpacked = unpack_bits(&packed, 1, indices.len());
        assert_eq!(indices, unpacked);
    }

    #[test]
    fn round_trip_bits2() {
        let indices = vec![3u8, 1, 2, 0, 3, 2, 1, 0];
        let packed = pack_bits(&indices, 2);
        let unpacked = unpack_bits(&packed, 2, indices.len());
        assert_eq!(indices, unpacked);
    }

    #[test]
    fn round_trip_bits3() {
        let indices: Vec<u8> = (0..8).map(|i| i as u8).collect(); // 0..7
        let packed = pack_bits(&indices, 3);
        let unpacked = unpack_bits(&packed, 3, indices.len());
        assert_eq!(indices, unpacked);
    }

    #[test]
    fn round_trip_bits4() {
        let indices: Vec<u8> = (0..16).collect();
        let packed = pack_bits(&indices, 4);
        assert_eq!(packed.len(), 8); // 16 * 4 / 8
        let unpacked = unpack_bits(&packed, 4, indices.len());
        assert_eq!(indices, unpacked);
    }

    #[test]
    fn round_trip_large_b4() {
        // 128 indices at 4 bits → 64 bytes
        let indices: Vec<u8> = (0..128u8).map(|i| i % 16).collect();
        let packed = pack_bits(&indices, 4);
        assert_eq!(packed.len(), 64);
        let unpacked = unpack_bits(&packed, 4, 128);
        assert_eq!(indices, unpacked);
    }

    #[test]
    fn round_trip_large_b3() {
        // 128 indices at 3 bits → 48 bytes
        let indices: Vec<u8> = (0..128u8).map(|i| i % 8).collect();
        let packed = pack_bits(&indices, 3);
        assert_eq!(packed.len(), 48);
        let unpacked = unpack_bits(&packed, 3, 128);
        assert_eq!(indices, unpacked);
    }

    #[test]
    fn specific_values_b3() {
        // index=5 (101), index=3 (011) → 6 bits packed in 1 byte: 1010_1100
        let packed = pack_bits(&[5, 3], 3);
        assert_eq!(packed.len(), 1);
        assert_eq!(packed[0], 0b1010_1100);
        let unpacked = unpack_bits(&packed, 3, 2);
        assert_eq!(unpacked, vec![5, 3]);
    }
}
