//! Error types for axon-quant.

#[derive(Debug, thiserror::Error)]
pub enum QuantError {
    #[error("dimension mismatch: state.dim={state_dim}, input.len={input_dim}")]
    DimMismatch { state_dim: usize, input_dim: usize },

    #[error("unsupported bit width {0}: must be 1..=4")]
    UnsupportedBits(u8),

    #[error("packing error: packed_len={packed} does not match expected for dim={dim} at bits={bits}")]
    PackingError { packed: usize, dim: usize, bits: u8 },
}
