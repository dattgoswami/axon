use crate::domain::ModelId;

#[derive(Debug, thiserror::Error)]
pub enum InferenceError {
    #[error("model not found: {0}")]
    ModelNotFound(ModelId),

    #[error("batch channel closed")]
    ChannelClosed,

    #[error("arena full: requested {requested} slots, capacity {capacity}")]
    ArenaFull { requested: usize, capacity: usize },

    #[error("validation failed: {0}")]
    Validation(String),

    #[error("inference timed out")]
    Timeout,

    #[error("serialization error: {0}")]
    Serialization(#[from] serde_json::Error),

    #[error("worker panic: {0}")]
    WorkerPanic(String),

    #[error("rate limit exceeded for model {0}")]
    RateLimitExceeded(ModelId),

    #[error("queue full — server overloaded")]
    QueueFull,
}
