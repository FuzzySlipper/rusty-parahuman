use std::path::PathBuf;
use thiserror::Error;

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, Error)]
pub enum Error {
    #[error("I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("JSON parse error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("invalid .aspack container: {0}")]
    InvalidAspack(String),

    #[error("missing chunk {0:?} in .aspack container")]
    MissingChunk(String),

    #[error("bundle manifest validation failed: {0}")]
    InvalidManifest(String),

    #[error("SHA-256 mismatch for {path}: expected {expected}, got {actual}")]
    ChecksumMismatch {
        path: String,
        expected: String,
        actual: String,
    },

    #[error("image decode error for {path}: {message}")]
    ImageDecode { path: PathBuf, message: String },
}
