use std::fmt;
#[cfg(feature = "fs")]
use std::path::PathBuf;

pub type Result<T> = std::result::Result<T, Error>;

/// Why a `parahuman-data/1` bundle or a character could not be read or built.
#[derive(Debug)]
pub enum Error {
    /// The bundle has no file at this bundle-relative path.
    MissingFile(String),
    #[cfg(feature = "fs")]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    Json(serde_json::Error),
    InvalidAspack(String),
    MissingChunk(String),
    InvalidManifest(String),
    #[cfg(feature = "verify")]
    ChecksumMismatch {
        path: String,
        expected: String,
        actual: String,
    },
    ImageDecode {
        path: String,
        message: String,
    },
    /// A wardrobe piece's GLB cannot be read.
    Glb {
        path: String,
        message: String,
    },
    /// The rig a body is fitted to cannot hold it.
    Rest(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingFile(path) => write!(f, "the bundle has no file `{path}`"),
            #[cfg(feature = "fs")]
            Self::Io { path, source } => write!(f, "I/O error at {}: {source}", path.display()),
            Self::Json(error) => write!(f, "JSON parse error: {error}"),
            Self::InvalidAspack(message) => write!(f, "invalid .aspack container: {message}"),
            Self::MissingChunk(chunk) => write!(f, "missing chunk {chunk:?} in .aspack container"),
            Self::InvalidManifest(message) => write!(f, "bundle manifest: {message}"),
            #[cfg(feature = "verify")]
            Self::ChecksumMismatch {
                path,
                expected,
                actual,
            } => write!(
                f,
                "checksum mismatch for `{path}`: expected {expected}, got {actual}"
            ),
            Self::ImageDecode { path, message } => {
                write!(f, "image decode error for `{path}`: {message}")
            }
            Self::Glb { path, message } => write!(f, "wardrobe piece `{path}`: {message}"),
            Self::Rest(message) => write!(f, "rest fit: {message}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            #[cfg(feature = "fs")]
            Self::Io { source, .. } => Some(source),
            Self::Json(error) => Some(error),
            _ => None,
        }
    }
}

impl From<serde_json::Error> for Error {
    fn from(error: serde_json::Error) -> Self {
        Self::Json(error)
    }
}
