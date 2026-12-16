//! Typed errors with legacy-compatible codes and JSON serialization.

use serde::{Deserialize, Serialize};
use serde_json::Value;

pub type OvResult<T> = Result<T, OvError>;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OvError {
    /// Machine-readable code, e.g. `VIDEO_NOT_FOUND`.
    pub code: String,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suggested_retry: Option<Value>,
}

impl OvError {
    pub fn new(code: impl Into<String>, message: impl Into<String>) -> Self {
        OvError { code: code.into(), message: message.into(), suggested_retry: None }
    }

    pub fn with_retry(mut self, retry: Value) -> Self {
        self.suggested_retry = Some(retry);
        self
    }

    /// Legacy `OpenVisionError.to_dict()` shape.
    pub fn to_dict(&self) -> Value {
        serde_json::json!({
            "error": self.code,
            "message": self.message,
            "suggested_retry": self.suggested_retry,
        })
    }

    pub fn video_not_found(path: &str) -> Self {
        OvError::new("VIDEO_NOT_FOUND", format!("Video file not found or cannot be opened: {path}"))
            .with_retry(serde_json::json!({"check_path": true, "path": path}))
    }
    pub fn media_error(msg: impl Into<String>) -> Self {
        OvError::new("MEDIA_ERROR", msg)
    }
    pub fn probe_failed(msg: impl Into<String>) -> Self {
        OvError::new("PROBE_FAILED", msg)
    }
    pub fn decode_failed(msg: impl Into<String>) -> Self {
        OvError::new("DECODE_FAILED", msg)
    }
    pub fn tool_missing(tool: &str) -> Self {
        OvError::new(
            "TOOL_MISSING",
            format!("Required external tool '{tool}' was not found on PATH. Install FFmpeg and retry."),
        )
        .with_retry(serde_json::json!({"install": "https://ffmpeg.org/download.html"}))
    }
    pub fn config(msg: impl Into<String>) -> Self {
        OvError::new("INVALID_CONFIG", msg)
    }
    pub fn cancelled() -> Self {
        OvError::new("CANCELLED", "Operation cancelled")
    }
    pub fn backend_unavailable(msg: impl Into<String>) -> Self {
        OvError::new("BACKEND_UNAVAILABLE", msg)
    }
    pub fn backend_error(msg: impl Into<String>) -> Self {
        OvError::new("BACKEND_ERROR", msg)
    }
    pub fn limit_exceeded(msg: impl Into<String>) -> Self {
        OvError::new("LIMIT_EXCEEDED", msg)
    }
    pub fn store(msg: impl Into<String>) -> Self {
        OvError::new("STORE_ERROR", msg)
    }
    pub fn io(msg: impl Into<String>) -> Self {
        OvError::new("IO_ERROR", msg)
    }
    pub fn not_supported(msg: impl Into<String>) -> Self {
        OvError::new("NOT_SUPPORTED", msg)
    }
    pub fn server(msg: impl Into<String>) -> Self {
        OvError::new("SERVER_ERROR", msg)
    }
}

impl std::fmt::Display for OvError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "[{}] {}", self.code, self.message)
    }
}

impl std::error::Error for OvError {}

impl From<std::io::Error> for OvError {
    fn from(e: std::io::Error) -> Self {
        OvError::io(e.to_string())
    }
}

impl From<serde_json::Error> for OvError {
    fn from(e: serde_json::Error) -> Self {
        OvError::new("SERIALIZATION_ERROR", e.to_string())
    }
}
