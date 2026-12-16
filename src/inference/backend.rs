//! Capability-driven inference backend contract.
//!
//! The PRD's illustrative trait is synchronous; here `load`/`submit`/`health`
//! are async because in-process execution and remote adapters both need to
//! await I/O, cancellation and deadlines. Everything else (capabilities,
//! resource estimates, typed inputs/outputs, model handles) follows FR-04.

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use tokio_util::sync::CancellationToken;

use crate::core::error::OvError;
use crate::core::types::TokenUsage;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Modality {
    Vlm,
    Speech,
    Ocr,
    Detection,
    Segmentation,
    Embedding,
}

impl Modality {
    pub fn as_str(&self) -> &'static str {
        match self {
            Modality::Vlm => "vlm",
            Modality::Speech => "speech",
            Modality::Ocr => "ocr",
            Modality::Detection => "detection",
            Modality::Segmentation => "segmentation",
            Modality::Embedding => "embedding",
        }
    }
}

/// What a backend can actually do. Modality-specific capabilities are kept
/// distinct instead of pretending every model is interchangeable.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackendCapabilities {
    pub name: String,
    pub modalities: Vec<Modality>,
    /// Independent batched predictions are supported.
    pub supports_batching: bool,
    /// One prompt may reference several images (not the same as batching).
    pub supports_multi_image_prompt: bool,
    pub supports_streaming: bool,
    /// Whether an in-flight operation can be interrupted.
    pub supports_cancellation: bool,
    pub max_concurrency: usize,
    pub max_images_per_request: usize,
    pub context_length: Option<u32>,
    pub cost_per_1k_tokens_usd: Option<f64>,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelSpec {
    pub model_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quantization: Option<String>,
}

impl ModelSpec {
    pub fn new(model_id: impl Into<String>) -> Self {
        ModelSpec { model_id: model_id.into(), revision: None, quantization: None }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ModelHandle(pub String);

/// Estimated resource requirements used by admission control.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, Default)]
pub struct ResourceEstimate {
    pub memory_mb: u64,
    pub vram_mb: u64,
    pub tokens_in: u64,
}

#[derive(Debug, Clone)]
pub enum InferenceInput {
    DescribeImage {
        image_png: Vec<u8>,
        width: u32,
        height: u32,
        timestamp: f64,
        prompt: String,
        max_tokens: u32,
    },
    TranscribeAudio {
        wav: Vec<u8>,
        duration_seconds: f64,
    },
}

impl InferenceInput {
    pub fn modality(&self) -> Modality {
        match self {
            InferenceInput::DescribeImage { .. } => Modality::Vlm,
            InferenceInput::TranscribeAudio { .. } => Modality::Speech,
        }
    }
}

#[derive(Debug, Clone)]
pub struct InferenceRequest {
    /// Sequence identifier for correlating out-of-order completions.
    pub seq: u64,
    pub model: ModelSpec,
    pub input: InferenceInput,
    /// Higher runs first.
    pub priority: u8,
    pub cost_cap_usd: Option<f64>,
    /// Per-request deadline in milliseconds (None = backend default).
    pub deadline_ms: Option<u64>,
}

impl InferenceRequest {
    pub fn new(seq: u64, model: ModelSpec, input: InferenceInput) -> Self {
        InferenceRequest { seq, model, input, priority: 0, cost_cap_usd: None, deadline_ms: None }
    }
    pub fn modality(&self) -> Modality {
        self.input.modality()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscriptSegmentOut {
    pub start: f64,
    pub end: f64,
    pub text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InferenceResponse {
    pub text: String,
    #[serde(default)]
    pub segments: Vec<TranscriptSegmentOut>,
    #[serde(default)]
    pub tokens: TokenUsage,
    pub model: String,
    pub backend: String,
    pub latency_ms: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_usd: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HealthStatus {
    pub ok: bool,
    pub detail: String,
}

#[async_trait]
pub trait InferenceBackend: Send + Sync {
    fn name(&self) -> &str;
    fn capabilities(&self) -> BackendCapabilities;
    fn estimate_resources(&self, request: &InferenceRequest) -> ResourceEstimate;
    async fn health(&self) -> HealthStatus;
    async fn load(&self, spec: &ModelSpec) -> Result<ModelHandle, OvError>;
    async fn submit(
        &self,
        request: InferenceRequest,
        cancel: CancellationToken,
    ) -> Result<InferenceResponse, OvError>;
    async fn unload(&self, _handle: &ModelHandle) -> Result<(), OvError> {
        Ok(())
    }
}
