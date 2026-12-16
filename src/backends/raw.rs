//! Raw evidence backend: performs no model inference.
//!
//! Used for `--raw-frames` (vision-capable agents inspect the frames
//! themselves) and when no VLM endpoint is configured. It keeps the unified
//! `ObserveResult` contract: timeline entries carry the `[FRAME]` marker and
//! the frame path.

use async_trait::async_trait;
use tokio_util::sync::CancellationToken;

use crate::core::error::OvError;
use crate::core::types::TokenUsage;
use crate::inference::backend::{
    BackendCapabilities, HealthStatus, InferenceBackend, InferenceInput, InferenceRequest,
    InferenceResponse, Modality, ModelHandle, ModelSpec, ResourceEstimate,
};

pub struct RawBackend {
    label: String,
}

impl RawBackend {
    pub fn new(label: impl Into<String>) -> Self {
        RawBackend { label: label.into() }
    }
}

#[async_trait]
impl InferenceBackend for RawBackend {
    fn name(&self) -> &str {
        &self.label
    }

    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            name: self.label.clone(),
            modalities: vec![Modality::Vlm],
            supports_batching: true,
            supports_multi_image_prompt: false,
            supports_streaming: false,
            supports_cancellation: true,
            max_concurrency: 8,
            max_images_per_request: 1,
            context_length: None,
            cost_per_1k_tokens_usd: None,
            notes: vec!["No model inference; emits frame evidence only".into()],
        }
    }

    fn estimate_resources(&self, _request: &InferenceRequest) -> ResourceEstimate {
        ResourceEstimate { memory_mb: 1, vram_mb: 0, tokens_in: 0 }
    }

    async fn health(&self) -> HealthStatus {
        HealthStatus { ok: true, detail: "raw evidence backend (no inference)".into() }
    }

    async fn load(&self, spec: &ModelSpec) -> Result<ModelHandle, OvError> {
        Ok(ModelHandle(format!("raw:{}", spec.model_id)))
    }

    async fn submit(
        &self,
        request: InferenceRequest,
        cancel: CancellationToken,
    ) -> Result<InferenceResponse, OvError> {
        if cancel.is_cancelled() {
            return Err(OvError::cancelled());
        }
        match &request.input {
            InferenceInput::DescribeImage { .. } => Ok(InferenceResponse {
                text: "[FRAME] not yet described".into(),
                segments: vec![],
                tokens: TokenUsage::default(),
                model: "raw".into(),
                backend: self.label.clone(),
                latency_ms: 0.0,
                cost_usd: None,
            }),
            InferenceInput::TranscribeAudio { .. } => {
                Err(OvError::not_supported("raw backend cannot transcribe audio"))
            }
        }
    }
}
