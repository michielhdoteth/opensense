//! whisper.cpp server STT adapter (also accepts OpenAI-compatible
//! `/v1/audio/transcriptions` endpoints when the base URL ends in `/v1`).
//!
//! Keeps speech local-first with no mandatory Python.

use std::time::{Duration, Instant};

use async_trait::async_trait;
use reqwest::multipart::{Form, Part};
use reqwest::Client;
use serde_json::Value;
use tokio_util::sync::CancellationToken;

use crate::core::error::{OvError, OvResult};
use crate::core::types::TokenUsage;
use crate::inference::backend::{
    BackendCapabilities, HealthStatus, InferenceBackend, InferenceInput, InferenceRequest,
    InferenceResponse, Modality, ModelHandle, ModelSpec, ResourceEstimate, TranscriptSegmentOut,
};

pub struct WhisperServerBackend {
    base_url: String,
    client: Client,
    timeout_ms: u64,
    model: String,
}

impl WhisperServerBackend {
    pub fn new(base_url: String) -> OvResult<Self> {
        let base = base_url.trim().trim_end_matches('/').to_string();
        if !(base.starts_with("http://") || base.starts_with("https://")) {
            return Err(OvError::config(format!(
                "STT base URL must start with http:// or https:// (got '{base}')"
            )));
        }
        let client = Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .build()
            .map_err(|e| OvError::backend_error(format!("Failed to build HTTP client: {e}")))?;
        let timeout_ms = std::env::var("OPENVISION_STT_TIMEOUT_MS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(300_000);
        let model = std::env::var("OPENVISION_STT_MODEL").unwrap_or_else(|_| "whisper-1".into());
        Ok(WhisperServerBackend { base_url: base, client, timeout_ms, model })
    }

    fn endpoint(&self) -> (String, bool) {
        if self.base_url.ends_with("/v1") {
            (format!("{}/audio/transcriptions", self.base_url), true)
        } else {
            (format!("{}/inference", self.base_url), false)
        }
    }
}

pub fn parse_whisper_json(text: &str, duration_seconds: f64, model: &str) -> OvResult<InferenceResponse> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err(OvError::backend_error("STT endpoint returned an empty body"));
    }
    // Try JSON first; fall back to plain-text response.
    if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
        let full_text = v
            .get("text")
            .and_then(|t| t.as_str())
            .map(|s| s.to_string())
            .unwrap_or_default();
        let mut segments = Vec::new();
        if let Some(arr) = v.get("segments").and_then(|s| s.as_array()) {
            for seg in arr {
                let start = seg.get("start").and_then(|x| x.as_f64()).unwrap_or(0.0);
                let end = seg.get("end").and_then(|x| x.as_f64()).unwrap_or(start);
                let text = seg
                    .get("text")
                    .and_then(|t| t.as_str())
                    .unwrap_or("")
                    .trim()
                    .to_string();
                if text.is_empty() {
                    continue;
                }
                segments.push(TranscriptSegmentOut { start, end, text, speaker: None });
            }
        }
        if segments.is_empty() && !full_text.trim().is_empty() {
            segments.push(TranscriptSegmentOut {
                start: 0.0,
                end: duration_seconds.max(0.0),
                text: full_text.trim().to_string(),
                speaker: None,
            });
        }
        if full_text.trim().is_empty() && segments.is_empty() {
            return Ok(InferenceResponse {
                text: String::new(),
                segments: vec![],
                tokens: TokenUsage::default(),
                model: model.to_string(),
                backend: "whisper-server".into(),
                latency_ms: 0.0,
                cost_usd: None,
            });
        }
        let text_out = if full_text.trim().is_empty() {
            segments.iter().map(|s| s.text.clone()).collect::<Vec<_>>().join(" ")
        } else {
            full_text.trim().to_string()
        };
        return Ok(InferenceResponse {
            text: text_out,
            segments,
            tokens: TokenUsage::default(),
            model: model.to_string(),
            backend: "whisper-server".into(),
            latency_ms: 0.0,
            cost_usd: None,
        });
    }
    // Plain text body.
    let segment = TranscriptSegmentOut {
        start: 0.0,
        end: duration_seconds.max(0.0),
        text: trimmed.to_string(),
        speaker: None,
    };
    Ok(InferenceResponse {
        text: trimmed.to_string(),
        segments: vec![segment],
        tokens: TokenUsage::default(),
        model: model.to_string(),
        backend: "whisper-server".into(),
        latency_ms: 0.0,
        cost_usd: None,
    })
}

#[async_trait]
impl InferenceBackend for WhisperServerBackend {
    fn name(&self) -> &str {
        "whisper-server"
    }

    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            name: "whisper-server".into(),
            modalities: vec![Modality::Speech],
            supports_batching: false,
            supports_multi_image_prompt: false,
            supports_streaming: false,
            supports_cancellation: true,
            max_concurrency: 1,
            max_images_per_request: 0,
            context_length: None,
            cost_per_1k_tokens_usd: None,
            notes: vec![
                "whisper.cpp /inference (or OpenAI-compatible /v1/audio/transcriptions)".into(),
            ],
        }
    }

    fn estimate_resources(&self, request: &InferenceRequest) -> ResourceEstimate {
        let bytes = match &request.input {
            InferenceInput::TranscribeAudio { wav, .. } => wav.len() as u64,
            _ => 0,
        };
        ResourceEstimate { memory_mb: 512 + bytes / (1024 * 1024), vram_mb: 0, tokens_in: 0 }
    }

    async fn health(&self) -> HealthStatus {
        let fut = self.client.get(&self.base_url).timeout(Duration::from_secs(3)).send();
        match fut.await {
            Ok(resp) if resp.status().is_success() || resp.status().as_u16() == 404 => {
                HealthStatus { ok: true, detail: format!("reachable at {}", self.base_url) }
            }
            Ok(resp) => HealthStatus { ok: false, detail: format!("{} returned {}", self.base_url, resp.status()) },
            Err(e) => HealthStatus { ok: false, detail: format!("unreachable at {}: {e}", self.base_url) },
        }
    }

    async fn load(&self, spec: &ModelSpec) -> Result<ModelHandle, OvError> {
        let health = self.health().await;
        if health.ok {
            Ok(ModelHandle(format!("whisper-server:{}:{}", self.base_url, spec.model_id)))
        } else {
            Err(OvError::backend_unavailable(format!("STT endpoint is not reachable: {}", health.detail)))
        }
    }

    async fn submit(
        &self,
        request: InferenceRequest,
        cancel: CancellationToken,
    ) -> Result<InferenceResponse, OvError> {
        if cancel.is_cancelled() {
            return Err(OvError::cancelled());
        }
        let (wav, duration) = match &request.input {
            InferenceInput::TranscribeAudio { wav, duration_seconds } => (wav.clone(), *duration_seconds),
            _ => return Err(OvError::not_supported("whisper-server backend only accepts audio requests")),
        };
        let started = Instant::now();
        let (url, is_openai) = self.endpoint();
        let part = Part::bytes(wav)
            .file_name("audio.wav")
            .mime_str("audio/wav")
            .map_err(|e| OvError::backend_error(format!("Invalid multipart audio: {e}")))?;
        let mut form = Form::new().part("file", part);
        if is_openai {
            form = form
                .text("model", self.model.clone())
                .text("response_format", "verbose_json");
        } else {
            form = form.text("response_format", "verbose_json").text("temperature", "0.0");
        }
        let fut = async {
            let resp = self
                .client
                .post(&url)
                .timeout(Duration::from_millis(self.timeout_ms))
                .multipart(form)
                .send()
                .await
                .map_err(|e| {
                    if e.is_timeout() {
                        OvError::new("BACKEND_TIMEOUT", format!("STT request timed out: {e}"))
                    } else {
                        OvError::backend_error(format!("STT request failed: {e}"))
                    }
                })?;
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            if !status.is_success() {
                let snippet: String = body.chars().take(300).collect();
                return Err(OvError::backend_error(format!("STT endpoint returned {status}: {snippet}")));
            }
            let model = request.model.model_id.clone();
            let mut parsed = parse_whisper_json(&body, duration, &model)?;
            parsed.latency_ms = started.elapsed().as_secs_f64() * 1000.0;
            Ok(parsed)
        };
        tokio::select! {
            _ = cancel.cancelled() => Err(OvError::cancelled()),
            r = fut => r,
        }
    }

    async fn unload(&self, _handle: &ModelHandle) -> Result<(), OvError> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_whisper_cpp_json_with_segments() {
        let payload = r#"{"text":" Hello world.","segments":[{"start":0.0,"end":1.5,"text":" Hello"},{"start":1.5,"end":3.0,"text":" world."}]}"#;
        let r = parse_whisper_json(payload, 3.0, "base").unwrap();
        assert_eq!(r.segments.len(), 2);
        assert_eq!(r.segments[1].text, "world.");
        assert_eq!(r.text, "Hello world.");
    }

    #[test]
    fn parses_plain_text_body() {
        let r = parse_whisper_json("Just some speech", 4.2, "base").unwrap();
        assert_eq!(r.segments.len(), 1);
        assert_eq!(r.segments[0].end, 4.2);
    }

    #[test]
    fn endpoint_shape_depends_on_v1_suffix() {
        let b = WhisperServerBackend::new("http://127.0.0.1:8081".into()).unwrap();
        assert_eq!(b.endpoint().0, "http://127.0.0.1:8081/inference");
        let b = WhisperServerBackend::new("http://127.0.0.1:8081/v1".into()).unwrap();
        assert_eq!(b.endpoint().0, "http://127.0.0.1:8081/v1/audio/transcriptions");
    }
}
