//! OpenAI-compatible chat-completions VLM adapter.
//!
//! Works against llama.cpp server, LM Studio, vLLM, and hosted compatible
//! endpoints. Images are sent as `data:image/png;base64,...` content parts.
//! The API key is read from the environment and never logged.

use std::time::{Duration, Instant};

use async_trait::async_trait;
use base64::Engine as _;
use reqwest::Client;
use serde_json::{json, Value};
use tokio_util::sync::CancellationToken;

use crate::core::error::{OvError, OvResult};
use crate::core::types::TokenUsage;
use crate::inference::backend::{
    BackendCapabilities, HealthStatus, InferenceBackend, InferenceInput, InferenceRequest,
    InferenceResponse, Modality, ModelHandle, ModelSpec, ResourceEstimate,
};

pub struct OpenAiCompatBackend {
    base_url: String,
    model: String,
    api_key: Option<String>,
    client: Client,
    timeout_ms: u64,
    retries: u32,
    max_concurrency: usize,
    cost_per_1k_usd: Option<f64>,
}

impl OpenAiCompatBackend {
    pub fn new(base_url: String, model: String, api_key: Option<String>) -> OvResult<Self> {
        let base = base_url.trim().trim_end_matches('/').to_string();
        if !(base.starts_with("http://") || base.starts_with("https://")) {
            return Err(OvError::config(format!(
                "VLM base URL must start with http:// or https:// (got '{base}')"
            )));
        }
        let client = Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .build()
            .map_err(|e| OvError::backend_error(format!("Failed to build HTTP client: {e}")))?;
        let timeout_ms = std::env::var("OPENVISION_VLM_TIMEOUT_MS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(120_000);
        let retries = std::env::var("OPENVISION_VLM_RETRIES").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
        let cost = std::env::var("OPENVISION_VLM_COST_PER_1K_USD").ok().and_then(|v| v.parse().ok());
        Ok(OpenAiCompatBackend {
            base_url: base,
            model,
            api_key,
            client,
            timeout_ms,
            retries,
            max_concurrency: 4,
            cost_per_1k_usd: cost,
        })
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    async fn submit_once(&self, request: &InferenceRequest) -> OvResult<InferenceResponse> {
        let started = Instant::now();
        let (body, model_id) = match &request.input {
            InferenceInput::DescribeImage { image_png, timestamp, prompt, max_tokens, .. } => {
                let b64 = base64::engine::general_purpose::STANDARD.encode(image_png);
                let model = if request.model.model_id.is_empty() { self.model.clone() } else { request.model.model_id.clone() };
                let body = json!({
                    "model": model,
                    "messages": [{
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{b64}")}}
                        ]
                    }],
                    "max_tokens": (*max_tokens).max(1),
                    "temperature": 0.1,
                    "stream": false,
                    "_meta": {"timestamp": timestamp}
                });
                (body, model)
            }
            InferenceInput::TranscribeAudio { .. } => {
                return Err(OvError::not_supported("OpenAI-compatible backend in VLM mode cannot transcribe audio; configure OPENVISION_STT_URL"));
            }
        };

        let url = format!("{}/chat/completions", self.base_url);
        let mut last_err: Option<OvError> = None;
        let attempts = self.retries.saturating_add(1);
        let mut body = body;
        // Some strict servers reject unknown fields; strip our private metadata.
        if let Some(obj) = body.as_object_mut() {
            obj.remove("_meta");
        }
        for attempt in 0..attempts {
            let mut rb = self
                .client
                .post(&url)
                .timeout(Duration::from_millis(self.timeout_ms))
                .json(&body);
            if let Some(key) = &self.api_key {
                rb = rb.bearer_auth(key);
            }
            match rb.send().await {
                Ok(resp) => {
                    let status = resp.status();
                    let text = resp.text().await.unwrap_or_default();
                    if status.is_success() {
                        let parsed = parse_chat_completion(&text, &model_id, self.cost_per_1k_usd)?;
                        return Ok(InferenceResponse {
                            latency_ms: started.elapsed().as_secs_f64() * 1000.0,
                            ..parsed
                        });
                    }
                    let retryable = status.as_u16() == 429 || status.is_server_error();
                    let snippet: String = text.chars().take(300).collect();
                    let err = OvError::backend_error(format!("VLM endpoint returned {status}: {snippet}"));
                    if !retryable || attempt + 1 >= attempts {
                        return Err(err);
                    }
                    last_err = Some(err);
                }
                Err(e) => {
                    let err = if e.is_timeout() {
                        OvError::new("BACKEND_TIMEOUT", format!("VLM request timed out: {e}"))
                    } else {
                        OvError::backend_error(format!("VLM request failed: {e}"))
                    };
                    if attempt + 1 >= attempts {
                        return Err(err);
                    }
                    last_err = Some(err);
                }
            }
            tokio::time::sleep(Duration::from_millis(250 * (attempt as u64 + 1))).await;
        }
        Err(last_err.unwrap_or_else(|| OvError::backend_error("VLM request failed")))
    }
}

pub fn parse_chat_completion(text: &str, model: &str, cost_per_1k: Option<f64>) -> OvResult<InferenceResponse> {
    let v: Value = serde_json::from_str(text)
        .map_err(|e| OvError::backend_error(format!("VLM endpoint returned invalid JSON: {e}")))?;
    if let Some(err) = v.get("error") {
        let msg = err.get("message").and_then(|m| m.as_str()).unwrap_or("unknown error");
        return Err(OvError::backend_error(format!("VLM endpoint error: {msg}")));
    }
    let choice = v
        .get("choices")
        .and_then(|c| c.as_array())
        .and_then(|c| c.first())
        .ok_or_else(|| OvError::backend_error("VLM response missing choices"))?;
    let message = choice.get("message").cloned().unwrap_or(Value::Null);
    let content = message.get("content").cloned().unwrap_or(Value::Null);
    let content_text = match content {
        Value::String(s) => s,
        Value::Array(parts) => parts
            .iter()
            .filter_map(|p| p.get("text").and_then(|t| t.as_str()).map(|s| s.to_string()))
            .collect::<Vec<_>>()
            .join(""),
        _ => String::new(),
    };
    let usage = v.get("usage").cloned().unwrap_or(Value::Null);
    let prompt_tokens = usage.get("prompt_tokens").and_then(|x| x.as_u64()).unwrap_or(0);
    let completion_tokens = usage.get("completion_tokens").and_then(|x| x.as_u64()).unwrap_or(0);
    let reasoning_tokens = usage
        .get("completion_tokens_details")
        .and_then(|d| d.get("reasoning_tokens"))
        .and_then(|x| x.as_u64())
        .unwrap_or(0);
    let total_tokens = usage
        .get("total_tokens")
        .and_then(|x| x.as_u64())
        .unwrap_or(prompt_tokens + completion_tokens);
    let tokens = TokenUsage { prompt_tokens, completion_tokens, reasoning_tokens, total_tokens };
    let cost_usd = cost_per_1k.map(|c| c * (total_tokens as f64) / 1000.0);
    let model_name = v.get("model").and_then(|m| m.as_str()).unwrap_or(model).to_string();
    Ok(InferenceResponse {
        text: content_text.trim().to_string(),
        segments: vec![],
        tokens,
        model: model_name,
        backend: "openai-compatible".into(),
        latency_ms: 0.0,
        cost_usd,
    })
}

#[async_trait]
impl InferenceBackend for OpenAiCompatBackend {
    fn name(&self) -> &str {
        "openai-compatible"
    }

    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            name: "openai-compatible".into(),
            modalities: vec![Modality::Vlm],
            // Independent concurrent requests are supported; this adapter does
            // not assume compatible batched prediction semantics.
            supports_batching: false,
            supports_multi_image_prompt: true,
            supports_streaming: false,
            supports_cancellation: true,
            max_concurrency: self.max_concurrency,
            max_images_per_request: 1,
            context_length: None,
            cost_per_1k_tokens_usd: self.cost_per_1k_usd,
            notes: vec!["Requests are issued concurrently; each prompt carries one image.".into()],
        }
    }

    fn estimate_resources(&self, request: &InferenceRequest) -> ResourceEstimate {
        let bytes = match &request.input {
            InferenceInput::DescribeImage { image_png, .. } => image_png.len() as u64,
            _ => 0,
        };
        let tokens_in = match &request.input {
            InferenceInput::DescribeImage { width, height, .. } => {
                // Rough visual token estimate (~ (w/28)*(h/28) + prompt overhead).
                ((*width as u64 / 28) * (*height as u64 / 28) + 64).max(64)
            }
            _ => 0,
        };
        ResourceEstimate { memory_mb: 32 + bytes / (1024 * 1024), vram_mb: 0, tokens_in }
    }

    async fn health(&self) -> HealthStatus {
        let url = format!("{}/models", self.base_url);
        let fut = self.client.get(&url).timeout(Duration::from_secs(3)).send();
        match fut.await {
            Ok(resp) if resp.status().is_success() => HealthStatus { ok: true, detail: format!("reachable at {url}") },
            Ok(resp) => HealthStatus { ok: false, detail: format!("{url} returned {}", resp.status()) },
            Err(e) => HealthStatus { ok: false, detail: format!("unreachable at {url}: {e}") },
        }
    }

    async fn load(&self, spec: &ModelSpec) -> Result<ModelHandle, OvError> {
        let handle = ModelHandle(format!("openai-compatible:{}:{}", self.base_url, spec.model_id));
        let req = InferenceRequest::new(
            0,
            spec.clone(),
            InferenceInput::DescribeImage {
                image_png: Vec::new(),
                width: 1,
                height: 1,
                timestamp: 0.0,
                prompt: "ping".into(),
                max_tokens: 1,
            },
        );
        let _ = req;
        let health = self.health().await;
        if health.ok {
            Ok(handle)
        } else {
            Err(OvError::backend_unavailable(format!(
                "VLM endpoint is not reachable: {}",
                health.detail
            )))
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
        tokio::select! {
            _ = cancel.cancelled() => Err(OvError::cancelled()),
            r = self.submit_once(&request) => r,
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
    fn parses_openai_compatible_completion() {
        let payload = r#"{
            "model": "qwen2.5-vl-7b",
            "choices": [{"message": {"role": "assistant", "content": "A UI error dialog appears at 00:12."}}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 12, "total_tokens": 132}
        }"#;
        let r = parse_chat_completion(payload, "local-model", Some(0.001)).unwrap();
        assert!(r.text.contains("UI error"));
        assert_eq!(r.tokens.total_tokens, 132);
        assert!((r.cost_usd.unwrap() - 0.000132).abs() < 1e-9);
    }

    #[test]
    fn parses_content_parts_and_errors() {
        let payload = r#"{"choices":[{"message":{"content":[{"type":"text","text":"hello "},{"type":"text","text":"world"}]}}]}"#;
        let r = parse_chat_completion(payload, "m", None).unwrap();
        assert_eq!(r.text, "hello world");
        let err = parse_chat_completion(r#"{"error":{"message":"model not loaded"}}"#, "m", None).unwrap_err();
        assert_eq!(err.code, "BACKEND_ERROR");
    }

    #[test]
    fn rejects_non_http_base_url() {
        assert!(OpenAiCompatBackend::new("file:///etc/passwd".into(), "m".into(), None).is_err());
    }
}
