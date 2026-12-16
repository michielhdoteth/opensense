//! Inference backend adapters.
//!
//! All adapters implement [`crate::inference::InferenceBackend`] and are
//! selected from configuration, never silently. A backend that is not
//! configured is reported as such; the runtime never offloads to a remote
//! provider on its own.

pub mod openai_compat;
pub mod raw;
pub mod whisper_server;

use std::sync::Arc;

use crate::core::config::RuntimeConfig;
use crate::core::error::{OvError, OvResult};
use crate::inference::backend::InferenceBackend;

pub use openai_compat::OpenAiCompatBackend;
pub use raw::RawBackend;
pub use whisper_server::WhisperServerBackend;

/// Resolve the VLM/visual backend from config and environment.
pub fn resolve_vlm(cfg: &RuntimeConfig) -> OvResult<Arc<dyn InferenceBackend>> {
    if cfg.raw_frames {
        return Ok(Arc::new(RawBackend::new("raw (raw-frames mode)")));
    }
    let provider = cfg.provider.trim().to_ascii_lowercase();
    match provider.as_str() {
        "raw" | "none" | "off" => Ok(Arc::new(RawBackend::new("raw"))),
        "openai-compatible" | "openai_compatible" | "llamacpp" | "llama.cpp" | "lmstudio" | "vllm"
        | "localai" | "openai" | "local-managed" | "local_managed" | "managed" | "sidecar" => {
            let base = resolve_base_url(&provider, cfg)?;
            let model = cfg.model.clone().unwrap_or_else(|| "local-model".to_string());
            let api_key = vlm_api_key(&provider);
            Ok(Arc::new(OpenAiCompatBackend::new(base, model, api_key)?))
        }
        "auto" => {
            if let Some(base) = resolve_base_url_optional("auto", cfg) {
                let model = cfg.model.clone().unwrap_or_else(|| "local-model".to_string());
                Ok(Arc::new(OpenAiCompatBackend::new(base, model, vlm_api_key("auto"))?))
            } else {
                Ok(Arc::new(RawBackend::new("raw (no VLM endpoint configured)")))
            }
        }
        other => Err(OvError::config(format!(
            "Unknown VLM provider '{other}'. Valid: auto, raw, openai-compatible, llamacpp, lmstudio, vllm, localai, openai, local-managed"
        ))),
    }
}

fn resolve_base_url(provider: &str, cfg: &RuntimeConfig) -> OvResult<String> {
    resolve_base_url_optional(provider, cfg).ok_or_else(|| {
        OvError::backend_unavailable(format!(
            "Provider '{provider}' requires a base URL. Pass --base-url or set OPENVISION_VLM_BASE_URL."
        ))
    })
}

fn resolve_base_url_optional(provider: &str, cfg: &RuntimeConfig) -> Option<String> {
    if let Some(u) = cfg.base_url.as_ref() {
        if !u.trim().is_empty() {
            return Some(u.clone());
        }
    }
    let env_keys: &[&str] = match provider {
        "lmstudio" => &["LMSTUDIO_BASE_URL", "OPENVISION_VLM_BASE_URL"],
        "llamacpp" | "llama.cpp" => &["LLAMACPP_BASE_URL", "OPENVISION_VLM_BASE_URL"],
        "openai" => &["OPENAI_BASE_URL", "OPENVISION_VLM_BASE_URL"],
        "local-managed" | "local_managed" | "managed" | "sidecar" => &[],
        "openai-compatible" | "openai_compatible" | "vllm" | "localai" | "auto" => &["OPENVISION_VLM_BASE_URL"],
        _ => &["OPENVISION_VLM_BASE_URL"],
    };
    for k in env_keys {
        if let Ok(v) = std::env::var(k) {
            if !v.trim().is_empty() {
                return Some(v);
            }
        }
    }
    None
}

fn vlm_api_key(provider: &str) -> Option<String> {
    let keys: &[&str] = match provider {
        "openai" => &["OPENVISION_VLM_API_KEY", "OPENAI_API_KEY"],
        _ => &["OPENVISION_VLM_API_KEY"],
    };
    for k in keys {
        if let Ok(v) = std::env::var(k) {
            if !v.trim().is_empty() {
                return Some(v);
            }
        }
    }
    None
}

/// Resolve the speech-to-text backend. Returns `None` when no STT endpoint is
/// configured (the runtime reports the stage as skipped, never fails the run).
pub fn resolve_stt(cfg: &RuntimeConfig) -> Option<Arc<dyn InferenceBackend>> {
    if !cfg.transcribe {
        return None;
    }
    let url = cfg
        .stt_url
        .clone()
        .or_else(|| std::env::var("OPENVISION_STT_URL").ok())
        .filter(|v| !v.trim().is_empty())?;
    match WhisperServerBackend::new(url) {
        Ok(b) => Some(Arc::new(b)),
        Err(_) => None,
    }
}

/// Indicates whether any real generative VLM is configured (vs. raw evidence).
pub fn is_raw(backend: &Arc<dyn InferenceBackend>) -> bool {
    backend.name().starts_with("raw")
}
