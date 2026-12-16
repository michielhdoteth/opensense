//! Audio transcription command over the configured STT backend.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use serde_json::json;
use tokio_util::sync::CancellationToken;

use crate::backends::resolve_stt;
use crate::core::config::{BudgetConfig, RuntimeConfig};
use crate::core::error::{OvError, OvResult};
use crate::core::events::EventSink;
use crate::core::types::{format_timestamp, AudioSegment, TokenUsage};
use crate::inference::{InferenceInput, InferenceRequest, ModelSpec, Scheduler};
use crate::media::audio::{extract_audio_wav, AudioOptions};
use crate::media::{probe, ProbeOptions};

/// Legacy `TranscribeResult` shape.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscribeResult {
    pub segments: Vec<AudioSegment>,
    pub language: String,
    pub duration_seconds: f64,
    pub device: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokens: Option<TokenUsage>,
}

pub async fn transcribe(
    cfg: &RuntimeConfig,
    source: &str,
    sink: Arc<dyn EventSink>,
    cancel: CancellationToken,
) -> OvResult<TranscribeResult> {
    sink.emit("start", json!({"video": source, "path": source, "mode": "transcribe"}));
    match transcribe_core(cfg, source, sink.clone(), cancel).await {
        Ok(result) => Ok(result),
        Err(err) => {
            sink.emit("error", json!({"message": err.message, "code": err.code}));
            sink.emit("done", json!({"status": "error", "code": err.code}));
            Err(err)
        }
    }
}

async fn transcribe_core(
    cfg: &RuntimeConfig,
    source: &str,
    sink: Arc<dyn EventSink>,
    cancel: CancellationToken,
) -> OvResult<TranscribeResult> {
    let started = Instant::now();
    let source_path = PathBuf::from(source);
    if !source_path.exists() {
        return Err(OvError::video_not_found(source));
    }
    let mut cfg = cfg.clone();
    let probe_started = Instant::now();
    let meta = probe(
        &source_path,
        &ProbeOptions {
            ffprobe_override: cfg.media.ffprobe.clone(),
            timeout_ms: 30_000,
            max_dimension: cfg.media.max_dimension,
        },
    )
    .await?;
    let probe_ms = probe_started.elapsed().as_secs_f64() * 1000.0;
    sink.emit("stage", json!({"name": "probe", "status": "completed", "duration_ms": round1(probe_ms)}));
    sink.emit("probe", serde_json::to_value(&meta).unwrap_or(serde_json::Value::Null));
    if !meta.has_audio {
        return Err(OvError::media_error(format!("No audio stream found in {}", source_path.display())));
    }
    let _managed_sidecars =
        crate::sidecar::prepare_managed_sidecars(&mut cfg, &cancel).await?;
    let Some(backend) = resolve_stt(&cfg) else {
        return Err(OvError::backend_unavailable(
            "No STT endpoint configured. Set OPENVISION_STT_URL to a whisper.cpp-compatible server \
             (or an OpenAI-compatible .../v1 base URL).",
        ));
    };
    let extract_started = Instant::now();
    let wav = extract_audio_wav(
        &source_path,
        &AudioOptions {
            ffmpeg_override: cfg.media.ffmpeg.clone(),
            timeout_ms: cfg.request_timeout_ms.max(120_000),
            max_duration_seconds: cfg.media.max_duration_seconds,
            ..Default::default()
        },
    )
    .await?;
    let extract_ms = extract_started.elapsed().as_secs_f64() * 1000.0;
    sink.emit("stage", json!({"name": "audio_extract", "status": "completed", "duration_ms": round1(extract_ms)}));
    if cancel.is_cancelled() {
        return Err(OvError::cancelled());
    }
    let model = cfg.stt_model_name();
    let mut req = InferenceRequest::new(
        0,
        ModelSpec::new(model),
        InferenceInput::TranscribeAudio { wav, duration_seconds: meta.duration_seconds },
    );
    req.deadline_ms = Some(cfg.request_timeout_ms.max(300_000));
    let budget = BudgetConfig { max_concurrency: 1, max_queue: 4, ..cfg.budgets.clone() };
    let scheduler = Arc::new(Scheduler::new(backend, budget));
    let infer_started = Instant::now();
    let mut results = scheduler.execute_batch(vec![req], cancel).await;
    let infer_ms = infer_started.elapsed().as_secs_f64() * 1000.0;
    let (_, outcome) = results
        .pop()
        .ok_or_else(|| OvError::backend_error("STT request produced no result"))?;
    let resp = outcome?;
    let segments: Vec<AudioSegment> = resp
        .segments
        .iter()
        .map(|s| AudioSegment {
            start: Some(s.start),
            end: Some(s.end),
            text: Some(s.text.clone()),
            speaker: s.speaker.clone(),
        })
        .collect();
    for seg in &segments {
        sink.emit(
            "transcript",
            json!({
                "start": seg.start.unwrap_or(0.0),
                "end": seg.end.unwrap_or(0.0),
                "text": seg.text.clone().unwrap_or_default(),
                "speaker": seg.speaker,
            }),
        );
    }
    let tokens = if resp.tokens.total_tokens > 0 { Some(resp.tokens.clone()) } else { None };
    let result = TranscribeResult {
        segments,
        language: "unknown".to_string(),
        duration_seconds: meta.duration_seconds,
        device: cfg.device.clone(),
        tokens,
    };
    let stage = if result.segments.is_empty() {
        json!({"name": "transcription", "status": "empty"})
    } else {
        json!({
            "name": "transcription",
            "status": "completed",
            "calls": 1,
            "model": resp.model,
            "backend": resp.backend,
            "duration_ms": round1(infer_ms),
        })
    };
    sink.emit("stage", stage);
    sink.emit("result", serde_json::to_value(&result).unwrap_or(serde_json::Value::Null));
    sink.emit(
        "summary",
        json!({
            "summary": format!("Transcribed {} speech segments from {}", result.segments.len(),
                source_path.file_name().and_then(|n| n.to_str()).unwrap_or("audio")),
            "entities": [],
        }),
    );
    sink.emit(
        "done",
        json!({
            "status": "ok",
            "segments": result.segments.len(),
            "duration_ms": round1(started.elapsed().as_secs_f64() * 1000.0),
        }),
    );
    let _ = format_timestamp;
    Ok(result)
}

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}
