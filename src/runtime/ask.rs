//! Question answering: memory-grounded verification and single-video ask.

use std::path::PathBuf;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use tokio_util::sync::CancellationToken;

use crate::backends::{is_raw, resolve_vlm};
use crate::core::config::RuntimeConfig;
use crate::core::error::{OvError, OvResult};
use crate::core::events::{EventSink, NullSink};
use crate::core::types::{format_timestamp, Confidence, TokenUsage};
use crate::inference::{InferenceInput, InferenceRequest, ModelSpec, Scheduler};
use crate::memory::VideoMemoryStore;

use super::observe::observe;

/// One verified evidence interval, mirroring legacy `memory ask` evidence items.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AskEvidence {
    /// `[start, end]` formatted timestamps.
    pub interval: [String; 2],
    pub answer: String,
    pub speech_evidence: String,
    pub visual_evidence: String,
    pub speakers: Vec<String>,
    pub identity_link: String,
    pub visual_frame_verified: bool,
    pub source: String,
}

/// Legacy `AskResult` shape (used by memory-grounded ask).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AskResult {
    pub answer: String,
    pub evidence: Vec<AskEvidence>,
    pub confidence: Confidence,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokens: Option<TokenUsage>,
}

/// Evidence item emitted by legacy `openvision ask VIDEO QUESTION --json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VideoAskEvidence {
    pub timestamp: String,
    pub time_seconds: f64,
    pub answer: String,
    pub confidence: Confidence,
}

/// Legacy `openvision ask VIDEO QUESTION --json` result shape.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VideoAskResult {
    pub answer: String,
    pub evidence: Vec<VideoAskEvidence>,
    pub confidence: Confidence,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokens: Option<TokenUsage>,
}

fn low_no_vlm(reason: &str) -> AskResult {
    AskResult {
        answer: format!("Could not verify retrieved evidence with a VLM: {reason}"),
        evidence: vec![],
        confidence: Confidence::Low,
        tokens: None,
    }
}

/// Answer a question from indexed memory and verify against saved source frames.
pub async fn ask_memory(
    cfg: &RuntimeConfig,
    video: &str,
    question: &str,
    limit: usize,
    _sink: Arc<dyn EventSink>,
    cancel: CancellationToken,
) -> OvResult<AskResult> {
    let store = VideoMemoryStore::open(&cfg.memory_db)?;
    let limit = limit.clamp(1, 12);
    let hits = store.search(question, limit, Some(video))?;
    if hits.is_empty() {
        return Ok(AskResult {
            answer: "No matching indexed evidence. Build richer coverage with \
                     `openvision observe VIDEO --memory --max-frames N`."
                .to_string(),
            evidence: vec![],
            confidence: Confidence::Low,
            tokens: None,
        });
    }

    let mut local_cfg = cfg.clone();
    let _managed_sidecars =
        crate::sidecar::prepare_managed_sidecars(&mut local_cfg, &cancel).await?;
    let cfg = &local_cfg;
    let backend = match resolve_vlm(cfg) {
        Ok(b) => b,
        Err(e) => return Ok(low_no_vlm(&e.message)),
    };
    if is_raw(&backend) {
        return Ok(low_no_vlm(
            "no VLM endpoint configured (pass --base-url/--provider or set OPENVISION_VLM_BASE_URL)",
        ));
    }
    let health = backend.health().await;
    if !health.ok {
        return Ok(low_no_vlm(&format!("selected vision-language provider is not reachable ({})", health.detail)));
    }

    let model_id = cfg.model.clone().unwrap_or_else(|| "local-model".to_string());
    let mut prepared: Vec<(usize, String)> = Vec::new();
    let mut seen_frames: Vec<String> = Vec::new();
    let mut requests: Vec<InferenceRequest> = Vec::new();
    for (idx, hit) in hits.iter().enumerate() {
        let frame = hit
            .evidence
            .iter()
            .find_map(|e| {
                if e.get("modality").and_then(|m| m.as_str()) != Some("visual") {
                    return None;
                }
                let p = e.get("frame_path").and_then(|f| f.as_str())?;
                if p.trim().is_empty() || seen_frames.iter().any(|s| s == p) {
                    return None;
                }
                let path = PathBuf::from(p);
                if path.is_file() {
                    Some(path)
                } else {
                    None
                }
            });
        let Some(frame_path) = frame else { continue };
        let frame_str = frame_path.to_string_lossy().to_string();
        let context = format!(
            "Question: {question}\n\
             Transcript in this exact interval: {}\n\
             Speaker labels: {}\n\
             Prior visual notes: {}\n\n\
             Answer only from visible or quoted evidence. Distinguish speaker labels from visible identity; \
             do not claim that a visible person said a line unless the evidence directly verifies it. \
             Cite the interval time in your answer.",
            if hit.speech_evidence.trim().is_empty() { "[no transcript evidence]" } else { hit.speech_evidence.as_str() },
            if hit.speakers.is_empty() { "unavailable".to_string() } else { hit.speakers.join(", ") },
            if hit.visual_evidence.trim().is_empty() { "[no visual notes]" } else { hit.visual_evidence.as_str() },
        );
        let (image_png, frame_w, frame_h) = match load_frame_png(&frame_path) {
            Ok(png) => png,
            Err(_) => continue,
        };
        let mut req = InferenceRequest::new(
            requests.len() as u64,
            ModelSpec::new(model_id.clone()),
            InferenceInput::DescribeImage {
                image_png,
                width: frame_w,
                height: frame_h,
                timestamp: hit.start_seconds,
                prompt: context,
                max_tokens: cfg.max_tokens,
            },
        );
        req.deadline_ms = Some(cfg.request_timeout_ms);
        prepared.push((idx, frame_str.clone()));
        seen_frames.push(frame_str);
        requests.push(req);
    }

    if requests.is_empty() {
        return Ok(AskResult {
            answer: "Retrieved intervals did not yield a reliable model response; inspect the evidence or replay the source video."
                .to_string(),
            evidence: vec![],
            confidence: Confidence::Low,
            tokens: None,
        });
    }

    let scheduler = Arc::new(Scheduler::new(backend, cfg.budgets.clone()));
    let results = scheduler.execute_batch(requests, cancel).await;
    let mut by_seq: std::collections::BTreeMap<u64, OvResult<crate::inference::InferenceResponse>> =
        results.into_iter().collect();
    let mut checked: Vec<AskEvidence> = Vec::new();
    let mut tokens = TokenUsage::default();
    for (seq, (hit_idx, _frame)) in prepared.iter().enumerate() {
        let Some(Ok(resp)) = by_seq.remove(&(seq as u64)) else { continue };
        tokens.add(&resp.tokens);
        let answer = resp.text.trim().to_string();
        let lower = answer.to_lowercase();
        if answer.is_empty()
            || lower.starts_with("could not connect")
            || lower.starts_with("request to ")
            || lower.starts_with("unexpected error contacting")
            || lower.contains(" returned http ")
        {
            continue;
        }
        let hit = &hits[*hit_idx];
        checked.push(AskEvidence {
            interval: [
                format_timestamp(hit.start_seconds),
                format_timestamp(hit.end_seconds),
            ],
            answer,
            speech_evidence: hit.speech_evidence.clone(),
            visual_evidence: hit.visual_evidence.clone(),
            speakers: hit.speakers.clone(),
            identity_link: hit.speaker_to_visible_person.clone(),
            visual_frame_verified: true,
            source: hit.source_path.clone(),
        });
    }
    if checked.is_empty() {
        return Ok(AskResult {
            answer: "Retrieved intervals did not yield a reliable model response; inspect the evidence or replay the source video."
                .to_string(),
            evidence: vec![],
            confidence: Confidence::Low,
            tokens: Some(tokens),
        });
    }
    let answer = checked
        .iter()
        .map(|c| format!("[{}] {}", c.interval[0], c.answer))
        .collect::<Vec<_>>()
        .join("\n");
    let confidence = if checked.iter().any(|c| c.visual_frame_verified) {
        Confidence::Medium
    } else {
        Confidence::Low
    };
    Ok(AskResult { answer, evidence: checked, confidence, tokens: Some(tokens) })
}

fn is_uncertain(answer: &str) -> bool {
    let lower = answer.to_lowercase();
    const PHRASES: &[&str] = &[
        "i cannot",
        "i can't",
        "unable to",
        "no information",
        "not visible",
        "cannot determine",
        "not clear",
        "i don't know",
        "there is no",
        "does not appear",
        "insufficient",
        "unclear",
        "not enough",
        "could not connect",
        "timed out after",
        "returned http ",
        "unexpected error contacting",
        "inference failed",
    ];
    PHRASES.iter().any(|phrase| lower.contains(phrase))
}

/// Ask a direct question about one video by running the query sampling policy.
///
/// Mirrors the legacy video-ask selection: keep up to three non-empty,
/// non-uncertain frame answers, use the longest as the final answer, append
/// observed timestamps when more than one frame contributed, and report `high`
/// confidence when at least two frames agreed.
pub async fn ask_video(
    cfg: RuntimeConfig,
    source: &str,
    question: &str,
    sink: Option<Arc<dyn EventSink>>,
    cancel: CancellationToken,
) -> OvResult<VideoAskResult> {
    let mut cfg = cfg;
    cfg.question = Some(question.to_string());
    let sink = sink.unwrap_or_else(|| Arc::new(NullSink::new(uuid::Uuid::new_v4().to_string())));
    let observed = observe(cfg, source, sink, cancel).await?;
    let mut evidence: Vec<VideoAskEvidence> = Vec::new();
    for entry in observed.timeline.iter().filter(|e| e.modality == "visual") {
        let answer = entry.observation.trim().to_string();
        if answer.len() > 5 && !is_uncertain(&answer) {
            evidence.push(VideoAskEvidence {
                timestamp: entry.timestamp.clone(),
                time_seconds: entry.time_seconds,
                answer,
                confidence: Confidence::Medium,
            });
        }
        if evidence.len() >= 3 {
            break;
        }
    }
    let (answer, confidence) = if evidence.is_empty() {
        (
            format!("Could not find evidence in the video to answer: {question}"),
            Confidence::Low,
        )
    } else {
        let mut best_idx = 0usize;
        let mut best_len = 0usize;
        for (idx, item) in evidence.iter().enumerate() {
            if item.answer.len() > best_len {
                best_len = item.answer.len();
                best_idx = idx;
            }
        }
        let mut final_answer = evidence[best_idx].answer.clone();
        let confidence = if evidence.len() >= 2 {
            Confidence::High
        } else {
            Confidence::Medium
        };
        if evidence.len() > 1 {
            let timestamps: Vec<&str> = evidence.iter().map(|e| e.timestamp.as_str()).collect();
            final_answer.push_str(&format!(" (observed at {})", timestamps.join(", ")));
        }
        (final_answer, confidence)
    };
    Ok(VideoAskResult {
        answer,
        evidence,
        confidence,
        tokens: observed.tokens,
    })
}

fn load_frame_png(path: &std::path::Path) -> OvResult<(Vec<u8>, u32, u32)> {
    let img = image::open(path)
        .map_err(|e| OvError::media_error(format!("Failed to load frame {}: {e}", path.display())))?;
    let rgb = img.to_rgb8();
    let (w, h) = (rgb.width(), rgb.height());
    let png = super::observe::encode_png(rgb.as_raw(), w, h)?;
    Ok((png, w, h))
}
