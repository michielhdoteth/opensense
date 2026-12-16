//! Wire-compatible data types.
//!
//! Field names mirror the legacy Python Pydantic models (see `openvision/models.py`)
//! so existing JSON consumers keep working. New fields are additive and default
//! when absent.

use serde::{Deserialize, Serialize};

/// Stable schema identifier for new event/result payloads.
pub const SCHEMA_VERSION: &str = "2.0";

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Confidence {
    Low,
    Medium,
    High,
}

impl Default for Confidence {
    fn default() -> Self {
        Confidence::Low
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct TokenUsage {
    #[serde(default)]
    pub prompt_tokens: u64,
    #[serde(default)]
    pub completion_tokens: u64,
    #[serde(default)]
    pub reasoning_tokens: u64,
    #[serde(default)]
    pub total_tokens: u64,
}

impl TokenUsage {
    pub fn add(&mut self, other: &TokenUsage) {
        self.prompt_tokens += other.prompt_tokens;
        self.completion_tokens += other.completion_tokens;
        self.reasoning_tokens += other.reasoning_tokens;
        self.total_tokens += other.total_tokens;
    }
}

/// Media metadata. Superset of legacy `ProbeResult`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ProbeResult {
    pub duration_seconds: f64,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub codec: String,
    pub frame_count: u64,
    pub estimated_processing_cost: String,
    #[serde(default = "unknown")]
    pub vfr_mode: String,
    #[serde(default = "unknown")]
    pub color_range: String,
    #[serde(default)]
    pub has_audio: bool,
    #[serde(default = "default_true")]
    pub has_video: bool,
    #[serde(default = "unknown")]
    pub pixel_format: String,
    #[serde(default)]
    pub bit_rate: u64,
    // --- additive v2 extensions ---
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vfr_variable_frames: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vfr_constant_frames: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vfr_ratio: Option<f64>,
    /// Rotation metadata in degrees (0, 90, 180, 270).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rotation: Option<i32>,
    /// Container start time in seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start_time: Option<f64>,
    /// Display dimensions after rotation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display_width: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display_height: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time_base: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_codec: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_sample_rate: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_channels: Option<u32>,
}

fn unknown() -> String {
    "unknown".to_string()
}
fn default_true() -> bool {
    true
}

impl Default for ProbeResult {
    fn default() -> Self {
        ProbeResult {
            duration_seconds: 0.0,
            width: 0,
            height: 0,
            fps: 0.0,
            codec: "unknown".to_string(),
            frame_count: 0,
            estimated_processing_cost: "low".to_string(),
            vfr_mode: "unknown".to_string(),
            color_range: "unknown".to_string(),
            has_audio: false,
            has_video: true,
            pixel_format: "unknown".to_string(),
            bit_rate: 0,
            vfr_variable_frames: None,
            vfr_constant_frames: None,
            vfr_ratio: None,
            rotation: None,
            start_time: None,
            display_width: None,
            display_height: None,
            time_base: None,
            audio_codec: None,
            audio_sample_rate: None,
            audio_channels: None,
        }
    }
}

impl ProbeResult {
    /// Legacy-compatible processing cost estimate.
    pub fn estimate_cost(duration: f64, width: u32, height: u32, mode: &str) -> &'static str {
        let limit = match mode {
            "fast" => 120.0,
            "detailed" | "deep" => 30.0,
            _ => 60.0,
        };
        let resolution = (width as f64) * (height as f64);
        if duration <= limit && resolution <= 1280.0 * 720.0 {
            "low"
        } else if duration <= limit * 3.0 {
            "medium"
        } else {
            "high"
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TimelineEntry {
    pub time_seconds: f64,
    pub timestamp: String,
    pub observation: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker: Option<String>,
    #[serde(default = "default_modality")]
    pub modality: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub boxes: Vec<serde_json::Value>,
    // --- additive v2 extensions ---
    /// Monotonic sequence identifier assigned to the producing worker/item.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seq: Option<u64>,
    /// `evidence`, `interpretation`, or `transcript`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evidence_kind: Option<String>,
    /// Provisional observations may be corrected by a later final entry.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provisional: Option<bool>,
}

fn default_modality() -> String {
    "visual".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RawFrame {
    pub index: u64,
    pub timestamp: f64,
    pub path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base64: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AudioSegment {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker: Option<String>,
}

/// Legacy-compatible sampling coverage summary.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct SamplingCoverage {
    pub frames: usize,
    pub duration_seconds: f64,
    pub sampled_start_seconds: f64,
    pub sampled_end_seconds: f64,
    pub sampled_span_seconds: f64,
    pub coverage_percent: f64,
    // --- additive v2 extensions ---
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frames_decoded: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frames_dropped: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_gap_seconds: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub achievements: Option<Vec<String>>,
}

impl SamplingCoverage {
    pub fn from_timestamps(timestamps: &[f64], duration: f64) -> Self {
        let mut sorted: Vec<f64> = timestamps.to_vec();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let n = sorted.len();
        let (start, end) = if n == 0 {
            (0.0, 0.0)
        } else {
            (sorted[0], sorted[n - 1])
        };
        let span = (end - start).max(0.0);
        let coverage = if duration > 0.0 {
            (span / duration * 100.0).min(100.0)
        } else {
            0.0
        };
        SamplingCoverage {
            frames: n,
            duration_seconds: duration,
            sampled_start_seconds: round3(start),
            sampled_end_seconds: round3(end),
            sampled_span_seconds: round3(span),
            coverage_percent: (coverage * 10.0).round() / 10.0,
            frames_decoded: None,
            frames_dropped: None,
            max_gap_seconds: None,
            achievements: None,
        }
    }
}

pub fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct StageReport {
    pub status: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calls: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backend: Option<String>,
}

impl StageReport {
    pub fn completed() -> Self {
        StageReport { status: "completed".into(), ..Default::default() }
    }
    pub fn skipped(reason: impl Into<String>) -> Self {
        StageReport { status: "skipped".into(), reason: Some(reason.into()), ..Default::default() }
    }
    pub fn failed(reason: impl Into<String>) -> Self {
        StageReport { status: "failed".into(), reason: Some(reason.into()), ..Default::default() }
    }
    pub fn empty() -> Self {
        StageReport { status: "empty".into(), ..Default::default() }
    }
}

/// Result of an observe run. Superset of legacy `ObserveResult`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ObserveResult {
    pub summary: String,
    pub timeline: Vec<TimelineEntry>,
    pub entities: Vec<String>,
    pub artifacts_dir: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_path: Option<String>,
    pub confidence: Confidence,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokens: Option<TokenUsage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_frames: Option<Vec<RawFrame>>,
    #[serde(default)]
    pub audio_segments: Vec<AudioSegment>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub segmentation: Option<serde_json::Value>,
    #[serde(default)]
    pub stages: std::collections::BTreeMap<String, StageReport>,
    #[serde(default)]
    pub duration_seconds: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sampling: Option<SamplingCoverage>,
    // --- additive v2 extensions ---
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub job_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timings: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached: Option<bool>,
}

/// Result of a single image observation (`openvision observe IMAGE` /
/// `openvision ask IMAGE QUESTION`), matching legacy `ImageResult`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ImageResult {
    pub description: String,
    #[serde(default)]
    pub objects: Vec<String>,
    #[serde(default)]
    pub text_detected: Vec<String>,
    pub confidence: Confidence,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokens: Option<TokenUsage>,
    #[serde(default)]
    pub stages: std::collections::BTreeMap<String, serde_json::Value>,
}

/// Format seconds as legacy `MM:SS` (or `HH:MM:SS` for hours).
pub fn format_timestamp(seconds: f64) -> String {
    let total = if seconds.is_finite() && seconds > 0.0 { seconds.round() as u64 } else { 0 };
    let h = total / 3600;
    let m = (total % 3600) / 60;
    let s = total % 60;
    if h > 0 {
        format!("{h}:{m:02}:{s:02}")
    } else {
        format!("{m:02}:{s:02}")
    }
}

/// Parse legacy timestamp strings: `90`, `1:30`, `0:15:00`.
pub fn parse_time(input: &str) -> Option<f64> {
    let t = input.trim();
    if t.is_empty() {
        return None;
    }
    let parts: Vec<&str> = t.split(':').collect();
    let mut acc = 0.0f64;
    for p in &parts {
        let v: f64 = p.trim().parse().ok()?;
        if v < 0.0 || !v.is_finite() {
            return None;
        }
        acc = acc * 60.0 + v;
    }
    Some(acc)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_legacy_times() {
        assert_eq!(parse_time("45"), Some(45.0));
        assert_eq!(parse_time("1:30"), Some(90.0));
        assert_eq!(parse_time("0:15:00"), Some(900.0));
        assert_eq!(parse_time(""), None);
        assert_eq!(parse_time("abc"), None);
    }

    #[test]
    fn format_legacy_times() {
        assert_eq!(format_timestamp(0.0), "00:00");
        assert_eq!(format_timestamp(61.4), "01:01");
        assert_eq!(format_timestamp(3661.0), "1:01:01");
    }

    #[test]
    fn probe_result_accepts_legacy_payload() {
        let legacy = r#"{
            "duration_seconds": 12.5, "width": 640, "height": 360, "fps": 30.0,
            "codec": "h264", "frame_count": 375, "estimated_processing_cost": "low",
            "vfr_mode": "cfr", "color_range": "tv", "has_audio": true, "has_video": true,
            "pixel_format": "yuv420p", "bit_rate": 1000000
        }"#;
        let p: ProbeResult = serde_json::from_str(legacy).unwrap();
        assert_eq!(p.width, 640);
        assert_eq!(p.vfr_mode, "cfr");
        assert!(p.rotation.is_none());
    }

    #[test]
    fn coverage_matches_legacy_shape() {
        let c = SamplingCoverage::from_timestamps(&[0.0, 5.0, 10.0], 10.0);
        assert_eq!(c.frames, 3);
        assert_eq!(c.coverage_percent, 100.0);
        assert_eq!(c.sampled_end_seconds, 10.0);
    }
}
