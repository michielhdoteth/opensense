//! Measured benchmark harness.
//!
//! Every number in a report is measured in the current process on the named
//! fixture. Nothing is estimated or carried over from another machine. The
//! benchmark pipeline uses the raw-evidence backend (no external model), so
//! the report labels inference as not exercised.

use std::path::Path;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use tokio_util::sync::CancellationToken;

use crate::core::capability::probe_capabilities;
use crate::core::config::RuntimeConfig;
use crate::core::error::{OvError, OvResult};
use crate::perception::{PolicyMode, SamplingPolicy};

use super::observe::observe_with_default_sink;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkEnvironment {
    pub openvision_version: String,
    pub os: String,
    pub arch: String,
    pub logical_cores: usize,
    pub available_ram_mb: Option<u64>,
    pub tools: Vec<crate::core::capability::ToolReport>,
    pub gpus: Vec<crate::core::capability::GpuAdapter>,
    pub python_required: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FixtureInfo {
    pub path: String,
    pub size_bytes: u64,
    pub duration_seconds: f64,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub codec: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkMetrics {
    pub repeats: usize,
    pub probe_ms: Vec<f64>,
    pub decode_select_ms: Vec<f64>,
    pub total_ms: Vec<f64>,
    pub median_probe_ms: f64,
    pub median_decode_select_ms: f64,
    pub median_total_ms: f64,
    pub p95_total_ms: f64,
    pub frames_observed: Vec<usize>,
    pub frames_selected: Vec<usize>,
    pub coverage_percent: Vec<f64>,
    pub selected_frames_per_second: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkReport {
    pub schema_version: String,
    pub generated_at: String,
    pub pipeline: String,
    pub mode: String,
    pub fixture: FixtureInfo,
    pub environment: BenchmarkEnvironment,
    pub metrics: BenchmarkMetrics,
    /// Optional measured comparison against the legacy Python CLI.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub legacy_comparison: Option<serde_json::Value>,
    pub notes: Vec<String>,
}

fn median(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mid = values.len() / 2;
    if values.len() % 2 == 0 {
        (values[mid - 1] + values[mid]) / 2.0
    } else {
        values[mid]
    }
}

fn p95(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let idx = (((values.len() as f64) * 0.95).ceil() as usize).saturating_sub(1).min(values.len() - 1);
    values[idx]
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

/// Run the raw-evidence observe pipeline `repeats` times on one fixture and
/// return measured phase timings.
pub async fn benchmark_fixture(
    base_cfg: &RuntimeConfig,
    fixture: &str,
    mode: &str,
    repeats: usize,
) -> OvResult<BenchmarkReport> {
    let repeats = repeats.clamp(1, 50);
    let path = Path::new(fixture);
    if !path.is_file() {
        return Err(OvError::video_not_found(fixture));
    }
    let policy_mode = PolicyMode::parse(mode)?;

    let probe_started = Instant::now();
    let meta = crate::media::probe(
        path,
        &crate::media::ProbeOptions {
            ffprobe_override: base_cfg.media.ffprobe.clone(),
            timeout_ms: 30_000,
            max_dimension: base_cfg.media.max_dimension,
        },
    )
    .await?;
    let single_probe_ms = probe_started.elapsed().as_secs_f64() * 1000.0;
    let _ = meta;

    let size_bytes = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);

    let mut probe_ms = Vec::new();
    let mut decode_select_ms = Vec::new();
    let mut total_ms = Vec::new();
    let mut frames_observed = Vec::new();
    let mut frames_selected = Vec::new();
    let mut coverage_percent = Vec::new();
    let mut total_selected = 0usize;

    for _ in 0..repeats {
        let mut cfg = base_cfg.clone();
        cfg.sampling = SamplingPolicy::defaults(policy_mode);
        cfg.provider = "raw".to_string();
        cfg.raw_frames = true;
        cfg.cache = false;
        cfg.force = true;
        cfg.memory = false;
        cfg.transcribe = false;
        cfg.artifacts_dir = Some(
            base_cfg
                .cache_dir
                .join("benchmark")
                .join(format!("run-{}", uuid::Uuid::new_v4())),
        );
        let result = observe_with_default_sink(cfg, fixture, CancellationToken::new()).await?;
        let timings = result.timings.clone().unwrap_or(serde_json::Value::Null);
        let p = timings.get("probe_ms").and_then(|v| v.as_f64()).unwrap_or(single_probe_ms);
        let d = timings.get("decode_select_ms").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let t = timings.get("total_ms").and_then(|v| v.as_f64()).unwrap_or(0.0);
        probe_ms.push(round2(p));
        decode_select_ms.push(round2(d));
        total_ms.push(round2(t));
        let cov = result.sampling.clone().unwrap_or_default();
        frames_observed.push(cov.frames_decoded.unwrap_or(0));
        frames_selected.push(cov.frames);
        coverage_percent.push(cov.coverage_percent);
        total_selected += cov.frames;
    }

    let mut total_sorted = total_ms.clone();
    let median_total = median(&mut total_sorted);
    let mut probe_sorted = probe_ms.clone();
    let median_probe = median(&mut probe_sorted);
    let mut decode_sorted = decode_select_ms.clone();
    let median_decode = median(&mut decode_sorted);
    let p95_total = p95(&mut total_sorted);
    let total_seconds: f64 = total_ms.iter().sum::<f64>() / 1000.0;
    let throughput = if total_seconds > 0.0 {
        total_selected as f64 / total_seconds
    } else {
        0.0
    };

    let caps = probe_capabilities(
        base_cfg.media.ffmpeg.as_deref(),
        base_cfg.media.ffprobe.as_deref(),
        if base_cfg.device.trim().is_empty() { "auto" } else { &base_cfg.device },
    );

    Ok(BenchmarkReport {
        schema_version: crate::core::events::SCHEMA_VERSION.to_string(),
        generated_at: chrono::Utc::now().to_rfc3339(),
        pipeline: "observe (raw-frames evidence; FFmpeg CPU decode; no VLM/STT calls)".to_string(),
        mode: policy_mode.as_str().to_string(),
        fixture: FixtureInfo {
            path: crate::memory::fingerprint::normalize_path(fixture).to_string_lossy().to_string(),
            size_bytes,
            duration_seconds: meta.duration_seconds,
            width: meta.width,
            height: meta.height,
            fps: meta.fps,
            codec: meta.codec,
        },
        environment: BenchmarkEnvironment {
            openvision_version: crate::VERSION.to_string(),
            os: caps.hardware.os,
            arch: caps.hardware.arch,
            logical_cores: caps.hardware.logical_cores,
            available_ram_mb: caps.hardware.available_ram_mb,
            tools: caps.tools,
            gpus: caps.hardware.gpus,
            python_required: caps.python_required,
        },
        metrics: BenchmarkMetrics {
            repeats,
            probe_ms,
            decode_select_ms,
            total_ms,
            median_probe_ms: round2(median_probe),
            median_decode_select_ms: round2(median_decode),
            median_total_ms: round2(median_total),
            p95_total_ms: round2(p95_total),
            frames_observed,
            frames_selected,
            coverage_percent,
            selected_frames_per_second: round2(throughput),
        },
        legacy_comparison: None,
        notes: vec![
            "All timings are wall-clock milliseconds measured in this process on the named fixture.".into(),
            "The benchmark path uses the raw-evidence backend, so model inference and transcription latency are not measured here.".into(),
            "GPU acceleration was not validated; decode ran on CPU via FFmpeg.".into(),
        ],
    })
}
