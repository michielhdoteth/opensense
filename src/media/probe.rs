//! Single-call metadata probing via `ffprobe`.
//!
//! Replaces the legacy combination of OpenCV property reads plus two separate
//! `ffprobe`/`ffmpeg` subprocess calls with one structured probe. Deep VFR and
//! color analysis remain separate opt-in calls because they require decoding.

use std::path::Path;
use std::time::Duration;

use crate::core::error::{OvError, OvResult};
use crate::core::types::ProbeResult;
use serde_json::Value;

use crate::media::tool::{resolve_tool, run_with_timeout};

#[derive(Debug, Clone)]
pub struct ProbeOptions {
    pub ffprobe_override: Option<String>,
    pub timeout_ms: u64,
    pub max_dimension: u32,
}

impl Default for ProbeOptions {
    fn default() -> Self {
        ProbeOptions { ffprobe_override: None, timeout_ms: 30_000, max_dimension: 16_384 }
    }
}

#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct DeepProbe {
    pub vfr_mode: String,
    pub vfr_variable_frames: u64,
    pub vfr_constant_frames: u64,
    pub vfr_ratio: f64,
    pub color_range: String,
    pub y_low: i32,
    pub y_high: i32,
}

pub async fn probe(path: &Path, opts: &ProbeOptions) -> OvResult<ProbeResult> {
    if !path.exists() {
        return Err(OvError::video_not_found(&path.display().to_string()));
    }
    if !path.is_file() {
        return Err(OvError::media_error(format!("Not a file: {}", path.display())));
    }
    let ffprobe = resolve_tool(opts.ffprobe_override.as_deref(), "ffprobe")?;
    let args: Vec<String> = vec![
        "-v".into(),
        "error".into(),
        "-print_format".into(),
        "json".into(),
        "-show_format".into(),
        "-show_streams".into(),
        path.to_string_lossy().to_string(),
    ];
    let out = run_with_timeout(&ffprobe, &args, Duration::from_millis(opts.timeout_ms)).await?;
    if !out.ok() {
        let tail = out.stderr_tail();
        if tail.to_ascii_lowercase().contains("no such file") {
            return Err(OvError::video_not_found(&path.display().to_string()));
        }
        return Err(OvError::probe_failed(format!("ffprobe failed: {tail}")));
    }
    let value: Value = serde_json::from_str(&out.stdout_str())
        .map_err(|e| OvError::probe_failed(format!("ffprobe returned invalid JSON: {e}")))?;
    parse_probe(&value, opts.max_dimension)
}

pub fn parse_probe(value: &Value, max_dimension: u32) -> OvResult<ProbeResult> {
    let streams = value.get("streams").and_then(|s| s.as_array()).cloned().unwrap_or_default();
    let format = value.get("format").cloned().unwrap_or(Value::Null);

    let video = streams.iter().find(|s| s.get("codec_type").and_then(|v| v.as_str()) == Some("video"));
    let audio = streams.iter().find(|s| s.get("codec_type").and_then(|v| v.as_str()) == Some("audio"));

    let Some(v) = video else {
        // Audio-only (or empty) input. Preserve the legacy shape.
        let has_audio = audio.is_some();
        if !has_audio {
            return Err(OvError::probe_failed("No audio or video streams found"));
        }
        let mut r = ProbeResult {
            has_video: false,
            has_audio: true,
            duration_seconds: duration_of(&format, None),
            ..Default::default()
        };
        if let Some(a) = audio {
            r.audio_codec = s_str(a, "codec_name");
            r.audio_sample_rate = s_str(a, "sample_rate").and_then(|s| s.parse().ok());
            r.audio_channels = a.get("channels").and_then(|c| c.as_u64()).map(|c| c as u32);
        }
        r.estimated_processing_cost = ProbeResult::estimate_cost(r.duration_seconds, r.width, r.height, "balanced").into();
        return Ok(r);
    };

    let width = v.get("width").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
    let height = v.get("height").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
    if max_dimension > 0 && (width > max_dimension || height > max_dimension) {
        return Err(OvError::limit_exceeded(format!(
            "Media dimensions {width}x{height} exceed the configured maximum of {max_dimension}px"
        )));
    }

    let avg_fps = parse_rational(v.get("avg_frame_rate").and_then(|x| x.as_str()));
    let r_fps = parse_rational(v.get("r_frame_rate").and_then(|x| x.as_str()));
    let fps = if avg_fps > 0.0 { avg_fps } else { r_fps };

    let duration = duration_of(&format, Some(v));
    let nb_frames = s_str(v, "nb_frames").and_then(|s| s.parse::<u64>().ok());
    let frame_count = nb_frames.unwrap_or_else(|| {
        if fps > 0.0 && duration > 0.0 {
            (duration * fps).round() as u64
        } else {
            0
        }
    });

    let vfr_mode = if avg_fps > 0.0 && r_fps > 0.0 {
        let denom = avg_fps.max(r_fps);
        if (avg_fps - r_fps).abs() / denom > 0.005 {
            "vfr".to_string()
        } else {
            "cfr".to_string()
        }
    } else {
        "unknown".to_string()
    };

    let rotation = detect_rotation(v);
    let (display_width, display_height) = if rotation == 90 || rotation == 270 {
        (height, width)
    } else {
        (width, height)
    };

    let bit_rate = format
        .get("bit_rate")
        .and_then(|x| x.as_str())
        .and_then(|s| s.parse::<u64>().ok())
        .or_else(|| v.get("bit_rate").and_then(|x| x.as_str()).and_then(|s| s.parse::<u64>().ok()))
        .unwrap_or(0);

    let start_time = format
        .get("start_time")
        .and_then(|x| x.as_str())
        .and_then(|s| s.parse::<f64>().ok())
        .or_else(|| v.get("start_time").and_then(|x| x.as_str()).and_then(|s| s.parse::<f64>().ok()))
        .map(|s| if s.is_finite() { s } else { 0.0 });

    let mut result = ProbeResult {
        duration_seconds: if duration.is_finite() && duration > 0.0 { duration } else { 0.0 },
        width,
        height,
        fps,
        codec: s_str(v, "codec_name").unwrap_or_else(|| "unknown".into()),
        frame_count,
        estimated_processing_cost: String::new(),
        vfr_mode,
        color_range: s_str(v, "color_range").unwrap_or_else(|| "unknown".into()),
        has_audio: audio.is_some(),
        has_video: true,
        pixel_format: s_str(v, "pix_fmt").unwrap_or_else(|| "unknown".into()),
        bit_rate,
        vfr_variable_frames: None,
        vfr_constant_frames: None,
        vfr_ratio: None,
        rotation: if rotation != 0 { Some(rotation) } else { None },
        start_time,
        display_width: Some(display_width),
        display_height: Some(display_height),
        time_base: s_str(v, "time_base"),
        audio_codec: audio.and_then(|a| s_str(a, "codec_name")),
        audio_sample_rate: audio.and_then(|a| s_str(a, "sample_rate")).and_then(|s| s.parse().ok()),
        audio_channels: audio.and_then(|a| a.get("channels").and_then(|c| c.as_u64())).map(|c| c as u32),
    };
    result.estimated_processing_cost =
        ProbeResult::estimate_cost(result.duration_seconds, display_width, display_height, "balanced").into();
    Ok(result)
}

fn duration_of(format: &Value, video: Option<&Value>) -> f64 {
    let from_format = format.get("duration").and_then(|x| x.as_str()).and_then(|s| s.parse::<f64>().ok());
    let from_stream = video
        .and_then(|v| v.get("duration"))
        .and_then(|x| x.as_str())
        .and_then(|s| s.parse::<f64>().ok());
    match (from_format, from_stream) {
        (Some(a), Some(b)) if a > 0.0 && b > 0.0 => a.max(b),
        (Some(a), _) if a > 0.0 => a,
        (_, Some(b)) if b > 0.0 => b,
        _ => 0.0,
    }
}

fn s_str(v: &Value, key: &str) -> Option<String> {
    match v.get(key) {
        Some(Value::String(s)) if !s.is_empty() => Some(s.clone()),
        Some(Value::Number(n)) => Some(n.to_string()),
        _ => None,
    }
}

pub fn parse_rational(raw: Option<&str>) -> f64 {
    let Some(raw) = raw else { return 0.0 };
    let raw = raw.trim();
    if raw.is_empty() || raw == "0/0" {
        return 0.0;
    }
    if let Some((n, d)) = raw.split_once('/') {
        let num: f64 = n.parse().unwrap_or(0.0);
        let den: f64 = d.parse().unwrap_or(0.0);
        if den > 0.0 {
            num / den
        } else {
            0.0
        }
    } else {
        raw.parse::<f64>().unwrap_or(0.0)
    }
}

fn detect_rotation(v: &Value) -> i32 {
    if let Some(sd) = v.get("side_data_list").and_then(|x| x.as_array()) {
        for item in sd {
            if let Some(r) = item.get("rotation").and_then(|x| x.as_f64()) {
                return normalize_rotation(r);
            }
        }
    }
    if let Some(tags) = v.get("tags") {
        if let Some(r) = tags.get("rotate").and_then(|x| x.as_str()).and_then(|s| s.parse::<f64>().ok()) {
            return normalize_rotation(r);
        }
    }
    0
}

fn normalize_rotation(r: f64) -> i32 {
    let rr = ((r.round() as i64) % 360 + 360) % 360;
    // ffprobe reports counter-clockwise rotation; display rotation is clockwise.
    let cw = (360 - rr) % 360;
    match cw {
        90 | 180 | 270 => cw as i32,
        _ => 0,
    }
}

/// Opt-in deep analysis: packet-level VFR classification and color-range detection.
pub async fn deep_probe(path: &Path, opts: &ProbeOptions, ffmpeg: &Path) -> OvResult<DeepProbe> {
    let ffprobe = resolve_tool(opts.ffprobe_override.as_deref(), "ffprobe")?;
    let mut result = DeepProbe { vfr_mode: "unknown".into(), color_range: "unknown".into(), y_low: 0, y_high: 255, ..Default::default() };

    let args: Vec<String> = vec![
        "-v".into(),
        "error".into(),
        "-select_streams".into(),
        "v:0".into(),
        "-show_entries".into(),
        "packet=pts_time".into(),
        "-of".into(),
        "csv=p=0".into(),
        path.to_string_lossy().to_string(),
    ];
    if let Ok(out) = run_with_timeout(&ffprobe, &args, Duration::from_millis(opts.timeout_ms.max(10_000))).await {
        if out.ok() {
            let mut pts: Vec<f64> = Vec::new();
            for line in out.stdout_str().lines() {
                let first = line.split(',').next().unwrap_or("").trim();
                if let Ok(t) = first.parse::<f64>() {
                    if t.is_finite() {
                        pts.push(t);
                    }
                }
            }
            if pts.len() >= 3 {
                let mut diffs: Vec<f64> = pts.windows(2).map(|w| w[1] - w[0]).filter(|d| *d > 0.0).collect();
                if !diffs.is_empty() {
                    diffs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                    let median = diffs[diffs.len() / 2];
                    let tol = (median * 0.02).max(0.0005);
                    let total = diffs.len() as u64;
                    let variable = diffs.iter().filter(|d| (**d - median).abs() > tol).count() as u64;
                    let constant = total - variable;
                    result.vfr_variable_frames = variable;
                    result.vfr_constant_frames = constant;
                    result.vfr_ratio = if total > 0 { (variable as f64 / total as f64 * 1000.0).round() / 1000.0 } else { 0.0 };
                    result.vfr_mode = if result.vfr_ratio > 0.02 { "vfr".into() } else { "cfr".into() };
                }
            }
        }
    }

    // Color range via ffmpeg's colordetect filter (best-effort, bounded).
    let args: Vec<String> = vec![
        "-hide_banner".into(),
        "-nostats".into(),
        "-i".into(),
        path.to_string_lossy().to_string(),
        "-vf".into(),
        "colordetect".into(),
        "-f".into(),
        "null".into(),
        "-".into(),
    ];
    if let Ok(out) = run_with_timeout(ffmpeg, &args, Duration::from_millis(opts.timeout_ms.max(60_000))).await {
        for line in out.stderr_str().lines() {
            if line.contains("colordetect") {
                if let Some((lo, hi)) = parse_colordetect(line) {
                    result.y_low = lo;
                    result.y_high = hi;
                    result.color_range = if hi < 250 { "limited".into() } else { "full".into() };
                }
            }
        }
    }

    Ok(result)
}

fn parse_colordetect(line: &str) -> Option<(i32, i32)> {
    let idx = line.find("Y:")?;
    let rest = &line[idx + 2..];
    let (left, right) = rest.split_once("->")?;
    let low = left.trim().split_whitespace().next()?.parse::<i32>().ok()?;
    let high = right.trim().split_whitespace().next()?.parse::<i32>().ok()?;
    Some((low, high))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_rationals() {
        assert!((parse_rational(Some("30000/1001")) - 29.97).abs() < 0.01);
        assert_eq!(parse_rational(Some("0/0")), 0.0);
        assert_eq!(parse_rational(None), 0.0);
    }

    #[test]
    fn parses_ffprobe_payload_with_rotation() {
        let payload: Value = serde_json::from_str(
            r#"{
              "streams": [
                {"codec_type":"video","codec_name":"h264","width":1920,"height":1080,"pix_fmt":"yuv420p",
                 "color_range":"tv","r_frame_rate":"30/1","avg_frame_rate":"30/1","nb_frames":"300",
                 "time_base":"1/15360","side_data_list":[{"rotation":-90}]},
                {"codec_type":"audio","codec_name":"aac","sample_rate":"48000","channels":2}
              ],
              "format": {"duration":"10.0","bit_rate":"2000000","start_time":"0.5"}
            }"#,
        )
        .unwrap();
        let p = parse_probe(&payload, 16_384).unwrap();
        assert_eq!(p.width, 1920);
        assert_eq!(p.display_width, Some(1080));
        assert_eq!(p.display_height, Some(1920));
        assert_eq!(p.rotation, Some(90));
        assert_eq!(p.fps, 30.0);
        assert_eq!(p.frame_count, 300);
        assert!(p.has_audio);
        assert_eq!(p.vfr_mode, "cfr");
        assert_eq!(p.start_time, Some(0.5));
        // 1920x1080 exceeds 1280x720, so a 10s clip is "medium" per legacy estimate_processing_cost.
        assert_eq!(p.estimated_processing_cost, "medium");
    }

    #[test]
    fn rejects_oversized_dimensions() {
        let payload: Value = serde_json::from_str(
            r#"{"streams":[{"codec_type":"video","width":30000,"height":30000,"avg_frame_rate":"30/1","r_frame_rate":"30/1"}],
                "format":{"duration":"1.0"}}"#,
        )
        .unwrap();
        let err = parse_probe(&payload, 16_384).unwrap_err();
        assert_eq!(err.code, "LIMIT_EXCEEDED");
    }

    #[test]
    fn audio_only_preserves_shape() {
        let payload: Value = serde_json::from_str(
            r#"{"streams":[{"codec_type":"audio","codec_name":"aac","sample_rate":"44100","channels":2}],
                "format":{"duration":"5.0"}}"#,
        )
        .unwrap();
        let p = parse_probe(&payload, 16_384).unwrap();
        assert!(!p.has_video);
        assert!(p.has_audio);
        assert_eq!(p.duration_seconds, 5.0);
    }
}
