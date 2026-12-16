//! Sequential decoding and selective frame extraction over FFmpeg pipes.
//!
//! Frames stream one at a time through a bounded channel; raw RGB bytes only
//! live for the frame currently held by the consumer (plus whatever the caller
//! explicitly retains). Presentation timestamps are read from FFmpeg's
//! `showinfo` filter, so variable frame rate sources keep their original PTS
//! instead of being reconstructed from an assumed FPS.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::core::error::{OvError, OvResult};
use tokio::io::{AsyncBufReadExt, AsyncReadExt};
use tokio::process::Command;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::media::tool::{configure_command, resolve_tool, run_with_timeout};

#[derive(Debug, Clone)]
pub struct DecodeOptions {
    /// Output sampling rate. `None` keeps the native frame rate.
    pub fps: Option<f64>,
    /// Exact output dimensions (already rotation-aware and even).
    pub width: u32,
    pub height: u32,
    pub start: Option<f64>,
    pub end: Option<f64>,
    pub max_frames: Option<usize>,
    /// Abort if FFmpeg produces no output for this long.
    pub stall_timeout_ms: u64,
    pub ffmpeg_override: Option<String>,
}

impl Default for DecodeOptions {
    fn default() -> Self {
        DecodeOptions {
            fps: None,
            width: 640,
            height: 360,
            start: None,
            end: None,
            max_frames: None,
            stall_timeout_ms: 120_000,
            ffmpeg_override: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct DecodedFrame {
    /// Sequential index in the decoded (sampled) stream.
    pub index: u64,
    /// Presentation timestamp in seconds on the source timeline.
    pub pts_seconds: f64,
    pub width: u32,
    pub height: u32,
    /// Tightly packed RGB24 pixels (width * height * 3 bytes).
    pub rgb: Vec<u8>,
}

pub fn frame_bytes(width: u32, height: u32) -> usize {
    (width as usize) * (height as usize) * 3
}

/// Compute even, aspect-preserving output dimensions constrained to `max_resolution`,
/// accounting for display rotation.
pub fn target_dimensions(probe: &crate::core::ProbeResult, max_resolution: u32) -> (u32, u32) {
    let (dw, dh) = match (probe.display_width, probe.display_height) {
        (Some(w), Some(h)) if w > 0 && h > 0 => (w, h),
        _ => (probe.width.max(1), probe.height.max(1)),
    };
    let max_side = max_resolution.max(16) as f64;
    let longest = dw.max(dh) as f64;
    let scale = if longest > max_side { max_side / longest } else { 1.0 };
    let mut w = ((dw as f64 * scale).round() as u32).max(2);
    let mut h = ((dh as f64 * scale).round() as u32).max(2);
    // yuv420p requires even dimensions; round to even without dropping below 2.
    if w % 2 != 0 {
        w += 1;
    }
    if h % 2 != 0 {
        h += 1;
    }
    (w, h)
}

fn build_filter_chain(opts: &DecodeOptions) -> String {
    let mut parts: Vec<String> = Vec::new();
    if opts.start.is_some() || opts.end.is_some() {
        let mut trim = String::from("trim");
        if let Some(s) = opts.start {
            trim.push_str(&format!("=start={s:.6}"));
        }
        if let Some(e) = opts.end {
            if opts.start.is_some() {
                trim.push_str(&format!(":end={e:.6}"));
            } else {
                trim.push_str(&format!("=end={e:.6}"));
            }
        }
        parts.push(trim);
    }
    if let Some(fps) = opts.fps {
        parts.push(format!("fps={fps:.6}"));
    }
    parts.push("showinfo".to_string());
    parts.push(format!("scale={}:{}:flags=area", opts.width, opts.height));
    parts.join(",")
}

fn build_decode_args(path: &Path, opts: &DecodeOptions) -> Vec<String> {
    vec![
        "-hide_banner".into(),
        "-loglevel".into(),
        "info".into(),
        "-nostats".into(),
        "-i".into(),
        path.to_string_lossy().to_string(),
        "-an".into(),
        "-sn".into(),
        "-dn".into(),
        "-vf".into(),
        build_filter_chain(opts),
        "-fps_mode".into(),
        "passthrough".into(),
        "-f".into(),
        "rawvideo".into(),
        "-pix_fmt".into(),
        "rgb24".into(),
        "pipe:1".into(),
    ]
}

/// Parse `pts_time:<float>` from a `showinfo` stderr line.
pub fn parse_showinfo_pts(line: &str) -> Option<f64> {
    let idx = line.find("pts_time:")?;
    let rest = &line[idx + "pts_time:".len()..];
    let token = rest.split_whitespace().next()?;
    let v: f64 = token.parse().ok()?;
    if v.is_finite() {
        Some(v)
    } else {
        None
    }
}

/// Start a sequential decode. Returns a bounded receiver; dropping it cancels
/// the child process.
pub fn decode_sequential(
    path: PathBuf,
    opts: DecodeOptions,
    cancel: CancellationToken,
) -> mpsc::Receiver<OvResult<DecodedFrame>> {
    let (tx, rx) = mpsc::channel::<OvResult<DecodedFrame>>(4);
    tokio::spawn(async move {
        if let Err(e) = run_decode(path, opts, cancel, tx.clone()).await {
            let _ = tx.send(Err(e)).await;
        }
    });
    rx
}

async fn run_decode(
    path: PathBuf,
    opts: DecodeOptions,
    cancel: CancellationToken,
    tx: mpsc::Sender<OvResult<DecodedFrame>>,
) -> OvResult<()> {
    let ffmpeg = resolve_tool(opts.ffmpeg_override.as_deref(), "ffmpeg")?;
    if !path.exists() {
        return Err(OvError::video_not_found(&path.display().to_string()));
    }
    let args = build_decode_args(&path, &opts);
    let mut cmd = Command::new(&ffmpeg);
    cmd.args(&args);
    configure_command(&mut cmd);
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = cmd.spawn().map_err(|e| OvError::io(format!("Failed to start ffmpeg: {e}")))?;

    let stdout = child.stdout.take().ok_or_else(|| OvError::decode_failed("ffmpeg stdout unavailable"))?;
    let stderr = child.stderr.take().ok_or_else(|| OvError::decode_failed("ffmpeg stderr unavailable"))?;

    let (pts_tx, mut pts_rx) = mpsc::channel::<f64>(16);
    let stderr_tail: Arc<Mutex<VecDeque<String>>> = Arc::new(Mutex::new(VecDeque::new()));
    let tail_for_task = stderr_tail.clone();
    let stderr_task = tokio::spawn(async move {
        let mut lines = tokio::io::BufReader::new(stderr).lines();
        while let Ok(Some(line)) = lines.next_line().await {
            if let Some(pts) = parse_showinfo_pts(&line) {
                if pts_tx.send(pts).await.is_err() {
                    break;
                }
            }
            if !line.trim().is_empty() {
                if let Ok(mut tail) = tail_for_task.lock() {
                    if tail.len() >= 8 {
                        tail.pop_front();
                    }
                    tail.push_back(line);
                }
            }
        }
    });

    let size = frame_bytes(opts.width, opts.height);
    let mut buf = vec![0u8; size];
    let mut reader = tokio::io::BufReader::with_capacity(size.max(64 * 1024), stdout);
    let mut index: u64 = 0;
    let stall = Duration::from_millis(opts.stall_timeout_ms.max(1000));
    let mut failure: Option<OvError> = None;

    loop {
        if let Some(max) = opts.max_frames {
            if index as usize >= max {
                break;
            }
        }
        let read_res = tokio::select! {
            _ = cancel.cancelled() => { failure = Some(OvError::cancelled()); break; }
            r = tokio::time::timeout(stall, reader.read_exact(&mut buf)) => r,
        };
        match read_res {
            Err(_) => {
                failure = Some(OvError::decode_failed(format!(
                    "ffmpeg produced no output for {}s",
                    stall.as_secs()
                )));
                break;
            }
            Ok(Err(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Ok(Err(e)) => {
                failure = Some(OvError::decode_failed(format!("ffmpeg stream read failed: {e}")));
                break;
            }
            Ok(Ok(_)) => {}
        }

        let pts = tokio::select! {
            _ = cancel.cancelled() => { failure = Some(OvError::cancelled()); break; }
            p = pts_rx.recv() => p,
        };
        let Some(pts_seconds) = pts else {
            failure = Some(OvError::decode_failed("ffmpeg showinfo stream ended unexpectedly"));
            break;
        };

        let frame = DecodedFrame {
            index,
            pts_seconds,
            width: opts.width,
            height: opts.height,
            rgb: buf.clone(),
        };
        index += 1;
        let send_res = tokio::select! {
            _ = cancel.cancelled() => { failure = Some(OvError::cancelled()); break; }
            r = tx.send(Ok(frame)) => r,
        };
        if send_res.is_err() {
            // Consumer dropped the stream.
            break;
        }
    }

    // Reap the child, killing it if it is still running.
    match tokio::time::timeout(Duration::from_secs(5), child.wait()).await {
        Ok(_) => {}
        Err(_) => {
            let _ = child.kill().await;
            let _ = child.wait().await;
        }
    }
    if failure.is_some() {
        let _ = child.kill().await;
    }
    stderr_task.abort();

    if let Some(err) = failure {
        if err.code != "CANCELLED" {
            let tail = stderr_tail
                .lock()
                .map(|t| t.iter().cloned().collect::<Vec<_>>().join(" | "))
                .unwrap_or_default();
            return Err(OvError::decode_failed(format!("{} ({tail})", err.message)));
        }
        return Err(err);
    }
    if index == 0 {
        let tail = stderr_tail
            .lock()
            .map(|t| t.iter().cloned().collect::<Vec<_>>().join(" | "))
            .unwrap_or_default();
        return Err(OvError::decode_failed(format!("ffmpeg produced no frames: {tail}")));
    }
    Ok(())
}

/// Extract a single frame near `timestamp` using an input seek. Cheaper than
/// decoding from the start for isolated forced timestamps.
pub async fn extract_frame_at(
    path: &Path,
    ffmpeg_override: Option<&str>,
    timestamp: f64,
    width: u32,
    height: u32,
    timeout_ms: u64,
) -> OvResult<Option<DecodedFrame>> {
    let ffmpeg = resolve_tool(ffmpeg_override, "ffmpeg")?;
    let args = vec![
        "-hide_banner".to_string(),
        "-loglevel".into(),
        "error".into(),
        "-nostats".into(),
        "-ss".into(),
        format!("{:.6}", timestamp.max(0.0)),
        "-i".into(),
        path.to_string_lossy().to_string(),
        "-an".into(),
        "-sn".into(),
        "-dn".into(),
        "-frames:v".into(),
        "1".into(),
        "-vf".into(),
        format!("scale={width}:{height}:flags=area"),
        "-f".into(),
        "rawvideo".into(),
        "-pix_fmt".into(),
        "rgb24".into(),
        "pipe:1".into(),
    ];
    let out = run_with_timeout(&ffmpeg, &args, Duration::from_millis(timeout_ms.max(5_000))).await?;
    let expected = frame_bytes(width, height);
    if out.ok() && out.stdout.len() >= expected {
        let mut rgb = out.stdout;
        rgb.truncate(expected);
        Ok(Some(DecodedFrame { index: 0, pts_seconds: timestamp, width, height, rgb }))
    } else {
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filter_chain_includes_trim_fps_showinfo_scale() {
        let opts = DecodeOptions { fps: Some(2.0), width: 320, height: 180, start: Some(1.5), end: Some(9.0), ..Default::default() };
        let chain = build_filter_chain(&opts);
        assert!(chain.starts_with("trim=start=1.500000:end=9.000000"));
        assert!(chain.contains("fps=2.000000"));
        assert!(chain.contains("showinfo"));
        assert!(chain.ends_with("scale=320:180:flags=area"));
    }

    #[test]
    fn parses_showinfo_lines() {
        let line = "[Parsed_showinfo_2 @ 000001D0] n:   3 pts:    1024 pts_time:0.0333333 duration: 512 duration_time:0.0333333 fmt:rgb24";
        assert_eq!(parse_showinfo_pts(line), Some(0.0333333));
        assert_eq!(parse_showinfo_pts("n: 1 pts: NOPTS pts_time:NOPTS"), None);
        assert_eq!(parse_showinfo_pts("random"), None);
    }

    #[test]
    fn target_dimensions_respect_rotation_and_budget() {
        let mut p = crate::core::ProbeResult { width: 1920, height: 1080, display_width: Some(1080), display_height: Some(1920), ..Default::default() };
        assert_eq!(target_dimensions(&p, 768), (432, 768));
        p.display_width = Some(1920);
        p.display_height = Some(1080);
        assert_eq!(target_dimensions(&p, 768), (768, 432));
        let p_small = crate::core::ProbeResult { width: 321, height: 181, display_width: Some(321), display_height: Some(181), ..Default::default() };
        let (w, h) = target_dimensions(&p_small, 768);
        assert_eq!(w % 2, 0);
        assert_eq!(h % 2, 0);
    }
}
