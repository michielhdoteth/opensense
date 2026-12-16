//! Audio extraction for speech recognition.

use std::path::Path;
use std::time::Duration;

use crate::core::error::{OvError, OvResult};

use crate::media::tool::{resolve_tool, run_with_timeout};

#[derive(Debug, Clone)]
pub struct AudioOptions {
    pub ffmpeg_override: Option<String>,
    pub sample_rate: u32,
    pub channels: u16,
    pub timeout_ms: u64,
    pub max_duration_seconds: Option<f64>,
}

impl Default for AudioOptions {
    fn default() -> Self {
        AudioOptions { ffmpeg_override: None, sample_rate: 16_000, channels: 1, timeout_ms: 120_000, max_duration_seconds: None }
    }
}

/// Decode the first audio track to mono 16-bit PCM WAV bytes.
pub async fn extract_audio_wav(path: &Path, opts: &AudioOptions) -> OvResult<Vec<u8>> {
    let ffmpeg = resolve_tool(opts.ffmpeg_override.as_deref(), "ffmpeg")?;
    let mut args: Vec<String> = vec![
        "-hide_banner".into(),
        "-loglevel".into(),
        "error".into(),
        "-nostats".into(),
        "-i".into(),
        path.to_string_lossy().to_string(),
        "-vn".into(),
        "-sn".into(),
        "-dn".into(),
    ];
    if let Some(max_d) = opts.max_duration_seconds {
        args.push("-t".into());
        args.push(format!("{max_d:.3}"));
    }
    args.extend([
        "-ac".into(),
        opts.channels.to_string(),
        "-ar".into(),
        opts.sample_rate.to_string(),
        "-c:a".into(),
        "pcm_s16le".into(),
        "-f".into(),
        "wav".into(),
        "pipe:1".into(),
    ]);
    let out = run_with_timeout(&ffmpeg, &args, Duration::from_millis(opts.timeout_ms.max(5_000))).await?;
    if !out.ok() || out.stdout.len() <= 44 {
        return Err(OvError::decode_failed(format!("Audio extraction failed: {}", out.stderr_tail())));
    }
    Ok(out.stdout)
}
