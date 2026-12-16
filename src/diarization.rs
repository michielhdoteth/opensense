//! Native speaker diarization through sherpa-onnx.
//!
//! Segments a recording into speaker turns using a pyannote segmentation
//! model, a speaker embedding model and clustering. Audio is decoded with the
//! existing FFmpeg adapter at the diarizer's expected sample rate, so no
//! Python is involved.

use std::path::{Path, PathBuf};

use serde::Serialize;
use sherpa_onnx::{
    FastClusteringConfig, OfflineSpeakerDiarization, OfflineSpeakerDiarizationConfig,
};

use crate::core::config::openvision_home;
use crate::core::error::{OvError, OvResult};
use crate::media::audio::{extract_audio_wav, AudioOptions};

#[derive(Debug, Clone, Serialize)]
pub struct DiarizationSegment {
    pub start: f64,
    pub end: f64,
    pub speaker: i32,
    /// Clustering confidence when the backend computes one; sherpa-onnx
    /// reports a negative sentinel otherwise.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct DiarizationResult {
    pub num_speakers: usize,
    pub segments: Vec<DiarizationSegment>,
}

#[derive(Debug, Clone)]
pub struct DiarizationOptions {
    pub segmentation_model: PathBuf,
    pub embedding_model: PathBuf,
    pub num_threads: i32,
    /// -1 = estimate automatically.
    pub num_speakers: i32,
    pub threshold: f32,
}

/// Conventional local model directory under the OpenVision home.
pub fn default_models_dir() -> PathBuf {
    openvision_home().join("models").join("diarization")
}

/// Default segmentation and embedding model paths, overridable with
/// `OPENVISION_DIARIZATION_SEGMENTATION_MODEL` / `..._EMBEDDING_MODEL`.
pub fn resolve_default_models() -> (PathBuf, PathBuf) {
    let dir = default_models_dir();
    let read = |key: &str| {
        std::env::var(key)
            .ok()
            .filter(|v| !v.trim().is_empty())
            .map(PathBuf::from)
    };
    let segmentation = read("OPENVISION_DIARIZATION_SEGMENTATION_MODEL").unwrap_or_else(|| {
        dir.join("sherpa-onnx-pyannote-segmentation-3-0")
            .join("model.onnx")
    });
    let embedding = read("OPENVISION_DIARIZATION_EMBEDDING_MODEL")
        .unwrap_or_else(|| dir.join("nemo_en_titanet_small.onnx"));
    (segmentation, embedding)
}

/// Copy speaker labels onto transcript segments by maximum time overlap.
pub fn assign_speakers(
    segments: &mut [crate::core::types::AudioSegment],
    diarization: &[DiarizationSegment],
) {
    for segment in segments.iter_mut() {
        let Some(start) = segment.start else { continue };
        let end = segment.end.unwrap_or(start);
        let best = diarization
            .iter()
            .filter_map(|turn| {
                let overlap = end.min(turn.end) - start.max(turn.start);
                (overlap > 0.0).then_some((overlap, turn.speaker))
            })
            .max_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        if let Some((_, speaker)) = best {
            segment.speaker = Some(format!("speaker_{speaker}"));
        }
    }
}

fn create_diarizer(opts: &DiarizationOptions) -> OvResult<OfflineSpeakerDiarization> {
    for (label, path) in [
        ("segmentation", &opts.segmentation_model),
        ("embedding", &opts.embedding_model),
    ] {
        if !path.is_file() {
            return Err(OvError::config(format!(
                "Diarization {label} model not found: {}",
                path.display()
            )));
        }
    }
    let mut config = OfflineSpeakerDiarizationConfig::default();
    config.segmentation.pyannote.model =
        Some(opts.segmentation_model.to_string_lossy().to_string());
    config.segmentation.num_threads = opts.num_threads.max(1);
    config.embedding.model = Some(opts.embedding_model.to_string_lossy().to_string());
    config.embedding.num_threads = opts.num_threads.max(1);
    config.clustering = FastClusteringConfig {
        num_clusters: opts.num_speakers,
        threshold: opts.threshold,
        compute_confidence: true,
    };
    OfflineSpeakerDiarization::create(&config).ok_or_else(|| {
        OvError::backend_unavailable(
            "Could not create the sherpa-onnx diarizer; check the segmentation and embedding model files",
        )
    })
}

/// Parse a mono 16-bit PCM WAV produced by FFmpeg into normalized samples.
pub fn wav_to_f32(wav: &[u8]) -> OvResult<Vec<f32>> {
    if wav.len() < 12 || &wav[0..4] != b"RIFF" || &wav[8..12] != b"WAVE" {
        return Err(OvError::media_error("Audio output is not a RIFF/WAVE stream"));
    }
    let mut offset = 12usize;
    while offset + 8 <= wav.len() {
        let id = &wav[offset..offset + 4];
        let size = u32::from_le_bytes([
            wav[offset + 4],
            wav[offset + 5],
            wav[offset + 6],
            wav[offset + 7],
        ]) as usize;
        let body = offset + 8;
        if id == b"data" {
            let end = (body + size).min(wav.len());
            return Ok(wav[body..end]
                .chunks_exact(2)
                .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0)
                .collect());
        }
        offset = body + size + (size % 2);
    }
    Err(OvError::media_error("WAV stream has no data chunk"))
}

/// Diarize a media file (video or audio).
pub async fn diarize_media(
    path: &Path,
    opts: &DiarizationOptions,
    ffmpeg_override: Option<&str>,
) -> OvResult<DiarizationResult> {
    if !path.is_file() {
        return Err(OvError::video_not_found(&path.to_string_lossy()));
    }
    let diarizer = create_diarizer(opts)?;
    let sample_rate = diarizer.sample_rate().max(1) as u32;
    let wav = extract_audio_wav(
        path,
        &AudioOptions {
            ffmpeg_override: ffmpeg_override.map(str::to_string),
            sample_rate,
            channels: 1,
            timeout_ms: 300_000,
            max_duration_seconds: None,
        },
    )
    .await?;
    let samples = wav_to_f32(&wav)?;
    let result = diarizer
        .process(&samples)
        .ok_or_else(|| OvError::backend_error("sherpa-onnx diarization failed"))?;
    let num_speakers = result.num_speakers().max(0) as usize;
    let segments = result
        .sort_by_start_time()
        .into_iter()
        .map(|segment| DiarizationSegment {
            start: segment.start as f64,
            end: segment.end as f64,
            speaker: segment.speaker,
            confidence: (segment.confidence > 0.0).then_some(segment.confidence),
        })
        .collect();
    Ok(DiarizationResult { num_speakers, segments })
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn parses_pcm_wav_samples() {
        let samples: [i16; 4] = [0, 16384, -32768, 32767];
        let mut wav = Vec::new();
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36u32 + 8).to_le_bytes());
        wav.extend_from_slice(b"WAVE");
        wav.extend_from_slice(b"fmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&[0u8; 16]);
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&(8u32).to_le_bytes());
        for sample in samples {
            wav.extend_from_slice(&sample.to_le_bytes());
        }
        let parsed = wav_to_f32(&wav).unwrap();
        assert_eq!(parsed.len(), 4);
        assert!((parsed[1] - 0.5).abs() < 1e-6);
        assert!((parsed[2] + 1.0).abs() < 1e-6);
        assert!(wav_to_f32(b"not a wav").is_err());
    }

    #[test]
    fn assigns_speakers_by_maximum_overlap() {
        use crate::core::types::AudioSegment;
        let diarization = vec![
            DiarizationSegment { start: 0.0, end: 2.0, speaker: 0, confidence: None },
            DiarizationSegment { start: 2.0, end: 5.0, speaker: 1, confidence: None },
        ];
        let mut segments = vec![
            AudioSegment { start: Some(0.5), end: Some(1.5), text: Some("a".into()), speaker: None },
            AudioSegment { start: Some(1.8), end: Some(3.0), text: Some("b".into()), speaker: None },
            AudioSegment { start: Some(9.0), end: Some(10.0), text: Some("c".into()), speaker: None },
        ];
        assign_speakers(&mut segments, &diarization);
        assert_eq!(segments[0].speaker.as_deref(), Some("speaker_0"));
        assert_eq!(segments[1].speaker.as_deref(), Some("speaker_1"));
        assert_eq!(segments[2].speaker, None);
    }

    #[tokio::test]
    async fn missing_models_report_config_errors() {
        let dir = TempDir::new().unwrap();
        let source = dir.path().join("audio.wav");
        std::fs::write(&source, b"x").unwrap();
        let opts = DiarizationOptions {
            segmentation_model: dir.path().join("missing-seg.onnx"),
            embedding_model: dir.path().join("missing-emb.onnx"),
            num_threads: 1,
            num_speakers: -1,
            threshold: 0.5,
        };
        let err = diarize_media(&source, &opts, None).await.unwrap_err();
        assert_eq!(err.code, "INVALID_CONFIG");
        assert!(err.message.contains("segmentation model not found"));
    }
}
