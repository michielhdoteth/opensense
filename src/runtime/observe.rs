//! End-to-end observe pipeline.
//!
//! Video: probe -> adaptive decode/observe -> selection cascade -> scheduled
//! VLM inference (or raw evidence) with overlapping speech transcription ->
//! timeline assembly -> optional memory indexing -> streaming events.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use serde_json::{json, Value};
use tokio_util::sync::CancellationToken;

use crate::backends::{is_raw, resolve_stt, resolve_vlm};
use crate::core::config::{BudgetConfig, RuntimeConfig};
use crate::core::error::{OvError, OvResult};
use crate::core::events::{EventSink, NullSink};
use crate::core::types::{
    format_timestamp, AudioSegment, Confidence, ImageResult, ObserveResult, ProbeResult, RawFrame,
    SamplingCoverage, StageReport, TimelineEntry, TokenUsage,
};
use crate::inference::{InferenceInput, InferenceRequest, ModelSpec, Scheduler};
use crate::media::audio::{extract_audio_wav, AudioOptions};
use crate::media::{decode_sequential, extract_frame_at, probe, target_dimensions, DecodeOptions, ProbeOptions};
use crate::memory::fingerprint::{content_key, source_fingerprint};
use crate::memory::store::VideoMemoryStore;
use crate::memory::ArtifactCache;
use crate::perception::{compute_features, Cascade, CascadeEvent, PolicyMode, SamplingPolicy};

#[derive(Debug, Clone, Default)]
pub struct ObserveOptions {
    /// Create the default null sink (used by library callers and tests).
    pub quiet: bool,
}

/// Convenience wrapper that runs `observe` with a null event sink.
pub async fn observe_with_default_sink(
    cfg: RuntimeConfig,
    source: &str,
    cancel: CancellationToken,
) -> OvResult<ObserveResult> {
    let sink: Arc<dyn EventSink> = Arc::new(NullSink::new(uuid::Uuid::new_v4().to_string()));
    observe(cfg, source, sink, cancel).await
}

pub async fn observe(
    cfg: RuntimeConfig,
    source: &str,
    sink: Arc<dyn EventSink>,
    cancel: CancellationToken,
) -> OvResult<ObserveResult> {
    let job_id = if sink.job_id().is_empty() {
        uuid::Uuid::new_v4().to_string()
    } else {
        sink.job_id().to_string()
    };
    sink.emit(
        "start",
        json!({"video": source, "path": source, "mode": cfg.sampling.mode, "job_id": job_id}),
    );
    match observe_core(cfg, source, &job_id, sink.clone(), cancel).await {
        Ok(result) => Ok(result),
        Err(err) => {
            sink.emit("error", json!({"message": err.message, "code": err.code}));
            sink.emit("done", json!({"status": "error", "code": err.code}));
            Err(err)
        }
    }
}

struct RetainedFrame {
    seq: u64,
    timestamp: f64,
    width: u32,
    height: u32,
    rgb: Vec<u8>,
    png: Vec<u8>,
    reasons: Vec<String>,
    path: Option<String>,
}

struct SttOutcome {
    stage: StageReport,
    segments: Vec<AudioSegment>,
    tokens: TokenUsage,
}

async fn observe_core(
    mut cfg: RuntimeConfig,
    source: &str,
    job_id: &str,
    sink: Arc<dyn EventSink>,
    cancel: CancellationToken,
) -> OvResult<ObserveResult> {
    let total_started = Instant::now();
    let source_path = PathBuf::from(source);
    if !source_path.exists() {
        return Err(OvError::video_not_found(source));
    }
    let is_image = is_image_source(&source_path);

    let mut timings: BTreeMap<String, f64> = BTreeMap::new();

    // ------------------------------------------------------------------ probe
    let probe_started = Instant::now();
    let probe_result = if is_image {
        image_probe(&source_path)?
    } else {
        let opts = ProbeOptions {
            ffprobe_override: cfg.media.ffprobe.clone(),
            timeout_ms: 30_000,
            max_dimension: cfg.media.max_dimension,
        };
        probe(&source_path, &opts).await?
    };
    let probe_ms = probe_started.elapsed().as_secs_f64() * 1000.0;
    timings.insert("probe_ms".into(), round1(probe_ms));
    sink.emit("stage", json!({"name": "probe", "status": "completed", "duration_ms": round1(probe_ms)}));
    sink.emit("probe", serde_json::to_value(&probe_result).unwrap_or(Value::Null));

    if !is_image && !probe_result.has_video {
        return Err(OvError::media_error(format!(
            "No video stream found in {}",
            source_path.display()
        )));
    }
    if !is_image {
        if let Some(max_d) = cfg.media.max_duration_seconds {
            if probe_result.duration_seconds > max_d {
                return Err(OvError::limit_exceeded(format!(
                    "Media duration {:.1}s exceeds configured maximum {:.1}s",
                    probe_result.duration_seconds, max_d
                )));
            }
        }
    }

    // --------------------------------------------------------- sampling policy
    let duration = if is_image { 0.0 } else { probe_result.duration_seconds.max(0.0) };
    let native_fps = if probe_result.fps > 0.0 { probe_result.fps } else { 30.0 };
    // Exhaustive mode intentionally starts with observe_fps=0 (native); resolve first.
    let resolved = SamplingPolicy::resolve(cfg.sampling.clone(), duration, native_fps);
    cfg.sampling = resolved;
    cfg.validate()?;

    let mode = cfg.sampling.mode.clone();
    let range_start = cfg.start_seconds.unwrap_or(0.0).clamp(0.0, duration.max(0.0));
    let range_end = cfg.end_seconds.unwrap_or(duration).clamp(range_start, duration.max(range_start)).max(range_start);
    let effective_end = if !is_image && range_end <= range_start {
        duration
    } else {
        range_end
    };

    let (target_w, target_h) = target_dimensions(&probe_result, cfg.sampling.max_resolution);
    let filename = source_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("source")
        .to_string();

    // ---------------------------------------------------------------- cache
    let fingerprint = source_fingerprint(source).ok();
    let raw_mode = cfg.raw_frames || matches!(cfg.provider.trim().to_ascii_lowercase().as_str(), "raw" | "none" | "off");
    let cache_key = if !is_image
        && cfg.cache
        && !cfg.force
        && !cfg.memory
        && !cfg.grid
        && !cfg.keep_audio
        && !cfg.report
        && !cfg.viewer
        && !cfg.diarize
        && cfg.dnn_model.is_none()
    {
        let backend_name = if crate::sidecar::is_managed_provider(&cfg.provider) {
            "openai-compatible".to_string()
        } else {
            resolve_vlm(&cfg)?.name().to_string()
        };
        let ns = crate::memory::cache::ns::observe(
            fingerprint.as_deref().unwrap_or("unknown"),
            &options_hash(&cfg, &backend_name),
        );
        Some(ArtifactCache::key(&ns, "result"))
    } else {
        None
    };
    if let Some(key) = &cache_key {
        if let Ok(cache) = ArtifactCache::open(&cfg.cache_dir) {
            if let Ok(Some(value)) = cache.get_json(key) {
                if let Ok(mut cached) = serde_json::from_value::<ObserveResult>(value) {
                    cached.cached = Some(true);
                    sink.emit(
                        "stage",
                        json!({"name": "cache", "status": "hit", "key": key}),
                    );
                    return finish_ok(
                        &sink,
                        cached,
                        total_started,
                        json!({"probe_ms": round1(probe_ms), "cached": true}),
                    );
                }
            }
        }
    }

    let _managed_sidecars =
        crate::sidecar::prepare_managed_sidecars(&mut cfg, &cancel).await?;

    let run_dir = cfg.resolve_artifacts_dir(&source_path, job_id);
    let frames_dir = run_dir.join("frames");
    std::fs::create_dir_all(&frames_dir).map_err(|e| OvError::io(e.to_string()))?;
    let mut side_stages: BTreeMap<String, StageReport> = BTreeMap::new();

    if cfg.keep_audio && !is_image {
        let audio_path = run_dir.join("audio.m4a");
        match crate::media::audio::save_full_audio(
            &source_path,
            &audio_path,
            cfg.media.ffmpeg.as_deref(),
            300_000,
        )
        .await
        {
            Ok(()) => {
                sink.emit(
                    "stage",
                    json!({"name": "audio", "status": "completed", "path": audio_path.to_string_lossy()}),
                );
                side_stages.insert("audio".into(), StageReport::completed());
            }
            Err(err) => {
                sink.emit(
                    "stage",
                    json!({"name": "audio", "status": "failed", "reason": err.message}),
                );
                side_stages.insert("audio".into(), StageReport::failed(err.message));
            }
        }
    }

    // ------------------------------------------------------ decode + selection
    let decode_started = Instant::now();
    let mut selection_log: Vec<Value> = Vec::new();
    let cascade_stats: Option<Value>;
    let mut coverage: SamplingCoverage;
    let mut retained: Vec<RetainedFrame>;

    if is_image {
        let img = image::open(&source_path)
            .map_err(|e| OvError::media_error(format!("Failed to decode image {}: {e}", source_path.display())))?;
        let resized = image::imageops::resize(
            &img.to_rgb8(),
            target_w,
            target_h,
            image::imageops::FilterType::Triangle,
        );
        let rgb = resized.into_raw();
        let png = encode_png(&rgb, target_w, target_h)?;
        retained = vec![RetainedFrame {
            seq: 0,
            timestamp: 0.0,
            width: target_w,
            height: target_h,
            rgb,
            png,
            reasons: vec!["still_image".into()],
            path: None,
        }];
        coverage = SamplingCoverage {
            frames: 1,
            duration_seconds: 0.0,
            sampled_start_seconds: 0.0,
            sampled_end_seconds: 0.0,
            sampled_span_seconds: 0.0,
            coverage_percent: 0.0,
            frames_decoded: Some(1),
            frames_dropped: Some(0),
            max_gap_seconds: Some(0.0),
            achievements: Some(vec!["still image analyzed as a single frame".into()]),
        };
        cascade_stats = Some(json!({"mode": mode, "observed": 1, "selected": 1}));
    } else {
        let decode_opts = DecodeOptions {
            fps: Some(cfg.sampling.observe_fps),
            width: target_w,
            height: target_h,
            start: Some(range_start),
            end: Some(effective_end),
            max_frames: Some(cfg.sampling.max_observed_frames),
            stall_timeout_ms: cfg.request_timeout_ms.max(30_000),
            ffmpeg_override: cfg.media.ffmpeg.clone(),
        };
        let mut rx = decode_sequential(source_path.clone(), decode_opts, cancel.clone());
        let mut cascade = Cascade::new(cfg.sampling.clone(), range_start, effective_end);
        retained = Vec::new();
        let mut next_seq: u64 = 0;

        while let Some(item) = rx.recv().await {
            if cancel.is_cancelled() {
                return Err(OvError::cancelled());
            }
            let frame = item?;
            let features = compute_features(&frame.rgb, frame.width, frame.height);
            match cascade.observe(frame.index, frame.pts_seconds, features) {
                CascadeEvent::Selected { timestamp, reasons, .. } => {
                    let png = encode_png(&frame.rgb, frame.width, frame.height)?;
                    retained.push(RetainedFrame {
                        seq: next_seq,
                        timestamp,
                        width: frame.width,
                        height: frame.height,
                        rgb: frame.rgb,
                        png,
                        reasons,
                        path: None,
                    });
                    next_seq += 1;
                }
                CascadeEvent::Dropped { timestamp, reasons, .. } => {
                    selection_log.push(json!({
                        "frame_index": frame.index,
                        "timestamp": round3(timestamp),
                        "selected": false,
                        "reasons": reasons,
                    }));
                }
            }
        }

        let cascade_summary = cascade.finish(duration);
        for decision in &cascade_summary.decisions {
            if decision.selected {
                selection_log.push(json!({
                    "frame_index": decision.frame_index,
                    "timestamp": round3(decision.timestamp),
                    "selected": true,
                    "reasons": decision.reasons,
                }));
            }
        }
        selection_log.sort_by(|a, b| {
            a["timestamp"]
                .as_f64()
                .unwrap_or(0.0)
                .partial_cmp(&b["timestamp"].as_f64().unwrap_or(0.0))
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        // Forced timestamps the online pass could not match are extracted by seek.
        for ts in &cascade_summary.missing_forced {
            if retained.iter().any(|f| (f.timestamp - ts).abs() <= 0.2) {
                continue;
            }
            let extracted = extract_frame_at(
                &source_path,
                cfg.media.ffmpeg.as_deref(),
                *ts,
                target_w,
                target_h,
                30_000,
            )
            .await?;
            if let Some(frame) = extracted {
                let png = encode_png(&frame.rgb, frame.width, frame.height)?;
                retained.push(RetainedFrame {
                    seq: next_seq,
                    timestamp: *ts,
                    width: frame.width,
                    height: frame.height,
                    rgb: frame.rgb,
                    png,
                    reasons: vec!["forced_timestamp_seek".into()],
                    path: None,
                });
                next_seq += 1;
                selection_log.push(json!({
                    "frame_index": frame.index,
                    "timestamp": round3(*ts),
                    "selected": true,
                    "reasons": ["forced_timestamp_seek"],
                }));
            } else {
                selection_log.push(json!({
                    "frame_index": Value::Null,
                    "timestamp": round3(*ts),
                    "selected": false,
                    "reasons": ["forced_timestamp_unavailable"],
                }));
            }
        }
        retained.sort_by(|a, b| a.timestamp.partial_cmp(&b.timestamp).unwrap_or(std::cmp::Ordering::Equal));
        for (i, frame) in retained.iter_mut().enumerate() {
            frame.seq = i as u64;
        }

        // Coverage reflects the frames actually retained (including seek-extracted).
        let selected_ts: Vec<f64> = retained.iter().map(|f| f.timestamp).collect();
        coverage = SamplingCoverage::from_timestamps(&selected_ts, duration);
        coverage.frames_decoded = cascade_summary.coverage.frames_decoded;
        coverage.frames_dropped = cascade_summary.coverage.frames_dropped;
        coverage.achievements = cascade_summary.coverage.achievements.clone();
        let mut max_gap = 0.0f64;
        for pair in selected_ts.windows(2) {
            let gap = (pair[1] - pair[0]).abs();
            if gap > max_gap {
                max_gap = gap;
            }
        }
        coverage.max_gap_seconds = Some(round3(max_gap));
        cascade_stats = Some(serde_json::to_value(&cascade_summary.stats).unwrap_or(Value::Null));
    }

    // Save frames as JPEG artifacts (model input stays PNG in memory).
    let mut raw_frames: Vec<RawFrame> = Vec::new();
    for (i, frame) in retained.iter_mut().enumerate() {
        let jpg_path = frames_dir.join(format!("frame_{i:04}.jpg"));
        save_frame_jpeg(&frame.rgb, frame.width, frame.height, &jpg_path, cfg.sampling.jpeg_quality)?;
        let path_str = jpg_path.to_string_lossy().to_string();
        frame.path = Some(path_str.clone());
        raw_frames.push(RawFrame {
            index: i as u64,
            timestamp: round3(frame.timestamp),
            path: path_str.clone(),
            base64: None,
        });
        sink.emit(
            "frame",
            json!({
                "index": i,
                "timestamp": round3(frame.timestamp),
                "path": path_str,
                "reasons": frame.reasons,
            }),
        );
    }
    if cfg.grid {
        let grid_started = Instant::now();
        let contact: Vec<crate::media::contact_sheet::ContactFrame<'_>> = retained
            .iter()
            .map(|f| crate::media::contact_sheet::ContactFrame {
                rgb: &f.rgb,
                width: f.width,
                height: f.height,
                timestamp: f.timestamp,
            })
            .collect();
        let outcome = crate::media::contact_sheet::compose_contact_sheet(&contact, cfg.grid_size)
            .and_then(|sheet| {
                let path = run_dir.join("contact_sheet.jpg");
                sheet
                    .save_with_format(&path, image::ImageFormat::Jpeg)
                    .map_err(|e| OvError::io(format!("Could not write {}: {e}", path.display())))?;
                Ok(path)
            });
        let mut stage = match outcome {
            Ok(path) => {
                sink.emit(
                    "stage",
                    json!({"name": "contact_sheet", "status": "completed", "path": path.to_string_lossy()}),
                );
                StageReport::completed()
            }
            Err(err) => {
                sink.emit(
                    "stage",
                    json!({"name": "contact_sheet", "status": "failed", "reason": err.message}),
                );
                StageReport::failed(err.message)
            }
        };
        stage.duration_ms = Some(round1(grid_started.elapsed().as_secs_f64() * 1000.0));
        side_stages.insert("contact_sheet".into(), stage);
    }

    if let Some(model_path) = cfg.dnn_model.clone() {
        #[cfg(feature = "onnx")]
        {
            let dnn_started = Instant::now();
            let backend = crate::inference::onnx::OnnxBackend::new(1);
            let mut frames: Vec<Value> = Vec::new();
            let mut failure: Option<String> = None;
            let (source_w, source_h) = match (probe_result.display_width, probe_result.display_height) {
                (Some(w), Some(h)) if w > 0 && h > 0 => (w, h),
                _ => (probe_result.width.max(1), probe_result.height.max(1)),
            };
            let still_image = if is_image {
                match image::open(&source_path) {
                    Ok(image) => Some(image.to_rgb8()),
                    Err(e) => {
                        failure = Some(format!("Could not decode {}: {e}", source_path.display()));
                        None
                    }
                }
            } else {
                None
            };
            for (index, frame) in retained.iter().enumerate() {
                if failure.is_some() {
                    break;
                }
                // Detect on the source-resolution frame, not the downscaled
                // observation artifact, so boxes match the source coordinates.
                let image = if let Some(image) = &still_image {
                    image.clone()
                } else {
                    match extract_frame_at(
                        &source_path,
                        cfg.media.ffmpeg.as_deref(),
                        frame.timestamp,
                        source_w,
                        source_h,
                        30_000,
                    )
                    .await
                    {
                        Ok(Some(decoded)) => {
                            match image::RgbImage::from_raw(decoded.width, decoded.height, decoded.rgb) {
                                Some(image) => image,
                                None => {
                                    failure = Some(format!("frame {index} could not be converted to RGB"));
                                    break;
                                }
                            }
                        }
                        Ok(None) => {
                            failure = Some(format!("no source frame at {:.2}s", frame.timestamp));
                            break;
                        }
                        Err(err) => {
                            failure = Some(err.message);
                            break;
                        }
                    }
                };
                match crate::inference::detection::detect_image(
                    &backend,
                    &model_path,
                    &image,
                    0.25,
                    &cfg.device,
                )
                .await
                {
                    Ok(detections) => {
                        let items: Vec<Value> = detections
                            .iter()
                            .map(|d| {
                                json!({
                                    "class_id": d.class_id,
                                    "label": d.label,
                                    "score": d.score,
                                    "bbox": d.bbox,
                                })
                            })
                            .collect();
                        frames.push(json!({
                            "index": index,
                            "timestamp": round3(frame.timestamp),
                            "detections": items,
                        }));
                    }
                    Err(err) => {
                        failure = Some(err.message);
                        break;
                    }
                }
            }
            let path = run_dir.join("detections.json");
            if failure.is_none() {
                let document = json!({
                    "model": model_path.to_string_lossy(),
                    "threshold": 0.25,
                    "frames": frames,
                });
                if let Ok(bytes) = serde_json::to_vec_pretty(&document) {
                    if let Err(err) = std::fs::write(&path, bytes) {
                        failure = Some(format!("Could not write {}: {err}", path.display()));
                    }
                }
            }
            let mut stage = match failure {
                Some(message) => {
                    sink.emit(
                        "stage",
                        json!({"name": "dnn", "status": "failed", "reason": message}),
                    );
                    StageReport::failed(message)
                }
                None => {
                    sink.emit("stage", json!({"name": "dnn", "status": "completed", "path": path.to_string_lossy(), "frames": frames.len()}));
                    StageReport::completed()
                }
            };
            stage.calls = Some(frames.len() as u64);
            stage.duration_ms = Some(round1(dnn_started.elapsed().as_secs_f64() * 1000.0));
            side_stages.insert("dnn".into(), stage);
        }
        #[cfg(not(feature = "onnx"))]
        {
            let _ = &model_path;
            side_stages.insert(
                "dnn".into(),
                StageReport::skipped("--dnn-model requires a build with --features onnx"),
            );
        }
    }

    let decode_ms = decode_started.elapsed().as_secs_f64() * 1000.0;
    timings.insert("decode_select_ms".into(), round1(decode_ms));
    sink.emit(
        "stage",
        json!({
            "name": "decode",
            "status": "completed",
            "duration_ms": round1(decode_ms),
            "observed": coverage.frames_decoded,
            "selected": retained.len(),
        }),
    );
    sink.emit(
        "sampling",
        json!({
            "coverage": coverage,
            "stats": cascade_stats,
            "decisions": selection_log,
            "policy": cfg.sampling,
            "disclosure": PolicyMode::parse(&mode).map(|m| m.disclosure(&cfg.sampling)).unwrap_or_default(),
        }),
    );
    if let Ok(bytes) = serde_json::to_vec_pretty(&json!({
        "coverage": coverage,
        "stats": cascade_stats,
        "decisions": selection_log,
        "policy": cfg.sampling,
    })) {
        let _ = std::fs::write(run_dir.join("selection.json"), bytes);
    }

    // ---------------------------------------------------------- inference
    let vlm = resolve_vlm(&cfg)?;
    let raw_backend = is_raw(&vlm) || raw_mode;
    let prompt_template = build_frame_prompt(&cfg, is_image);
    let model_id = cfg.model.clone().unwrap_or_else(|| "local-model".to_string());

    let requests: Vec<InferenceRequest> = retained
        .iter()
        .map(|frame| {
            let prompt = if is_image {
                // Legacy image observations send the prompt without a video
                // frame-timestamp suffix.
                prompt_template.clone()
            } else {
                format!(
                    "{}\nFrame timestamp: {} ({:.3}s).",
                    prompt_template,
                    format_timestamp(frame.timestamp),
                    frame.timestamp
                )
            };
            let mut req = InferenceRequest::new(
                frame.seq,
                ModelSpec::new(model_id.clone()),
                InferenceInput::DescribeImage {
                    image_png: frame.png.clone(),
                    width: frame.width,
                    height: frame.height,
                    timestamp: frame.timestamp,
                    prompt,
                    max_tokens: cfg.max_tokens,
                },
            );
            req.deadline_ms = Some(cfg.request_timeout_ms);
            req
        })
        .collect();

    let inference_started = Instant::now();
    let vlm_handle = {
        let vlm = vlm.clone();
        let budget = cfg.budgets.clone();
        let cancel = cancel.clone();
        let requests = requests.clone();
        tokio::spawn(async move {
            let scheduler = Arc::new(Scheduler::new(vlm, budget));
            let results = scheduler.execute_batch(requests, cancel).await;
            (results, scheduler.stats())
        })
    };

    // Speech transcription overlaps visual inference.
    let stt_handle = {
        let cfg = cfg.clone();
        let source_path = source_path.clone();
        let cancel = cancel.clone();
        let has_audio = probe_result.has_audio && !is_image;
        tokio::spawn(async move {
            run_stt(&cfg, &source_path, has_audio, duration, cancel).await
        })
    };

    let (vlm_results, scheduler_stats) = vlm_handle
        .await
        .map_err(|e| OvError::new("BACKEND_ERROR", format!("Inference task failed: {e}")))?;
    #[allow(unused_mut)]
    let mut stt = stt_handle
        .await
        .map_err(|e| OvError::new("BACKEND_ERROR", format!("Transcription task failed: {e}")))?;
    let inference_ms = inference_started.elapsed().as_secs_f64() * 1000.0;
    timings.insert("inference_ms".into(), round1(inference_ms));

    // ----------------------------------------------------------- diarization
    let mut diarization_stage = StageReport::skipped(if is_image {
        "still image"
    } else if !cfg.diarize {
        "not requested"
    } else if !probe_result.has_audio {
        "no audio stream"
    } else {
        "not configured"
    });
    if cfg.diarize && !is_image && probe_result.has_audio {
        #[cfg(feature = "diarize")]
        {
            let started = Instant::now();
            let (segmentation_model, embedding_model) = crate::diarization::resolve_default_models();
            let options = crate::diarization::DiarizationOptions {
                segmentation_model,
                embedding_model,
                num_threads: cfg.budgets.cpu_threads.max(1) as i32,
                num_speakers: -1,
                threshold: 0.5,
            };
            match crate::diarization::diarize_media(
                &source_path,
                &options,
                cfg.media.ffmpeg.as_deref(),
            )
            .await
            {
                Ok(result) => {
                    crate::diarization::assign_speakers(&mut stt.segments, &result.segments);
                    let mut stage = StageReport::completed();
                    stage.duration_ms =
                        Some(round1(started.elapsed().as_secs_f64() * 1000.0));
                    stage.calls = Some(result.segments.len() as u64);
                    diarization_stage = stage;
                }
                Err(err) => diarization_stage = StageReport::failed(err.message),
            }
        }
        #[cfg(not(feature = "diarize"))]
        {
            diarization_stage =
                StageReport::skipped("native diarization requires a build with --features diarize");
        }
    }
    sink.emit("stage", stage_event("diarization", &diarization_stage));

    let mut responses: BTreeMap<u64, OvResult<crate::inference::InferenceResponse>> =
        vlm_results.into_iter().collect();
    let mut total_tokens = TokenUsage::default();
    total_tokens.add(&stt.tokens);
    let mut visual_failures: Vec<String> = Vec::new();
    let mut visual_observations: BTreeMap<u64, String> = BTreeMap::new();

    for frame in &retained {
        match responses.remove(&frame.seq) {
            Some(Ok(resp)) => {
                total_tokens.add(&resp.tokens);
                let text = if resp.text.trim().is_empty() {
                    "(model returned an empty response)".to_string()
                } else {
                    resp.text.trim().to_string()
                };
                visual_observations.insert(frame.seq, text);
            }
            Some(Err(err)) => {
                if err.code == "CANCELLED" {
                    return Err(err);
                }
                visual_failures.push(format!("frame {} ({:.1}s): {}", frame.seq, frame.timestamp, err.message));
                visual_observations.insert(
                    frame.seq,
                    format!("[FRAME] inference failed: {}", err.message),
                );
            }
            None => {
                visual_failures.push(format!("frame {}: no result returned", frame.seq));
                visual_observations.insert(frame.seq, "[FRAME] inference failed: no result".into());
            }
        }
    }
    if !raw_backend && !retained.is_empty() && visual_failures.len() == retained.len() {
        return Err(OvError::backend_error(format!(
            "All {} frame inferences failed: {}",
            retained.len(),
            visual_failures.first().cloned().unwrap_or_default()
        )));
    }

    let visual_stage = if raw_backend {
        StageReport::skipped(if cfg.raw_frames { "raw-frames mode" } else { "no VLM provider configured" })
    } else if visual_failures.is_empty() {
        let mut s = StageReport::completed();
        s.calls = Some(retained.len() as u64);
        s.model = Some(model_id.clone());
        s.backend = Some(vlm.name().to_string());
        s.duration_ms = Some(round1(inference_ms));
        s
    } else {
        let mut s = StageReport::failed(format!("{} of {} frame inferences failed", visual_failures.len(), retained.len()));
        s.calls = Some(retained.len() as u64);
        s.model = Some(model_id.clone());
        s.backend = Some(vlm.name().to_string());
        s.duration_ms = Some(round1(inference_ms));
        s
    };
    sink.emit("stage", stage_event("visual", &visual_stage));
    for failure in &visual_failures {
        sink.emit("stage", json!({"name": "visual", "status": "frame_failed", "reason": failure}));
    }
    sink.emit("stage", stage_event("transcription", &stt.stage));

    // --------------------------------------------------------------- timeline
    let raw_frames_mode = cfg.raw_frames;
    let mut timeline: Vec<TimelineEntry> = Vec::new();
    if raw_frames_mode {
        for seg in &stt.segments {
            let text = seg.text.clone().unwrap_or_default();
            if text.trim().is_empty() {
                continue;
            }
            let start = seg.start.unwrap_or(0.0);
            timeline.push(TimelineEntry {
                time_seconds: start,
                timestamp: format_timestamp(start),
                observation: text,
                frame_path: None,
                speaker: seg.speaker.clone(),
                modality: "audio".into(),
                boxes: vec![],
                seq: None,
                evidence_kind: Some("transcript".into()),
                provisional: None,
            });
        }
        for frame in &retained {
            timeline.push(TimelineEntry {
                time_seconds: frame.timestamp,
                timestamp: format_timestamp(frame.timestamp),
                observation: "[FRAME] not yet described".into(),
                frame_path: frame.path.clone(),
                speaker: None,
                modality: "visual".into(),
                boxes: vec![],
                seq: Some(frame.seq),
                evidence_kind: Some("evidence".into()),
                provisional: None,
            });
        }
    } else {
        for frame in &retained {
            let observation = visual_observations
                .get(&frame.seq)
                .cloned()
                .unwrap_or_else(|| "[FRAME] not yet described".into());
            timeline.push(TimelineEntry {
                time_seconds: frame.timestamp,
                timestamp: format_timestamp(frame.timestamp),
                observation,
                frame_path: frame.path.clone(),
                speaker: None,
                modality: "visual".into(),
                boxes: vec![],
                seq: Some(frame.seq),
                evidence_kind: Some("evidence".into()),
                provisional: None,
            });
        }
        for seg in &stt.segments {
            let text = seg.text.clone().unwrap_or_default();
            if text.trim().is_empty() {
                continue;
            }
            let start = seg.start.unwrap_or(0.0);
            let speaker_prefix = match seg.speaker.as_deref() {
                Some(s) if !s.trim().is_empty() => format!("[{}] ", s.trim()),
                _ => String::new(),
            };
            timeline.push(TimelineEntry {
                time_seconds: start,
                timestamp: format_timestamp(start),
                observation: format!("[SPEECH] {speaker_prefix}{}", text.trim()),
                frame_path: None,
                speaker: seg.speaker.clone(),
                modality: "audio".into(),
                boxes: vec![],
                seq: None,
                evidence_kind: Some("transcript".into()),
                provisional: None,
            });
        }
    }
    timeline.sort_by(|a, b| a.time_seconds.partial_cmp(&b.time_seconds).unwrap_or(std::cmp::Ordering::Equal));

    let summary = if raw_frames_mode {
        format!("Raw frames extracted: {} frames from {}", retained.len(), filename)
    } else if retained.is_empty() {
        format!("No frames selected from {filename}")
    } else {
        format!(
            "Analyzed {} of {} observed frames from {} ({} mode).",
            retained.len(),
            coverage.frames_decoded.unwrap_or(retained.len()),
            filename,
            mode
        )
    };

    if cfg.viewer {
        let viewer_started = Instant::now();
        let saved: Vec<(&RetainedFrame, Vec<u8>)> = retained
            .iter()
            .filter_map(|frame| {
                frame
                    .path
                    .as_ref()
                    .map(|path| (frame, std::fs::read(path).unwrap_or_default()))
            })
            .collect();
        let viewer_frames: Vec<crate::media::viewer::ViewerFrame<'_>> = saved
            .iter()
            .enumerate()
            .map(|(index, (frame, jpeg))| crate::media::viewer::ViewerFrame {
                index,
                timestamp: frame.timestamp,
                jpeg,
            })
            .collect();
        let transcript: Vec<crate::media::viewer::ViewerTranscript<'_>> = stt
            .segments
            .iter()
            .filter_map(|segment| {
                Some(crate::media::viewer::ViewerTranscript {
                    start: segment.start?,
                    text: segment.text.as_deref()?,
                })
            })
            .collect();
        let html = crate::media::viewer::render_viewer(
            "OpenVision Viewer",
            &summary,
            &viewer_frames,
            &transcript,
        );
        let path = run_dir.join("viewer.html");
        let mut stage = match std::fs::write(&path, html) {
            Ok(()) => {
                sink.emit(
                    "stage",
                    json!({"name": "viewer", "status": "completed", "path": path.to_string_lossy()}),
                );
                StageReport::completed()
            }
            Err(err) => {
                let message = format!("Could not write {}: {err}", path.display());
                sink.emit(
                    "stage",
                    json!({"name": "viewer", "status": "failed", "reason": message}),
                );
                StageReport::failed(message)
            }
        };
        stage.duration_ms = Some(round1(viewer_started.elapsed().as_secs_f64() * 1000.0));
        side_stages.insert("viewer".into(), stage);
    }

    if cfg.report {
        let report_started = Instant::now();
        let mut md = String::new();
        md.push_str("# Frame Selection Report\n\n");
        md.push_str(&format!("- Source: `{source}`\n"));
        md.push_str(&format!("- Mode: `{mode}`\n"));
        md.push_str(&format!("- Duration: {duration:.2}s\n"));
        md.push_str(&format!("- Selected frames: {}\n", retained.len()));
        if let Some(decoded) = coverage.frames_decoded {
            md.push_str(&format!("- Decoded frames: {decoded}\n"));
        }
        md.push_str(&format!("- Coverage: {:.1}%", coverage.coverage_percent));
        if let Some(gap) = coverage.max_gap_seconds {
            md.push_str(&format!(", maximum gap {gap:.2}s"));
        }
        md.push('\n');
        md.push_str("\n## Selected frames\n\n| # | Timestamp | Reasons | Artifact |\n| ---: | ---: | --- | --- |\n");
        for (i, frame) in retained.iter().enumerate() {
            md.push_str(&format!(
                "| {} | {:.3}s | {} | {} |\n",
                i,
                frame.timestamp,
                frame.reasons.join(", "),
                frame.path.as_deref().unwrap_or("-")
            ));
        }
        let mut dropped: BTreeMap<String, usize> = BTreeMap::new();
        for entry in &selection_log {
            if entry["selected"].as_bool() == Some(false) {
                if let Some(reasons) = entry["reasons"].as_array() {
                    for reason in reasons {
                        if let Some(name) = reason.as_str() {
                            *dropped.entry(name.to_string()).or_insert(0) += 1;
                        }
                    }
                }
            }
        }
        if !dropped.is_empty() {
            md.push_str("\n## Dropped frame reasons\n\n| Reason | Frames |\n| --- | ---: |\n");
            for (reason, count) in &dropped {
                md.push_str(&format!("| {reason} | {count} |\n"));
            }
        }
        let path = run_dir.join("selection-report.md");
        let mut stage = match std::fs::write(&path, md) {
            Ok(()) => {
                sink.emit(
                    "stage",
                    json!({"name": "selection_report", "status": "completed", "path": path.to_string_lossy()}),
                );
                StageReport::completed()
            }
            Err(err) => {
                let message = format!("Could not write {}: {err}", path.display());
                sink.emit(
                    "stage",
                    json!({"name": "selection_report", "status": "failed", "reason": message}),
                );
                StageReport::failed(message)
            }
        };
        stage.duration_ms = Some(round1(report_started.elapsed().as_secs_f64() * 1000.0));
        side_stages.insert("selection_report".into(), stage);
    }

    let mut stages: BTreeMap<String, StageReport> = BTreeMap::new();
    stages.insert("visual".into(), visual_stage);
    stages.insert("transcription".into(), stt.stage.clone());
    stages.insert("diarization".into(), diarization_stage);
    stages.insert(
        "segmentation".into(),
        StageReport::skipped(if raw_frames_mode { "raw-frames mode" } else { "not requested" }),
    );
    stages.insert("grounding".into(), StageReport::skipped("not requested"));
    for (name, stage) in side_stages {
        stages.insert(name, stage);
    }

    let tokens_out = if raw_frames_mode || raw_backend {
        None
    } else {
        Some(total_tokens.clone())
    };
    let mut result = ObserveResult {
        summary: summary.clone(),
        timeline,
        entities: vec![],
        artifacts_dir: run_dir.to_string_lossy().to_string(),
        source_path: Some(canonical_display(source)),
        confidence: if retained.is_empty() { Confidence::Low } else { Confidence::Medium },
        tokens: tokens_out,
        raw_frames: if raw_frames_mode { Some(raw_frames.clone()) } else { None },
        audio_segments: stt.segments.clone(),
        segmentation: None,
        stages,
        duration_seconds: duration,
        sampling: Some(coverage.clone()),
        schema_version: Some(crate::core::events::SCHEMA_VERSION.to_string()),
        job_id: Some(job_id.to_string()),
        timings: None,
        cached: Some(false),
    };

    // -------------------------------------------------------------- memory
    if cfg.memory {
        let mem_started = Instant::now();
        match index_memory(&cfg, source, &run_dir, &result) {
            Ok(built) => {
                let mut stage = StageReport::completed();
                stage.duration_ms = Some(round1(mem_started.elapsed().as_secs_f64() * 1000.0));
                stages_memory_emit(&sink, &result, &mut stage, &built);
                result.stages.insert("memory".into(), stage);
            }
            Err(err) => {
                let stage = StageReport::failed(err.message.clone());
                sink.emit("stage", json!({"name": "memory", "status": "failed", "reason": err.message}));
                result.stages.insert("memory".into(), stage);
            }
        }
    }

    let total_ms = total_started.elapsed().as_secs_f64() * 1000.0;
    timings.insert("total_ms".into(), round1(total_ms));
    result.timings = Some(json!(timings));

    // Persist observations and selection/cache.
    if let Ok(bytes) = serde_json::to_vec_pretty(&result) {
        let _ = std::fs::write(run_dir.join("observations.json"), &bytes);
    }
    if let (Some(key), true) = (&cache_key, cfg.cache) {
        if let Ok(cache) = ArtifactCache::open(&cfg.cache_dir) {
            let ns = crate::memory::cache::ns::observe(
                fingerprint.as_deref().unwrap_or("unknown"),
                &options_hash(&cfg, vlm.name()),
            );
            let _ = cache.put_json(key, &ns, &serde_json::to_value(&result).unwrap_or(Value::Null));
        }
    }
    let _ = scheduler_stats;

    finish_ok(&sink, result, total_started, json!(timings))
}

fn finish_ok(
    sink: &Arc<dyn EventSink>,
    result: ObserveResult,
    total_started: Instant,
    timings: Value,
) -> OvResult<ObserveResult> {
    // Legacy JSONL order: result, summary, done. v2 fields are additive.
    sink.emit("result", serde_json::to_value(&result).unwrap_or(Value::Null));
    sink.emit("summary", json!({"summary": result.summary, "entities": result.entities}));
    let coverage_percent = result.sampling.as_ref().map(|s| s.coverage_percent).unwrap_or(0.0);
    let done = if let Some(raw) = &result.raw_frames {
        json!({
            "raw_frames": raw.len(),
            "transcript_segments": result.audio_segments.len(),
            "coverage_percent": coverage_percent,
            "cached": result.cached.unwrap_or(false),
            "duration_ms": round1(total_started.elapsed().as_secs_f64() * 1000.0),
            "timings": timings,
        })
    } else {
        json!({
            "timeline_entries": result.timeline.len(),
            "entities": result.entities.len(),
            "has_transcript": !result.audio_segments.is_empty(),
            "coverage_percent": coverage_percent,
            "cached": result.cached.unwrap_or(false),
            "duration_ms": round1(total_started.elapsed().as_secs_f64() * 1000.0),
            "timings": timings,
        })
    };
    sink.emit("done", done);
    Ok(result)
}

fn stage_event(name: &str, stage: &StageReport) -> Value {
    let mut v = serde_json::to_value(stage).unwrap_or_else(|_| json!({}));
    if let Some(obj) = v.as_object_mut() {
        obj.insert("name".into(), json!(name));
    }
    v
}

fn stages_memory_emit(
    sink: &Arc<dyn EventSink>,
    result: &ObserveResult,
    stage: &mut StageReport,
    built: &crate::memory::BuildSummary,
) {
    stage.calls = Some(built.chunks as u64);
    sink.emit("stage", stage_event("memory", stage));
    sink.emit(
        "memory",
        json!({
            "source": built.source,
            "fingerprint": built.fingerprint,
            "chunks": built.chunks,
            "sections": built.sections,
            "speakers": built.speakers,
            "database": built.database,
            "entries": result.timeline.len(),
        }),
    );
}

fn index_memory(
    cfg: &RuntimeConfig,
    source: &str,
    run_dir: &Path,
    result: &ObserveResult,
) -> OvResult<crate::memory::BuildSummary> {
    let store = VideoMemoryStore::open(&cfg.memory_db)?;
    store.build(
        source,
        run_dir,
        &result.summary,
        &result.timeline,
        &result.entities,
        &result.audio_segments,
        result.segmentation.as_ref(),
        result.duration_seconds,
    )
}

async fn run_stt(
    cfg: &RuntimeConfig,
    source_path: &Path,
    has_audio: bool,
    duration: f64,
    cancel: CancellationToken,
) -> SttOutcome {
    let empty = |stage: StageReport| SttOutcome { stage, segments: vec![], tokens: TokenUsage::default() };
    if !cfg.transcribe {
        return empty(StageReport::skipped("disabled (--no-transcribe)"));
    }
    if !has_audio {
        return empty(StageReport::skipped("no audio stream"));
    }
    let Some(backend) = resolve_stt(cfg) else {
        return empty(StageReport::skipped(
            "no STT endpoint configured (set OPENVISION_STT_URL to a whisper.cpp-compatible server)",
        ));
    };
    let started = Instant::now();
    let wav = match extract_audio_wav(
        source_path,
        &AudioOptions {
            ffmpeg_override: cfg.media.ffmpeg.clone(),
            timeout_ms: cfg.request_timeout_ms.max(120_000),
            max_duration_seconds: cfg.media.max_duration_seconds,
            ..Default::default()
        },
    )
    .await
    {
        Ok(w) => w,
        Err(e) => return empty(StageReport::failed(format!("audio extraction failed: {}", e.message))),
    };
    let model = cfg.stt_model_name();
    let mut req = InferenceRequest::new(
        0,
        ModelSpec::new(model),
        InferenceInput::TranscribeAudio { wav, duration_seconds: duration },
    );
    req.deadline_ms = Some(cfg.request_timeout_ms.max(300_000));
    let budget = BudgetConfig { max_concurrency: 1, max_queue: 4, ..cfg.budgets.clone() };
    let scheduler = Arc::new(Scheduler::new(backend, budget));
    let results = scheduler.execute_batch(vec![req], cancel).await;
    let elapsed = started.elapsed().as_secs_f64() * 1000.0;
    match results.into_iter().next() {
        Some((_, Ok(resp))) => {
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
            let mut stage = if segments.is_empty() && resp.text.trim().is_empty() {
                StageReport::empty()
            } else {
                StageReport::completed()
            };
            stage.calls = Some(1);
            stage.model = Some(resp.model.clone());
            stage.backend = Some(resp.backend.clone());
            stage.duration_ms = Some(round1(elapsed));
            SttOutcome { stage, segments, tokens: resp.tokens }
        }
        Some((_, Err(err))) => empty(StageReport::failed(err.message)),
        None => empty(StageReport::failed("STT request produced no result")),
    }
}

fn image_probe(path: &Path) -> OvResult<ProbeResult> {
    let (w, h) = image::image_dimensions(path)
        .map_err(|e| OvError::media_error(format!("Failed to read image metadata {}: {e}", path.display())))?;
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("image")
        .to_ascii_lowercase();
    Ok(ProbeResult {
        duration_seconds: 0.0,
        width: w,
        height: h,
        fps: 0.0,
        codec: ext,
        frame_count: 1,
        estimated_processing_cost: "low".into(),
        vfr_mode: "unknown".into(),
        color_range: "unknown".into(),
        has_audio: false,
        has_video: true,
        pixel_format: "rgb24".into(),
        bit_rate: 0,
        vfr_variable_frames: None,
        vfr_constant_frames: None,
        vfr_ratio: None,
        rotation: None,
        start_time: None,
        display_width: Some(w),
        display_height: Some(h),
        time_base: None,
        audio_codec: None,
        audio_sample_rate: None,
        audio_channels: None,
    })
}

/// Still images handled by `observe`/`ask` (legacy image extensions).
pub fn is_image_source(path: &Path) -> bool {
    matches!(
        path.extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_ascii_lowercase())
            .as_deref(),
        Some("png") | Some("jpg") | Some("jpeg")
    )
}

/// Legacy read-text suffix appended to the visual prompt by `--read-text`.
pub const READ_TEXT_PROMPT_SUFFIX: &str = "Also transcribe only clearly legible text visible in this frame. \
Quote it exactly under a 'Visible text:' label, preserve line breaks where useful, \
and mark uncertain characters as [unclear]. Do not guess obscured or unreadable text.";

/// Parse the `Visible text:` section emitted under `--read-text`, mirroring
/// legacy `_visible_text_lines` in `openvision/cli/commands/observe.py`.
pub fn visible_text_lines(description: &str) -> Vec<String> {
    let lines: Vec<&str> = description.lines().collect();
    let mut found: Option<(usize, String)> = None;
    for (i, line) in lines.iter().enumerate() {
        let trimmed = line.trim_start();
        let lower = trimmed.to_ascii_lowercase();
        if lower.starts_with("visible text:") {
            let rest = trimmed["visible text:".len()..].trim().to_string();
            found = Some((i, rest));
            break;
        }
    }
    let Some((idx, first)) = found else {
        return vec![];
    };
    let mut parts: Vec<String> = Vec::new();
    if !first.is_empty() {
        parts.push(first);
    }
    for line in lines.iter().skip(idx + 1) {
        let trimmed = line.trim();
        // Stop at the next short "Label:" section header.
        if let Some(colon) = trimmed.find(':') {
            let prefix = &trimmed[..colon];
            if !prefix.is_empty()
                && prefix.chars().count() <= 40
                && !prefix.chars().any(|c| c.is_whitespace() && false)
                && prefix.chars().all(|c| c != ':' && c != '\n')
            {
                break;
            }
        }
        parts.push(trimmed.to_string());
    }
    let value = parts.join("\n").trim().to_string();
    if value.is_empty()
        || matches!(
            value.to_ascii_lowercase().as_str(),
            "none" | "none visible" | "no legible text" | "[none]"
        )
    {
        return vec![];
    }
    value
        .lines()
        .map(|line| line.trim_matches(|c| c == ' ' || c == '-' || c == '*' || c == '\t').to_string())
        .filter(|line| !line.is_empty())
        .collect()
}

/// Convert an image `observe()` run into the legacy `ImageResult` wire shape.
pub fn image_result_from_observe(observed: &ObserveResult, read_text: bool) -> ImageResult {
    let description = observed
        .timeline
        .iter()
        .find(|entry| entry.modality == "visual")
        .map(|entry| entry.observation.clone())
        .unwrap_or_default();
    let text_detected = if read_text { visible_text_lines(&description) } else { vec![] };
    let mut stages: BTreeMap<String, Value> = BTreeMap::new();
    stages.insert("visual".into(), json!({"status": "completed"}));
    if read_text {
        stages.insert(
            "text_reading".into(),
            json!({"status": "completed", "method": "vlm_prompt"}),
        );
    } else {
        stages.insert(
            "text_reading".into(),
            json!({"status": "skipped", "method": null}),
        );
    }
    ImageResult {
        description,
        objects: vec![],
        text_detected,
        confidence: observed.confidence,
        tokens: observed.tokens.clone(),
        stages,
    }
}

fn build_frame_prompt(cfg: &RuntimeConfig, is_image: bool) -> String {
    let read_text = cfg
        .extra_prompt_text
        .as_ref()
        .map(|e| e.contains("Visible text:"))
        .unwrap_or(false);
    let mut prompt = if let Some(p) = cfg.prompt.as_ref().filter(|p| !p.trim().is_empty()) {
        p.trim().to_string()
    } else if let Some(q) = cfg.question.as_ref().filter(|q| !q.trim().is_empty()) {
        if is_image {
            format!("Answer this question about the image: {q}\nBe concise and specific.")
        } else {
            format!(
                "Answer this question using the video frame as evidence: {q}\n\
                 State only what is visible or legible; say when the frame does not show enough to answer."
            )
        }
    } else if is_image {
        if read_text {
            "Describe important objects, people, and actions in this image.".to_string()
        } else {
            "Describe this image in detail. If it contains a chart, graph, or data visualization, \
             read ALL numbers, labels, axis values, and data points precisely. \
             List the main objects visible."
                .to_string()
        }
    } else {
        "Describe what this video frame shows. Note visible text, UI state, people, and actions concisely. \
         Mark any small on-screen change (new dialog, message, error, cursor, value) explicitly."
            .to_string()
    };
    if let Some(extra) = cfg.extra_prompt_text.as_ref().filter(|e| !e.trim().is_empty()) {
        prompt.push_str("\n\n");
        prompt.push_str(extra.trim());
    }
    prompt
}

fn options_hash(cfg: &RuntimeConfig, backend_name: &str) -> String {
    let managed_vlm = crate::sidecar::is_managed_provider(&cfg.provider);
    let managed_stt = crate::sidecar::is_managed_provider(&cfg.stt_provider);
    let value = json!({
        "v": 3,
        "sampling": cfg.sampling,
        "provider": cfg.provider,
        "base_url": if managed_vlm { Value::Null } else { json!(cfg.base_url) },
        "model": cfg.model,
        "managed_models": crate::sidecar::managed_model_fingerprint(cfg),
        "stt_provider": cfg.stt_provider,
        "stt_url": if managed_stt { Value::Null } else { json!(cfg.stt_url) },
        "stt_model": cfg.stt_model,
        "prompt": cfg.prompt,
        "question": cfg.question,
        "extra_prompt_text": cfg.extra_prompt_text,
        "raw_frames": cfg.raw_frames,
        "transcribe": cfg.transcribe,
        "max_tokens": cfg.max_tokens,
        "device": cfg.device,
        "backend": backend_name,
        "start": cfg.start_seconds,
        "end": cfg.end_seconds,
        "synthesize": cfg.synthesize,
    });
    let bytes = serde_json::to_vec(&value).unwrap_or_default();
    content_key("observe-options", &bytes)[..24].to_string()
}

fn canonical_display(source: &str) -> String {
    let p = crate::memory::fingerprint::normalize_path(source);
    p.to_string_lossy().to_string()
}

pub(crate) fn encode_png(rgb: &[u8], width: u32, height: u32) -> OvResult<Vec<u8>> {
    let img = image::RgbImage::from_raw(width, height, rgb.to_vec())
        .ok_or_else(|| OvError::media_error("Invalid RGB frame buffer dimensions"))?;
    let mut png = Vec::new();
    image::DynamicImage::ImageRgb8(img)
        .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
        .map_err(|e| OvError::media_error(format!("PNG encode failed: {e}")))?;
    Ok(png)
}

fn save_frame_jpeg(rgb: &[u8], width: u32, height: u32, path: &Path, quality: u8) -> OvResult<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| OvError::io(e.to_string()))?;
    }
    let mut file = std::fs::File::create(path).map_err(|e| OvError::io(e.to_string()))?;
    let mut encoder = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut file, quality.clamp(1, 100));
    encoder
        .encode(rgb, width, height, image::ExtendedColorType::Rgb8)
        .map_err(|e| OvError::media_error(format!("JPEG encode failed: {e}")))?;
    Ok(())
}

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}
