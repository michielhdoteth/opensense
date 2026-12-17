//! Word-error-rate evaluation on a LibriSpeech split through either pipeline:
//!
//! - `--pipeline opensense` (default): `opensense transcribe <flac> --json`,
//!   i.e. the full product path (decode, scheduler, STT, memory persistence).
//! - `--pipeline conventional`: FFmpeg decode with the same arguments
//!   OpenSense uses, then a direct multipart POST to the whisper.cpp
//!   `/inference` endpoint - the standard local script pipeline, no product.
//!
//! Both pipelines use the same model server, hardware and media, and the
//! same WER code, so the comparison isolates orchestration and persistence.
//!
//! Usage:
//!   cargo run --release --locked --example evaluate_librispeech -- \
//!     --split-dir benchmarks/data/librispeech/LibriSpeech/test-clean \
//!     --max-utterances 50 --pipeline conventional \
//!     --output benchmarks/results/librispeech-test-clean-conventional.json

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use serde_json::{json, Value};

fn arg_value(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

fn normalize(text: &str) -> Vec<String> {
    text.to_uppercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '\'' { c } else { ' ' })
        .collect::<String>()
        .split_whitespace()
        .map(str::to_string)
        .collect()
}

/// Word-level edit distance returning (substitutions, deletions, insertions).
fn edit_counts(reference: &[String], hypothesis: &[String]) -> (usize, usize, usize) {
    let n = reference.len();
    let m = hypothesis.len();
    // Each cell stores (cost, sub, del, ins).
    let mut dp = vec![vec![(0usize, 0usize, 0usize, 0usize); m + 1]; n + 1];
    for i in 1..=n {
        dp[i][0] = (i, 0, i, 0);
    }
    for j in 1..=m {
        dp[0][j] = (j, 0, 0, j);
    }
    for i in 1..=n {
        for j in 1..=m {
            let (cost, sub, del, ins) = dp[i - 1][j - 1];
            let diagonal = if reference[i - 1] == hypothesis[j - 1] {
                (cost, sub, del, ins)
            } else {
                (cost + 1, sub + 1, del, ins)
            };
            let up = dp[i - 1][j];
            let up = (up.0 + 1, up.1, up.2 + 1, up.3);
            let left = dp[i][j - 1];
            let left = (left.0 + 1, left.1, left.2, left.3 + 1);
            dp[i][j] = if diagonal.0 <= up.0 && diagonal.0 <= left.0 {
                diagonal
            } else if up.0 <= left.0 {
                up
            } else {
                left
            };
        }
    }
    let best = dp[n][m];
    (best.1, best.2, best.3)
}

/// Audio duration in seconds via ffprobe.
fn audio_duration(path: &Path) -> Option<f64> {
    let out = Command::new("ffprobe")
        .args(["-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1"])
        .arg(path)
        .output()
        .ok()?;
    String::from_utf8_lossy(&out.stdout).trim().parse().ok()
}

/// Decode to mono 16 kHz PCM WAV using the same FFmpeg arguments OpenSense uses.
async fn decode_wav(path: &Path) -> Result<Vec<u8>, String> {
    let output = tokio::process::Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-nostats", "-i"])
        .arg(path)
        .args([
            "-vn", "-sn", "-dn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", "-f", "wav",
            "pipe:1",
        ])
        .output()
        .await
        .map_err(|e| format!("ffmpeg: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "ffmpeg failed: {}",
            String::from_utf8_lossy(&output.stderr).chars().take(200).collect::<String>()
        ));
    }
    Ok(output.stdout)
}

/// Direct multipart POST to whisper.cpp `/inference`, as a shell script would.
async fn post_whisper(
    client: &reqwest::Client,
    base_url: &str,
    wav: Vec<u8>,
) -> Result<String, String> {
    let part = reqwest::multipart::Part::bytes(wav)
        .file_name("audio.wav")
        .mime_str("audio/wav")
        .map_err(|e| e.to_string())?;
    let form = reqwest::multipart::Form::new()
        .part("file", part)
        .text("response_format", "verbose_json")
        .text("temperature", "0.0");
    let response = client
        .post(format!("{}/inference", base_url.trim_end_matches('/')))
        .multipart(form)
        .send()
        .await
        .map_err(|e| e.to_string())?;
    let status = response.status();
    let body = response.text().await.unwrap_or_default();
    if !status.is_success() {
        return Err(format!("STT endpoint returned {status}: {}", body.chars().take(200).collect::<String>()));
    }
    let value: Value = serde_json::from_str(&body).map_err(|e| e.to_string())?;
    Ok(value["text"].as_str().unwrap_or_default().to_string())
}

fn round(value: f64, digits: i32) -> f64 {
    let factor = 10f64.powi(digits);
    (value * factor).round() / factor
}

#[tokio::main]
async fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let split_dir = arg_value(&args, "--split-dir")
        .unwrap_or_else(|| "benchmarks/data/librispeech/LibriSpeech/test-clean".into());
    let max_utterances: usize = arg_value(&args, "--max-utterances")
        .and_then(|v| v.parse().ok())
        .unwrap_or(50);
    let output = arg_value(&args, "--output")
        .unwrap_or_else(|| "benchmarks/results/librispeech.json".into());
    let bin = arg_value(&args, "--bin")
        .or_else(|| std::env::var("OPENSENSE_BIN").ok())
        .unwrap_or_else(|| {
            if cfg!(windows) {
                "target/release/opensense.exe".into()
            } else {
                "target/release/opensense".into()
            }
        });

    // Collect (utterance id, reference text, flac path) from the split.
    let mut utterances: Vec<(String, String, PathBuf)> = Vec::new();
    let mut stack = vec![PathBuf::from(&split_dir)];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else { continue };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.file_name().and_then(|n| n.to_str()).map(|n| n.ends_with(".trans.txt")).unwrap_or(false) {
                let Ok(text) = std::fs::read_to_string(&path) else { continue };
                for line in text.lines() {
                    let mut parts = line.splitn(2, ' ');
                    let (Some(id), Some(reference)) = (parts.next(), parts.next()) else { continue };
                    let flac = path.parent().unwrap().join(format!("{id}.flac"));
                    utterances.push((id.to_string(), reference.trim().to_string(), flac));
                }
            }
        }
    }
    utterances.sort_by(|a, b| a.0.cmp(&b.0));
    let step = (utterances.len() / max_utterances.max(1)).max(1);
    let selected: Vec<_> = utterances.iter().step_by(step).take(max_utterances).collect();
    println!(
        "LibriSpeech {}: {} of {} utterances (step {step})",
        split_dir, selected.len(), utterances.len()
    );

    let pipeline = arg_value(&args, "--pipeline").unwrap_or_else(|| "opensense".into());
    let stt_url = std::env::var("OPENSENSE_STT_URL").unwrap_or_else(|_| "http://127.0.0.1:8082".into());
    let client = reqwest::Client::new();
    let mut per_utterance = Vec::new();
    let (mut errors, mut ref_words, mut sub_total, mut del_total, mut ins_total) = (0usize, 0usize, 0usize, 0usize, 0usize);
    let (mut audio_seconds, mut process_seconds) = (0.0f64, 0.0f64);
    let mut failures = 0usize;
    for (index, (id, reference, flac)) in selected.iter().enumerate() {
        let duration = audio_duration(flac).unwrap_or(0.0);
        let started = Instant::now();
        let hypothesis = if pipeline == "conventional" {
            match decode_wav(flac).await {
                Ok(wav) => match post_whisper(&client, &stt_url, wav).await {
                    Ok(text) => text,
                    Err(e) => {
                        failures += 1;
                        eprintln!("{id}: {e}");
                        continue;
                    }
                },
                Err(e) => {
                    failures += 1;
                    eprintln!("{id}: {e}");
                    continue;
                }
            }
        } else {
            let out = Command::new(&bin)
                .arg("transcribe")
                .arg(flac)
                .arg("--json")
                .output();
            let out = match out {
                Ok(out) if out.status.success() => out,
                Ok(out) => {
                    failures += 1;
                    eprintln!("{id}: exit {:?}: {}", out.status.code(), String::from_utf8_lossy(&out.stderr).chars().take(160).collect::<String>());
                    continue;
                }
                Err(e) => {
                    failures += 1;
                    eprintln!("{id}: could not run {bin}: {e}");
                    continue;
                }
            };
            let parsed: Value = serde_json::from_slice(&out.stdout).unwrap_or(Value::Null);
            parsed["segments"]
                .as_array()
                .map(|segments| {
                    segments
                        .iter()
                        .filter_map(|s| s["text"].as_str())
                        .collect::<Vec<_>>()
                        .join(" ")
                })
                .unwrap_or_default()
        };
        let wall = started.elapsed().as_secs_f64();
        let reference_words = normalize(reference);
        let hypothesis_words = normalize(&hypothesis);
        let (sub, del, ins) = edit_counts(&reference_words, &hypothesis_words);
        let utt_errors = sub + del + ins;
        errors += utt_errors;
        ref_words += reference_words.len();
        sub_total += sub;
        del_total += del;
        ins_total += ins;
        audio_seconds += duration;
        process_seconds += wall;
        per_utterance.push(json!({
            "id": id,
            "reference": reference,
            "hypothesis": hypothesis.trim(),
            "audio_seconds": round(duration, 2),
            "wall_seconds": round(wall, 3),
            "ref_words": reference_words.len(),
            "errors": utt_errors,
            "wer": if reference_words.is_empty() { Value::Null } else { json!(round(utt_errors as f64 / reference_words.len() as f64, 4)) },
            "sub": sub, "del": del, "ins": ins,
        }));
        if (index + 1) % 10 == 0 {
            println!("  processed {}/{}", index + 1, selected.len());
        }
    }

    let wer = if ref_words == 0 { 0.0 } else { errors as f64 / ref_words as f64 };
    let mean_utt_wer = {
        let values: Vec<f64> = per_utterance.iter().filter_map(|u| u["wer"].as_f64()).collect();
        if values.is_empty() { 0.0 } else { values.iter().sum::<f64>() / values.len() as f64 }
    };
    let rtf = if audio_seconds > 0.0 { process_seconds / audio_seconds } else { 0.0 };
    let report = json!({
        "dataset": "LibriSpeech",
        "split_dir": split_dir,
        "pipeline": pipeline,
        "model": std::env::var("OPENSENSE_STT_MODEL").unwrap_or_else(|_| "configured STT backend".into()),
        "stt_url": std::env::var("OPENSENSE_STT_URL").unwrap_or_else(|_| "default".into()),
        "utterances": per_utterance.len(),
        "failures": failures,
        "wer": round(wer, 4),
        "mean_utterance_wer": round(mean_utt_wer, 4),
        "substitutions": sub_total,
        "deletions": del_total,
        "insertions": ins_total,
        "ref_words": ref_words,
        "audio_seconds": round(audio_seconds, 2),
        "processing_seconds": round(process_seconds, 2),
        "real_time_factor": round(rtf, 3),
        "throughput_audio_x": if rtf > 0.0 { round(1.0 / rtf, 2) } else { 0.0 },
        "per_utterance": per_utterance,
        "generated_at": chrono::Utc::now().to_rfc3339(),
    });
    let path = Path::new(&output);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).ok();
    }
    std::fs::write(path, serde_json::to_string_pretty(&report).unwrap()).unwrap();
    println!(
        "WER {:.4} (mean {:.4}), RTF {:.3}, {} utterances, {} failures",
        wer, mean_utt_wer, rtf, report["utterances"], failures
    );
    println!("wrote {output}");
}
