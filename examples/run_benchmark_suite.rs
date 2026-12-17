//! Reproducible benchmark suite runner.
//!
//! Runs a JSON suite of CLI invocations (OpenSense or any external baseline
//! binary), repeats each case, extracts metrics from JSON output, checks
//! quality assertions, samples child peak working set on Windows, and writes
//! machine-readable results plus a Markdown summary.
//!
//! Usage:
//!   cargo run --release --locked --example run_benchmark_suite -- \
//!     --suite benchmarks/suites/pilot.json --output benchmarks/results/pilot

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use serde::Deserialize;
use serde_json::{json, Value};

#[derive(Debug, Deserialize)]
struct Suite {
    name: String,
    #[serde(default = "default_repeats")]
    repeats: usize,
    #[serde(default)]
    cases: Vec<Case>,
}

fn default_repeats() -> usize {
    3
}

#[derive(Debug, Deserialize)]
struct Case {
    id: String,
    /// Executable to run. Defaults to `--bin` (or the release OpenSense binary).
    #[serde(default)]
    bin: Option<String>,
    #[serde(default)]
    args: Vec<String>,
    /// Multi-step workload: each step runs in order and the repeat's wall time
    /// is the sum of its steps. Takes precedence over `args`.
    #[serde(default)]
    steps: Vec<Step>,
    /// Optional human note recorded with the result.
    #[serde(default)]
    note: Option<String>,
    /// Optional quality assertion over the parsed JSON output.
    #[serde(default)]
    quality: Option<Quality>,
}

#[derive(Debug, Deserialize)]
struct Step {
    args: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct Quality {
    /// Dot path into the JSON output, e.g. "summary" or "sampling.frames".
    field: String,
    /// Every substring must appear in the (stringified) field value.
    #[serde(default)]
    contains: Vec<String>,
    /// Numeric bounds for a numeric field.
    #[serde(default)]
    min: Option<f64>,
    #[serde(default)]
    max: Option<f64>,
}

fn arg_value(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

fn json_field<'a>(value: &'a Value, path: &str) -> Option<&'a Value> {
    let mut current = value;
    for part in path.split('.') {
        current = current.get(part)?;
    }
    Some(current)
}

#[cfg(windows)]
fn peak_working_set(pid: u32) -> Option<u64> {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::{
        OpenProcess, PROCESS_QUERY_INFORMATION, PROCESS_VM_READ,
    };
    unsafe {
        let handle = OpenProcess(PROCESS_QUERY_INFORMATION | PROCESS_VM_READ, 0, pid);
        if handle.is_null() {
            return None;
        }
        let mut counters: PROCESS_MEMORY_COUNTERS = std::mem::zeroed();
        counters.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
        let ok = GetProcessMemoryInfo(handle, &mut counters, counters.cb);
        CloseHandle(handle);
        if ok == 0 {
            None
        } else {
            Some(counters.PeakWorkingSetSize as u64)
        }
    }
}

#[cfg(not(windows))]
fn peak_working_set(_pid: u32) -> Option<u64> {
    None
}

/// Run one command, sampling the child's peak working set while it runs.
fn run_once(bin: &str, args: &[String]) -> Value {
    let started = Instant::now();
    let mut child = match Command::new(bin)
        .args(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(child) => child,
        Err(e) => {
            return json!({
                "status": "spawn_error",
                "error": e.to_string(),
                "wall_ms": ms(started.elapsed()),
            })
        }
    };
    let pid = child.id();
    let mut peak = 0u64;
    loop {
        if let Some(sample) = peak_working_set(pid) {
            peak = peak.max(sample);
        }
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) => std::thread::sleep(Duration::from_millis(25)),
            Err(_) => break,
        }
    }
    let output = match child.wait_with_output() {
        Ok(output) => output,
        Err(e) => {
            return json!({
                "status": "wait_error",
                "error": e.to_string(),
                "wall_ms": ms(started.elapsed()),
            })
        }
    };
    let wall_ms = ms(started.elapsed());
    let stdout = String::from_utf8_lossy(&output.stdout).to_string();
    let stderr = String::from_utf8_lossy(&output.stderr).to_string();
    let parsed: Option<Value> = serde_json::from_str(stdout.trim()).ok();
    let mut record = json!({
        "status": if output.status.success() { "ok" } else { "exit_error" },
        "exit_code": output.status.code(),
        "wall_ms": wall_ms,
        "peak_working_set_mb": if peak > 0 { json!(round1(peak as f64 / 1_048_576.0)) } else { Value::Null },
        "stderr_tail": tail(&stderr),
    });
    if let Some(value) = &parsed {
        record["output"] = value.clone();
        let mut metrics = BTreeMap::new();
        for path in [
            "timings.probe_ms",
            "timings.decode_select_ms",
            "timings.inference_ms",
            "timings.stt_ms",
            "timings.total_ms",
            "sampling.frames",
            "sampling.frames_decoded",
            "sampling.frames_dropped",
            "sampling.coverage_percent",
            "tokens.total_tokens",
        ] {
            if let Some(Value::Number(n)) = json_field(value, path) {
                metrics.insert(path.to_string(), json!(n));
            }
        }
        if let Some(Value::Bool(cached)) = json_field(value, "cached") {
            metrics.insert("cached".into(), json!(cached));
        }
        record["metrics"] = json!(metrics);
    } else {
        record["stdout_tail"] = json!(tail(&stdout));
    }
    record
}

fn tail(text: &str) -> String {
    let trimmed = text.trim();
    let chars: Vec<char> = trimmed.chars().collect();
    if chars.len() <= 400 {
        return trimmed.to_string();
    }
    chars[chars.len() - 400..].iter().collect()
}

fn ms(duration: Duration) -> f64 {
    round1(duration.as_secs_f64() * 1000.0)
}

fn round1(value: f64) -> f64 {
    (value * 10.0).round() / 10.0
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let index = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    sorted[index]
}

fn summarize(values: &[f64]) -> Value {
    if values.is_empty() {
        return Value::Null;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median = percentile(&sorted, 0.5);
    let mean = sorted.iter().sum::<f64>() / sorted.len() as f64;
    let variance = sorted.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / sorted.len() as f64;
    json!({
        "n": sorted.len(),
        "min": round1(sorted[0]),
        "median": round1(median),
        "p95": round1(percentile(&sorted, 0.95)),
        "max": round1(sorted[sorted.len() - 1]),
        "mean": round1(mean),
        "stddev": round1(variance.sqrt()),
    })
}

fn check_quality(quality: &Quality, output: &Value) -> Value {
    let Some(field) = json_field(output, &quality.field) else {
        return json!({"passed": false, "reason": format!("field '{}' missing", quality.field)});
    };
    let text = match field {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    };
    let mut checks = Vec::new();
    let mut passed = true;
    for expected in &quality.contains {
        let hit = text.to_lowercase().contains(&expected.to_lowercase());
        passed &= hit;
        checks.push(json!({"kind": "contains", "expected": expected, "matched": hit}));
    }
    if let Some(number) = field
        .as_f64()
        .or_else(|| match field {
            Value::Bool(flag) => Some(if *flag { 1.0 } else { 0.0 }),
            Value::Array(items) => items.first().and_then(Value::as_f64),
            _ => None,
        })
    {
        if let Some(min) = quality.min {
            let hit = number >= min;
            passed &= hit;
            checks.push(json!({"kind": "min", "expected": min, "actual": number, "matched": hit}));
        }
        if let Some(max) = quality.max {
            let hit = number <= max;
            passed &= hit;
            checks.push(json!({"kind": "max", "expected": max, "actual": number, "matched": hit}));
        }
    } else if quality.min.is_some() || quality.max.is_some() {
        passed = false;
        checks.push(json!({"kind": "numeric", "matched": false, "reason": "field is not numeric"}));
    }
    json!({"passed": passed, "field": quality.field, "value": field, "checks": checks})
}

fn resolve_bin(explicit: Option<&str>, suite_bin: Option<&str>) -> String {
    if let Some(bin) = explicit {
        return bin.to_string();
    }
    if let Some(bin) = suite_bin {
        return bin.to_string();
    }
    if let Ok(bin) = std::env::var("OPENSENSE_BIN") {
        return bin;
    }
    let exe = if cfg!(windows) { "opensense.exe" } else { "opensense" };
    PathBuf::from("target").join("release").join(exe).to_string_lossy().to_string()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let suite_path = arg_value(&args, "--suite")
        .unwrap_or_else(|| "benchmarks/suites/pilot.json".to_string());
    let output_dir = arg_value(&args, "--output")
        .unwrap_or_else(|| "benchmarks/results/pilot".to_string());
    let bin_override = arg_value(&args, "--bin");
    let repeats_override: Option<usize> =
        arg_value(&args, "--repeats").and_then(|v| v.parse().ok());

    let text = std::fs::read_to_string(&suite_path)
        .unwrap_or_else(|e| panic!("cannot read suite {suite_path}: {e}"));
    let suite: Suite =
        serde_json::from_str(&text).unwrap_or_else(|e| panic!("invalid suite {suite_path}: {e}"));
    let repeats = repeats_override.unwrap_or(suite.repeats).max(1);
    let output_dir = Path::new(&output_dir);
    std::fs::create_dir_all(output_dir).unwrap_or_else(|e| panic!("cannot create output dir: {e}"));

    println!(
        "suite '{}': {} case(s), {} repeat(s)",
        suite.name,
        suite.cases.len(),
        repeats
    );

    let mut case_results = Vec::new();
    for case in &suite.cases {
        let bin = resolve_bin(case.bin.as_deref(), bin_override.as_deref());
        let mut runs = Vec::new();
        for _ in 0..repeats {
            if case.steps.is_empty() {
                runs.push(run_once(&bin, &case.args));
            } else {
                let started = Instant::now();
                let mut steps = Vec::new();
                let mut step_failures = 0usize;
                for step in &case.steps {
                    let record = run_once(&bin, &step.args);
                    if record.get("status").and_then(Value::as_str) != Some("ok") {
                        step_failures += 1;
                    }
                    steps.push(record);
                }
                let mut record = json!({
                    "status": if step_failures == 0 { "ok" } else { "exit_error" },
                    "wall_ms": ms(started.elapsed()),
                    "steps": steps,
                });
                if let Some(last) = record["steps"].as_array().and_then(|s| s.last()).cloned() {
                    record["output"] = last.get("output").cloned().unwrap_or(Value::Null);
                    record["metrics"] = last.get("metrics").cloned().unwrap_or(Value::Null);
                }
                let peak = record["steps"]
                    .as_array()
                    .map(|steps| {
                        steps
                            .iter()
                            .filter_map(|s| s.get("peak_working_set_mb").and_then(Value::as_f64))
                            .fold(0.0f64, f64::max)
                    })
                    .unwrap_or(0.0);
                if peak > 0.0 {
                    record["peak_working_set_mb"] = json!(peak);
                }
                runs.push(record);
            }
        }
        let wall: Vec<f64> = runs
            .iter()
            .filter_map(|r| r.get("wall_ms").and_then(Value::as_f64))
            .collect();
        let peaks: Vec<f64> = runs
            .iter()
            .filter_map(|r| r.get("peak_working_set_mb").and_then(Value::as_f64))
            .collect();
        let failures = runs
            .iter()
            .filter(|r| r.get("status").and_then(Value::as_str) != Some("ok"))
            .count();
        let quality = case.quality.as_ref().and_then(|quality| {
            runs.last()
                .and_then(|r| r.get("output"))
                .map(|output| check_quality(quality, output))
        });
        let result = json!({
            "id": case.id,
            "bin": bin,
            "args": case.args,
            "note": case.note,
            "repeats": repeats,
            "failures": failures,
            "wall_ms": summarize(&wall),
            "peak_working_set_mb": summarize(&peaks),
            "quality": quality,
            "runs": runs,
        });
        let status = result["quality"]["passed"].as_bool().unwrap_or(failures == 0);
        println!(
            "  {:<32} wall median {:>10} ms  peak {:>8} MB  quality {}",
            case.id,
            result["wall_ms"]["median"],
            result["peak_working_set_mb"]["median"],
            if status { "pass" } else { "FAIL" }
        );
        case_results.push(result);
    }

    let report = json!({
        "suite": suite.name,
        "suite_path": suite_path,
        "generated_at": chrono::Utc::now().to_rfc3339(),
        "repeats": repeats,
        "cases": case_results,
    });
    let json_path = output_dir.join("results.json");
    std::fs::write(&json_path, serde_json::to_string_pretty(&report).unwrap())
        .unwrap_or_else(|e| panic!("cannot write {json_path:?}: {e}"));

    let mut csv = String::from("case,status,wall_median_ms,wall_p95_ms,peak_median_mb,quality\n");
    let mut summary = format!("# Benchmark suite: {}\n\n", suite.name);
    summary.push_str("| Case | Wall median (ms) | p95 (ms) | Peak WS (MB) | Quality |\n");
    summary.push_str("|---|---|---|---|---|\n");
    for case in report["cases"].as_array().unwrap() {
        let id = case["id"].as_str().unwrap_or("");
        let quality = case["quality"]["passed"].as_bool();
        let status = match quality {
            Some(true) => "pass",
            Some(false) => "fail",
            None => if case["failures"].as_u64().unwrap_or(0) == 0 { "pass" } else { "fail" },
        };
        csv.push_str(&format!(
            "{id},{status},{},{},{},{}\n",
            case["wall_ms"]["median"], case["wall_ms"]["p95"], case["peak_working_set_mb"]["median"], status
        ));
        summary.push_str(&format!(
            "| {id} | {} | {} | {} | {status} |\n",
            case["wall_ms"]["median"], case["wall_ms"]["p95"], case["peak_working_set_mb"]["median"]
        ));
    }
    std::fs::write(output_dir.join("results.csv"), csv).unwrap();
    std::fs::write(output_dir.join("summary.md"), summary).unwrap();
    println!("wrote {}", json_path.display());
}
