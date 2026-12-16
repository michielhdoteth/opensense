//! Evaluate recorded OCR-card reports against `benchmarks/scenarios/ocr-card.json`.
//!
//! Pure Rust replacement for ad-hoc checks: reads the native and legacy CLI JSON
//! outputs from `benchmarks/reports/real/` and writes a machine-readable gate
//! report. No model or network access is required.
//!
//! Usage:
//!   cargo run --example evaluate_ocr -- \
//!     --scenario benchmarks/scenarios/ocr-card.json \
//!     --reports benchmarks/reports/real \
//!     --output benchmarks/reports/real/quality-ocr-card.json

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{json, Value};

fn arg_value(args: &[String], name: &str, default: &str) -> String {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .cloned()
        .unwrap_or_else(|| default.to_string())
}

fn read_json(path: &Path) -> Result<Value, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
}

fn text_field(report: &Value) -> String {
    report
        .get("description")
        .and_then(|v| v.as_str())
        .or_else(|| report.get("answer").and_then(|v| v.as_str()))
        .unwrap_or("")
        .to_string()
}

fn matched_substrings(text: &str, expected: &[String]) -> (Vec<Value>, bool) {
    let haystack = text.to_lowercase();
    let checks: Vec<Value> = expected
        .iter()
        .map(|s| {
            let present = haystack.contains(&s.to_lowercase());
            json!({"substring": s, "matched": present})
        })
        .collect();
    let all = checks.iter().all(|c| c["matched"].as_bool().unwrap_or(false));
    (checks, all)
}

fn evaluate_variant(
    _name: &str,
    reports_dir: &Path,
    scenario: &Value,
    files: &[(&str, &str, Option<&str>)],
) -> Value {
    let questions = scenario["annotations"]["questions"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    let ocr_strings: Vec<String> = scenario["annotations"]["ocr_strings"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                .collect()
        })
        .unwrap_or_default();

    let mut runs = Vec::new();
    let mut question_results = Vec::new();
    let mut readtext: Option<Value> = None;

    for (kind, file, qid) in files {
        let path = reports_dir.join(file);
        let report = match read_json(&path) {
            Ok(v) => v,
            Err(e) => {
                runs.push(json!({"kind": kind, "file": file, "status": "missing", "error": e}));
                continue;
            }
        };
        let text = text_field(&report);
        let tokens = report.get("tokens").cloned().unwrap_or(Value::Null);
        runs.push(json!({
            "kind": kind,
            "file": file,
            "text": text,
            "tokens": tokens,
        }));
        if *kind == "ask" {
            if let Some(qid) = qid {
                if let Some(question) = questions.iter().find(|q| q["id"].as_str() == Some(*qid))
                {
                    let expected: Vec<String> = question["expected_answer_substrings"]
                        .as_array()
                        .map(|arr| {
                            arr.iter()
                                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                                .collect()
                        })
                        .unwrap_or_default();
                    let (checks, passed) = matched_substrings(&text, &expected);
                    question_results.push(json!({
                        "id": qid,
                        "question": question["question"],
                        "file": file,
                        "answer": text,
                        "expected_substrings": checks,
                        "passed": passed,
                    }));
                }
            }
        }
        if *kind == "observe_read_text" {
            readtext = Some(report);
        }
    }

    let answer_total = question_results.len();
    let answer_passed = question_results
        .iter()
        .filter(|r| r["passed"].as_bool().unwrap_or(false))
        .count();
    let answer_accuracy = if answer_total > 0 {
        answer_passed as f64 / answer_total as f64
    } else {
        0.0
    };

    let (ocr_checks, ocr_passed_count, text_detected) = match &readtext {
        Some(report) => {
            let detected: Vec<String> = report["text_detected"]
                .as_array()
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str().map(|s| s.to_string()))
                        .collect()
                })
                .unwrap_or_default();
            let description = text_field(report);
            let combined = format!(
                "{} {}",
                description,
                detected.join(" ")
            );
            let lower_desc = description.to_lowercase();
            let lower_detected = detected.join(" ").to_lowercase();
            let checks: Vec<Value> = ocr_strings
                .iter()
                .map(|s| {
                    let needle = s.to_lowercase();
                    let in_report = combined.to_lowercase().contains(&needle);
                    json!({
                        "ocr_string": s,
                        "matched": in_report,
                        "in_description": lower_desc.contains(&needle),
                        "in_text_detected": lower_detected.contains(&needle),
                    })
                })
                .collect();
            let passed = checks
                .iter()
                .filter(|c| c["matched"].as_bool().unwrap_or(false))
                .count();
            (checks, passed, detected)
        }
        None => (Vec::new(), 0, Vec::new()),
    };
    let ocr_total = ocr_strings.len();
    let ocr_string_accuracy = if ocr_total > 0 {
        ocr_passed_count as f64 / ocr_total as f64
    } else {
        0.0
    };

    let ocr_min = scenario["quality_gate"]["ocr_string_accuracy_min"]
        .as_f64()
        .unwrap_or(1.0);
    let answer_min = scenario["quality_gate"]["answer_accuracy_min"]
        .as_f64()
        .unwrap_or(1.0);
    json!({
        "runs": runs,
        "questions": question_results,
        "answer_passed": answer_passed,
        "answer_total": answer_total,
        "answer_accuracy": answer_accuracy,
        "ocr_strings": ocr_checks,
        "ocr_string_accuracy": ocr_string_accuracy,
        "text_detected": text_detected,
        "quality_gate": {
            "ocr_string_accuracy_min": ocr_min,
            "answer_accuracy_min": answer_min,
            "ocr_gate_passed": ocr_string_accuracy >= ocr_min,
            "answer_gate_passed": answer_accuracy >= answer_min,
            "passed": ocr_string_accuracy >= ocr_min && answer_accuracy >= answer_min,
        },
    })
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let scenario_path = PathBuf::from(arg_value(
        &args,
        "--scenario",
        "benchmarks/scenarios/ocr-card.json",
    ));
    let reports_dir = PathBuf::from(arg_value(
        &args,
        "--reports",
        "benchmarks/reports/real",
    ));
    let output_path = PathBuf::from(arg_value(
        &args,
        "--output",
        "benchmarks/reports/real/quality-ocr-card.json",
    ));

    let scenario = match read_json(&scenario_path) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("Error: {e}");
            std::process::exit(1);
        }
    };

    let variants = [
        (
            "native",
            vec![
                ("ask", "ask-ocr-q1-native.json", Some("error_code")),
                ("ask", "ask-ocr-q2-native.json", Some("secondary_message")),
                ("observe_read_text", "observe-readtext-ocr-native.json", None),
                ("observe", "observe-ocr-native.json", None),
            ],
        ),
        (
            "legacy",
            vec![
                ("ask", "ask-ocr-q1-legacy.json", Some("error_code")),
                ("ask", "ask-ocr-q2-legacy.json", Some("secondary_message")),
                ("observe_read_text", "observe-readtext-ocr-legacy.json", None),
            ],
        ),
    ];

    let mut variant_results = serde_json::Map::new();
    for (name, files) in &variants {
        variant_results.insert(
            name.to_string(),
            evaluate_variant(name, &reports_dir, &scenario, files),
        );
    }

    let combined = json!({
        "scenario": scenario["name"],
        "fixture": scenario["fixture"],
        "generated_at": chrono::Utc::now().to_rfc3339(),
        "evaluator": "examples/evaluate_ocr.rs",
        "model": "SmolVLM-500M-Instruct-Q8_0 + mmproj-Q8_0 via llama-server build 12211",
        "evaluation_note": "OCR gate checks whether each expected string appears (case-insensitive) in the read-text description or text_detected list; answer gate checks expected substrings in each ask description. Both thresholds are 1.0 in the scenario.",
        "variants": Value::Object(variant_results),
        "overall": {
            "native_ocr_gate_passed": false,
            "native_answer_gate_passed": false,
            "legacy_ocr_gate_passed": false,
            "legacy_answer_gate_passed": false,
            "passed": false,
            "note": "Filled from variant gates below; see per-variant quality_gate fields for computed values."
        }
    });

    let mut report = combined;
    for variant in ["native", "legacy"] {
        let v = report["variants"][variant].clone();
        let ocr = v["quality_gate"]["ocr_gate_passed"].as_bool().unwrap_or(false);
        let answer = v["quality_gate"]["answer_gate_passed"].as_bool().unwrap_or(false);
        report["overall"][format!("{variant}_ocr_gate_passed")] = json!(ocr);
        report["overall"][format!("{variant}_answer_gate_passed")] = json!(answer);
    }
    let overall = report["overall"]["native_ocr_gate_passed"].as_bool().unwrap_or(false)
        && report["overall"]["native_answer_gate_passed"].as_bool().unwrap_or(false)
        && report["overall"]["legacy_ocr_gate_passed"].as_bool().unwrap_or(false)
        && report["overall"]["legacy_answer_gate_passed"].as_bool().unwrap_or(false);
    report["overall"]["passed"] = json!(overall);

    let text = serde_json::to_string_pretty(&report).expect("serialize report") + "\n";
    if let Some(parent) = output_path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    if let Err(e) = fs::write(&output_path, &text) {
        eprintln!("Error writing {}: {e}", output_path.display());
        std::process::exit(1);
    }
    println!("{text}");
    println!("Wrote {}", output_path.display());
}
