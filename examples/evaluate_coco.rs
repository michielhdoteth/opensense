//! Evaluate the native YOLOv8-style detector on a COCO val2017 subset.
//!
//! Computes COCO-style AP50 and AP@[.5:.95] (101-point interpolation) from
//! ground-truth instance annotations, and compares them with the published
//! Ultralytics YOLOv8n COCO val2017 numbers. The subset is a deterministic,
//! evenly spaced sample of annotated images, so results are reproducible but
//! are not the official full-val evaluation.
//!
//! Usage (requires the `onnx` feature and ORT_DYLIB_PATH):
//!   cargo run --release --locked --features onnx --example evaluate_coco -- \
//!     --instances benchmarks/data/coco/annotations/instances_val2017.json \
//!     --images benchmarks/data/coco/val2017 \
//!     --model models/yolo/yolov8n.onnx \
//!     --max-images 200 \
//!     --output benchmarks/results/coco-detection.json

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use opensense::inference::detection::{detect_image, Detection, COCO_CLASSES};
use opensense::inference::onnx::OnnxBackend;

fn arg_value(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

#[derive(Clone)]
struct GroundTruth {
    image_id: i64,
    category_id: i64,
    bbox: [f64; 4],
    crowd: bool,
}

fn iou(a: &[f64; 4], b: &[f64; 4]) -> f64 {
    let x1 = a[0].max(b[0]);
    let y1 = a[1].max(b[1]);
    let x2 = (a[0] + a[2]).min(b[0] + b[2]);
    let y2 = (a[1] + a[3]).min(b[1] + b[3]);
    let inter = (x2 - x1).max(0.0) * (y2 - y1).max(0.0);
    let area_a = a[2].max(0.0) * a[3].max(0.0);
    let area_b = b[2].max(0.0) * b[3].max(0.0);
    let union = area_a + area_b - inter;
    if union <= 0.0 {
        0.0
    } else {
        inter / union
    }
}

fn detection_box(d: &Detection) -> [f64; 4] {
    let [x1, y1, x2, y2] = d.bbox;
    [x1 as f64, y1 as f64, (x2 - x1) as f64, (y2 - y1) as f64]
}

/// COCO 101-point interpolated average precision for one class/IoU.
fn average_precision(preds: &[(f64, [f64; 4], i64)], gts: &[GroundTruth], iou_threshold: f64) -> f64 {
    if gts.is_empty() {
        return f64::NAN;
    }
    // Official COCO keeps at most 100 detections per image and category.
    let mut per_image: HashMap<i64, Vec<(f64, [f64; 4], i64)>> = HashMap::new();
    for pred in preds {
        per_image.entry(pred.2).or_default().push(*pred);
    }
    let mut capped: Vec<(f64, [f64; 4], i64)> = Vec::new();
    for (_, mut items) in per_image {
        items.sort_by(|a, b| b.0.total_cmp(&a.0));
        items.truncate(100);
        capped.extend(items);
    }
    let mut by_image: HashMap<i64, Vec<usize>> = HashMap::new();
    for (index, gt) in gts.iter().enumerate() {
        by_image.entry(gt.image_id).or_default().push(index);
    }
    let mut matched = vec![false; gts.len()];
    let mut ordered: Vec<&(f64, [f64; 4], i64)> = capped.iter().collect();
    ordered.sort_by(|a, b| b.0.total_cmp(&a.0));
    // true = TP, false = FP, in descending score order.
    let mut outcomes: Vec<bool> = Vec::new();
    for (_, bbox, image_id) in ordered {
        let mut best_iou = 0.0;
        let mut best: Option<usize> = None;
        for index in by_image.get(image_id).map(Vec::as_slice).unwrap_or(&[]) {
            let gt = &gts[*index];
            let overlap = iou(bbox, &gt.bbox);
            if overlap > best_iou {
                best_iou = overlap;
                best = Some(*index);
            }
        }
        match best {
            Some(index) if best_iou >= iou_threshold => {
                if gts[index].crowd {
                    // Matched to a crowd region: ignored, neither TP nor FP.
                } else if matched[index] {
                    outcomes.push(false);
                } else {
                    matched[index] = true;
                    outcomes.push(true);
                }
            }
            _ => outcomes.push(false),
        }
    }
    let total_gt = gts.iter().filter(|gt| !gt.crowd).count() as f64;
    if total_gt == 0.0 {
        return f64::NAN;
    }
    let mut recall = Vec::new();
    let mut precision = Vec::new();
    let (mut tp_acc, mut fp_acc) = (0.0, 0.0);
    for outcome in outcomes {
        if outcome {
            tp_acc += 1.0;
        } else {
            fp_acc += 1.0;
        }
        recall.push(tp_acc / total_gt);
        precision.push(tp_acc / (tp_acc + fp_acc));
    }
    let mut ap = 0.0;
    for step in 0..=100 {
        let level = step as f64 / 100.0;
        let best = recall
            .iter()
            .zip(precision.iter())
            .filter(|(r, _)| **r >= level)
            .map(|(_, p)| *p)
            .fold(0.0f64, f64::max);
        ap += best;
    }
    ap / 101.0
}

#[tokio::main]
async fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let instances = arg_value(&args, "--instances")
        .unwrap_or_else(|| "benchmarks/data/coco/annotations/instances_val2017.json".into());
    let images_dir = arg_value(&args, "--images")
        .unwrap_or_else(|| "benchmarks/data/coco/val2017".into());
    let model = arg_value(&args, "--model").unwrap_or_else(|| "models/yolo/yolov8n.onnx".into());
    let max_images: usize = arg_value(&args, "--max-images")
        .and_then(|v| v.parse().ok())
        .unwrap_or(200);
    let output = arg_value(&args, "--output")
        .unwrap_or_else(|| "benchmarks/results/coco-detection.json".into());
    let score_threshold: f32 = arg_value(&args, "--score-threshold")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.001);

    let text = std::fs::read_to_string(&instances)
        .unwrap_or_else(|e| panic!("cannot read {instances}: {e}"));
    let data: Value = serde_json::from_str(&text).unwrap_or_else(|e| panic!("invalid COCO json: {e}"));

    let mut file_names: HashMap<i64, String> = HashMap::new();
    for image in data["images"].as_array().unwrap() {
        file_names.insert(
            image["id"].as_i64().unwrap(),
            image["file_name"].as_str().unwrap().to_string(),
        );
    }
    let mut category_names: HashMap<i64, String> = HashMap::new();
    let mut name_to_category: HashMap<String, i64> = HashMap::new();
    for category in data["categories"].as_array().unwrap() {
        let id = category["id"].as_i64().unwrap();
        let name = category["name"].as_str().unwrap().to_string();
        category_names.insert(id, name.clone());
        name_to_category.insert(name, id);
    }
    let mut gts: Vec<GroundTruth> = Vec::new();
    for annotation in data["annotations"].as_array().unwrap() {
        let bbox = annotation["bbox"].as_array().unwrap();
        gts.push(GroundTruth {
            image_id: annotation["image_id"].as_i64().unwrap(),
            category_id: annotation["category_id"].as_i64().unwrap(),
            bbox: [
                bbox[0].as_f64().unwrap(),
                bbox[1].as_f64().unwrap(),
                bbox[2].as_f64().unwrap(),
                bbox[3].as_f64().unwrap(),
            ],
            crowd: annotation["iscrowd"].as_i64().unwrap_or(0) == 1,
        });
    }

    // Deterministic, evenly spaced subset of annotated images.
    let mut candidates: Vec<i64> = gts.iter().map(|gt| gt.image_id).collect();
    candidates.sort_unstable();
    candidates.dedup();
    let step = (candidates.len() / max_images.max(1)).max(1);
    let selected: Vec<i64> = candidates.iter().copied().step_by(step).take(max_images).collect();
    println!(
        "COCO val2017 subset: {} of {} annotated images (step {step})",
        selected.len(),
        candidates.len()
    );

    let backend = OnnxBackend::new(1);
    let model_path = PathBuf::from(&model);
    let mut predictions: Vec<(i64, f64, [f64; 4], i64)> = Vec::new();
    let mut failures = 0usize;
    let mut inference_ms: Vec<f64> = Vec::new();
    let wall_started = std::time::Instant::now();
    for (index, image_id) in selected.iter().enumerate() {
        let Some(file_name) = file_names.get(image_id) else { continue };
        let path = Path::new(&images_dir).join(file_name);
        let image = match image::open(&path) {
            Ok(image) => image.to_rgb8(),
            Err(e) => {
                failures += 1;
                eprintln!("skip {}: {e}", path.display());
                continue;
            }
        };
        let started = std::time::Instant::now();
        let result = detect_image(&backend, &model_path, &image, score_threshold, "cpu").await;
        inference_ms.push(started.elapsed().as_secs_f64() * 1000.0);
        match result {
            Ok(detections) => {
                for detection in detections {
                    // The model's 0..80 output index maps to the COCO class
                    // *name*; category ids are non-contiguous (1..90), so map
                    // through the name rather than index + 1.
                    let Some(label) = COCO_CLASSES.get(detection.class_id) else { continue };
                    let Some(category_id) = name_to_category.get(*label) else { continue };
                    predictions.push((
                        *category_id,
                        detection.score as f64,
                        detection_box(&detection),
                        *image_id,
                    ));
                }
            }
            Err(e) => {
                failures += 1;
                eprintln!("detector failed on {}: {e}", path.display());
            }
        }
        if (index + 1) % 50 == 0 {
            println!("  processed {}/{}", index + 1, selected.len());
        }
    }
    let selected_set: std::collections::HashSet<i64> = selected.iter().copied().collect();
    let subset_gts: Vec<GroundTruth> = gts
        .iter()
        .filter(|gt| selected_set.contains(&gt.image_id))
        .cloned()
        .collect();

    let iou_thresholds: Vec<f64> = (0..10).map(|i| 0.5 + 0.05 * i as f64).collect();
    let mut per_class: BTreeMap<String, Value> = BTreeMap::new();
    let mut ap_values: Vec<f64> = Vec::new();
    let mut ap50_values: Vec<f64> = Vec::new();
    let category_ids: std::collections::BTreeSet<i64> =
        subset_gts.iter().map(|gt| gt.category_id).collect();
    for category_id in category_ids {
        let class_gts: Vec<GroundTruth> = subset_gts
            .iter()
            .filter(|gt| gt.category_id == category_id)
            .cloned()
            .collect();
        let class_preds: Vec<(f64, [f64; 4], i64)> = predictions
            .iter()
            .filter(|(class_id, _, _, _)| *class_id == category_id)
            .map(|(_, score, bbox, image_id)| (*score, *bbox, *image_id))
            .collect();
        let ap50 = average_precision(&class_preds, &class_gts, 0.5);
        let mut ap_sum = 0.0;
        let mut ap_count = 0;
        for threshold in &iou_thresholds {
            let ap = average_precision(&class_preds, &class_gts, *threshold);
            if !ap.is_nan() {
                ap_sum += ap;
                ap_count += 1;
            }
        }
        if ap50.is_nan() || ap_count == 0 {
            continue;
        }
        let ap = ap_sum / ap_count as f64;
        ap_values.push(ap);
        ap50_values.push(ap50);
        let name = category_names
            .get(&category_id)
            .cloned()
            .unwrap_or_else(|| format!("category_{category_id}"));
        per_class.insert(
            name,
            json!({
                "ap50_95": round4(ap),
                "ap50": round4(ap50),
                "gt_instances": class_gts.iter().filter(|gt| !gt.crowd).count(),
                "predictions": class_preds.len(),
            }),
        );
    }
    let mean = |values: &[f64]| {
        if values.is_empty() {
            0.0
        } else {
            values.iter().sum::<f64>() / values.len() as f64
        }
    };
    // Cold = first inference (includes ONNX session and model load);
    // warm = every later image.
    let cold_ms = inference_ms.first().copied().unwrap_or(0.0);
    let warm: Vec<f64> = inference_ms.iter().skip(1).copied().collect();
    let warm_mean = mean(&warm);
    let timing = json!({
        "total_wall_seconds": round1(wall_started.elapsed().as_secs_f64()),
        "images_timed": inference_ms.len(),
        "cold_ms": round1(cold_ms),
        "warm_median_ms": round1(percentile(&warm, 0.5)),
        "warm_p95_ms": round1(percentile(&warm, 0.95)),
        "warm_mean_ms": round1(warm_mean),
        "images_per_second_warm": if warm_mean > 0.0 { round1(1000.0 / warm_mean) } else { 0.0 },
        "peak_working_set_mb": peak_working_set().map(|bytes| round1(bytes as f64 / 1_048_576.0)),
        "vram_mb": Value::Null,
        "vram_note": "CPU execution provider was used; no VRAM is consumed by this evaluation"
    });
    let report = json!({
        "dataset": "COCO val2017 (deterministic subset)",
        "subset_images": selected.len(),
        "subset_gt_instances": subset_gts.iter().filter(|gt| !gt.crowd).count(),
        "model": model,
        "score_threshold": score_threshold,
        "detector_failures": failures,
        "timing": timing,
        "map50_95": round4(mean(&ap_values)),
        "map50": round4(mean(&ap50_values)),
        "classes_evaluated": ap_values.len(),
        "per_class": per_class,
        "published_baseline": {
            "source": "Ultralytics YOLOv8 documentation (COCO val2017, 640)",
            "yolov8n_map50_95": 37.3,
            "yolov8n_map50": 50.2,
            "note": "Published full-val numbers; this subset is smaller and not directly comparable."
        },
        "generated_at": chrono::Utc::now().to_rfc3339(),
    });
    let path = Path::new(&output);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).ok();
    }
    std::fs::write(path, serde_json::to_string_pretty(&report).unwrap()).unwrap();
    println!(
        "mAP50-95 {:.4}  mAP50 {:.4}  over {} classes",
        report["map50_95"].as_f64().unwrap(),
        report["map50"].as_f64().unwrap(),
        report["classes_evaluated"]
    );
    println!("wrote {output}");
}

fn round4(value: f64) -> f64 {
    (value * 10000.0).round() / 10000.0
}

fn round1(value: f64) -> f64 {
    (value * 10.0).round() / 10.0
}

fn percentile(values: &[f64], p: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let index = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    sorted[index]
}

#[cfg(windows)]
fn peak_working_set() -> Option<u64> {
    use windows_sys::Win32::System::ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    unsafe {
        let mut counters: PROCESS_MEMORY_COUNTERS = std::mem::zeroed();
        counters.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
        let ok = GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb);
        if ok == 0 {
            None
        } else {
            Some(counters.PeakWorkingSetSize as u64)
        }
    }
}

#[cfg(not(windows))]
fn peak_working_set() -> Option<u64> {
    None
}
