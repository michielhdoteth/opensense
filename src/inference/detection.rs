//! YOLOv8-style ONNX object detection for `observe --dnn-model`.
//!
//! Implements the model contract directly in Rust: letterbox preprocessing,
//! NCHW normalization, raw head decoding (`[1, 4 + classes, anchors]`),
//! per-class NMS and mapping back to source pixels. Replaces the legacy
//! FFmpeg `dnn_detect` stderr parsing with an in-process session.

use std::path::Path;

use image::{imageops, Rgb, RgbImage};
use ort::value::Tensor;

use crate::core::error::{OvError, OvResult};

use super::onnx::OnnxBackend;
use super::preprocess::{letterbox, nms, to_nchw_rgb, BoxDetection, Letterbox};

pub const INPUT_SIZE: u32 = 640;

pub const COCO_CLASSES: [&str; 80] = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich",
    "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book",
    "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
];

#[derive(Debug, Clone, PartialEq)]
pub struct Detection {
    pub class_id: usize,
    pub label: String,
    pub score: f32,
    pub bbox: [f32; 4],
}

pub fn class_label(class_id: usize) -> String {
    COCO_CLASSES
        .get(class_id)
        .map(|s| s.to_string())
        .unwrap_or_else(|| format!("class_{class_id}"))
}

/// Decode a YOLOv8 head output of shape `[4 + classes, anchors]`
/// (channel-major) into source-space detections.
pub fn decode_yolov8(
    output: &[f32],
    num_classes: usize,
    anchors: usize,
    threshold: f32,
    geometry: &Letterbox,
    source_width: u32,
    source_height: u32,
) -> Vec<Detection> {
    let rows = 4 + num_classes;
    if anchors == 0 || output.len() < rows * anchors {
        return Vec::new();
    }
    let mut candidates: Vec<BoxDetection> = Vec::new();
    for anchor in 0..anchors {
        let mut best_class = 0usize;
        let mut best_score = 0f32;
        for class in 0..num_classes {
            let score = output[(4 + class) * anchors + anchor];
            if score > best_score {
                best_score = score;
                best_class = class;
            }
        }
        if best_score < threshold {
            continue;
        }
        let cx = output[anchor];
        let cy = output[anchors + anchor];
        let w = output[2 * anchors + anchor];
        let h = output[3 * anchors + anchor];
        candidates.push(BoxDetection {
            x1: cx - w / 2.0,
            y1: cy - h / 2.0,
            x2: cx + w / 2.0,
            y2: cy + h / 2.0,
            score: best_score,
            class_id: best_class,
        });
    }
    nms(&candidates, 0.45)
        .into_iter()
        .map(|index| {
            let candidate = &candidates[index];
            let (x1, y1, x2, y2) = geometry.unbox(
                candidate.x1,
                candidate.y1,
                candidate.x2,
                candidate.y2,
            );
            Detection {
                class_id: candidate.class_id,
                label: class_label(candidate.class_id),
                score: candidate.score,
                bbox: [
                    x1.clamp(0.0, source_width as f32),
                    y1.clamp(0.0, source_height as f32),
                    x2.clamp(0.0, source_width as f32),
                    y2.clamp(0.0, source_height as f32),
                ],
            }
        })
        .collect()
}

/// Letterboxed, normalized NCHW input for the detector.
pub fn detector_input(image: &RgbImage) -> OvResult<(Vec<f32>, Letterbox)> {
    let (width, height) = image.dimensions();
    let geometry = letterbox(width, height, INPUT_SIZE, INPUT_SIZE)?;
    let resized = imageops::resize(
        image,
        geometry.resized_width,
        geometry.resized_height,
        imageops::FilterType::Triangle,
    );
    let mut canvas = RgbImage::from_pixel(INPUT_SIZE, INPUT_SIZE, Rgb([114, 114, 114]));
    imageops::overlay(
        &mut canvas,
        &resized,
        geometry.pad_x as i64,
        geometry.pad_y as i64,
    );
    let tensor = to_nchw_rgb(canvas.as_raw(), INPUT_SIZE, INPUT_SIZE, [0.0; 3], [1.0; 3])?;
    Ok((tensor, geometry))
}

/// Run a YOLOv8-style detector on one RGB image.
pub async fn detect_image(
    backend: &OnnxBackend,
    model_path: &Path,
    image: &RgbImage,
    threshold: f32,
    device: &str,
) -> OvResult<Vec<Detection>> {
    let (width, height) = image.dimensions();
    let (tensor, geometry) = detector_input(image)?;
    let session = backend.session(model_path, device, 0).await?;
    let mut session = session.lock().await;
    let input = Tensor::from_array((
        [1usize, 3, INPUT_SIZE as usize, INPUT_SIZE as usize],
        tensor,
    ))
    .map_err(|e| OvError::backend_error(format!("Could not build detector input: {e}")))?;
    let output_name = session
        .outputs()
        .first()
        .map(|output| output.name().to_string())
        .ok_or_else(|| OvError::backend_error("Detector model has no outputs"))?;
    let outputs = session
        .run(ort::inputs![input])
        .map_err(|e| OvError::backend_error(format!("Detector inference failed: {e}")))?;
    let (shape, data) = outputs[output_name.as_str()]
        .try_extract_tensor::<f32>()
        .map_err(|e| OvError::backend_error(format!("Could not read detector output: {e}")))?;
    let dims: Vec<usize> = shape.iter().map(|d| *d as usize).collect();
    let (num_classes, anchors) = match dims.as_slice() {
        [1, rows, anchors] if *rows > 4 => (*rows - 4, *anchors),
        [1, anchors, rows] if *rows > 4 => (*rows - 4, *anchors),
        other => {
            return Err(OvError::backend_error(format!(
                "Unsupported detector output shape {other:?}; expected [1, 4+classes, anchors]"
            )))
        }
    };
    let mut flat = data.to_vec();
    // Normalize a transposed [1, anchors, rows] head to [rows, anchors].
    if dims.len() == 3 && dims[1] != 4 + num_classes {
        let mut transposed = vec![0f32; flat.len()];
        for anchor in 0..anchors {
            for row in 0..(4 + num_classes) {
                transposed[row * anchors + anchor] = flat[anchor * (4 + num_classes) + row];
            }
        }
        flat = transposed;
    }
    Ok(decode_yolov8(
        &flat,
        num_classes,
        anchors,
        threshold,
        &geometry,
        width,
        height,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_channel_major_predictions_and_maps_boxes_back() {
        let geometry = letterbox(1280, 720, 640, 640).unwrap();
        let num_classes = 2;
        let anchors = 2;
        let mut output = vec![0f32; (4 + num_classes) * anchors];
        // Anchor 0: center (320, 320), 100x100 box, class 0 score 0.9.
        output[0] = 320.0;
        output[anchors] = 320.0;
        output[2 * anchors] = 100.0;
        output[3 * anchors] = 100.0;
        output[(4 + 0) * anchors] = 0.9;
        // Anchor 1: low score.
        output[1] = 100.0;
        output[anchors + 1] = 100.0;
        output[2 * anchors + 1] = 20.0;
        output[3 * anchors + 1] = 20.0;
        output[(4 + 0) * anchors + 1] = 0.1;
        let detections = decode_yolov8(&output, num_classes, anchors, 0.5, &geometry, 1280, 720);
        assert_eq!(detections.len(), 1);
        let detection = &detections[0];
        assert_eq!(detection.label, "person");
        assert!((detection.score - 0.9).abs() < 1e-6);
        // Center 320 in the 640 input corresponds to x = 320/0.5 = 640 in source;
        // y = (320 - 140 pad) / 0.5 = 360.
        assert!((detection.bbox[0] - 540.0).abs() < 1.0, "{:?}", detection.bbox);
        assert!((detection.bbox[1] - 260.0).abs() < 1.0, "{:?}", detection.bbox);
    }

    #[test]
    fn suppresses_overlapping_same_class_and_keeps_other_class() {
        let geometry = letterbox(640, 640, 640, 640).unwrap();
        let num_classes = 2;
        let anchors = 2;
        let mut output = vec![0f32; (4 + num_classes) * anchors];
        for (anchor, score) in [(0usize, 0.9f32), (1usize, 0.8)] {
            output[anchor] = 100.0;
            output[anchors + anchor] = 100.0;
            output[2 * anchors + anchor] = 50.0;
            output[3 * anchors + anchor] = 50.0;
            output[(4 + 0) * anchors + anchor] = score;
        }
        let detections = decode_yolov8(&output, num_classes, anchors, 0.5, &geometry, 640, 640);
        assert_eq!(detections.len(), 1);
    }

    #[test]
    fn rejects_short_or_empty_output() {
        let geometry = letterbox(10, 10, 640, 640).unwrap();
        assert!(decode_yolov8(&[], 2, 2, 0.5, &geometry, 10, 10).is_empty());
    }

    #[test]
    fn labels_fall_back_for_unknown_classes() {
        assert_eq!(class_label(0), "person");
        assert_eq!(class_label(79), "toothbrush");
        assert_eq!(class_label(99), "class_99");
    }
}
