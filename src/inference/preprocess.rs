//! Shared preprocessing/postprocessing for native model runtimes.
//!
//! These are pure Rust tensor helpers used by the ONNX-backed
//! segment/track/ground/dnn paths: letterbox geometry, RGB -> NCHW
//! normalization, per-class non-maximum suppression and mask binarization.
//! Keeping them here means the model adapters stay thin and the math is unit
//! tested without weights or a GPU.

use crate::core::error::{OvError, OvResult};

/// A detected box in source-image coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct BoxDetection {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
    pub score: f32,
    pub class_id: usize,
}

impl BoxDetection {
    pub fn area(&self) -> f32 {
        (self.x2 - self.x1).max(0.0) * (self.y2 - self.y1).max(0.0)
    }
}

/// Geometry produced by letterboxing an image into a square model input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Letterbox {
    pub scale_num: u32,
    pub scale_den: u32,
    pub resized_width: u32,
    pub resized_height: u32,
    pub pad_x: u32,
    pub pad_y: u32,
    pub target_width: u32,
    pub target_height: u32,
}

impl Letterbox {
    /// Map a model-space box back to original-image coordinates.
    pub fn unbox(&self, x1: f32, y1: f32, x2: f32, y2: f32) -> (f32, f32, f32, f32) {
        let inverse = self.scale_den as f32 / self.scale_num as f32;
        (
            (x1 - self.pad_x as f32) * inverse,
            (y1 - self.pad_y as f32) * inverse,
            (x2 - self.pad_x as f32) * inverse,
            (y2 - self.pad_y as f32) * inverse,
        )
    }
}

/// Aspect-preserving resize + center padding into `target_width` x `target_height`.
pub fn letterbox(
    width: u32,
    height: u32,
    target_width: u32,
    target_height: u32,
) -> OvResult<Letterbox> {
    if width == 0 || height == 0 || target_width == 0 || target_height == 0 {
        return Err(OvError::config(
            "letterbox requires non-zero source and target dimensions",
        ));
    }
    // Integer scale ratio keeps geometry reproducible across platforms.
    let scale_num = target_width.min(target_height);
    let scale_den = width.max(height);
    let resized_width = ((width * scale_num) / scale_den).max(1).min(target_width);
    let resized_height = ((height * scale_num) / scale_den).max(1).min(target_height);
    Ok(Letterbox {
        scale_num,
        scale_den,
        resized_width,
        resized_height,
        pad_x: (target_width - resized_width) / 2,
        pad_y: (target_height - resized_height) / 2,
        target_width,
        target_height,
    })
}

/// Convert tightly packed RGB24 into a normalized NCHW f32 tensor.
pub fn to_nchw_rgb(
    rgb: &[u8],
    width: u32,
    height: u32,
    mean: [f32; 3],
    std: [f32; 3],
) -> OvResult<Vec<f32>> {
    let expected = width as usize * height as usize * 3;
    if rgb.len() != expected {
        return Err(OvError::config(format!(
            "RGB buffer is {} bytes but {width}x{height} requires {expected}",
            rgb.len()
        )));
    }
    let plane = width as usize * height as usize;
    let mut out = vec![0f32; plane * 3];
    for (i, px) in rgb.chunks_exact(3).enumerate() {
        for c in 0..3 {
            out[c * plane + i] = (px[c] as f32 / 255.0 - mean[c]) / std[c];
        }
    }
    Ok(out)
}

fn iou(a: &BoxDetection, b: &BoxDetection) -> f32 {
    let x1 = a.x1.max(b.x1);
    let y1 = a.y1.max(b.y1);
    let x2 = a.x2.min(b.x2);
    let y2 = a.y2.min(b.y2);
    let inter = (x2 - x1).max(0.0) * (y2 - y1).max(0.0);
    let union = a.area() + b.area() - inter;
    if union <= 0.0 {
        0.0
    } else {
        inter / union
    }
}

/// Per-class non-maximum suppression; returns indices kept, best first.
pub fn nms(boxes: &[BoxDetection], iou_threshold: f32) -> Vec<usize> {
    let mut order: Vec<usize> = (0..boxes.len()).collect();
    order.sort_by(|&a, &b| {
        boxes[b]
            .score
            .partial_cmp(&boxes[a].score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut kept: Vec<usize> = Vec::new();
    for idx in order {
        let candidate = &boxes[idx];
        let suppressed = kept.iter().any(|&k| {
            boxes[k].class_id == candidate.class_id
                && candidate.score > 0.0
                && iou(&boxes[k], candidate) > iou_threshold
        });
        if !suppressed {
            kept.push(idx);
        }
    }
    kept
}

/// Threshold a float mask (row-major, `width` x `height`) into 0/1 bytes.
pub fn binarize_mask(mask: &[f32], width: u32, height: u32, threshold: f32) -> OvResult<Vec<u8>> {
    let expected = width as usize * height as usize;
    if mask.len() != expected {
        return Err(OvError::config(format!(
            "mask has {} values but {width}x{height} requires {expected}",
            mask.len()
        )));
    }
    Ok(mask
        .iter()
        .map(|v| u8::from(*v >= threshold))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn letterbox_keeps_aspect_and_centers_padding() {
        let lb = letterbox(1280, 720, 640, 640).unwrap();
        assert_eq!(lb.resized_width, 640);
        assert_eq!(lb.resized_height, 360);
        assert_eq!(lb.pad_x, 0);
        assert_eq!(lb.pad_y, 140);
        let (x1, y1, x2, y2) = lb.unbox(0.0, 140.0, 640.0, 500.0);
        assert_eq!((x1, y1, x2, y2), (0.0, 0.0, 1280.0, 720.0));
        assert!(letterbox(0, 10, 640, 640).is_err());
    }

    #[test]
    fn nchw_normalizes_channels_into_planes() {
        let rgb = [255u8, 0, 0, 0, 255, 0];
        let tensor = to_nchw_rgb(&rgb, 2, 1, [0.0; 3], [1.0; 3]).unwrap();
        assert_eq!(tensor.len(), 6);
        assert!((tensor[0] - 1.0).abs() < 1e-6);
        assert!((tensor[1] - 0.0).abs() < 1e-6);
        assert!((tensor[3] - 1.0).abs() < 1e-6);
        assert!(to_nchw_rgb(&[0, 0], 1, 1, [0.0; 3], [1.0; 3]).is_err());
    }

    #[test]
    fn nms_suppresses_overlaps_per_class() {
        let boxes = [
            BoxDetection { x1: 0.0, y1: 0.0, x2: 10.0, y2: 10.0, score: 0.9, class_id: 0 },
            BoxDetection { x1: 1.0, y1: 1.0, x2: 11.0, y2: 11.0, score: 0.8, class_id: 0 },
            BoxDetection { x1: 1.0, y1: 1.0, x2: 11.0, y2: 11.0, score: 0.7, class_id: 1 },
            BoxDetection { x1: 50.0, y1: 50.0, x2: 60.0, y2: 60.0, score: 0.6, class_id: 0 },
        ];
        let kept = nms(&boxes, 0.5);
        assert_eq!(kept, vec![0, 2, 3]);
    }

    #[test]
    fn mask_binarization_checks_shape() {
        let mask = [0.1f32, 0.4, 0.5, 0.9];
        assert_eq!(binarize_mask(&mask, 2, 2, 0.5).unwrap(), vec![0, 0, 1, 1]);
        assert!(binarize_mask(&mask, 3, 2, 0.5).is_err());
    }
}
