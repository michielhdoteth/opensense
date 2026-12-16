//! MobileSAM ONNX pipeline (image encoder + prompt decoder).
//!
//! Prompted segmentation in the native runtime: the encoder runs once per
//! image and the decoder runs per point/box prompt. Masks are returned at the
//! source resolution. Text-prompted SAM 3 remains a separate model target.

use std::path::PathBuf;

use image::{imageops, RgbImage};
use ort::value::Tensor;

use crate::core::error::{OvError, OvResult};

use super::onnx::OnnxBackend;
use super::preprocess::{binarize_mask, to_nchw_rgb};

pub const INPUT_SIZE: u32 = 1024;
const MASK_SIDE: usize = 256;
const MEAN: [f32; 3] = [123.675, 116.28, 103.53];
const STD: [f32; 3] = [58.395, 57.12, 57.375];

#[derive(Debug)]
pub struct SamEmbedding {
    embedding: Vec<f32>,
    pub width: u32,
    pub height: u32,
    pub resized_width: u32,
    pub resized_height: u32,
}

#[derive(Debug, Clone)]
pub struct SamMask {
    pub mask: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub score: f32,
    pub bbox: Option<[f32; 4]>,
}

impl SamMask {
    pub fn area(&self) -> usize {
        self.mask.iter().filter(|v| **v > 0).count()
    }
}

pub struct SamModel {
    backend: OnnxBackend,
    encoder: PathBuf,
    decoder: PathBuf,
    device: String,
}

fn bilinear(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    let mut out = vec![0f32; dw.saturating_mul(dh)];
    if sw == 0 || sh == 0 || dw == 0 || dh == 0 {
        return out;
    }
    let x_ratio = if dw > 1 { (sw - 1) as f32 / (dw - 1) as f32 } else { 0.0 };
    let y_ratio = if dh > 1 { (sh - 1) as f32 / (dh - 1) as f32 } else { 0.0 };
    for y in 0..dh {
        let sy = y as f32 * y_ratio;
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let fy = sy - y0 as f32;
        for x in 0..dw {
            let sx = x as f32 * x_ratio;
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let fx = sx - x0 as f32;
            let top = src[y0 * sw + x0] * (1.0 - fx) + src[y0 * sw + x1] * fx;
            let bottom = src[y1 * sw + x0] * (1.0 - fx) + src[y1 * sw + x1] * fx;
            out[y * dw + x] = top * (1.0 - fy) + bottom * fy;
        }
    }
    out
}

/// SAM's stability score: high-confidence area over the permissive area.
/// Predicted IoU alone ranked an over-segmented mask first in parity tests.
fn stability(logits: &[f32]) -> f32 {
    let high = logits.iter().filter(|v| **v > 1.0).count() as f32;
    let low = logits.iter().filter(|v| **v > -1.0).count().max(1) as f32;
    high / low
}

fn bbox_from_mask(mask: &[u8], width: u32, height: u32) -> Option<[f32; 4]> {
    let mut min_x = width;
    let mut min_y = height;
    let mut max_x = 0u32;
    let mut max_y = 0u32;
    let mut found = false;
    for y in 0..height {
        for x in 0..width {
            if mask[(y * width + x) as usize] > 0 {
                found = true;
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
            }
        }
    }
    if found {
        Some([
            min_x as f32,
            min_y as f32,
            (max_x + 1) as f32,
            (max_y + 1) as f32,
        ])
    } else {
        None
    }
}

impl SamModel {
    pub fn new(
        encoder: impl Into<PathBuf>,
        decoder: impl Into<PathBuf>,
        max_sessions: usize,
        device: impl Into<String>,
    ) -> Self {
        SamModel {
            backend: OnnxBackend::new(max_sessions),
            encoder: encoder.into(),
            decoder: decoder.into(),
            device: device.into(),
        }
    }

    /// Encode an RGB image once; the result is reused for every prompt.
    pub async fn embed(&self, image: &RgbImage) -> OvResult<SamEmbedding> {
        let (width, height) = image.dimensions();
        if width == 0 || height == 0 {
            return Err(OvError::config("cannot embed an empty image"));
        }
        let scale = INPUT_SIZE as f64 / width.max(height) as f64;
        let resized_width = ((width as f64 * scale).round() as u32).clamp(1, INPUT_SIZE);
        let resized_height = ((height as f64 * scale).round() as u32).clamp(1, INPUT_SIZE);
        let resized = imageops::resize(
            image,
            resized_width,
            resized_height,
            imageops::FilterType::Triangle,
        );
        let mut canvas = vec![0u8; (INPUT_SIZE * INPUT_SIZE * 3) as usize];
        for y in 0..resized_height {
            for x in 0..resized_width {
                let pixel = resized.get_pixel(x, y);
                let offset = ((y * INPUT_SIZE + x) * 3) as usize;
                canvas[offset..offset + 3].copy_from_slice(&pixel.0[..3]);
            }
        }
        let tensor_data = to_nchw_rgb(
            &canvas,
            INPUT_SIZE,
            INPUT_SIZE,
            MEAN.map(|m| m / 255.0),
            STD.map(|s| s / 255.0),
        )?;

        let session = self.backend.session(&self.encoder, &self.device, 0).await?;
        let mut session = session.lock().await;
        let tensor = Tensor::from_array((
            [1usize, 3, INPUT_SIZE as usize, INPUT_SIZE as usize],
            tensor_data,
        ))
        .map_err(|e| OvError::backend_error(format!("Could not build SAM image tensor: {e}")))?;
        let outputs = session
            .run(ort::inputs![tensor])
            .map_err(|e| OvError::backend_error(format!("SAM encoder failed: {e}")))?;
        let (_shape, data) = outputs["embedding"]
            .try_extract_tensor::<f32>()
            .map_err(|e| OvError::backend_error(format!("Could not read SAM embedding: {e}")))?;
        Ok(SamEmbedding {
            embedding: data.to_vec(),
            width,
            height,
            resized_width,
            resized_height,
        })
    }

    /// Segment with point prompts `(x, y, positive)` in source-image pixels.
    pub async fn segment(
        &self,
        embedding: &SamEmbedding,
        points: &[(f32, f32, bool)],
    ) -> OvResult<SamMask> {
        self.segment_with_index(embedding, points, None).await
    }

    /// Like [`SamModel::segment`], but `mask_index` forces one of the four
    /// decoder masks (0 = single-mask output, 1-3 = multimask outputs).
    pub async fn segment_with_index(
        &self,
        embedding: &SamEmbedding,
        points: &[(f32, f32, bool)],
        mask_index: Option<usize>,
    ) -> OvResult<SamMask> {
        if points.is_empty() {
            return Err(OvError::config(
                "SAM requires at least one point prompt (x, y, positive)",
            ));
        }
        let scale_x = embedding.resized_width as f32 / embedding.width as f32;
        let scale_y = embedding.resized_height as f32 / embedding.height as f32;
        let mut coords: Vec<f32> = Vec::with_capacity((points.len() + 1) * 3);
        for (x, y, positive) in points {
            coords.extend([
                x * scale_x,
                y * scale_y,
                if *positive { 1.0 } else { 0.0 },
            ]);
        }
        // SAM's decoder expects one trailing padding point when no box is given.
        coords.extend([0.0, 0.0, -1.0]);
        let n = points.len();

        let session = self.backend.session(&self.decoder, &self.device, 0).await?;
        let mut session = session.lock().await;
        let embedding_tensor = Tensor::from_array(([1usize, 256, 64, 64], embedding.embedding.clone()))
            .map_err(|e| OvError::backend_error(format!("Could not build SAM embedding tensor: {e}")))?;
        let points_tensor = Tensor::from_array(([1usize, n + 1, 3usize], coords))
            .map_err(|e| OvError::backend_error(format!("Could not build SAM points tensor: {e}")))?;
        let outputs = session
            .run(ort::inputs![embedding_tensor, points_tensor])
            .map_err(|e| OvError::backend_error(format!("SAM decoder failed: {e}")))?;
        let (_shape, data) = outputs["masks"]
            .try_extract_tensor::<f32>()
            .map_err(|e| OvError::backend_error(format!("Could not read SAM masks: {e}")))?;

        let per_mask = MASK_SIDE * MASK_SIDE;
        if data.len() < 4 * per_mask + 4 {
            return Err(OvError::backend_error(format!(
                "SAM decoder returned {} values, expected at least {}",
                data.len(),
                4 * per_mask + 4
            )));
        }
        let ious = &data[4 * per_mask..4 * per_mask + 4];
        // One point -> choose the best of the three multimask outputs; several
        // points -> the decoder's single-mask output.
        let chosen = match mask_index {
            Some(index) if index < 4 => index,
            Some(index) => {
                return Err(OvError::config(format!(
                    "SAM mask index must be 0..3, got {index}"
                )))
            }
            None if n == 1 => (1..4)
                .max_by(|a, b| {
                    let score = |i: usize| {
                        ious[i] * stability(&data[i * per_mask..(i + 1) * per_mask])
                    };
                    score(*a)
                        .partial_cmp(&score(*b))
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .unwrap_or(1),
            None => 0,
        };
        let logits = &data[chosen * per_mask..(chosen + 1) * per_mask];

        let big = bilinear(logits, MASK_SIDE, MASK_SIDE, INPUT_SIZE as usize, INPUT_SIZE as usize);
        let rw = embedding.resized_width as usize;
        let rh = embedding.resized_height as usize;
        let mut cropped = vec![0f32; rw * rh];
        for y in 0..rh {
            for x in 0..rw {
                cropped[y * rw + x] = big[y * INPUT_SIZE as usize + x];
            }
        }
        let final_logits = bilinear(
            &cropped,
            rw,
            rh,
            embedding.width as usize,
            embedding.height as usize,
        );
        let mask = binarize_mask(&final_logits, embedding.width, embedding.height, 0.0)?;
        let bbox = bbox_from_mask(&mask, embedding.width, embedding.height);
        Ok(SamMask {
            mask,
            width: embedding.width,
            height: embedding.height,
            score: ious[chosen],
            bbox,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bilinear_preserves_constant_and_up_scales() {
        let src = [1.0f32, 1.0, 1.0, 1.0];
        let out = bilinear(&src, 2, 2, 4, 4);
        assert_eq!(out.len(), 16);
        assert!(out.iter().all(|v| (*v - 1.0).abs() < 1e-6));
        let ramp = [0.0f32, 1.0];
        let out = bilinear(&ramp, 2, 1, 3, 1);
        assert_eq!(out, vec![0.0, 0.5, 1.0]);
    }

    #[test]
    fn bbox_covers_mask_pixels() {
        let mask = [0u8, 0, 0, 1, 1, 0, 0, 1, 0];
        assert_eq!(bbox_from_mask(&mask, 3, 3), Some([0.0, 1.0, 2.0, 3.0]));
        assert_eq!(bbox_from_mask(&[0u8; 4], 2, 2), None);
    }

    #[tokio::test]
    async fn missing_models_report_config_errors() {
        let model = SamModel::new("missing-encoder.onnx", "missing-decoder.onnx", 1, "cpu");
        let image = RgbImage::new(2, 2);
        let err = model.embed(&image).await.unwrap_err();
        assert_eq!(err.code, "INVALID_CONFIG");
    }
}
