//! SAM 3 text-prompted segmentation through ONNX graphs.
//!
//! SAM 3 is promptable concept segmentation: a CLIP text encoder turns the
//! query into prompt features, a ViT image encoder produces the backbone
//! maps, and the detector/decoder emit instance masks. The weights are
//! downloaded separately into the model cache; nothing is bundled here.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use image::{imageops, RgbImage};
use ort::value::Tensor;
use tokio::sync::Mutex;

use crate::core::error::{OvError, OvResult};

use super::onnx::OnnxBackend;

pub const IMAGE_SIZE: u32 = 1008;
pub const MAX_TEXT_TOKENS: usize = 32;
/// The SAM 3 ONNX export pads the 32-token context with zeros.
pub const SAM3_PAD_ID: i64 = 0;

/// Truncate and right-pad token ids to the fixed text length.
pub fn fit_ids(mut ids: Vec<i64>) -> Vec<i64> {
    ids.truncate(MAX_TEXT_TOKENS);
    while ids.len() < MAX_TEXT_TOKENS {
        ids.push(SAM3_PAD_ID);
    }
    ids
}

pub fn load_tokenizer(path: &Path) -> OvResult<tokenizers::Tokenizer> {
    if !path.is_file() {
        return Err(OvError::config(format!(
            "SAM 3 tokenizer not found: {}",
            path.display()
        )));
    }
    tokenizers::Tokenizer::from_file(path).map_err(|e| {
        OvError::config(format!(
            "Could not load SAM 3 tokenizer {}: {e}",
            path.display()
        ))
    })
}

/// Encode a text prompt into the fixed 32-token CLIP ids the language
/// encoder expects.
pub fn encode_text(tokenizer: &tokenizers::Tokenizer, text: &str) -> OvResult<Vec<i64>> {
    let encoding = tokenizer
        .encode(text, true)
        .map_err(|e| OvError::config(format!("Could not tokenize prompt: {e}")))?;
    Ok(fit_ids(
        encoding.get_ids().iter().map(|id| *id as i64).collect(),
    ))
}

pub const IMAGE_GRAPH: &str = "sam3_image_encoder.onnx";
pub const LANGUAGE_GRAPH: &str = "sam3_language_encoder.onnx";
pub const DECODER_GRAPH: &str = "sam3_decoder.onnx";
/// Queries below this combined score are discarded (SAM 3 default).
pub const SCORE_THRESHOLD: f32 = 0.5;

#[derive(Debug, Clone)]
pub struct Sam3Detection {
    pub score: f32,
    pub bbox: [f32; 4],
    pub mask: Vec<u8>,
    pub width: u32,
    pub height: u32,
}

impl Sam3Detection {
    pub fn area(&self) -> usize {
        self.mask.iter().filter(|v| **v > 0).count()
    }
}

/// Reusable image-encoder output for one image, kept in memory so multiple
/// text prompts do not re-run the ~55 s ViT.
pub struct Sam3ImageEmbedding {
    width: u32,
    height: u32,
    maps: HashMap<String, Owned>,
}

/// Reusable language-encoder output for one prompt.
pub struct Sam3TextEmbedding {
    mask: Vec<bool>,
    features: Owned,
    embeds: Owned,
}

pub struct Sam3Model {
    backend: OnnxBackend,
    models_dir: PathBuf,
    device: String,
    images: Mutex<HashMap<String, Arc<Sam3ImageEmbedding>>>,
    texts: Mutex<HashMap<String, Arc<Sam3TextEmbedding>>>,
}

fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + (-value.clamp(-80.0, 80.0)).exp())
}

fn bilinear(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    let mut out = vec![0f32; dw * dh];
    if sw == 0 || sh == 0 || dw == 0 || dh == 0 {
        return out;
    }
    let x_ratio = if dw > 1 { (sw - 1) as f32 / (dw - 1) as f32 } else { 0.0 };
    let y_ratio = if dh > 1 { (sh - 1) as f32 / (dh - 1) as f32 } else { 0.0 };
    for y in 0..dh {
        let sy = y as f32 * y_ratio;
        let (y0, fy) = (sy.floor() as usize, sy.fract());
        let y1 = (y0 + 1).min(sh - 1);
        for x in 0..dw {
            let sx = x as f32 * x_ratio;
            let (x0, fx) = (sx.floor() as usize, sx.fract());
            let x1 = (x0 + 1).min(sw - 1);
            let top = src[y0 * sw + x0] * (1.0 - fx) + src[y0 * sw + x1] * fx;
            let bottom = src[y1 * sw + x0] * (1.0 - fx) + src[y1 * sw + x1] * fx;
            out[y * dw + x] = top * (1.0 - fy) + bottom * fy;
        }
    }
    out
}

type Owned = (Vec<usize>, Vec<f32>);

fn extract_f32(outputs: &ort::session::SessionOutputs<'_>, name: &str) -> OvResult<Owned> {
    let (shape, data) = outputs[name]
        .try_extract_tensor::<f32>()
        .map_err(|e| OvError::backend_error(format!("{name}: {e}")))?;
    Ok((shape.iter().map(|d| *d as usize).collect(), data.to_vec()))
}

fn extract_bool(outputs: &ort::session::SessionOutputs<'_>, name: &str) -> OvResult<Vec<bool>> {
    let (_, data) = outputs[name]
        .try_extract_tensor::<bool>()
        .map_err(|e| OvError::backend_error(format!("{name}: {e}")))?;
    Ok(data.to_vec())
}

impl Sam3Model {
    pub fn new(models_dir: impl Into<PathBuf>, device: impl Into<String>) -> Self {
        Sam3Model {
            backend: OnnxBackend::new(3),
            models_dir: models_dir.into(),
            device: device.into(),
            images: Mutex::new(HashMap::new()),
            texts: Mutex::new(HashMap::new()),
        }
    }

    /// Number of cached image and text embeddings, for diagnostics.
    pub async fn cache_sizes(&self) -> (usize, usize) {
        (self.images.lock().await.len(), self.texts.lock().await.len())
    }

    /// Image-encoder output for `image`, reusing a cached embedding when the
    /// same pixels were encoded before.
    pub async fn embed_image(&self, image: &RgbImage) -> OvResult<Arc<Sam3ImageEmbedding>> {
        let (width, height) = image.dimensions();
        if width == 0 || height == 0 {
            return Err(OvError::config("cannot segment an empty image"));
        }

        // Stretch to 1008x1008 and keep raw uint8 CHW: the graph normalizes.
        let resized = imageops::resize(
            image,
            IMAGE_SIZE,
            IMAGE_SIZE,
            imageops::FilterType::Triangle,
        );
        let plane = (IMAGE_SIZE * IMAGE_SIZE) as usize;
        let mut chw = vec![0u8; plane * 3];
        for (index, pixel) in resized.pixels().enumerate() {
            chw[index] = pixel[0];
            chw[plane + index] = pixel[1];
            chw[2 * plane + index] = pixel[2];
        }
        let key = {
            use sha2::{Digest, Sha256};
            let mut hasher = Sha256::new();
            hasher.update(width.to_le_bytes());
            hasher.update(height.to_le_bytes());
            hasher.update(&chw);
            hex::encode(hasher.finalize())
        };
        if let Some(hit) = self.images.lock().await.get(&key).cloned() {
            return Ok(hit);
        }

        let vision = self
            .backend
            .session(&self.models_dir.join(IMAGE_GRAPH), &self.device, 0)
            .await?;
        let mut vision = vision.lock().await;
        let input = Tensor::from_array(([3usize, IMAGE_SIZE as usize, IMAGE_SIZE as usize], chw))
            .map_err(|e| OvError::backend_error(format!("image tensor: {e}")))?;
        let vision_outputs = vision
            .run(ort::inputs![input])
            .map_err(|e| OvError::backend_error(format!("SAM 3 image encoder failed: {e}")))?;
        let mut maps: HashMap<String, Owned> = HashMap::new();
        for name in [
            "vision_pos_enc_0",
            "vision_pos_enc_1",
            "vision_pos_enc_2",
            "backbone_fpn_0",
            "backbone_fpn_1",
            "backbone_fpn_2",
        ] {
            maps.insert(name.to_string(), extract_f32(&vision_outputs, name)?);
        }
        drop(vision_outputs);
        drop(vision);
        let entry = Arc::new(Sam3ImageEmbedding { width, height, maps });
        self.images.lock().await.insert(key, entry.clone());
        Ok(entry)
    }

    /// Language-encoder output for `prompt`, cached by prompt text.
    pub async fn embed_text(&self, prompt: &str) -> OvResult<Arc<Sam3TextEmbedding>> {
        if let Some(hit) = self.texts.lock().await.get(prompt).cloned() {
            return Ok(hit);
        }
        let tokenizer = load_tokenizer(&self.models_dir.join("tokenizer.json"))?;
        let ids = encode_text(&tokenizer, prompt)?;
        let language = self
            .backend
            .session(&self.models_dir.join(LANGUAGE_GRAPH), &self.device, 0)
            .await?;
        let mut language = language.lock().await;
        let tokens = Tensor::from_array(([1usize, ids.len()], ids))
            .map_err(|e| OvError::backend_error(format!("tokens tensor: {e}")))?;
        let text_outputs = language
            .run(ort::inputs![tokens])
            .map_err(|e| OvError::backend_error(format!("SAM 3 language encoder failed: {e}")))?;
        let language_mask = extract_bool(&text_outputs, "text_attention_mask")?;
        let language_features = extract_f32(&text_outputs, "text_memory")?;
        let language_embeds = extract_f32(&text_outputs, "text_embeds")?;
        drop(text_outputs);
        drop(language);
        let entry = Arc::new(Sam3TextEmbedding {
            mask: language_mask,
            features: language_features,
            embeds: language_embeds,
        });
        self.texts
            .lock()
            .await
            .insert(prompt.to_string(), entry.clone());
        Ok(entry)
    }

    /// Text-prompted concept segmentation: every detected instance above the
    /// score threshold, with masks at the source resolution.
    pub async fn segment_text(
        &self,
        image: &RgbImage,
        prompt: &str,
    ) -> OvResult<Vec<Sam3Detection>> {
        let image = self.embed_image(image).await?;
        let text = self.embed_text(prompt).await?;
        let (width, height) = (image.width, image.height);

        let decoder = self
            .backend
            .session(&self.models_dir.join(DECODER_GRAPH), &self.device, 0)
            .await?;
        let mut decoder = decoder.lock().await;
        let make_f32 = |value: &Owned| -> OvResult<Tensor<f32>> {
            Tensor::from_array((value.0.clone(), value.1.clone()))
                .map_err(|e| OvError::backend_error(format!("tensor: {e}")))
        };
        let height_tensor = Tensor::from_array(([0usize; 0], vec![height as i64]))
            .map_err(|e| OvError::backend_error(format!("height tensor: {e}")))?;
        let width_tensor = Tensor::from_array(([0usize; 0], vec![width as i64]))
            .map_err(|e| OvError::backend_error(format!("width tensor: {e}")))?;
        let language_mask_tensor =
            Tensor::from_array(([1usize, text.mask.len()], text.mask.clone()))
                .map_err(|e| OvError::backend_error(format!("language mask tensor: {e}")))?;
        let box_coords = Tensor::from_array(([8usize, 1, 4], vec![0f32; 32]))
            .map_err(|e| OvError::backend_error(format!("box coords tensor: {e}")))?;
        let box_labels = Tensor::from_array(([8usize, 1], vec![0i64; 8]))
            .map_err(|e| OvError::backend_error(format!("box labels tensor: {e}")))?;
        let box_masks = Tensor::from_array(([1usize, 8], vec![true; 8]))
            .map_err(|e| OvError::backend_error(format!("box masks tensor: {e}")))?;
        let outputs = decoder
            .run(ort::inputs![
                "original_height" => height_tensor,
                "original_width" => width_tensor,
                "vision_pos_enc_0" => make_f32(&image.maps["vision_pos_enc_0"])?,
                "vision_pos_enc_1" => make_f32(&image.maps["vision_pos_enc_1"])?,
                "vision_pos_enc_2" => make_f32(&image.maps["vision_pos_enc_2"])?,
                "backbone_fpn_0" => make_f32(&image.maps["backbone_fpn_0"])?,
                "backbone_fpn_1" => make_f32(&image.maps["backbone_fpn_1"])?,
                "backbone_fpn_2" => make_f32(&image.maps["backbone_fpn_2"])?,
                "language_mask" => language_mask_tensor,
                "language_features" => make_f32(&text.features)?,
                "language_embeds" => make_f32(&text.embeds)?,
                "box_coords" => box_coords,
                "box_labels" => box_labels,
                "box_masks" => box_masks,
            ])
            .map_err(|e| OvError::backend_error(format!("SAM 3 decoder failed: {e}")))?;
        let (_, boxes) = extract_f32(&outputs, "pred_boxes")?;
        let (_, logits) = extract_f32(&outputs, "pred_logits")?;
        let (mask_shape, masks) = extract_f32(&outputs, "pred_masks")?;
        let (_, presence) = extract_f32(&outputs, "presence_logit_dec")?;
        drop(outputs);
        drop(decoder);

        let presence = sigmoid(presence[0]);
        let side = *mask_shape.get(2).unwrap_or(&288);
        let mut scored: Vec<(f32, usize)> = (0..logits.len())
            .map(|index| (sigmoid(logits[index]) * presence, index))
            .filter(|(score, _)| *score > SCORE_THRESHOLD)
            .collect();
        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

        let mut detections = Vec::with_capacity(scored.len());
        for (score, index) in scored {
            let raw = &masks[index * side * side..(index + 1) * side * side];
            let probabilities: Vec<f32> = raw.iter().map(|v| sigmoid(*v)).collect();
            let resized = bilinear(
                &probabilities,
                side,
                side,
                width as usize,
                height as usize,
            );
            let mask: Vec<u8> = resized.iter().map(|p| u8::from(*p > 0.5)).collect();
            let b = &boxes[index * 4..index * 4 + 4];
            detections.push(Sam3Detection {
                score,
                bbox: [
                    (b[0] - b[2] / 2.0) * width as f32,
                    (b[1] - b[3] / 2.0) * height as f32,
                    (b[0] + b[2] / 2.0) * width as f32,
                    (b[1] + b[3] / 2.0) * height as f32,
                ],
                mask,
                width,
                height,
            });
        }
        Ok(detections)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pads_and_truncates_to_fixed_length() {
        let short = fit_ids(vec![1, 2]);
        assert_eq!(short.len(), MAX_TEXT_TOKENS);
        assert_eq!(&short[..2], &[1, 2]);
        assert!(short[2..].iter().all(|id| *id == SAM3_PAD_ID));

        let long = fit_ids((0..40).collect());
        assert_eq!(long.len(), MAX_TEXT_TOKENS);
        assert_eq!(long[0], 0);
        assert_eq!(long[31], 31);
    }

    #[test]
    fn encodes_clip_text_when_the_tokenizer_is_cached() {
        // Model files are gitignored, so this check only runs locally.
        let path = Path::new("models/sam3/tokenizer.json");
        if !path.is_file() {
            return;
        }
        let tokenizer = load_tokenizer(path).unwrap();
        let ids = encode_text(&tokenizer, "person").unwrap();
        assert_eq!(ids.len(), MAX_TEXT_TOKENS);
        assert_eq!(ids[0], 49406); // <|startoftext|>
        assert_eq!(ids[1], 2533); // "person"
        assert_eq!(ids[2], 49407); // <|endoftext|>
        assert!(ids[3..].iter().all(|id| *id == SAM3_PAD_ID));
    }

    #[test]
    fn missing_tokenizer_is_a_config_error() {
        let err = load_tokenizer(Path::new("missing-tokenizer.json")).unwrap_err();
        assert_eq!(err.code, "INVALID_CONFIG");
    }
}

