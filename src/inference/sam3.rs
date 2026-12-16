//! SAM 3 text-prompted segmentation through ONNX graphs.
//!
//! SAM 3 is promptable concept segmentation: a CLIP text encoder turns the
//! query into prompt features, a ViT image encoder produces the backbone
//! maps, and the detector/decoder emit instance masks. The weights are
//! downloaded separately into the model cache; nothing is bundled here.

use std::path::Path;

use crate::core::error::{OvError, OvResult};

pub const IMAGE_SIZE: u32 = 1008;
pub const MAX_TEXT_TOKENS: usize = 32;
/// CLIP uses <|endoftext|> as its padding token.
pub const CLIP_PAD_ID: i64 = 49407;

/// Truncate and right-pad token ids to the fixed text length.
pub fn fit_ids(mut ids: Vec<i64>) -> Vec<i64> {
    ids.truncate(MAX_TEXT_TOKENS);
    while ids.len() < MAX_TEXT_TOKENS {
        ids.push(CLIP_PAD_ID);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pads_and_truncates_to_fixed_length() {
        let short = fit_ids(vec![1, 2]);
        assert_eq!(short.len(), MAX_TEXT_TOKENS);
        assert_eq!(&short[..2], &[1, 2]);
        assert!(short[2..].iter().all(|id| *id == CLIP_PAD_ID));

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
        assert!(ids[3..].iter().all(|id| *id == CLIP_PAD_ID));
    }

    #[test]
    fn missing_tokenizer_is_a_config_error() {
        let err = load_tokenizer(Path::new("missing-tokenizer.json")).unwrap_err();
        assert_eq!(err.code, "INVALID_CONFIG");
    }
}
