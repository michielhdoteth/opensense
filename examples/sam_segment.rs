//! Point-prompted segmentation with the MobileSAM ONNX models.
//!
//!   cargo run --features onnx --example sam_segment -- benchmarks/fixtures/still.png

#![cfg(feature = "onnx")]

use std::path::PathBuf;

use openvision::core::error::OvResult;
use openvision::inference::sam::SamModel;

#[tokio::main]
async fn main() -> OvResult<()> {
    let source = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "benchmarks/fixtures/still.png".to_string());
    let image = image::open(&source)
        .map_err(|e| openvision::core::error::OvError::media_error(format!("{source}: {e}")))?
        .to_rgb8();
    let (width, height) = image.dimensions();
    let model = SamModel::new(
        "models/mobile-sam/encoder.onnx",
        "models/mobile-sam/decoder.onnx",
        2,
        "cpu",
    );
    let embedding = model.embed(&image).await?;
    let center = [(width as f32 / 2.0, height as f32 / 2.0, true)];
    let mask = model.segment(&embedding, &center).await?;

    let out_dir = PathBuf::from(".workspace").join("sam");
    std::fs::create_dir_all(&out_dir).map_err(|e| openvision::core::error::OvError::io(e.to_string()))?;
    let mask_path = out_dir.join("mask_center.png");
    let gray = image::GrayImage::from_raw(mask.width, mask.height, mask.mask.iter().map(|v| v * 255).collect())
        .ok_or_else(|| openvision::core::error::OvError::io("could not build mask image"))?;
    gray.save(&mask_path)
        .map_err(|e| openvision::core::error::OvError::io(e.to_string()))?;

    println!("image: {width}x{height}");
    println!("mask: {}", mask_path.display());
    println!("score: {:.3} area: {} bbox: {:?}", mask.score, mask.area(), mask.bbox);
    Ok(())
}
