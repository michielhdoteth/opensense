//! Text-prompted SAM 3 through the ONNX graphs.
//!
//!   cargo run --features onnx --example sam3_smoke -- .workspace/bus.jpg person
//!
//! Requires downloaded ONNX graphs in `models/sam3/` and ONNX Runtime
//! (`ORT_DYLIB_PATH` or a library on PATH).

#![cfg(feature = "onnx")]

use openvision::core::error::{OvError, OvResult};
use openvision::inference::sam3::Sam3Model;

#[tokio::main]
async fn main() -> OvResult<()> {
    let mut args = std::env::args().skip(1);
    let source = args.next().unwrap_or_else(|| ".workspace/bus.jpg".to_string());
    let prompt = args.next().unwrap_or_else(|| "person".to_string());
    let image = image::open(&source)
        .map_err(|e| OvError::media_error(format!("{source}: {e}")))?
        .to_rgb8();

    let model = Sam3Model::new("models/sam3");
    let started = std::time::Instant::now();
    let detections = model.segment_text(&image, &prompt).await?;
    println!(
        "{} detection(s) above threshold for '{prompt}' in {:?}",
        detections.len(),
        started.elapsed()
    );
    for (index, detection) in detections.iter().enumerate() {
        println!(
            "{index}: score {:.4} bbox [{:.1}, {:.1}, {:.1}, {:.1}] area {}",
            detection.score,
            detection.bbox[0],
            detection.bbox[1],
            detection.bbox[2],
            detection.bbox[3],
            detection.area()
        );
    }
    if let Some(best) = detections.first() {
        let out_dir = std::path::PathBuf::from(".workspace").join("sam3");
        std::fs::create_dir_all(&out_dir).map_err(|e| OvError::io(e.to_string()))?;
        let path = out_dir.join("text_mask.png");
        let pixels: Vec<u8> = best.mask.iter().map(|v| v * 255).collect();
        image::GrayImage::from_raw(best.width, best.height, pixels)
            .ok_or_else(|| OvError::io("mask size mismatch"))?
            .save(&path)
            .map_err(|e| OvError::io(e.to_string()))?;
        println!("best mask: {}", path.display());
    }
    Ok(())
}
