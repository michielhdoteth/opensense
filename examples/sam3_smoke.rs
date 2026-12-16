//! Text-prompted SAM 3 through the ONNX graphs, with embedding reuse.
//!
//!   cargo run --features onnx --example sam3_smoke -- .workspace/bus.jpg person bus person
//!
//! The image encoder runs once per image; every later prompt reuses its
//! embedding. Requires ONNX graphs in `models/sam3/` and ONNX Runtime
//! (`ORT_DYLIB_PATH` or a library on PATH).

#![cfg(feature = "onnx")]

use openvision::core::error::{OvError, OvResult};
use openvision::inference::sam3::Sam3Model;

#[tokio::main]
async fn main() -> OvResult<()> {
    let mut args = std::env::args().skip(1);
    let source = args.next().unwrap_or_else(|| ".workspace/bus.jpg".to_string());
    let prompts: Vec<String> = args.collect();
    let prompts = if prompts.is_empty() {
        vec!["person".to_string()]
    } else {
        prompts
    };
    let image = image::open(&source)
        .map_err(|e| OvError::media_error(format!("{source}: {e}")))?
        .to_rgb8();

    let model = Sam3Model::new("models/sam3", "cpu");
    for prompt in &prompts {
        let started = std::time::Instant::now();
        let detections = model.segment_text(&image, prompt).await?;
        println!(
            "'{prompt}': {} detection(s) in {:?}",
            detections.len(),
            started.elapsed()
        );
        for (index, detection) in detections.iter().enumerate().take(5) {
            println!(
                "  {index}: score {:.4} bbox [{:.1}, {:.1}, {:.1}, {:.1}] area {}",
                detection.score,
                detection.bbox[0],
                detection.bbox[1],
                detection.bbox[2],
                detection.bbox[3],
                detection.area()
            );
        }
    }
    let (images, texts) = model.cache_sizes().await;
    println!("cache: {images} image embedding(s), {texts} text embedding(s)");
    Ok(())
}
