//! Load a real ONNX model through the optional backend, print its interface,
//! and run one inference. Requires `--features onnx` and ONNX Runtime at
//! runtime (`ORT_DYLIB_PATH` or a library on PATH).
//!
//!   cargo run --features onnx --example onnx_smoke -- models/mobile-sam/encoder.onnx

#![cfg(feature = "onnx")]

use std::path::PathBuf;

use openvision::core::error::{OvError, OvResult};
use openvision::inference::onnx::OnnxBackend;
use ort::value::Tensor;

#[tokio::main]
async fn main() -> OvResult<()> {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "models/mobile-sam/encoder.onnx".to_string());
    let backend = OnnxBackend::new(1);
    let session = backend.session(&PathBuf::from(path), "cpu", 2).await?;
    let mut session = session.lock().await;
    for input in session.inputs() {
        println!("input:  {} {:?}", input.name(), input.dtype());
    }
    for output in session.outputs() {
        println!("output: {} {:?}", output.name(), output.dtype());
    }

    // MobileSAM encoder: 1x3x1024x1024 RGB float input.
    let tensor = Tensor::from_array(([1usize, 3, 1024, 1024], vec![0f32; 3 * 1024 * 1024]))
        .map_err(|e| OvError::backend_error(format!("Could not build input tensor: {e}")))?;
    let outputs = session
        .run(ort::inputs![tensor])
        .map_err(|e| OvError::backend_error(format!("ONNX inference failed: {e}")))?;
    let (shape, data) = outputs["embedding"]
        .try_extract_tensor::<f32>()
        .map_err(|e| OvError::backend_error(format!("Could not read embedding output: {e}")))?;
    println!(
        "embedding shape: {:?}, values: {}, first: {:.4}",
        shape,
        data.len(),
        data.first().copied().unwrap_or(0.0)
    );
    println!("sessions loaded: {}", backend.loaded_sessions().await);
    Ok(())
}
