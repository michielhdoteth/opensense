//! Load a real ONNX model through the optional backend and print its
//! interface. Requires `--features onnx` and ONNX Runtime at runtime
//! (`ORT_DYLIB_PATH` or a library on PATH).
//!
//!   cargo run --features onnx --example onnx_smoke -- models/mobile-sam/encoder.onnx

#![cfg(feature = "onnx")]

use std::path::PathBuf;

use openvision::core::error::OvResult;
use openvision::inference::onnx::OnnxBackend;

#[tokio::main]
async fn main() -> OvResult<()> {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "models/mobile-sam/encoder.onnx".to_string());
    let backend = OnnxBackend::new(1);
    let session = backend.session(&PathBuf::from(path), "cpu", 2).await?;
    for input in session.inputs() {
        println!("input:  {}", input.name());
    }
    for output in session.outputs() {
        println!("output: {}", output.name());
    }
    println!("sessions loaded: {}", backend.loaded_sessions().await);
    Ok(())
}
