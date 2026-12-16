//! Optional ONNX Runtime backend for native model execution.
//!
//! Compiled only with `--features onnx`. Sessions are pooled by model path,
//! device label and thread count through [`SessionPool`], so repeated frames
//! reuse the loaded weights. ONNX Runtime itself is loaded dynamically
//! (`load-dynamic`), keeping it out of the default build and packaging; the
//! environment is created lazily on the first real session.

use std::path::Path;
use std::sync::Arc;

use ort::environment::{init, Environment};
use ort::ep::{ExecutionProviderDispatch, CPU};
#[cfg(feature = "onnx-coreml")]
use ort::ep::CoreML;
#[cfg(feature = "onnx-cuda")]
use ort::ep::CUDA;
#[cfg(feature = "onnx-directml")]
use ort::ep::DirectML;
use ort::session::Session;
use tokio::sync::{Mutex, OnceCell};

use crate::core::error::{OvError, OvResult};

use super::session_pool::{SessionKey, SessionPool};

/// Resolve a device label into ONNX Runtime execution providers.
///
/// The CPU provider is always appended as a fallback, so an accelerator that
/// rejects a graph still has a chance to run. Accelerator providers are only
/// compiled in through the matching `onnx-*` Cargo feature, and only work
/// when the loaded ONNX Runtime library actually ships them.
fn execution_providers(device: &str) -> OvResult<Vec<ExecutionProviderDispatch>> {
    let normalized = device.trim().to_ascii_lowercase();
    let mut providers = match normalized.as_str() {
        "" | "auto" | "cpu" => Vec::new(),
        "cuda" => cuda_provider()?,
        "directml" => directml_provider()?,
        "coreml" => coreml_provider()?,
        other => {
            return Err(OvError::config(format!(
                "Unknown ONNX device '{other}'. Valid: auto, cpu, cuda, directml, coreml"
            )))
        }
    };
    providers.push(CPU::default().build());
    Ok(providers)
}

#[cfg(feature = "onnx-cuda")]
fn cuda_provider() -> OvResult<Vec<ExecutionProviderDispatch>> {
    Ok(vec![CUDA::default().build()])
}

#[cfg(not(feature = "onnx-cuda"))]
fn cuda_provider() -> OvResult<Vec<ExecutionProviderDispatch>> {
    Err(OvError::config(
        "device 'cuda' requires a build with --features onnx-cuda",
    ))
}

#[cfg(feature = "onnx-directml")]
fn directml_provider() -> OvResult<Vec<ExecutionProviderDispatch>> {
    Ok(vec![DirectML::default().build()])
}

#[cfg(not(feature = "onnx-directml"))]
fn directml_provider() -> OvResult<Vec<ExecutionProviderDispatch>> {
    Err(OvError::config(
        "device 'directml' requires a build with --features onnx-directml",
    ))
}

#[cfg(feature = "onnx-coreml")]
fn coreml_provider() -> OvResult<Vec<ExecutionProviderDispatch>> {
    Ok(vec![CoreML::default().build()])
}

#[cfg(not(feature = "onnx-coreml"))]
fn coreml_provider() -> OvResult<Vec<ExecutionProviderDispatch>> {
    Err(OvError::config(
        "device 'coreml' requires a build with --features onnx-coreml",
    ))
}

pub struct OnnxBackend {
    environment: OnceCell<Environment>,
    pool: SessionPool<Mutex<Session>>,
}

impl OnnxBackend {
    pub fn new(max_sessions: usize) -> Self {
        OnnxBackend { environment: OnceCell::new(), pool: SessionPool::new(max_sessions) }
    }

    async fn environment(&self) -> OvResult<Environment> {
        self.environment
            .get_or_try_init(|| async {
                init().with_name("openvision").build()
            })
            .await
            .map(Clone::clone)
            .map_err(|e| OvError::backend_error(format!("Could not initialize ONNX Runtime: {e}")))
    }

    /// Load (or reuse) a session for `model_path`.
    pub async fn session(
        &self,
        model_path: &Path,
        device: &str,
        threads: usize,
    ) -> OvResult<Arc<Mutex<Session>>> {
        if !model_path.is_file() {
            return Err(OvError::config(format!(
                "ONNX model not found: {}",
                model_path.display()
            )));
        }
        let environment = self.environment().await?;
        let providers = execution_providers(device)?;
        let key = SessionKey::new(model_path.to_string_lossy().to_string(), device, threads);
        let path = model_path.to_path_buf();
        self.pool
            .get_or_insert_with(key, move || {
                let builder = Session::builder(&environment).map_err(|e| {
                    OvError::backend_error(format!("Could not create ONNX session builder: {e}"))
                })?;
                let builder = builder.with_execution_providers(providers).map_err(|e| {
                    OvError::backend_unavailable(format!(
                        "Could not register ONNX execution providers for {}: {e}",
                        path.display()
                    ))
                })?;
                let mut builder = builder;
                if threads > 0 {
                    builder = builder.with_intra_threads(threads).map_err(|e| {
                        OvError::backend_error(format!(
                            "Could not set ONNX intra-op threads: {e}"
                        ))
                    })?;
                }
                builder.commit_from_file(&path).map(Mutex::new).map_err(|e| {
                    OvError::backend_unavailable(format!(
                        "Could not load ONNX model {}: {e}",
                        path.display()
                    ))
                })
            })
            .await
    }

    pub async fn loaded_sessions(&self) -> usize {
        self.pool.len().await
    }

    pub async fn clear(&self) {
        self.pool.clear().await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn missing_model_is_a_config_error() {
        let backend = OnnxBackend::new(1);
        let err = backend
            .session(Path::new("does-not-exist.onnx"), "cpu", 1)
            .await
            .unwrap_err();
        assert_eq!(err.code, "INVALID_CONFIG");
        assert_eq!(backend.loaded_sessions().await, 0);
    }

    #[test]
    fn cpu_labels_select_only_the_cpu_provider() {
        for device in ["", "auto", "cpu", "CPU", " cpu "] {
            let providers = execution_providers(device).unwrap();
            assert_eq!(providers.len(), 1, "device {device:?}");
            assert_eq!(providers[0].name(), "CPUExecutionProvider");
        }
    }

    #[test]
    fn unknown_device_is_a_config_error() {
        let err = execution_providers("tpu").err().unwrap();
        assert_eq!(err.code, "INVALID_CONFIG");
        assert!(err.message.contains("Unknown ONNX device 'tpu'"));
    }

    #[cfg(not(feature = "onnx-cuda"))]
    #[test]
    fn cuda_without_the_feature_is_a_config_error() {
        let err = execution_providers("cuda").err().unwrap();
        assert_eq!(err.code, "INVALID_CONFIG");
        assert!(err.message.contains("onnx-cuda"));
    }

    #[cfg(feature = "onnx-cuda")]
    #[test]
    fn cuda_puts_the_gpu_first_and_keeps_cpu_fallback() {
        let providers = execution_providers("cuda").unwrap();
        assert_eq!(providers.len(), 2);
        assert_eq!(providers[0].name(), "CUDAExecutionProvider");
        assert_eq!(providers[1].name(), "CPUExecutionProvider");
    }
}

