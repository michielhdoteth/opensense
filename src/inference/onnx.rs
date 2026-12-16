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
use ort::session::Session;
use tokio::sync::{Mutex, OnceCell};

use crate::core::error::{OvError, OvResult};

use super::session_pool::{SessionKey, SessionPool};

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
        let key = SessionKey::new(model_path.to_string_lossy().to_string(), device, threads);
        let path = model_path.to_path_buf();
        self.pool
            .get_or_insert_with(key, move || {
                let mut builder = Session::builder(&environment).map_err(|e| {
                    OvError::backend_error(format!("Could not create ONNX session builder: {e}"))
                })?;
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
}

