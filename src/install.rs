//! Native model installation for the whisper.cpp/GGUF cache.
//!
//! `openvision install` manages model files under `$OPENVISION_HOME/models`
//! (or `$OPENVISION_MODELS_DIR` / an explicit `--model-dir`), which is the
//! same cache `openvision models` and `local-managed` read. Downloads are
//! streamed to a `.part` file, size-capped, and atomically renamed only after
//! a successful transfer.

use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::Serialize;
use tokio::io::AsyncWriteExt;

use crate::core::config::openvision_home;
use crate::core::error::{OvError, OvResult};

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ModelPreset {
    pub id: &'static str,
    pub provider: &'static str,
    pub file_name: &'static str,
    pub url: &'static str,
    pub approx_bytes: u64,
}

pub const WHISPER_PRESETS: &[ModelPreset] = &[
    ModelPreset {
        id: "tiny",
        provider: "whisper",
        file_name: "ggml-tiny.bin",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny.bin",
        approx_bytes: 77_700_000,
    },
    ModelPreset {
        id: "base",
        provider: "whisper",
        file_name: "ggml-base.bin",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.bin",
        approx_bytes: 147_900_000,
    },
    ModelPreset {
        id: "small",
        provider: "whisper",
        file_name: "ggml-small.bin",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.bin",
        approx_bytes: 487_600_000,
    },
    ModelPreset {
        id: "medium",
        provider: "whisper",
        file_name: "ggml-medium.bin",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-medium.bin",
        approx_bytes: 1_534_000_000,
    },
    ModelPreset {
        id: "large-v3",
        provider: "whisper",
        file_name: "ggml-large-v3.bin",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3.bin",
        approx_bytes: 3_094_000_000,
    },
];

/// Look up a whisper.cpp preset by size, accepting `large` as `large-v3`.
pub fn whisper_preset(size: &str) -> OvResult<&'static ModelPreset> {
    let normalized = size.trim().to_ascii_lowercase();
    let normalized = if normalized == "large" { "large-v3" } else { normalized.as_str() };
    WHISPER_PRESETS
        .iter()
        .find(|preset| preset.id.eq_ignore_ascii_case(normalized))
        .ok_or_else(|| {
            OvError::config(format!(
                "Unknown whisper model '{size}'. Available: {}",
                WHISPER_PRESETS
                    .iter()
                    .map(|p| p.id)
                    .collect::<Vec<_>>()
                    .join(", ")
            ))
        })
}

/// Model cache root: explicit directory, then `OPENVISION_MODELS_DIR`, then
/// `$OPENVISION_HOME/models`.
pub fn models_root(override_dir: Option<&Path>) -> PathBuf {
    if let Some(dir) = override_dir {
        return dir.to_path_buf();
    }
    if let Ok(value) = std::env::var("OPENVISION_MODELS_DIR") {
        if !value.trim().is_empty() {
            return PathBuf::from(value);
        }
    }
    openvision_home().join("models")
}

pub fn destination(preset: &ModelPreset, root: &Path) -> PathBuf {
    root.join(preset.file_name)
}

pub fn is_installed(preset: &ModelPreset, root: &Path) -> bool {
    destination(preset, root).is_file()
}

/// Stream `url` into `dest`, enforcing `max_bytes` (0 = unlimited). The file
/// only appears at `dest` after the transfer completes.
pub async fn download_to(url: &str, dest: &Path, max_bytes: u64) -> OvResult<u64> {
    if dest.is_file() {
        return Ok(std::fs::metadata(dest).map(|m| m.len()).unwrap_or(0));
    }
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent).map_err(|e| OvError::io(e.to_string()))?;
    }
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(600))
        .build()
        .map_err(|e| OvError::backend_error(format!("Could not build download client: {e}")))?;
    let mut response = client
        .get(url)
        .send()
        .await
        .map_err(|e| OvError::backend_unavailable(format!("Could not download {url}: {e}")))?;
    if !response.status().is_success() {
        return Err(OvError::backend_unavailable(format!(
            "Download of {url} failed with HTTP {}",
            response.status()
        )));
    }
    if let Some(length) = response.content_length() {
        if max_bytes > 0 && length > max_bytes {
            return Err(OvError::limit_exceeded(format!(
                "Download of {url} is {length} bytes, above the {max_bytes}-byte limit"
            )));
        }
    }
    let tmp = dest.with_extension("part");
    let mut file = tokio::fs::File::create(&tmp)
        .await
        .map_err(|e| OvError::io(format!("Could not create {}: {e}", tmp.display())))?;
    let mut written = 0u64;
    loop {
        match response.chunk().await {
            Ok(Some(chunk)) => {
                written += chunk.len() as u64;
                if max_bytes > 0 && written > max_bytes {
                    drop(file);
                    let _ = tokio::fs::remove_file(&tmp).await;
                    return Err(OvError::limit_exceeded(format!(
                        "Download of {url} exceeded the {max_bytes}-byte limit"
                    )));
                }
                file.write_all(&chunk)
                    .await
                    .map_err(|e| OvError::io(format!("Could not write {}: {e}", tmp.display())))?;
            }
            Ok(None) => break,
            Err(e) => {
                drop(file);
                let _ = tokio::fs::remove_file(&tmp).await;
                return Err(OvError::backend_error(format!("Download of {url} failed: {e}")));
            }
        }
    }
    file.flush()
        .await
        .map_err(|e| OvError::io(format!("Could not flush {}: {e}", tmp.display())))?;
    drop(file);
    tokio::fs::rename(&tmp, dest)
        .await
        .map_err(|e| OvError::io(format!("Could not move {} into place: {e}", tmp.display())))?;
    Ok(written)
}

/// Download a preset into the model cache, returning the installed path.
pub async fn download_model(
    preset: &ModelPreset,
    root: &Path,
    max_bytes: u64,
) -> OvResult<PathBuf> {
    let dest = destination(preset, root);
    download_to(preset.url, &dest, max_bytes).await?;
    Ok(dest)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn presets_resolve_with_aliases() {
        assert_eq!(whisper_preset("BASE").unwrap().id, "base");
        assert_eq!(whisper_preset("large").unwrap().id, "large-v3");
        let err = whisper_preset("huge").unwrap_err();
        assert_eq!(err.code, "INVALID_CONFIG");
        assert!(err.message.contains("large-v3"));
    }

    #[test]
    fn destination_and_install_state_use_the_root() {
        let dir = TempDir::new().unwrap();
        let preset = whisper_preset("tiny").unwrap();
        let dest = destination(preset, dir.path());
        assert!(dest.ends_with("ggml-tiny.bin"));
        assert!(!is_installed(preset, dir.path()));
        std::fs::write(&dest, b"model").unwrap();
        assert!(is_installed(preset, dir.path()));
    }

    #[test]
    fn explicit_root_overrides_environment() {
        let dir = TempDir::new().unwrap();
        assert_eq!(models_root(Some(dir.path())), dir.path());
    }

    async fn serve_once(body: Vec<u8>) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            use tokio::io::AsyncReadExt;
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 1024];
            let _ = socket.read(&mut buf).await;
            let header = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            socket.write_all(header.as_bytes()).await.unwrap();
            socket.write_all(&body).await.unwrap();
        });
        format!("http://{addr}")
    }

    #[tokio::test]
    async fn downloads_stream_to_disk_atomically() {
        let dir = TempDir::new().unwrap();
        let body = vec![7u8; 4096];
        let url = serve_once(body.clone()).await;
        let dest = dir.path().join("model.bin");
        let written = download_to(&url, &dest, 8192).await.unwrap();
        assert_eq!(written, 4096);
        assert_eq!(std::fs::read(&dest).unwrap(), body);
        assert!(!dest.with_extension("part").exists());
    }

    #[tokio::test]
    async fn enforces_the_size_limit_and_never_leaves_a_partial_file() {
        let dir = TempDir::new().unwrap();
        let url = serve_once(vec![1u8; 4096]).await;
        let dest = dir.path().join("model.bin");
        let err = download_to(&url, &dest, 1024).await.unwrap_err();
        assert_eq!(err.code, "LIMIT_EXCEEDED");
        assert!(!dest.exists());
        assert!(!dest.with_extension("part").exists());
    }
}
