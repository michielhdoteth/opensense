//! Source identity and legacy-compatible fingerprints.
//!
//! The legacy memory database keys sources by
//! `sha256(resolved_path + "\0" + size + "\0" + mtime_ns)`. Recomputing the
//! same fingerprint lets the Rust runtime read and extend memory built by the
//! Python implementation without destructive migration.

use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use sha2::{Digest, Sha256};

use crate::core::error::{OvError, OvResult};

/// Resolve a path the way Python's `Path.expanduser().resolve()` does: absolute,
/// canonical where possible, without the Windows `\\?\` verbatim prefix.
pub fn normalize_path(path: &str) -> PathBuf {
    let expanded = expand_tilde(path);
    let base = if expanded.is_absolute() { expanded } else {
        std::env::current_dir().map(|d| d.join(&expanded)).unwrap_or(expanded)
    };
    let canonical = std::fs::canonicalize(&base).unwrap_or(base);
    PathBuf::from(strip_verbatim(&canonical.to_string_lossy()))
}

fn expand_tilde(input: &str) -> PathBuf {
    if input == "~" || input.starts_with("~/") || input.starts_with("~\\") {
        let home = std::env::var("USERPROFILE")
            .or_else(|_| std::env::var("HOME"))
            .unwrap_or_default();
        if input.len() == 1 {
            return PathBuf::from(home);
        }
        return PathBuf::from(home).join(&input[2..]);
    }
    PathBuf::from(input)
}

pub fn strip_verbatim(path: &str) -> String {
    if let Some(rest) = path.strip_prefix(r"\\?\UNC\") {
        format!(r"\\{rest}")
    } else if let Some(rest) = path.strip_prefix(r"\\?\") {
        rest.to_string()
    } else {
        path.to_string()
    }
}

/// File metadata used to identify a source revision.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceIdentity {
    pub resolved_path: String,
    pub size_bytes: u64,
    pub mtime_ns: u128,
    pub fingerprint: String,
}

/// Compute the legacy fingerprint for an existing source file.
pub fn source_identity(source_path: &str) -> OvResult<SourceIdentity> {
    let path = normalize_path(source_path);
    let meta = std::fs::metadata(&path)
        .map_err(|e| OvError::video_not_found(&format!("{} ({e})", path.display())))?;
    if !meta.is_file() {
        return Err(OvError::media_error(format!("Not a file: {}", path.display())));
    }
    let resolved = path.to_string_lossy().to_string();
    let mtime_ns = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let raw = format!("{resolved}\0{}\0{mtime_ns}", meta.len());
    let mut hasher = Sha256::new();
    hasher.update(raw.as_bytes());
    let fingerprint = hex::encode(hasher.finalize());
    Ok(SourceIdentity {
        resolved_path: resolved,
        size_bytes: meta.len(),
        mtime_ns,
        fingerprint,
    })
}

/// Compute the legacy fingerprint string for an existing source file.
pub fn source_fingerprint(source_path: &str) -> OvResult<String> {
    Ok(source_identity(source_path)?.fingerprint)
}

/// Full content hash of a file (used for artifact verification).
pub fn file_sha256(path: &Path) -> OvResult<String> {
    use std::io::Read;
    let mut f = std::fs::File::open(path).map_err(|e| OvError::io(e.to_string()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = f.read(&mut buf).map_err(|e| OvError::io(e.to_string()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

/// Short content-addressed key from arbitrary material.
pub fn content_key(namespace: &str, material: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(namespace.as_bytes());
    hasher.update([0u8]);
    hasher.update(material);
    hex::encode(hasher.finalize())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_windows_verbatim_prefixes() {
        assert_eq!(strip_verbatim(r"\\?\C:\tmp\a.mp4"), r"C:\tmp\a.mp4");
        assert_eq!(strip_verbatim(r"\\?\UNC\srv\share\a.mp4"), r"\\srv\share\a.mp4");
        assert_eq!(strip_verbatim(r"C:\tmp\a.mp4"), r"C:\tmp\a.mp4");
    }

    #[test]
    fn fingerprint_is_stable_and_matches_legacy_formula() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("sample.bin");
        std::fs::write(&file, b"hello").unwrap();
        let id = source_identity(file.to_str().unwrap()).unwrap();
        let raw = format!("{}\0{}\0{}", id.resolved_path, id.size_bytes, id.mtime_ns);
        let mut hasher = Sha256::new();
        hasher.update(raw.as_bytes());
        assert_eq!(id.fingerprint, hex::encode(hasher.finalize()));
        assert_eq!(id.fingerprint.len(), 64);
        // Stable across calls and independent of path spelling.
        let id2 = source_fingerprint(file.to_str().unwrap()).unwrap();
        assert_eq!(id.fingerprint, id2);
    }

    #[test]
    fn missing_source_reports_video_not_found() {
        let err = source_identity("definitely/not/a/real/file.mp4").unwrap_err();
        assert_eq!(err.code, "VIDEO_NOT_FOUND");
    }
}
