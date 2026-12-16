//! Local model cache discovery.
//!
//! Finds GGUF VLM/LLM weights, paired multimodal projectors and whisper.cpp
//! GGML models that already exist on disk in OpenVision, LM Studio, llama.cpp,
//! Hugging Face and user-provided directories. Files are referenced in place;
//! nothing is downloaded, copied, moved or modified.

use std::collections::HashSet;
use std::env;
use std::fs::{self, File};
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::core::config::openvision_home;
use crate::core::events::SCHEMA_VERSION;

const MAX_METADATA_ENTRIES: usize = 512;
const MAX_STRING_BYTES: u64 = 4 * 1024 * 1024;
const MAX_SCAN_DEPTH: usize = 8;
const MAX_SCAN_FILES: usize = 50_000;
const MAX_ARRAY_ITEMS: u64 = 1_000_000;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelRoot {
    pub path: String,
    pub source: String,
    pub exists: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiscoveredModel {
    /// File stem used as a human-friendly model identifier (not necessarily unique).
    pub id: String,
    /// `vlm` (GGUF with a paired projector in the same directory), `llm` (GGUF
    /// without a projector), `projector` (multimodal projector/clip weights), or
    /// `whisper` (whisper.cpp `ggml-*.bin` model).
    pub kind: String,
    pub name: String,
    pub path: String,
    pub root: String,
    pub source: String,
    /// `gguf` or `whisper-ggml`
    pub format: String,
    pub size_bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub architecture: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quantization: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub license: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_length: Option<u64>,
    /// For `vlm` entries, the selected `mmproj`/clip projector path.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub projector_path: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ModelCounts {
    pub total: usize,
    pub vlm: usize,
    pub llm: usize,
    pub projector: usize,
    pub whisper: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelDiscoveryReport {
    pub schema_version: String,
    pub generated_at: String,
    pub roots: Vec<ModelRoot>,
    pub models: Vec<DiscoveredModel>,
    pub counts: ModelCounts,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Default)]
struct GgufSummary {
    architecture: Option<String>,
    model_type: Option<String>,
    name: Option<String>,
    license: Option<String>,
    quantization: Option<String>,
    context_length: Option<u64>,
    warnings: Vec<String>,
}

#[derive(Debug, Clone)]
struct ScannedFile {
    canonical: PathBuf,
    absolute: PathBuf,
    root: String,
    source: String,
}

fn env_path(name: &str) -> Option<PathBuf> {
    env::var_os(name)
        .map(PathBuf::from)
        .filter(|p| !p.as_os_str().is_empty())
}

fn home_dir() -> Option<PathBuf> {
    env_path("USERPROFILE").or_else(|| env_path("HOME"))
}

fn canonical_key(path: &Path) -> PathBuf {
    fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

fn display_path(path: &Path) -> String {
    let absolute = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    absolute.to_string_lossy().to_string()
}

fn push_root(roots: &mut Vec<ModelRoot>, seen: &mut HashSet<String>, path: PathBuf, source: &str) {
    let canonical = canonical_key(&path).to_string_lossy().to_string();
    let key = if cfg!(windows) { canonical.to_lowercase() } else { canonical };
    if seen.contains(&key) {
        return;
    }
    seen.insert(key);
    let exists = path.is_dir();
    roots.push(ModelRoot {
        path: display_path(&path),
        source: source.to_string(),
        exists,
    });
}

fn default_roots() -> Vec<ModelRoot> {
    let mut roots = Vec::new();
    let mut seen = HashSet::new();

    if let Some(dirs) = env_path("OPENVISION_MODEL_DIRS") {
        for p in env::split_paths(&dirs) {
            if !p.as_os_str().is_empty() {
                push_root(&mut roots, &mut seen, p, "OPENVISION_MODEL_DIRS");
            }
        }
    }

    let home = openvision_home();
    push_root(&mut roots, &mut seen, home.join("models"), "openvision_models");

    let candidate_roots: Vec<(PathBuf, &'static str)> = {
        let mut v = Vec::new();
        if let Some(cache) = env_path("LLAMA_CACHE") {
            v.push((cache, "llama.cpp_cache"));
        }
        if cfg!(target_os = "windows") {
            if let Some(local) = env_path("LOCALAPPDATA") {
                v.push((local.join("llama.cpp"), "llama.cpp_cache"));
            }
            if let Some(user) = home_dir() {
                v.push((user.join(".lmstudio").join("models"), "lm_studio"));
                v.push((user.join(".cache").join("llama.cpp"), "llama.cpp_cache"));
                v.push((user.join(".cache").join("whisper.cpp"), "whisper.cpp_cache"));
            }
        } else if cfg!(target_os = "macos") {
            if let Some(user) = home_dir() {
                v.push((user.join(".lmstudio").join("models"), "lm_studio"));
                v.push((user.join(".cache").join("lm-studio").join("models"), "lm_studio"));
                v.push((
                    user.join("Library")
                        .join("Application Support")
                        .join("LM Studio")
                        .join("models"),
                    "lm_studio",
                ));
                v.push((user.join("Library").join("Caches").join("llama.cpp"), "llama.cpp_cache"));
                v.push((user.join(".cache").join("llama.cpp"), "llama.cpp_cache"));
                v.push((user.join(".cache").join("whisper.cpp"), "whisper.cpp_cache"));
            }
        } else {
            if let Some(user) = home_dir() {
                v.push((user.join(".lmstudio").join("models"), "lm_studio"));
                v.push((user.join(".cache").join("lm-studio").join("models"), "lm_studio"));
                v.push((user.join(".cache").join("whisper.cpp"), "whisper.cpp_cache"));
                let xdg = env_path("XDG_CACHE_HOME")
                    .unwrap_or_else(|| user.join(".cache"));
                v.push((xdg.join("llama.cpp"), "llama.cpp_cache"));
            }
        }
        if let Some(hf) = env_path("HF_HUB_CACHE") {
            v.push((hf, "huggingface_cache"));
        } else if let Some(hf_home) = env_path("HF_HOME") {
            v.push((hf_home.join("hub"), "huggingface_cache"));
        } else if let Some(user) = home_dir() {
            v.push((user.join(".cache").join("huggingface").join("hub"), "huggingface_cache"));
        }
        v
    };

    for (path, source) in candidate_roots {
        if path.is_dir() {
            push_root(&mut roots, &mut seen, path, source);
        }
    }
    roots
}

fn roots_from_cli(dirs: &[PathBuf]) -> Vec<ModelRoot> {
    let mut roots = Vec::new();
    let mut seen = HashSet::new();
    for dir in dirs {
        push_root(&mut roots, &mut seen, dir.clone(), "cli");
    }
    roots
}

fn is_whisper_model_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.starts_with("ggml-") && lower.ends_with(".bin")
}

fn looks_like_projector_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.starts_with("mmproj") || lower.contains("mmproj")
}

fn gguf_file_type_name(file_type: u64) -> Option<&'static str> {
    match file_type {
        0 => Some("F32"),
        1 => Some("F16"),
        2 => Some("Q4_0"),
        3 => Some("Q4_1"),
        7 => Some("Q8_0"),
        8 => Some("Q5_0"),
        9 => Some("Q5_1"),
        10 => Some("Q2_K"),
        11 => Some("Q3_K_S"),
        12 => Some("Q3_K_M"),
        13 => Some("Q3_K_L"),
        14 => Some("Q4_K_S"),
        15 => Some("Q4_K_M"),
        16 => Some("Q5_K_S"),
        17 => Some("Q5_K_M"),
        18 => Some("Q6_K"),
        _ => None,
    }
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32, String> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf).map_err(|e| e.to_string())?;
    Ok(u32::from_le_bytes(buf))
}

fn read_u64<R: Read>(r: &mut R) -> Result<u64, String> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf).map_err(|e| e.to_string())?;
    Ok(u64::from_le_bytes(buf))
}

fn read_string<R: Read>(r: &mut R) -> Result<String, String> {
    let len = read_u64(r)?;
    if len > MAX_STRING_BYTES {
        return Err(format!("metadata string too large ({len} bytes)"));
    }
    let mut buf = vec![0u8; len as usize];
    r.read_exact(&mut buf).map_err(|e| e.to_string())?;
    String::from_utf8(buf).map_err(|e| format!("metadata string is not UTF-8: {e}"))
}

fn skip_array<R: Read>(r: &mut R, elem_type: u32, count: u64, depth: usize) -> Result<(), String> {
    if depth > 4 {
        return Err("metadata array nesting too deep".into());
    }
    if count > MAX_ARRAY_ITEMS {
        return Err(format!("metadata array too large ({count} items)"));
    }
    match elem_type {
        0 | 1 | 7 => skip_bytes(r, count),
        2 | 3 => skip_bytes(r, count.checked_mul(2).ok_or("array size overflow")?),
        4 | 5 | 6 => skip_bytes(r, count.checked_mul(4).ok_or("array size overflow")?),
        10 | 11 | 12 => skip_bytes(r, count.checked_mul(8).ok_or("array size overflow")?),
        8 => {
            for _ in 0..count {
                let len = read_u64(r)?;
                if len > MAX_STRING_BYTES {
                    return Err(format!("metadata string too large ({len} bytes)"));
                }
                skip_bytes(r, len)?;
            }
            Ok(())
        }
        9 => {
            for _ in 0..count {
                let nested_type = read_u32(r)?;
                let nested_count = read_u64(r)?;
                skip_array(r, nested_type, nested_count, depth + 1)?;
            }
            Ok(())
        }
        other => Err(format!("unknown GGUF metadata type {other}")),
    }
}

fn skip_bytes<R: Read>(r: &mut R, len: u64) -> Result<(), String> {
    let mut remaining = len;
    let mut buf = [0u8; 8192];
    while remaining > 0 {
        let want = remaining.min(buf.len() as u64) as usize;
        r.read_exact(&mut buf[..want]).map_err(|e| e.to_string())?;
        remaining -= want as u64;
    }
    Ok(())
}

fn skip_value<R: Read>(r: &mut R, value_type: u32) -> Result<(), String> {
    match value_type {
        0 | 1 | 7 => skip_bytes(r, 1),
        2 | 3 => skip_bytes(r, 2),
        4 | 5 | 6 => skip_bytes(r, 4),
        10 | 11 | 12 => skip_bytes(r, 8),
        8 => {
            let len = read_u64(r)?;
            if len > MAX_STRING_BYTES {
                return Err(format!("metadata string too large ({len} bytes)"));
            }
            skip_bytes(r, len)
        }
        9 => {
            let elem_type = read_u32(r)?;
            let count = read_u64(r)?;
            skip_array(r, elem_type, count, 0)
        }
        other => Err(format!("unknown GGUF metadata type {other}")),
    }
}

fn read_int_value<R: Read>(r: &mut R, value_type: u32) -> Result<Option<u64>, String> {
    match value_type {
        0 => {
            let mut b = [0u8; 1];
            r.read_exact(&mut b).map_err(|e| e.to_string())?;
            Ok(Some(b[0] as u64))
        }
        2 => {
            let mut b = [0u8; 2];
            r.read_exact(&mut b).map_err(|e| e.to_string())?;
            Ok(Some(u16::from_le_bytes(b) as u64))
        }
        4 => Ok(Some(read_u32(r)? as u64)),
        10 => Ok(Some(read_u64(r)?)),
        1 | 3 | 5 | 11 => {
            let size = match value_type {
                1 => 1,
                3 => 2,
                5 => 4,
                _ => 8,
            };
            let mut b = vec![0u8; size];
            r.read_exact(&mut b).map_err(|e| e.to_string())?;
            Ok(None)
        }
        _ => {
            skip_value(r, value_type)?;
            Ok(None)
        }
    }
}

/// Parse GGUF metadata needed for model discovery. The file is read in a
/// streaming fashion; tokenizer arrays are skipped without loading the model.
/// Metadata keys are not guaranteed to be ordered, so parsing continues past
/// `tokenizer.*` entries to find fields such as `general.file_type`.
fn read_gguf_summary(path: &Path) -> Result<GgufSummary, String> {
    let file = File::open(path).map_err(|e| e.to_string())?;
    let mut r = BufReader::new(file);
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic).map_err(|e| e.to_string())?;
    if &magic != b"GGUF" {
        return Err("not a GGUF file (bad magic)".into());
    }
    let version = read_u32(&mut r)?;
    if !(2..=3).contains(&version) {
        return Err(format!("unsupported GGUF version {version}"));
    }
    let _tensor_count = read_u64(&mut r)?;
    let kv_count = read_u64(&mut r)?;

    let mut summary = GgufSummary::default();
    let entries = kv_count.min(MAX_METADATA_ENTRIES as u64);
    for _ in 0..entries {
        let key = match read_string(&mut r) {
            Ok(k) => k,
            Err(e) => {
                summary.warnings.push(format!("metadata stopped early: {e}"));
                break;
            }
        };
        let value_type = match read_u32(&mut r) {
            Ok(t) => t,
            Err(e) => {
                summary.warnings.push(format!("metadata stopped early: {e}"));
                break;
            }
        };
        let result: Result<(), String> = (|| {
            match key.as_str() {
                "general.architecture" => {
                    if value_type == 8 {
                        summary.architecture = Some(read_string(&mut r)?);
                    } else {
                        skip_value(&mut r, value_type)?;
                    }
                }
                "general.type" => {
                    if value_type == 8 {
                        summary.model_type = Some(read_string(&mut r)?);
                    } else {
                        skip_value(&mut r, value_type)?;
                    }
                }
                "general.name" => {
                    if value_type == 8 {
                        summary.name = Some(read_string(&mut r)?);
                    } else {
                        skip_value(&mut r, value_type)?;
                    }
                }
                "general.license" => {
                    if value_type == 8 {
                        summary.license = Some(read_string(&mut r)?);
                    } else {
                        skip_value(&mut r, value_type)?;
                    }
                }
                "general.file_type" => {
                    if let Some(file_type) = read_int_value(&mut r, value_type)? {
                        summary.quantization = gguf_file_type_name(file_type)
                            .map(|s| s.to_string())
                            .or_else(|| Some(format!("file_type_{file_type}")));
                    }
                }
                _ if key.ends_with(".context_length") => {
                    if let Some(v) = read_int_value(&mut r, value_type)? {
                        summary.context_length = Some(v);
                    }
                }
                _ => skip_value(&mut r, value_type)?,
            }
            Ok(())
        })();
        if let Err(e) = result {
            summary.warnings.push(format!("metadata stopped at '{key}': {e}"));
            break;
        }
    }
    Ok(summary)
}

fn scan_dir(
    dir: &Path,
    root: &ModelRoot,
    depth: usize,
    files: &mut Vec<ScannedFile>,
    warnings: &mut Vec<String>,
) {
    if depth > MAX_SCAN_DEPTH || files.len() >= MAX_SCAN_FILES {
        return;
    }
    let entries = match fs::read_dir(dir) {
        Ok(e) => e,
        Err(e) => {
            warnings.push(format!("cannot read directory {}: {e}", dir.display()));
            return;
        }
    };
    let mut paths: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|e| e.path())).collect();
    paths.sort();
    for path in paths {
        if files.len() >= MAX_SCAN_FILES {
            warnings.push(format!("scan stopped after {MAX_SCAN_FILES} files"));
            return;
        }
        let meta = match fs::symlink_metadata(&path) {
            Ok(m) => m,
            Err(_) => continue,
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            let name = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or_default();
            if matches!(name, ".git" | "node_modules" | "target" | ".cache") || name.starts_with('.') {
                continue;
            }
            scan_dir(&path, root, depth + 1, files, warnings);
        } else if meta.is_file() {
            let name = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or_default();
            let lower = name.to_ascii_lowercase();
            if lower.ends_with(".gguf") || is_whisper_model_name(name) {
                files.push(ScannedFile {
                    canonical: canonical_key(&path),
                    absolute: std::path::absolute(&path).unwrap_or(path.clone()),
                    root: root.path.clone(),
                    source: root.source.clone(),
                });
            }
        }
    }
}

/// Discover models under the given root directories. This is the pure,
/// deterministic core used by both the CLI and tests; no network access is
/// performed.
pub fn discover_models_in_roots(roots: &[ModelRoot]) -> ModelDiscoveryReport {
    let mut warnings = Vec::new();
    let mut scanned: Vec<ScannedFile> = Vec::new();
    let mut seen_files: HashSet<PathBuf> = HashSet::new();

    for root in roots {
        if !root.exists {
            warnings.push(format!("model root does not exist: {} ({})", root.path, root.source));
            continue;
        }
        let mut found = Vec::new();
        scan_dir(Path::new(&root.path), root, 0, &mut found, &mut warnings);
        for file in found {
            if seen_files.insert(file.canonical.clone()) {
                scanned.push(file);
            }
        }
    }

    struct RawModel {
        file: ScannedFile,
        stem: String,
        is_projector: bool,
        is_whisper: bool,
        gguf: Option<GgufSummary>,
        size_bytes: u64,
    }

    let mut raw: Vec<RawModel> = Vec::new();
    for file in scanned {
        let name = file
            .absolute
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default()
            .to_string();
        let stem = file
            .absolute
            .file_stem()
            .and_then(|n| n.to_str())
            .unwrap_or(&name)
            .to_string();
        let size_bytes = fs::metadata(&file.absolute).map(|m| m.len()).unwrap_or(0);
        if is_whisper_model_name(&name) {
            raw.push(RawModel {
                file,
                stem,
                is_projector: false,
                is_whisper: true,
                gguf: None,
                size_bytes,
            });
            continue;
        }
        match read_gguf_summary(&file.absolute) {
            Ok(mut summary) => {
                for w in summary.warnings.drain(..) {
                    warnings.push(format!("{}: {w}", file.absolute.display()));
                }
                let is_clip = summary
                    .architecture
                    .as_deref()
                    .map(|a| a.eq_ignore_ascii_case("clip"))
                    .unwrap_or(false)
                    || summary
                        .model_type
                        .as_deref()
                        .map(|t| t.to_ascii_lowercase().contains("clip"))
                        .unwrap_or(false)
                    || looks_like_projector_name(&name);
                raw.push(RawModel {
                    file,
                    stem,
                    is_projector: is_clip,
                    is_whisper: false,
                    gguf: Some(summary),
                    size_bytes,
                });
            }
            Err(e) => {
                warnings.push(format!("skipping {}: {e}", file.absolute.display()));
            }
        }
    }

    // Map each directory to its projector candidates so VLM weights can be
    // paired with the matching mmproj/clip file without copying anything.
    let mut projectors_by_dir: std::collections::HashMap<PathBuf, Vec<String>> =
        std::collections::HashMap::new();
    for m in raw.iter().filter(|m| m.is_projector) {
        if let Some(parent) = m.file.absolute.parent() {
            projectors_by_dir
                .entry(parent.to_path_buf())
                .or_default()
                .push(m.file.absolute.to_string_lossy().to_string());
        }
    }
    for v in projectors_by_dir.values_mut() {
        v.sort();
    }

    let mut models: Vec<DiscoveredModel> = Vec::new();
    for m in raw {
        let path = m.file.absolute.to_string_lossy().to_string();
        if m.is_whisper {
            models.push(DiscoveredModel {
                id: m.stem.clone(),
                kind: "whisper".into(),
                name: m.stem,
                path,
                root: m.file.root,
                source: m.file.source,
                format: "whisper-ggml".into(),
                size_bytes: m.size_bytes,
                architecture: None,
                model_type: None,
                quantization: None,
                license: None,
                context_length: None,
                projector_path: None,
            });
            continue;
        }
        let summary = m.gguf.unwrap_or_default();
        let name = summary
            .name
            .clone()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| m.stem.clone());
        let (kind, projector_path) = if m.is_projector {
            ("projector", None)
        } else {
            let parent = m.file.absolute.parent();
            let candidates = parent
                .and_then(|p| projectors_by_dir.get(p))
                .cloned()
                .unwrap_or_default();
            if let Some(chosen) = candidates.first().cloned() {
                if candidates.len() > 1 {
                    warnings.push(format!(
                        "multiple projectors found next to {}; using {}",
                        m.file.absolute.display(),
                        chosen
                    ));
                }
                ("vlm", Some(chosen))
            } else {
                ("llm", None)
            }
        };
        models.push(DiscoveredModel {
            id: m.stem,
            kind: kind.into(),
            name,
            path,
            root: m.file.root,
            source: m.file.source,
            format: "gguf".into(),
            size_bytes: m.size_bytes,
            architecture: summary.architecture,
            model_type: summary.model_type,
            quantization: summary.quantization,
            license: summary.license,
            context_length: summary.context_length,
            projector_path,
        });
    }

    fn kind_order(kind: &str) -> u8 {
        match kind {
            "vlm" => 0,
            "llm" => 1,
            "whisper" => 2,
            "projector" => 3,
            _ => 4,
        }
    }
    models.sort_by(|a, b| {
        kind_order(&a.kind)
            .cmp(&kind_order(&b.kind))
            .then_with(|| a.name.to_lowercase().cmp(&b.name.to_lowercase()))
            .then_with(|| a.path.cmp(&b.path))
    });

    let mut counts = ModelCounts {
        total: models.len(),
        ..ModelCounts::default()
    };
    for m in &models {
        match m.kind.as_str() {
            "vlm" => counts.vlm += 1,
            "llm" => counts.llm += 1,
            "projector" => counts.projector += 1,
            "whisper" => counts.whisper += 1,
            _ => {}
        }
    }

    ModelDiscoveryReport {
        schema_version: SCHEMA_VERSION.to_string(),
        generated_at: chrono::Utc::now().to_rfc3339(),
        roots: roots.to_vec(),
        models,
        counts,
        warnings,
    }
}

/// Discover models using OpenVision, LM Studio, llama.cpp, whisper.cpp and
/// Hugging Face cache locations plus `OPENVISION_MODEL_DIRS`. When `dirs` is
/// non-empty, only those directories are scanned.
pub fn discover_models(dirs: &[PathBuf]) -> ModelDiscoveryReport {
    let roots = if dirs.is_empty() {
        default_roots()
    } else {
        roots_from_cli(dirs)
    };
    discover_models_in_roots(&roots)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn kv_string(buf: &mut Vec<u8>, key: &str, value: &str) {
        push_str(buf, key);
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_str(buf, value);
    }

    fn kv_u32(buf: &mut Vec<u8>, key: &str, value: u32) {
        push_str(buf, key);
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&value.to_le_bytes());
    }

    fn write_gguf(path: &Path, entries: &[(&str, &str, &str)]) {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&(entries.len() as u64).to_le_bytes());
        for (key, kind, value) in entries {
            match *kind {
                "str" => kv_string(&mut buf, key, value),
                "u32" => kv_u32(&mut buf, key, value.parse::<u32>().unwrap()),
                _ => unreachable!(),
            }
        }
        fs::write(path, buf).unwrap();
    }

    #[test]
    fn discovers_vlm_projector_whisper_and_metadata() {
        let dir = TempDir::new().unwrap();
        let model_dir = dir.path().join("smolvlm");
        fs::create_dir_all(&model_dir).unwrap();
        write_gguf(
            &model_dir.join("TestVLM-Q8_0.gguf"),
            &[
                ("general.architecture", "str", "llama"),
                ("general.type", "str", "model"),
                ("general.name", "str", "Test VLM"),
                ("general.license", "str", "apache-2.0"),
                ("general.file_type", "u32", "7"),
                ("llama.context_length", "u32", "4096"),
            ],
        );
        write_gguf(
            &model_dir.join("mmproj-TestVLM-Q8_0.gguf"),
            &[
                ("general.architecture", "str", "clip"),
                ("general.type", "str", "clip-vision"),
                ("general.name", "str", "Test VLM"),
            ],
        );
        write_gguf(
            &dir.path().join("TextOnly-Q4_K_M.gguf"),
            &[
                ("general.architecture", "str", "llama"),
                ("general.name", "str", "Text Only"),
                ("general.file_type", "u32", "15"),
            ],
        );
        fs::write(dir.path().join("ggml-base.en-q5_1.bin"), b"fake whisper model").unwrap();
        fs::create_dir_all(dir.path().join(".hidden")).unwrap();
        fs::write(dir.path().join(".hidden").join("hidden.gguf"), b"ignored").unwrap();

        let roots = vec![ModelRoot {
            path: display_path(dir.path()),
            source: "cli".into(),
            exists: true,
        }];
        let report = discover_models_in_roots(&roots);
        assert_eq!(report.counts.vlm, 1);
        assert_eq!(report.counts.llm, 1);
        assert_eq!(report.counts.projector, 1);
        assert_eq!(report.counts.whisper, 1);
        assert_eq!(report.counts.total, 4);
        assert!(report.warnings.is_empty(), "warnings: {:?}", report.warnings);

        let vlm = report.models.iter().find(|m| m.kind == "vlm").unwrap();
        assert_eq!(vlm.name, "Test VLM");
        assert_eq!(vlm.quantization.as_deref(), Some("Q8_0"));
        assert_eq!(vlm.license.as_deref(), Some("apache-2.0"));
        assert_eq!(vlm.context_length, Some(4096));
        assert!(vlm
            .projector_path
            .as_deref()
            .unwrap()
            .ends_with("mmproj-TestVLM-Q8_0.gguf"));

        let whisper = report.models.iter().find(|m| m.kind == "whisper").unwrap();
        assert_eq!(whisper.id, "ggml-base.en-q5_1");
        assert_eq!(whisper.format, "whisper-ggml");
        let llm = report.models.iter().find(|m| m.kind == "llm").unwrap();
        assert_eq!(llm.quantization.as_deref(), Some("Q4_K_M"));
    }

    #[test]
    fn malformed_gguf_reports_warning_without_crashing() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("broken.gguf"), b"not a gguf").unwrap();
        let roots = vec![ModelRoot {
            path: display_path(dir.path()),
            source: "cli".into(),
            exists: true,
        }];
        let report = discover_models_in_roots(&roots);
        assert!(report.models.is_empty());
        assert_eq!(report.warnings.len(), 1);
        assert!(report.warnings[0].contains("broken.gguf"));
    }
}
