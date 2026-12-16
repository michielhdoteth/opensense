//! Managed local model sidecars.
//!
//! When a run selects the `local-managed` provider, OpenVision discovers an
//! already-downloaded model with [`crate::models`] and launches a loopback-only
//! `llama-server` or `whisper-server` child process for the duration of the
//! run, routing the existing HTTP adapters to it. The child is killed when the
//! run ends or is cancelled. No models are downloaded, copied or modified.

use std::collections::HashMap;
use std::fs::File;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};

use serde::Serialize;
use tokio::process::{Child, Command};
use tokio::sync::Mutex as AsyncMutex;
use tokio_util::sync::CancellationToken;

use crate::core::config::RuntimeConfig;
use crate::core::error::{OvError, OvResult};
use crate::core::events::SCHEMA_VERSION;
use crate::models::{discover_models, DiscoveredModel, ModelDiscoveryReport};

const MANAGED_PROVIDER_NAMES: &[&str] = &["local-managed", "local_managed", "managed", "sidecar"];

/// Returns true when a provider name requests a managed local sidecar.
pub fn is_managed_provider(name: &str) -> bool {
    MANAGED_PROVIDER_NAMES.contains(&name.trim().to_ascii_lowercase().as_str())
}

#[derive(Debug, Clone, Serialize)]
pub struct SidecarStatus {
    pub kind: String,
    pub model_id: String,
    pub model_path: String,
    pub endpoint: String,
    pub pid: Option<u32>,
    pub schema_version: String,
}

struct SidecarModel {
    id: String,
    path: PathBuf,
    projector: Option<PathBuf>,
    context_length: Option<u64>,
}

fn same_file(a: &Path, b: &Path) -> bool {
    let ca = std::fs::canonicalize(a).unwrap_or_else(|_| a.to_path_buf());
    let cb = std::fs::canonicalize(b).unwrap_or_else(|_| b.to_path_buf());
    let sa = ca.to_string_lossy();
    let sb = cb.to_string_lossy();
    if cfg!(windows) {
        sa.eq_ignore_ascii_case(&sb)
    } else {
        sa == sb
    }
}

fn matches_selector(m: &DiscoveredModel, selector: &str) -> bool {
    let sel = selector.trim();
    let lower = sel.to_ascii_lowercase();
    let path = Path::new(&m.path);
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    lower == m.id.to_ascii_lowercase()
        || lower == m.name.to_ascii_lowercase()
        || lower == stem
        || lower == file_name
        || lower == m.path.to_ascii_lowercase()
        || same_file(path, Path::new(sel))
}

fn available_ids(report: &ModelDiscoveryReport, kind: &str) -> String {
    let ids: Vec<String> = report
        .models
        .iter()
        .filter(|m| m.kind == kind)
        .map(|m| m.id.clone())
        .collect();
    if ids.is_empty() {
        "(none discovered)".to_string()
    } else {
        ids.join(", ")
    }
}

fn find_projector(dir: &Path) -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .map(|e| e.eq_ignore_ascii_case("gguf"))
                    .unwrap_or(false)
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .map(|n| {
                        let lower = n.to_ascii_lowercase();
                        lower.contains("mmproj") || lower.contains("clip") || lower.contains("projector")
                    })
                    .unwrap_or(false)
        })
        .collect();
    candidates.sort();
    candidates.into_iter().next()
}

fn vlm_from_model(m: &DiscoveredModel) -> OvResult<SidecarModel> {
    let path = PathBuf::from(&m.path);
    if !path.is_file() {
        return Err(OvError::backend_unavailable(format!(
            "Discovered VLM model file no longer exists: {}",
            path.display()
        )));
    }
    let projector = m
        .projector_path
        .as_ref()
        .map(PathBuf::from)
        .filter(|p| p.is_file())
        .or_else(|| path.parent().and_then(find_projector))
        .ok_or_else(|| {
            OvError::backend_unavailable(format!(
                "VLM model '{}' has no paired mmproj/projector file in the same directory",
                m.id
            ))
        })?;
    Ok(SidecarModel {
        id: m.id.clone(),
        path,
        projector: Some(projector),
        context_length: m.context_length,
    })
}

fn choose_vlm_model(report: &ModelDiscoveryReport, selector: Option<&str>) -> OvResult<SidecarModel> {
    if let Some(sel) = selector.map(str::trim).filter(|s| !s.is_empty()) {
        let p = PathBuf::from(sel);
        if p.is_file() {
            if let Some(m) = report
                .models
                .iter()
                .find(|m| m.kind == "vlm" && same_file(Path::new(&m.path), &p))
            {
                return vlm_from_model(m);
            }
            let projector = find_projector(p.parent().unwrap_or_else(|| Path::new(".")))
                .ok_or_else(|| {
                    OvError::backend_unavailable(format!(
                        "VLM model '{}' has no paired mmproj/projector .gguf in the same directory",
                        p.display()
                    ))
                })?;
            let id = p
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("local-vlm")
                .to_string();
            return Ok(SidecarModel {
                id,
                path: p,
                projector: Some(projector),
                context_length: None,
            });
        }
        if let Some(m) = report
            .models
            .iter()
            .find(|m| m.kind == "vlm" && matches_selector(m, sel))
        {
            return vlm_from_model(m);
        }
        return Err(OvError::config(format!(
            "VLM model '{}' was not found among discovered models. Available VLM ids: {}",
            sel,
            available_ids(report, "vlm")
        )));
    }
    let m = report
        .models
        .iter()
        .find(|m| m.kind == "vlm")
        .ok_or_else(|| {
            OvError::backend_unavailable(
                "No local VLM model with a paired mmproj/projector was found. Put GGUF weights \
                 and the projector in OPENVISION_MODEL_DIRS, ~/.openvision/models, or an LM \
                 Studio/llama.cpp cache (see `openvision models`).",
            )
        })?;
    vlm_from_model(m)
}

/// Pick a discovered VLM model, honoring an explicit id/name/path selector.
pub fn select_vlm_model(
    report: &ModelDiscoveryReport,
    selector: Option<&str>,
) -> OvResult<(String, PathBuf, PathBuf)> {
    let chosen = choose_vlm_model(report, selector)?;
    Ok((
        chosen.id,
        chosen.path,
        chosen.projector.expect("vlm_from_model always sets projector"),
    ))
}

fn whisper_from_model(m: &DiscoveredModel) -> OvResult<SidecarModel> {
    let path = PathBuf::from(&m.path);
    if !path.is_file() {
        return Err(OvError::backend_unavailable(format!(
            "Discovered whisper model file no longer exists: {}",
            path.display()
        )));
    }
    Ok(SidecarModel { id: m.id.clone(), path, projector: None, context_length: None })
}

fn choose_whisper_model(
    report: &ModelDiscoveryReport,
    selector: Option<&str>,
) -> OvResult<SidecarModel> {
    if let Some(sel) = selector.map(str::trim).filter(|s| !s.is_empty()) {
        let p = PathBuf::from(sel);
        if p.is_file() {
            let id = p
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("local-whisper")
                .to_string();
            return Ok(SidecarModel { id, path: p, projector: None, context_length: None });
        }
        if let Some(m) = report
            .models
            .iter()
            .find(|m| m.kind == "whisper" && matches_selector(m, sel))
        {
            return whisper_from_model(m);
        }
        return Err(OvError::config(format!(
            "Whisper model '{}' was not found among discovered models. Available whisper ids: {}",
            sel,
            available_ids(report, "whisper")
        )));
    }
    let m = report
        .models
        .iter()
        .find(|m| m.kind == "whisper")
        .ok_or_else(|| {
            OvError::backend_unavailable(
                "No local whisper.cpp model (ggml-*.bin) was found. Put a model in \
                 OPENVISION_MODEL_DIRS, ~/.openvision/models, or a whisper.cpp cache (see \
                 `openvision models`).",
            )
        })?;
    whisper_from_model(m)
}

/// Pick a discovered whisper.cpp model, honoring an explicit id/name/path selector.
pub fn select_whisper_model(
    report: &ModelDiscoveryReport,
    selector: Option<&str>,
) -> OvResult<(String, PathBuf)> {
    let chosen = choose_whisper_model(report, selector)?;
    Ok((chosen.id, chosen.path))
}

fn threads_from(cfg: &RuntimeConfig) -> usize {
    cfg.budgets.cpu_threads
}

/// Arguments for a managed `llama-server` process (loopback only).
pub fn llama_server_args(
    model: &Path,
    projector: &Path,
    port: u16,
    ctx_size: u64,
    threads: usize,
    device: &str,
) -> Vec<String> {
    let mut args = vec![
        "-m".to_string(),
        model.to_string_lossy().to_string(),
        "--mmproj".to_string(),
        projector.to_string_lossy().to_string(),
        "--host".to_string(),
        "127.0.0.1".to_string(),
        "--port".to_string(),
        port.to_string(),
        "--ctx-size".to_string(),
        ctx_size.to_string(),
    ];
    if device.eq_ignore_ascii_case("cpu") {
        args.push("--device".to_string());
        args.push("none".to_string());
    }
    if threads > 0 {
        args.push("-t".to_string());
        args.push(threads.to_string());
    }
    args
}

/// Arguments for a managed `whisper-server` process (loopback only).
pub fn whisper_server_args(model: &Path, port: u16, threads: usize, device: &str) -> Vec<String> {
    let mut args = vec![
        "-m".to_string(),
        model.to_string_lossy().to_string(),
        "--host".to_string(),
        "127.0.0.1".to_string(),
        "--port".to_string(),
        port.to_string(),
    ];
    if device.eq_ignore_ascii_case("cpu") {
        args.push("--no-gpu".to_string());
    }
    if threads > 0 {
        args.push("-t".to_string());
        args.push(threads.to_string());
    }
    args
}

fn resolve_binary(env_key: &str, default_name: &str, label: &str) -> OvResult<PathBuf> {
    if let Ok(value) = std::env::var(env_key) {
        let trimmed = value.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            if p.is_file() {
                return Ok(p);
            }
            return Err(OvError::backend_unavailable(format!(
                "{env_key} points to '{trimmed}', which is not a file"
            )));
        }
    }
    which::which(default_name).map_err(|_| {
        OvError::backend_unavailable(format!(
            "Managed {label} requires '{default_name}' on PATH or {env_key} set to the server binary"
        ))
    })
}

fn free_loopback_port() -> OvResult<u16> {
    let listener = TcpListener::bind(("127.0.0.1", 0))
        .map_err(|e| OvError::backend_error(format!("Could not allocate a loopback port: {e}")))?;
    listener
        .local_addr()
        .map(|addr| addr.port())
        .map_err(|e| {
            OvError::backend_error(format!("Could not read the allocated loopback port: {e}"))
        })
}

fn log_tail(path: &Path) -> String {
    let Ok(bytes) = std::fs::read(path) else {
        return String::new();
    };
    let text = String::from_utf8_lossy(&bytes);
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let tail: String = trimmed
        .chars()
        .rev()
        .take(1200)
        .collect::<String>()
        .chars()
        .rev()
        .collect();
    format!(" Last server output: {}", tail.replace(['\r', '\n'], " "))
}

fn startup_timeout() -> Duration {
    let ms = std::env::var("OPENVISION_SIDECAR_STARTUP_TIMEOUT_MS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|v| *v >= 1000)
        .unwrap_or(120_000);
    Duration::from_millis(ms)
}

pub struct ManagedSidecar {
    kind: String,
    model_id: String,
    model_path: PathBuf,
    endpoint: String,
    child: Option<Child>,
    log_path: PathBuf,
}

impl ManagedSidecar {
    pub fn kind(&self) -> &str {
        &self.kind
    }
    pub fn model_id(&self) -> &str {
        &self.model_id
    }
    pub fn model_path(&self) -> &Path {
        &self.model_path
    }
    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }
    pub fn pid(&self) -> Option<u32> {
        self.child.as_ref().and_then(|c| c.id())
    }
    pub fn status(&self) -> SidecarStatus {
        SidecarStatus {
            kind: self.kind.clone(),
            model_id: self.model_id.clone(),
            model_path: self.model_path.to_string_lossy().to_string(),
            endpoint: self.endpoint.clone(),
            pid: self.pid(),
            schema_version: SCHEMA_VERSION.to_string(),
        }
    }

    pub async fn shutdown(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill().await;
            let _ = child.wait().await;
        }
        let _ = std::fs::remove_file(&self.log_path);
    }

    /// Returns true while the child process has not exited. A sidecar whose
    /// child exited is treated as stale by the persistent server pool.
    fn is_running(&mut self) -> bool {
        match self.child.as_mut() {
            Some(child) => matches!(child.try_wait(), Ok(None)),
            None => false,
        }
    }
}

impl Drop for ManagedSidecar {
    fn drop(&mut self) {
        if let Some(child) = self.child.as_mut() {
            let _ = child.start_kill();
        }
        let _ = std::fs::remove_file(&self.log_path);
    }
}

#[derive(Default)]
pub struct ManagedSidecars {
    pub vlm: Option<ManagedSidecar>,
    pub stt: Option<ManagedSidecar>,
}

impl ManagedSidecars {
    pub fn vlm_endpoint(&self) -> Option<&str> {
        self.vlm.as_ref().map(|s| s.endpoint())
    }
    pub fn stt_endpoint(&self) -> Option<&str> {
        self.stt.as_ref().map(|s| s.endpoint())
    }
    pub fn statuses(&self) -> Vec<SidecarStatus> {
        let mut out = Vec::new();
        if let Some(v) = &self.vlm {
            out.push(v.status());
        }
        if let Some(s) = &self.stt {
            out.push(s.status());
        }
        out
    }
    pub async fn shutdown(&mut self) {
        if let Some(v) = self.vlm.as_mut() {
            v.shutdown().await;
        }
        if let Some(s) = self.stt.as_mut() {
            s.shutdown().await;
        }
    }
}

fn pool_key(kind: &str, model: &SidecarModel, cfg: &RuntimeConfig) -> String {
    let projector = model
        .projector
        .as_ref()
        .map(|p| p.to_string_lossy().to_string())
        .unwrap_or_default();
    format!(
        "{kind}|{}|{}|{}|{}|{}",
        model.id,
        model.path.display(),
        projector,
        cfg.device.trim().to_ascii_lowercase(),
        threads_from(cfg)
    )
}

/// Persistent pool of managed local sidecars for the localhost service.
///
/// Unlike per-run sidecars, a pool keeps a healthy child process alive across
/// jobs so warm model load latency is paid once per model/device/thread
/// combination. A job that selects a different model for the same modality
/// replaces the old child, and a dead child is restarted on demand. All
/// children are killed when the pool is shut down or dropped.
#[derive(Default)]
pub struct ManagedSidecarPool {
    inner: AsyncMutex<HashMap<String, ManagedSidecar>>,
}

impl ManagedSidecarPool {
    pub fn new() -> Self {
        Self::default()
    }

    async fn shutdown_existing(&self, guard: &mut HashMap<String, ManagedSidecar>, prefix: &str) {
        let stale: Vec<String> = guard
            .keys()
            .filter(|k| k.starts_with(prefix))
            .cloned()
            .collect();
        for key in stale {
            if let Some(mut old) = guard.remove(&key) {
                old.shutdown().await;
            }
        }
    }

    /// Ensure sidecars required by `cfg` are running and inject their loopback
    /// endpoints into `cfg`. Existing healthy sidecars that match the selected
    /// model, device and thread count are reused without restarting.
    pub async fn prepare(
        &self,
        cfg: &mut RuntimeConfig,
        cancel: &CancellationToken,
    ) -> OvResult<()> {
        if cfg.managed_started {
            return Ok(());
        }
        let want_vlm = !cfg.raw_frames && is_managed_provider(&cfg.provider);
        let want_stt = cfg.transcribe && is_managed_provider(&cfg.stt_provider);
        if !want_vlm && !want_stt {
            return Ok(());
        }

        let report = discover_models(&cfg.model_dirs);
        let chosen_vlm = if want_vlm {
            Some(choose_vlm_model(&report, cfg.model.as_deref())?)
        } else {
            None
        };
        let chosen_stt = if want_stt {
            Some(choose_whisper_model(&report, cfg.stt_model.as_deref())?)
        } else {
            None
        };

        let mut guard = self.inner.lock().await;
        let mut added: Vec<String> = Vec::new();

        let outcome: OvResult<()> = async {
            if let Some(model) = chosen_vlm {
                let key = pool_key("vlm", &model, cfg);
                let healthy = guard.get_mut(&key).map(|s| s.is_running()).unwrap_or(false);
                if !healthy {
                    self.shutdown_existing(&mut guard, "vlm|").await;
                    let sidecar = start_vlm_sidecar(model, cfg, cancel).await?;
                    guard.insert(key.clone(), sidecar);
                    added.push(key.clone());
                }
                let endpoint = guard
                    .get(&key)
                    .map(|s| s.endpoint().to_string())
                    .ok_or_else(|| OvError::backend_error("Managed VLM sidecar disappeared"))?;
                cfg.base_url = Some(endpoint);
            }
            if let Some(model) = chosen_stt {
                let key = pool_key("stt", &model, cfg);
                let healthy = guard.get_mut(&key).map(|s| s.is_running()).unwrap_or(false);
                if !healthy {
                    self.shutdown_existing(&mut guard, "stt|").await;
                    let sidecar = start_whisper_sidecar(model, cfg, cancel).await?;
                    guard.insert(key.clone(), sidecar);
                    added.push(key.clone());
                }
                let endpoint = guard
                    .get(&key)
                    .map(|s| s.endpoint().to_string())
                    .ok_or_else(|| OvError::backend_error("Managed STT sidecar disappeared"))?;
                cfg.stt_url = Some(endpoint);
            }
            Ok(())
        }
        .await;

        if let Err(err) = outcome {
            for key in added {
                if let Some(mut sidecar) = guard.remove(&key) {
                    sidecar.shutdown().await;
                }
            }
            return Err(err);
        }
        cfg.managed_started = true;
        Ok(())
    }

    pub async fn statuses(&self) -> Vec<SidecarStatus> {
        let guard = self.inner.lock().await;
        let mut statuses: Vec<SidecarStatus> = guard.values().map(|s| s.status()).collect();
        statuses.sort_by(|a, b| {
            a.kind
                .cmp(&b.kind)
                .then_with(|| a.model_id.cmp(&b.model_id))
                .then_with(|| a.endpoint.cmp(&b.endpoint))
        });
        statuses
    }

    pub async fn shutdown(&self) {
        let mut guard = self.inner.lock().await;
        for (_, mut sidecar) in guard.drain() {
            sidecar.shutdown().await;
        }
    }
}

async fn wait_for_health(
    kind: &str,
    endpoint: &str,
    child: &mut Child,
    log_path: &Path,
    cancel: &CancellationToken,
) -> OvResult<()> {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(2))
        .build()
        .map_err(|e| OvError::backend_error(format!("Could not build health client: {e}")))?;
    let health_url = format!("{endpoint}/health");
    let timeout = startup_timeout();
    let started = Instant::now();
    loop {
        if cancel.is_cancelled() {
            let _ = child.kill().await;
            let _ = child.wait().await;
            let _ = std::fs::remove_file(log_path);
            return Err(OvError::cancelled());
        }
        if let Some(status) = child.try_wait()? {
            let tail = log_tail(log_path);
            let _ = std::fs::remove_file(log_path);
            return Err(OvError::backend_error(format!(
                "Managed {kind} server exited before becoming ready ({status}).{tail}"
            )));
        }
        let healthy = match client.get(&health_url).send().await {
            Ok(resp) => resp.status().is_success(),
            Err(_) => false,
        };
        if healthy {
            return Ok(());
        }
        if started.elapsed() >= timeout {
            let _ = child.kill().await;
            let _ = child.wait().await;
            let tail = log_tail(log_path);
            let _ = std::fs::remove_file(log_path);
            return Err(OvError::new(
                "BACKEND_TIMEOUT",
                format!(
                    "Managed {kind} server did not become ready within {} ms.{tail}",
                    timeout.as_millis()
                ),
            ));
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
}

async fn spawn_sidecar(
    kind: &str,
    model_id: String,
    model_path: PathBuf,
    binary: &Path,
    args: Vec<String>,
    port: u16,
    cancel: &CancellationToken,
) -> OvResult<ManagedSidecar> {
    let endpoint = format!("http://127.0.0.1:{port}");
    let log_path = std::env::temp_dir().join(format!(
        "openvision-{kind}-{}-{port}.log",
        std::process::id()
    ));
    let log_file = File::create(&log_path).map_err(|e| {
        OvError::io(format!("Could not create sidecar log {}: {e}", log_path.display()))
    })?;
    let stderr_file = log_file.try_clone().map_err(|e| {
        OvError::io(format!("Could not clone sidecar log handle: {e}"))
    })?;
    let mut cmd = Command::new(binary);
    cmd.args(&args)
        .stdin(Stdio::null())
        .stdout(Stdio::from(log_file))
        .stderr(Stdio::from(stderr_file))
        .kill_on_drop(true);
    #[cfg(windows)]
    {
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    let mut child = cmd.spawn().map_err(|e| {
        let _ = std::fs::remove_file(&log_path);
        OvError::backend_unavailable(format!(
            "Could not start managed {kind} server '{}': {e}",
            binary.display()
        ))
    })?;
    if let Err(e) = wait_for_health(kind, &endpoint, &mut child, &log_path, cancel).await {
        return Err(e);
    }
    Ok(ManagedSidecar {
        kind: kind.to_string(),
        model_id,
        model_path,
        endpoint,
        child: Some(child),
        log_path,
    })
}

async fn start_vlm_sidecar(
    model: SidecarModel,
    cfg: &RuntimeConfig,
    cancel: &CancellationToken,
) -> OvResult<ManagedSidecar> {
    let projector = model.projector.ok_or_else(|| {
        OvError::backend_unavailable(format!(
            "Managed VLM model '{}' has no paired mmproj/projector",
            model.id
        ))
    })?;
    let binary = resolve_binary("OPENVISION_LLAMA_SERVER", "llama-server", "VLM")?;
    let port = free_loopback_port()?;
    let ctx = model.context_length.unwrap_or(4096).clamp(512, 32_768);
    let args = llama_server_args(&model.path, &projector, port, ctx, threads_from(cfg), &cfg.device);
    let model_id = model.id.clone();
    spawn_sidecar("vlm", model_id, model.path, &binary, args, port, cancel).await
}

async fn start_whisper_sidecar(
    model: SidecarModel,
    cfg: &RuntimeConfig,
    cancel: &CancellationToken,
) -> OvResult<ManagedSidecar> {
    let binary = resolve_binary("OPENVISION_WHISPER_SERVER", "whisper-server", "STT")?;
    let port = free_loopback_port()?;
    let args = whisper_server_args(&model.path, port, threads_from(cfg), &cfg.device);
    let model_id = model.id.clone();
    spawn_sidecar("stt", model_id, model.path, &binary, args, port, cancel).await
}

/// Stable model identity for managed-provider cache keys, computed without
/// launching any process. Returns `None` for non-managed configurations.
pub fn managed_model_fingerprint(cfg: &RuntimeConfig) -> Option<String> {
    let want_vlm = !cfg.raw_frames && is_managed_provider(&cfg.provider);
    let want_stt = cfg.transcribe && is_managed_provider(&cfg.stt_provider);
    if !want_vlm && !want_stt {
        return None;
    }
    let report = discover_models(&cfg.model_dirs);
    let mut parts = Vec::new();
    if want_vlm {
        match choose_vlm_model(&report, cfg.model.as_deref()) {
            Ok(m) => parts.push(format!("vlm:{}:{}", m.id, m.path.display())),
            Err(_) => parts.push("vlm:unavailable".to_string()),
        }
    }
    if want_stt {
        match choose_whisper_model(&report, cfg.stt_model.as_deref()) {
            Ok(m) => parts.push(format!("stt:{}:{}", m.id, m.path.display())),
            Err(_) => parts.push("stt:unavailable".to_string()),
        }
    }
    Some(parts.join("|"))
}

/// Start managed local sidecars requested by `cfg` and update `cfg` with their
/// loopback endpoints. Selected model ids stay on the sidecar handles so
/// cache keys computed before startup remain stable. Returns `None` when the
/// config does not request a managed provider or sidecars were already prepared.
pub async fn prepare_managed_sidecars(
    cfg: &mut RuntimeConfig,
    cancel: &CancellationToken,
) -> OvResult<Option<ManagedSidecars>> {
    if cfg.managed_started {
        return Ok(None);
    }
    let want_vlm = !cfg.raw_frames && is_managed_provider(&cfg.provider);
    let want_stt = cfg.transcribe && is_managed_provider(&cfg.stt_provider);
    if !want_vlm && !want_stt {
        return Ok(None);
    }
    let report = discover_models(&cfg.model_dirs);
    let mut sidecars = ManagedSidecars::default();
    if want_vlm {
        let chosen = choose_vlm_model(&report, cfg.model.as_deref())?;
        let sidecar = start_vlm_sidecar(chosen, cfg, cancel).await?;
        cfg.base_url = Some(sidecar.endpoint().to_string());
        sidecars.vlm = Some(sidecar);
    }
    if want_stt {
        let chosen = choose_whisper_model(&report, cfg.stt_model.as_deref())?;
        let sidecar = start_whisper_sidecar(chosen, cfg, cancel).await?;
        cfg.stt_url = Some(sidecar.endpoint().to_string());
        sidecars.stt = Some(sidecar);
    }
    cfg.managed_started = true;
    Ok(Some(sidecars))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{ModelCounts, ModelRoot};
    use tempfile::TempDir;

    fn report_with(models: Vec<DiscoveredModel>) -> ModelDiscoveryReport {
        let counts = ModelCounts { total: models.len(), ..ModelCounts::default() };
        ModelDiscoveryReport {
            schema_version: "2.0".into(),
            generated_at: "2026-01-01T00:00:00Z".into(),
            roots: Vec::<ModelRoot>::new(),
            models,
            counts,
            warnings: vec![],
        }
    }

    fn model(kind: &str, id: &str, path: &Path, projector: Option<&Path>) -> DiscoveredModel {
        DiscoveredModel {
            id: id.into(),
            kind: kind.into(),
            name: id.into(),
            path: path.to_string_lossy().to_string(),
            root: String::new(),
            source: "test".into(),
            format: "gguf".into(),
            size_bytes: 1,
            architecture: None,
            model_type: None,
            quantization: None,
            license: None,
            context_length: Some(4096),
            projector_path: projector.map(|p| p.to_string_lossy().to_string()),
        }
    }

    #[test]
    fn recognizes_managed_provider_aliases() {
        assert!(is_managed_provider("local-managed"));
        assert!(is_managed_provider("managed"));
        assert!(is_managed_provider("SIDECAR"));
        assert!(!is_managed_provider("auto"));
        assert!(!is_managed_provider("openai-compatible"));
    }

    #[test]
    fn llama_args_are_loopback_and_include_projector() {
        let args = llama_server_args(
            Path::new("C:/models/vlm.gguf"),
            Path::new("C:/models/mmproj-vlm.gguf"),
            19001,
            8192,
            4,
            "cpu",
        );
        assert!(args.windows(2).any(|w| w[0] == "--host" && w[1] == "127.0.0.1"));
        assert!(args.windows(2).any(|w| w[0] == "--port" && w[1] == "19001"));
        assert!(args.windows(2).any(|w| w[0] == "--mmproj"));
        assert!(args.windows(2).any(|w| w[0] == "--device" && w[1] == "none"));
        assert!(args.windows(2).any(|w| w[0] == "--ctx-size" && w[1] == "8192"));
        assert!(args.windows(2).any(|w| w[0] == "-t" && w[1] == "4"));
        assert!(!args.iter().any(|a| a == "http://" || a.contains("0.0.0.0")));
    }

    #[test]
    fn whisper_args_are_loopback_and_cpu_switchable() {
        let args = whisper_server_args(Path::new("models/ggml-base.en.bin"), 19002, 2, "cpu");
        assert!(args.windows(2).any(|w| w[0] == "--port" && w[1] == "19002"));
        assert!(args.iter().any(|a| a == "--no-gpu"));
        assert!(args.windows(2).any(|w| w[0] == "-t" && w[1] == "2"));
        let auto = whisper_server_args(Path::new("models/ggml-base.en.bin"), 19002, 0, "auto");
        assert!(!auto.iter().any(|a| a == "--no-gpu"));
        assert!(!auto.iter().any(|a| a == "-t"));
    }

    #[test]
    fn selects_vlm_and_whisper_models_by_id_and_path() {
        let dir = TempDir::new().unwrap();
        let vlm = dir.path().join("Vision-Q8_0.gguf");
        let projector = dir.path().join("mmproj-Vision-Q8_0.gguf");
        let whisper = dir.path().join("ggml-base.en-q5_1.bin");
        std::fs::write(&vlm, b"vlm").unwrap();
        std::fs::write(&projector, b"mmproj").unwrap();
        std::fs::write(&whisper, b"whisper").unwrap();
        let report = report_with(vec![
            model("vlm", "Vision-Q8_0", &vlm, Some(&projector)),
            model("whisper", "ggml-base.en-q5_1", &whisper, None),
        ]);
        let (id, path, proj) = select_vlm_model(&report, Some("vision-q8_0")).unwrap();
        assert_eq!(id, "Vision-Q8_0");
        assert_eq!(path, vlm);
        assert_eq!(proj, projector);
        let (_, path, _) = select_vlm_model(&report, Some(&vlm.to_string_lossy())).unwrap();
        assert_eq!(path, vlm);
        let (wid, wpath) = select_whisper_model(&report, None).unwrap();
        assert_eq!(wid, "ggml-base.en-q5_1");
        assert_eq!(wpath, whisper);
        assert!(select_vlm_model(&report, Some("missing")).is_err());
        assert!(select_whisper_model(&report, Some("missing")).is_err());
    }

    #[tokio::test]
    async fn managed_provider_without_models_reports_actionable_error() {
        let dir = TempDir::new().unwrap();
        let mut cfg = RuntimeConfig::default();
        cfg.provider = "local-managed".into();
        cfg.model_dirs = vec![dir.path().to_path_buf()];
        let err = match prepare_managed_sidecars(&mut cfg, &CancellationToken::new()).await {
            Err(e) => e,
            Ok(_) => panic!("expected managed provider without models to fail"),
        };
        assert_eq!(err.code, "BACKEND_UNAVAILABLE");
        assert!(err.message.contains("No local VLM model"));
        assert!(cfg.base_url.is_none());
    }

    #[test]
    fn loopback_port_allocates_nonzero_port() {
        let port = free_loopback_port().unwrap();
        assert!(port > 0);
    }

    #[test]
    fn pool_key_changes_with_model_device_and_threads() {
        let model = SidecarModel {
            id: "vision".into(),
            path: PathBuf::from("models/vision.gguf"),
            projector: Some(PathBuf::from("models/mmproj-vision.gguf")),
            context_length: Some(4096),
        };
        let mut cfg = RuntimeConfig::default();
        let base = pool_key("vlm", &model, &cfg);
        cfg.device = "cpu".into();
        let cpu = pool_key("vlm", &model, &cfg);
        assert_ne!(base, cpu);
        let threads = cfg.budgets.cpu_threads;
        cfg.budgets.cpu_threads = threads.saturating_add(1);
        assert_ne!(cpu, pool_key("vlm", &model, &cfg));
        assert_ne!(base, pool_key("stt", &model, &RuntimeConfig::default()));
    }

    #[tokio::test]
    async fn pool_reports_sorted_statuses_and_shuts_down_all_slots() {
        let pool = ManagedSidecarPool::new();
        {
            let mut guard = pool.inner.lock().await;
            guard.insert(
                "vlm|b".into(),
                ManagedSidecar {
                    kind: "vlm".into(),
                    model_id: "vision-b".into(),
                    model_path: PathBuf::from("models/b.gguf"),
                    endpoint: "http://127.0.0.1:19002".into(),
                    child: None,
                    log_path: std::env::temp_dir().join("openvision-test-b.log"),
                },
            );
            guard.insert(
                "vlm|a".into(),
                ManagedSidecar {
                    kind: "vlm".into(),
                    model_id: "vision-a".into(),
                    model_path: PathBuf::from("models/a.gguf"),
                    endpoint: "http://127.0.0.1:19001".into(),
                    child: None,
                    log_path: std::env::temp_dir().join("openvision-test-a.log"),
                },
            );
        }
        let statuses = pool.statuses().await;
        assert_eq!(statuses.len(), 2);
        assert_eq!(statuses[0].model_id, "vision-a");
        assert_eq!(statuses[1].model_id, "vision-b");
        assert_eq!(statuses[0].schema_version, "2.0");
        assert!(statuses[0].pid.is_none());
        pool.shutdown().await;
        assert!(pool.statuses().await.is_empty());
    }

    #[tokio::test]
    async fn pool_prepare_is_noop_without_managed_provider() {
        let pool = ManagedSidecarPool::new();
        let mut cfg = RuntimeConfig::default();
        cfg.provider = "openai-compatible".into();
        cfg.transcribe = false;
        let before = cfg.base_url.clone();
        pool.prepare(&mut cfg, &CancellationToken::new()).await.unwrap();
        assert_eq!(cfg.base_url, before);
        assert!(!cfg.managed_started);
    }
}
