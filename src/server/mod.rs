//! Optional localhost inference service.
//!
//! Binds to loopback by default. A non-loopback bind is refused unless a
//! bearer token is configured (`OPENVISION_SERVER_TOKEN` or `--token`), and the
//! service never performs remote URL ingestion, which keeps it out of the way
//! of SSRF-style abuse. Jobs run in-process with cancellation and a bounded
//! number of concurrent workers; every job keeps its structured event log.

use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::extract::rejection::JsonRejection;
use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::Notify;
use tokio_util::sync::CancellationToken;

use crate::core::config::RuntimeConfig;
use crate::core::error::{OvError, OvResult};
use crate::core::events::MemorySink;
use crate::core::types::{parse_time, ObserveResult};
use crate::perception::{PolicyMode, SamplingPolicy};
use crate::runtime::observe;
use crate::sidecar::ManagedSidecarPool;

#[derive(Debug, Clone)]
pub struct ServerOptions {
    pub host: String,
    pub port: u16,
    pub token: Option<String>,
    /// Maximum number of jobs executing at once.
    pub max_active_jobs: usize,
    /// Keep `local-managed` sidecars alive across jobs so warm model load
    /// latency is paid once until server shutdown.
    pub reuse_managed_sidecars: bool,
}

impl Default for ServerOptions {
    fn default() -> Self {
        ServerOptions {
            host: "127.0.0.1".to_string(),
            port: 8765,
            token: None,
            max_active_jobs: 2,
            reuse_managed_sidecars: true,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum JobState {
    Queued,
    Running,
    Completed,
    Failed,
    Cancelled,
}

impl JobState {
    pub fn as_str(&self) -> &'static str {
        match self {
            JobState::Queued => "queued",
            JobState::Running => "running",
            JobState::Completed => "completed",
            JobState::Failed => "failed",
            JobState::Cancelled => "cancelled",
        }
    }
    fn is_terminal(&self) -> bool {
        matches!(self, JobState::Completed | JobState::Failed | JobState::Cancelled)
    }
}

struct JobRecord {
    id: String,
    kind: String,
    source: String,
    question: Option<String>,
    created_at: String,
    inner: Mutex<JobInner>,
    events: Arc<MemorySink>,
    cancel: CancellationToken,
    notify: Notify,
}

struct JobInner {
    state: JobState,
    started_at: Option<String>,
    finished_at: Option<String>,
    result: Option<ObserveResult>,
    error: Option<OvError>,
}

impl JobRecord {
    fn snapshot(&self) -> Value {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        json!({
            "job_id": self.id,
            "kind": self.kind,
            "state": inner.state.as_str(),
            "source": self.source,
            "question": self.question,
            "created_at": self.created_at,
            "started_at": inner.started_at,
            "finished_at": inner.finished_at,
            "error": inner.error.as_ref().map(|e| e.to_dict()),
            "result": inner.result,
            "events": self.events.len(),
        })
    }
}

struct AppState {
    base_cfg: RuntimeConfig,
    token: Option<String>,
    jobs: Mutex<HashMap<String, Arc<JobRecord>>>,
    order: Mutex<Vec<String>>,
    active: AtomicUsize,
    max_active: usize,
    max_jobs: usize,
    managed_pool: Option<Arc<ManagedSidecarPool>>,
}

#[derive(Debug, Deserialize)]
pub struct CreateJobRequest {
    pub source: String,
    #[serde(default)]
    pub question: Option<String>,
    #[serde(default)]
    pub prompt: Option<String>,
    #[serde(default)]
    pub mode: Option<String>,
    #[serde(default)]
    pub memory: Option<bool>,
    #[serde(default)]
    pub raw_frames: Option<bool>,
    #[serde(default)]
    pub max_frames: Option<usize>,
    #[serde(default)]
    pub start: Option<String>,
    #[serde(default)]
    pub end: Option<String>,
    #[serde(default)]
    pub provider: Option<String>,
    #[serde(default)]
    pub base_url: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub device: Option<String>,
    #[serde(default)]
    pub transcribe: Option<bool>,
    #[serde(default)]
    pub cache: Option<bool>,
    #[serde(default)]
    pub force: Option<bool>,
    #[serde(default)]
    pub artifacts_dir: Option<String>,
}

#[derive(Debug, Deserialize)]
struct EventsQuery {
    #[serde(default)]
    wait: Option<bool>,
    #[serde(default)]
    timeout_ms: Option<u64>,
}

fn is_loopback(host: &str) -> bool {
    let h = host.trim().trim_start_matches('[').trim_end_matches(']').to_ascii_lowercase();
    matches!(h.as_str(), "127.0.0.1" | "localhost" | "::1") || h.starts_with("127.")
}

fn auth_ok(state: &AppState, headers: &HeaderMap) -> bool {
    let Some(expected) = state.token.as_deref() else {
        return true;
    };
    let bearer = headers
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer ").or_else(|| v.strip_prefix("bearer ")));
    if bearer.map(|t| t.trim() == expected).unwrap_or(false) {
        return true;
    }
    headers
        .get("x-openvision-token")
        .and_then(|v| v.to_str().ok())
        .map(|t| t.trim() == expected)
        .unwrap_or(false)
}

fn err_response(status: StatusCode, code: &str, message: impl Into<String>) -> Response {
    (
        status,
        Json(json!({"error": code, "message": message.into()})),
    )
        .into_response()
}

fn status_for_code(code: &str) -> StatusCode {
    match code {
        "VIDEO_NOT_FOUND" => StatusCode::NOT_FOUND,
        "INVALID_CONFIG" | "NOT_SUPPORTED" | "SERIALIZATION_ERROR" => StatusCode::BAD_REQUEST,
        "LIMIT_EXCEEDED" => StatusCode::TOO_MANY_REQUESTS,
        "CANCELLED" => StatusCode::CONFLICT,
        "BACKEND_UNAVAILABLE" => StatusCode::SERVICE_UNAVAILABLE,
        _ => StatusCode::INTERNAL_SERVER_ERROR,
    }
}

fn unauthorized() -> Response {
    err_response(StatusCode::UNAUTHORIZED, "UNAUTHORIZED", "Missing or invalid bearer token")
}

#[cfg(test)]
fn job_id_for_request(req: &CreateJobRequest) -> String {
    let raw = format!(
        "{}|{}|{}|{}|{}",
        req.source,
        req.question.clone().unwrap_or_default(),
        req.mode.clone().unwrap_or_default(),
        req.start.clone().unwrap_or_default(),
        req.end.clone().unwrap_or_default()
    );
    let digest = crate::memory::fingerprint::content_key("server-job", raw.as_bytes());
    format!("job-{}", &digest[..16])
}

fn build_job_config(base: &RuntimeConfig, req: &CreateJobRequest) -> OvResult<RuntimeConfig> {
    let mut cfg = base.clone();
    if let Some(mode) = &req.mode {
        let parsed = PolicyMode::parse(mode)?;
        cfg.sampling = SamplingPolicy::defaults(parsed);
    }
    if let Some(v) = &req.question {
        cfg.question = Some(v.clone());
    }
    if let Some(v) = &req.prompt {
        cfg.prompt = Some(v.clone());
    }
    if let Some(v) = req.memory {
        cfg.memory = v;
    }
    if let Some(v) = req.raw_frames {
        cfg.raw_frames = v;
    }
    if let Some(v) = req.max_frames {
        if v == 0 {
            return Err(OvError::config("max_frames must be at least 1"));
        }
        cfg.sampling.max_frames = v;
    }
    if let Some(v) = &req.start {
        let secs = parse_time(v)
            .ok_or_else(|| OvError::config(format!("invalid start time '{v}'")))?;
        cfg.start_seconds = Some(secs);
    }
    if let Some(v) = &req.end {
        let secs =
            parse_time(v).ok_or_else(|| OvError::config(format!("invalid end time '{v}'")))?;
        cfg.end_seconds = Some(secs);
    }
    if let Some(v) = &req.provider {
        cfg.provider = v.clone();
    }
    if let Some(v) = &req.base_url {
        cfg.base_url = Some(v.clone());
    }
    if let Some(v) = &req.model {
        cfg.model = Some(v.clone());
    }
    if let Some(v) = &req.device {
        // Validate device names early so a typo is a 400, not a late failure.
        crate::core::config::DeviceChoice::parse(v)?;
        cfg.device = v.clone();
    }
    if let Some(v) = req.transcribe {
        cfg.transcribe = v;
    }
    if let Some(v) = req.cache {
        cfg.cache = v;
    }
    if let Some(v) = req.force {
        cfg.force = v;
    }
    if let Some(v) = &req.artifacts_dir {
        cfg.artifacts_dir = Some(std::path::PathBuf::from(v));
    }
    cfg.validate()?;
    Ok(cfg)
}

async fn health(State(state): State<Arc<AppState>>) -> Response {
    let active = state.active.load(Ordering::SeqCst);
    let managed_sidecars = match &state.managed_pool {
        Some(pool) => pool.statuses().await,
        None => Vec::new(),
    };
    Json(json!({
        "status": "ok",
        "service": "openvision",
        "version": crate::VERSION,
        "schema_version": crate::core::events::SCHEMA_VERSION,
        "python_required": false,
        "active_jobs": active,
        "max_active_jobs": state.max_active,
        "auth_required": state.token.is_some(),
        "remote_ingestion": false,
        "reuse_managed_sidecars": state.managed_pool.is_some(),
        "managed_sidecars": managed_sidecars,
        "vlm_configured": std::env::var("OPENVISION_VLM_BASE_URL").map(|v| !v.trim().is_empty()).unwrap_or(false),
        "stt_configured": std::env::var("OPENVISION_STT_URL").map(|v| !v.trim().is_empty()).unwrap_or(false),
    }))
    .into_response()
}

async fn create_job(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    payload: Result<Json<CreateJobRequest>, JsonRejection>,
) -> Response {
    if !auth_ok(&state, &headers) {
        return unauthorized();
    }
    let Json(req) = match payload {
        Ok(p) => p,
        Err(rej) => {
            return err_response(StatusCode::BAD_REQUEST, "INVALID_CONFIG", format!("invalid request body: {rej}"));
        }
    };
    if req.source.trim().is_empty() {
        return err_response(StatusCode::BAD_REQUEST, "INVALID_CONFIG", "source is required");
    }
    if req.source.contains("://") {
        return err_response(
            StatusCode::BAD_REQUEST,
            "NOT_SUPPORTED",
            "remote URL ingestion is not enabled on the local service; download the source to a local file first",
        );
    }
    let source_path = std::path::Path::new(&req.source);
    if !source_path.is_file() {
        return err_response(
            StatusCode::NOT_FOUND,
            "VIDEO_NOT_FOUND",
            format!("source file not found: {}", req.source),
        );
    }
    let cfg = match build_job_config(&state.base_cfg, &req) {
        Ok(c) => c,
        Err(err) => return err_response(status_for_code(&err.code), &err.code, err.message),
    };

    if state.active.load(Ordering::SeqCst) >= state.max_active {
        return err_response(
            StatusCode::TOO_MANY_REQUESTS,
            "LIMIT_EXCEEDED",
            format!(
                "server is already running {} jobs; retry after one completes or cancel an active job",
                state.max_active
            ),
        );
    }

    let job_id = uuid::Uuid::new_v4().to_string();
    let events = Arc::new(MemorySink::new(job_id.clone()));
    let cancel = CancellationToken::new();
    let record = Arc::new(JobRecord {
        id: job_id.clone(),
        kind: "observe".to_string(),
        source: req.source.clone(),
        question: req.question.clone(),
        created_at: chrono::Utc::now().to_rfc3339(),
        inner: Mutex::new(JobInner {
            state: JobState::Queued,
            started_at: None,
            finished_at: None,
            result: None,
            error: None,
        }),
        events: events.clone(),
        cancel: cancel.clone(),
        notify: Notify::new(),
    });

    {
        let mut jobs = state.jobs.lock().unwrap_or_else(|e| e.into_inner());
        let mut order = state.order.lock().unwrap_or_else(|e| e.into_inner());
        if jobs.len() >= state.max_jobs {
            // Drop the oldest finished job to bound memory.
            if let Some(pos) = order.iter().position(|id| {
                jobs.get(id)
                    .map(|j| j.inner.lock().unwrap_or_else(|e| e.into_inner()).state.is_terminal())
                    .unwrap_or(true)
            }) {
                let old = order.remove(pos);
                jobs.remove(&old);
            } else {
                return err_response(
                    StatusCode::TOO_MANY_REQUESTS,
                    "LIMIT_EXCEEDED",
                    format!("job table is full ({} entries)", state.max_jobs),
                );
            }
        }
        jobs.insert(job_id.clone(), record.clone());
        order.push(job_id.clone());
    }

    state.active.fetch_add(1, Ordering::SeqCst);
    let state_clone = state.clone();
    let record_clone = record.clone();
    let sink: Arc<dyn crate::core::events::EventSink> = events;
    let managed_pool = state.managed_pool.clone();
    tokio::spawn(async move {
        {
            let mut inner = record_clone.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.state = JobState::Running;
            inner.started_at = Some(chrono::Utc::now().to_rfc3339());
        }
        record_clone.notify.notify_waiters();
        let mut cfg = cfg;
        let outcome = match &managed_pool {
            Some(pool) => match pool.prepare(&mut cfg, &cancel).await {
                Ok(()) => observe(cfg, &req.source, sink, cancel).await,
                Err(err) => Err(err),
            },
            None => observe(cfg, &req.source, sink, cancel).await,
        };
        {
            let mut inner = record_clone.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.finished_at = Some(chrono::Utc::now().to_rfc3339());
            match outcome {
                Ok(result) => {
                    inner.state = JobState::Completed;
                    inner.result = Some(result);
                }
                Err(err) => {
                    inner.state = if err.code == "CANCELLED" {
                        JobState::Cancelled
                    } else {
                        JobState::Failed
                    };
                    inner.error = Some(err);
                }
            }
        }
        state_clone.active.fetch_sub(1, Ordering::SeqCst);
        record_clone.notify.notify_waiters();
    });

    let body = json!({
        "job_id": job_id,
        "state": JobState::Queued.as_str(),
        "kind": "observe",
        "status_url": format!("/v1/jobs/{job_id}"),
        "events_url": format!("/v1/jobs/{job_id}/events"),
        "cancel_url": format!("/v1/jobs/{job_id}/cancel"),
    });
    (StatusCode::ACCEPTED, Json(body)).into_response()
}

fn lookup(state: &AppState, id: &str) -> Option<Arc<JobRecord>> {
    state.jobs.lock().unwrap_or_else(|e| e.into_inner()).get(id).cloned()
}

async fn get_job(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Response {
    if !auth_ok(&state, &headers) {
        return unauthorized();
    }
    match lookup(&state, &id) {
        Some(job) => Json(job.snapshot()).into_response(),
        None => err_response(StatusCode::NOT_FOUND, "NOT_FOUND", format!("unknown job '{id}'")),
    }
}

async fn list_jobs(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !auth_ok(&state, &headers) {
        return unauthorized();
    }
    let order = state.order.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let jobs = state.jobs.lock().unwrap_or_else(|e| e.into_inner());
    let items: Vec<Value> = order
        .iter()
        .filter_map(|id| jobs.get(id).map(|j| j.snapshot()))
        .collect();
    Json(json!({"jobs": items, "count": items.len()})).into_response()
}

async fn job_events(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Query(q): Query<EventsQuery>,
) -> Response {
    if !auth_ok(&state, &headers) {
        return unauthorized();
    }
    let Some(job) = lookup(&state, &id) else {
        return err_response(StatusCode::NOT_FOUND, "NOT_FOUND", format!("unknown job '{id}'"));
    };
    if q.wait.unwrap_or(false) {
        let timeout = Duration::from_millis(q.timeout_ms.unwrap_or(60_000).min(600_000));
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            let terminal = {
                let inner = job.inner.lock().unwrap_or_else(|e| e.into_inner());
                inner.state.is_terminal()
            };
            if terminal || tokio::time::Instant::now() >= deadline {
                break;
            }
            let notified = job.notify.notified();
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            if remaining.is_zero() {
                break;
            }
            if tokio::time::timeout(remaining, notified).await.is_err() {
                break;
            }
        }
    }
    let state_name = job
        .inner
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .state
        .as_str()
        .to_string();
    Json(json!({
        "job_id": job.id,
        "state": state_name,
        "events": job.events.snapshot(),
    }))
    .into_response()
}

async fn cancel_job(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Response {
    if !auth_ok(&state, &headers) {
        return unauthorized();
    }
    let Some(job) = lookup(&state, &id) else {
        return err_response(StatusCode::NOT_FOUND, "NOT_FOUND", format!("unknown job '{id}'"));
    };
    job.cancel.cancel();
    let current = job.inner.lock().unwrap_or_else(|e| e.into_inner()).state;
    Json(json!({
        "job_id": job.id,
        "state": current.as_str(),
        "cancel_requested": true,
        "note": if current.is_terminal() {
            "job already finished; cancel is a no-op"
        } else {
            "cancellation requested; in-flight decode or provider call stops at the next checkpoint"
        }
    }))
    .into_response()
}

fn build_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/jobs", get(list_jobs).post(create_job))
        .route("/v1/jobs/{id}", get(get_job))
        .route("/v1/jobs/{id}/events", get(job_events))
        .route("/v1/jobs/{id}/cancel", post(cancel_job))
        .with_state(state)
}

fn make_state(base_cfg: RuntimeConfig, opts: ServerOptions) -> Arc<AppState> {
    let token = opts.token.filter(|t| !t.trim().is_empty());
    Arc::new(AppState {
        base_cfg,
        token,
        jobs: Mutex::new(HashMap::new()),
        order: Mutex::new(Vec::new()),
        active: AtomicUsize::new(0),
        max_active: opts.max_active_jobs.max(1),
        max_jobs: 128,
        managed_pool: if opts.reuse_managed_sidecars {
            Some(Arc::new(ManagedSidecarPool::new()))
        } else {
            None
        },
    })
}

/// Build the router without binding, for tests and embedding.
pub fn make_app(base_cfg: RuntimeConfig, opts: ServerOptions) -> Router {
    build_router(make_state(base_cfg, opts))
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };
    #[cfg(windows)]
    let terminate = async {
        // CTRL_BREAK_EVENT can be delivered to a process group, unlike
        // CTRL_C_EVENT, which makes service shutdown scriptable.
        if let Ok(mut sig) = tokio::signal::windows::ctrl_break() {
            sig.recv().await;
        }
    };
    #[cfg(not(any(unix, windows)))]
    let terminate = std::future::pending::<()>();
    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
}

/// Cancel active jobs and give them a bounded window to release per-run
/// resources before the managed sidecar pool is torn down.
async fn drain_active_jobs(state: &AppState) {
    let records: Vec<Arc<JobRecord>> = state
        .jobs
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .values()
        .cloned()
        .collect();
    let mut cancelled = false;
    for job in &records {
        let terminal = job
            .inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .state
            .is_terminal();
        if !terminal {
            job.cancel.cancel();
            cancelled = true;
        }
    }
    if !cancelled {
        return;
    }
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    while state.active.load(Ordering::SeqCst) > 0 && tokio::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

/// Bind and serve until Ctrl-C / SIGTERM. Returns the bound address through
/// `on_bound` before serving so the CLI can print it.
pub async fn serve(
    base_cfg: RuntimeConfig,
    opts: ServerOptions,
    on_bound: impl FnOnce(SocketAddr),
) -> OvResult<()> {
    let token = opts
        .token
        .clone()
        .filter(|t| !t.trim().is_empty())
        .or_else(|| std::env::var("OPENVISION_SERVER_TOKEN").ok().filter(|t| !t.trim().is_empty()));
    if !is_loopback(&opts.host) && token.is_none() {
        return Err(OvError::config(format!(
            "refusing to bind non-loopback host '{}' without a token; pass --token or set OPENVISION_SERVER_TOKEN, or bind 127.0.0.1",
            opts.host
        )));
    }
    let opts = ServerOptions { token, ..opts };
    let state = make_state(base_cfg, opts.clone());
    let app = build_router(state.clone());
    let addr = format!("{}:{}", opts.host, opts.port);
    let listener = tokio::net::TcpListener::bind(&addr)
        .await
        .map_err(|e| OvError::server(format!("failed to bind {addr}: {e}")))?;
    let local = listener.local_addr().map_err(|e| OvError::server(e.to_string()))?;
    on_bound(local);
    let result = axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .map_err(|e| OvError::server(format!("server error: {e}")));
    drain_active_jobs(&state).await;
    if let Some(pool) = &state.managed_pool {
        pool.shutdown().await;
    }
    result
}

/// Validate a candidate bind host without binding.
pub fn validate_bind(host: &str, token: Option<&str>) -> OvResult<()> {
    if !is_loopback(host) && token.map(|t| t.trim().is_empty()).unwrap_or(true) {
        return Err(OvError::config(format!(
            "refusing to bind non-loopback host '{host}' without a token; pass --token or set OPENVISION_SERVER_TOKEN"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn non_loopback_requires_token() {
        assert!(validate_bind("127.0.0.1", None).is_ok());
        assert!(validate_bind("0.0.0.0", None).is_err());
        assert!(validate_bind("0.0.0.0", Some("secret")).is_ok());
    }

    #[test]
    fn rejects_remote_sources_in_config_builder() {
        let base = RuntimeConfig::default();
        let req = CreateJobRequest {
            source: "http://example.com/v.mp4".into(),
            question: None,
            prompt: None,
            mode: None,
            memory: None,
            raw_frames: None,
            max_frames: None,
            start: Some("not-a-time".into()),
            end: None,
            provider: None,
            base_url: None,
            model: None,
            device: None,
            transcribe: None,
            cache: None,
            force: None,
            artifacts_dir: None,
        };
        assert!(build_job_config(&base, &req).is_err());
        let _ = job_id_for_request(&req);
    }
}
