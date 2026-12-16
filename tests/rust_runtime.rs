//! Rust integration tests for the OpenVision 2.0 native runtime.
//!
//! These tests exercise the compiled `openvision` binary and the library API
//! end to end against synthetic fixtures in `benchmarks/fixtures/`, using
//! in-process mock VLM/STT HTTP servers so no external model is needed.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use axum::extract::State;
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Value};
use tempfile::TempDir;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, Lines};

const BIN: &str = env!("CARGO_BIN_EXE_openvision");

fn fixture(name: &str) -> String {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("benchmarks")
        .join("fixtures")
        .join(name)
        .to_string_lossy()
        .to_string()
}

async fn spawn_router(app: Router) -> (String, tokio::task::JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.expect("bind mock server");
    let addr = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (format!("http://{addr}"), handle)
}

async fn run_cli(args: &[&str], envs: &[(&str, &str)]) -> std::process::Output {
    let mut cmd = tokio::process::Command::new(BIN);
    cmd.args(args);
    // Isolate from any developer environment configuration.
    for key in [
        "OPENVISION_VLM_BASE_URL",
        "OPENVISION_VLM_MODEL",
        "OPENVISION_VLM_API_KEY",
        "OPENVISION_STT_URL",
        "OPENVISION_STT_MODEL",
        "OPENVISION_SERVER_TOKEN",
    ] {
        cmd.env_remove(key);
    }
    for (k, v) in envs {
        cmd.env(k, v);
    }
    cmd.kill_on_drop(true);
    tokio::time::timeout(std::time::Duration::from_secs(120), cmd.output())
        .await
        .expect("openvision CLI timed out")
        .expect("failed to launch openvision CLI")
}

fn stdout_json(out: &std::process::Output) -> Value {
    let text = String::from_utf8_lossy(&out.stdout);
    serde_json::from_str(text.trim())
        .unwrap_or_else(|e| panic!("stdout was not JSON ({e}):\n{text}\nstderr:\n{}", String::from_utf8_lossy(&out.stderr)))
}

#[derive(Default)]
struct VlmCapture {
    requests: Mutex<Vec<Value>>,
    call_count: AtomicUsize,
}

async fn vlm_models() -> Json<Value> {
    Json(json!({"object": "list", "data": [{"id": "mock-vlm"}]}))
}

async fn vlm_chat(State(state): State<Arc<VlmCapture>>, Json(body): Json<Value>) -> Json<Value> {
    state.call_count.fetch_add(1, Ordering::SeqCst);
    state.requests.lock().unwrap().push(body);
    Json(json!({
        "id": "chatcmpl-mock",
        "object": "chat.completion",
        "model": "mock-vlm",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": "Mock VLM: a red error box appears at 00:12 and a green box at 00:14.\nVisible text:\nERROR 503\nSERVER DOWN"
            },
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 120, "completion_tokens": 14, "total_tokens": 134}
    }))
}

fn vlm_mock() -> (Router, Arc<VlmCapture>) {
    let capture = Arc::new(VlmCapture::default());
    let app = Router::new()
        .route("/models", get(vlm_models))
        .route("/chat/completions", post(vlm_chat))
        .with_state(capture.clone());
    (app, capture)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn observe_with_mock_vlm_sends_images_and_returns_legacy_json() {
    let home = TempDir::new().unwrap();
    let artifacts = TempDir::new().unwrap();
    let (app, capture) = vlm_mock();
    let (url, server) = spawn_router(app).await;

    let out = run_cli(
        &[
            "observe",
            &fixture("screen_recording.mp4"),
            "--provider",
            "openai-compatible",
            "--base-url",
            &url,
            "--model",
            "mock-vlm",
            "--max-frames",
            "3",
            "--no-transcribe",
            "--force",
            "--json",
            "--artifacts-dir",
            artifacts.path().to_str().unwrap(),
        ],
        &[("OPENVISION_HOME", home.path().to_str().unwrap())],
    )
    .await;
    assert!(
        out.status.success(),
        "observe failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json = stdout_json(&out);

    // Legacy top-level fields stay present.
    for key in ["summary", "timeline", "entities", "artifacts_dir", "confidence"] {
        assert!(json.get(key).is_some(), "missing legacy field {key} in {json}");
    }
    assert_eq!(json["cached"], json!(false));
    let timeline = json["timeline"].as_array().expect("timeline array");
    assert!(!timeline.is_empty(), "timeline should contain observations");
    assert!(
        timeline.iter().any(|e| e["observation"]
            .as_str()
            .unwrap_or("")
            .contains("Mock VLM: a red error box")),
        "timeline did not contain mock VLM response: {timeline:?}"
    );
    assert!(json["tokens"]["total_tokens"].as_u64().unwrap_or(0) > 0, "token usage should be aggregated");

    // The mock endpoint actually received base64 PNG data URLs.
    let calls = capture.call_count.load(Ordering::SeqCst);
    assert!(calls >= 1, "mock VLM was never called");
    let body = capture.requests.lock().unwrap().first().cloned().unwrap();
    assert_eq!(body["model"], "mock-vlm");
    let msg_text = body.to_string();
    assert!(
        msg_text.contains("data:image/png;base64,"),
        "request did not carry an image data URL"
    );

    server.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn observe_jsonl_event_order_is_legacy_compatible_and_cached_second_run() {
    let home = TempDir::new().unwrap();
    let home_s = home.path().to_str().unwrap().to_string();
    let video = fixture("screen_recording.mp4");
    let args = [
        "observe",
        video.as_str(),
        "--raw-frames",
        "--no-transcribe",
        "--max-frames",
        "3",
        "--jsonl",
    ];

    let first = run_cli(&args, &[("OPENVISION_HOME", &home_s)]).await;
    assert!(first.status.success(), "first run failed: {}", String::from_utf8_lossy(&first.stderr));
    let lines: Vec<Value> = String::from_utf8_lossy(&first.stdout)
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap_or_else(|e| panic!("bad JSONL line ({e}): {l}")))
        .collect();
    let events: Vec<&str> = lines.iter().filter_map(|v| v["event"].as_str()).collect();
    for required in ["start", "probe", "sampling", "frame", "result", "summary", "done"] {
        assert!(events.contains(&required), "missing event '{required}' in {events:?}");
    }
    let pos = |name: &str| events.iter().position(|e| *e == name).unwrap_or(usize::MAX);
    assert!(pos("result") < pos("summary"), "result must precede summary in {events:?}");
    assert!(pos("summary") < pos("done"), "summary must precede done in {events:?}");
    assert_eq!(events.last().copied(), Some("done"));
    let result_event = &lines[pos("result")];
    assert_eq!(result_event["data"]["schema_version"], "2.0");
    assert!(result_event["data"]["timeline"].is_array());
    assert_eq!(result_event["data"]["cached"], json!(false));

    let second = run_cli(&args, &[("OPENVISION_HOME", &home_s)]).await;
    assert!(second.status.success(), "second run failed");
    let second_lines: Vec<Value> = String::from_utf8_lossy(&second.stdout)
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let done = second_lines.last().unwrap();
    assert_eq!(done["event"], "done");
    assert_eq!(done["data"]["cached"], json!(true), "second observe should hit cache");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ask_with_mock_vlm_returns_answer_and_evidence() {
    let home = TempDir::new().unwrap();
    let (app, capture) = vlm_mock();
    let (url, server) = spawn_router(app).await;

    let out = run_cli(
        &[
            "ask",
            &fixture("screen_recording.mp4"),
            "When did the error appear?",
            "--provider",
            "openai-compatible",
            "--base-url",
            &url,
            "--model",
            "mock-vlm",
            "--max-frames",
            "2",
            "--force",
            "--json",
        ],
        &[("OPENVISION_HOME", home.path().to_str().unwrap())],
    )
    .await;
    assert!(
        out.status.success(),
        "ask failed: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let json = stdout_json(&out);
    assert!(json["answer"].as_str().unwrap_or("").contains("Mock VLM"));
    let evidence = json["evidence"].as_array().expect("evidence array");
    assert!(!evidence.is_empty(), "ask should return evidence");
    for key in ["timestamp", "time_seconds", "answer", "confidence"] {
        assert!(evidence[0].get(key).is_some(), "missing evidence field {key}: {evidence:?}");
    }
    assert!(evidence[0]["answer"].as_str().unwrap_or("").contains("Mock VLM: a red error box"));
    assert!(capture.call_count.load(Ordering::SeqCst) >= 1);
    server.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn image_observe_and_ask_return_legacy_image_result_shape() {
    let home = TempDir::new().unwrap();
    let (app, capture) = vlm_mock();
    let (url, server) = spawn_router(app).await;
    let envs = [("OPENVISION_HOME", home.path().to_str().unwrap())];
    let base = [
        "observe",
        &fixture("still.png"),
        "--provider",
        "openai-compatible",
        "--base-url",
        &url,
        "--model",
        "mock-vlm",
        "--force",
    ];

    // observe IMAGE --read-text --json returns ImageResult with parsed text.
    let mut obs_args = base.to_vec();
    obs_args.extend(["--read-text", "--json"]);
    let out = run_cli(&obs_args, &envs).await;
    assert!(out.status.success(), "image observe failed: {}", String::from_utf8_lossy(&out.stderr));
    let json = stdout_json(&out);
    assert!(json["description"].as_str().unwrap_or("").contains("Mock VLM"));
    assert_eq!(json["objects"], json!([]));
    assert_eq!(json["text_detected"], json!(["ERROR 503", "SERVER DOWN"]));
    assert_eq!(json["confidence"], json!("medium"));
    assert_eq!(json["stages"]["visual"], json!({"status": "completed"}));
    assert_eq!(json["stages"]["text_reading"], json!({"status": "completed", "method": "vlm_prompt"}));
    assert!(json["tokens"]["total_tokens"].as_u64().unwrap_or(0) > 0);

    // ask IMAGE QUESTION --json uses the same legacy ImageResult shape.
    let out = run_cli(
        &[
            "ask",
            &fixture("still.png"),
            "What error is shown?",
            "--provider",
            "openai-compatible",
            "--base-url",
            &url,
            "--model",
            "mock-vlm",
            "--force",
            "--json",
        ],
        &envs,
    )
    .await;
    assert!(out.status.success(), "image ask failed: {}", String::from_utf8_lossy(&out.stderr));
    let json = stdout_json(&out);
    assert!(json["description"].as_str().unwrap_or("").contains("Mock VLM"));
    assert_eq!(json["text_detected"], json!([]));
    assert_eq!(json["stages"]["text_reading"], json!({"status": "skipped", "method": null}));
    assert!(capture.call_count.load(Ordering::SeqCst) >= 2);
    server.abort();
}

async fn stt_whisper(
    State(calls): State<Arc<AtomicUsize>>,
    body: axum::body::Bytes,
) -> Json<Value> {
    calls.fetch_add(1, Ordering::SeqCst);
    // Drain the multipart upload before responding so the server never closes
    // the connection while the client is still writing a large WAV body.
    let body = String::from_utf8_lossy(&body);
    assert_eq!(body.matches("name=\"file\"").count(), 1, "expected one file field");
    assert!(body.contains("name=\"response_format\""), "missing response_format field");
    Json(json!({
        "text": " Hello world from the local model.",
        "language": "en",
        "segments": [
            {"start": 0.0, "end": 2.5, "text": " Hello world"},
            {"start": 2.5, "end": 5.0, "text": " from the local model."}
        ]
    }))
}

async fn stt_openai(State(calls): State<Arc<AtomicUsize>>, body: axum::body::Bytes) -> Json<Value> {
    calls.fetch_add(1, Ordering::SeqCst);
    // The multipart body must contain exactly one audio `file` part, never a
    // duplicate text field with the same name.
    let body = String::from_utf8_lossy(&body);
    assert_eq!(body.matches("name=\"file\"").count(), 1, "expected one file field");
    Json(json!({
        "text": " OpenAI compatible transcript.",
        "segments": [{"start": 0.0, "end": 4.0, "text": " OpenAI compatible transcript."}]
    }))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn transcribe_against_whisper_cpp_and_openai_endpoints_matches_legacy_json() {
    let home = TempDir::new().unwrap();
    let home_s = home.path().to_str().unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let app = Router::new()
        .route("/inference", post(stt_whisper))
        .route("/v1/audio/transcriptions", post(stt_openai))
        .with_state(calls.clone());
    let (base, server) = spawn_router(app).await;

    // whisper.cpp style base URL -> POST /inference
    let out = run_cli(
        &["transcribe", &fixture("screen_recording.mp4"), "--json"],
        &[("OPENVISION_HOME", home_s), ("OPENVISION_STT_URL", &base)],
    )
    .await;
    assert!(
        out.status.success(),
        "transcribe failed: stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let json = stdout_json(&out);
    assert_eq!(json["language"], "unknown");
    assert!(json["duration_seconds"].as_f64().unwrap_or(0.0) > 10.0);
    let segments = json["segments"].as_array().unwrap();
    assert_eq!(segments.len(), 2);
    assert_eq!(segments[0]["start"], json!(0.0));
    assert_eq!(segments[0]["end"], json!(2.5));
    assert_eq!(segments[0]["text"], "Hello world");
    assert_eq!(segments[0]["confidence"], Value::Null);
    assert!(segments[0].get("speaker").is_some());
    assert_eq!(json["full_text"], "Hello world from the local model.");

    // OpenAI-compatible `/v1` base URL -> POST /v1/audio/transcriptions
    let v1 = format!("{base}/v1");
    let out = run_cli(
        &["transcribe", &fixture("screen_recording.mp4"), "--json"],
        &[("OPENVISION_HOME", home_s), ("OPENVISION_STT_URL", &v1)],
    )
    .await;
    assert!(out.status.success(), "v1 transcribe failed: {}", String::from_utf8_lossy(&out.stderr));
    let json = stdout_json(&out);
    assert!(json["full_text"].as_str().unwrap_or("").contains("OpenAI compatible transcript"));
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    server.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn server_health_job_lifecycle_and_remote_source_rejection() {
    use openvision::core::config::RuntimeConfig;
    use openvision::server::{make_app, ServerOptions};

    let home = TempDir::new().unwrap();
    let cfg = RuntimeConfig {
        cache_dir: home.path().join("runs"),
        memory_db: home.path().join("runs").join("runs.db"),
        ..RuntimeConfig::default()
    };
    let opts = ServerOptions {
        host: "127.0.0.1".into(),
        port: 0,
        token: None,
        max_active_jobs: 1,
        reuse_managed_sidecars: true,
    };
    let app = make_app(cfg, opts);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr: SocketAddr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    let client = reqwest::Client::new();
    let base = format!("http://{addr}");

    let health: Value = client.get(format!("{base}/health")).send().await.unwrap().json().await.unwrap();
    assert_eq!(health["status"], "ok");
    assert_eq!(health["python_required"], json!(false));
    assert_eq!(health["auth_required"], json!(false));
    assert_eq!(health["remote_ingestion"], json!(false));
    assert_eq!(health["reuse_managed_sidecars"], json!(true));
    assert_eq!(health["managed_sidecars"], json!([]));

    // Remote URL sources are rejected outright.
    let resp = client
        .post(format!("{base}/v1/jobs"))
        .json(&json!({"source": "https://example.com/video.mp4"}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status().as_u16(), 400);
    let err: Value = resp.json().await.unwrap();
    assert_eq!(err["error"], "NOT_SUPPORTED");

    // Local job runs observe in raw mode and reaches a terminal state.
    let resp = client
        .post(format!("{base}/v1/jobs"))
        .json(&json!({
            "source": fixture("screen_recording.mp4"),
            "raw_frames": true,
            "transcribe": false,
            "cache": false,
            "max_frames": 2
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status().as_u16(), 202);
    let accepted: Value = resp.json().await.unwrap();
    let job_id = accepted["job_id"].as_str().unwrap().to_string();
    assert_eq!(accepted["state"], "queued");

    let mut snapshot = Value::Null;
    for _ in 0..200 {
        snapshot = client
            .get(format!("{base}/v1/jobs/{job_id}"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let state = snapshot["state"].as_str().unwrap_or("");
        if matches!(state, "completed" | "failed" | "cancelled") {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    }
    assert_eq!(snapshot["state"], "completed", "job snapshot: {snapshot}");
    assert!(snapshot["result"]["timeline"].is_array());

    let events: Value = client
        .get(format!("{base}/v1/jobs/{job_id}/events?wait=true&timeout_ms=5000"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let names: Vec<&str> = events["events"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|e| e["event"].as_str())
        .collect();
    assert!(names.contains(&"result") && names.contains(&"done"), "events: {names:?}");

    let list: Value = client.get(format!("{base}/v1/jobs")).send().await.unwrap().json().await.unwrap();
    assert_eq!(list["count"], json!(1));
    server.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn memory_observe_search_outline_note_and_ask_round_trip() {
    let home = TempDir::new().unwrap();
    let home_s = home.path().to_str().unwrap().to_string();
    let video = fixture("screen_recording.mp4");
    let (app, _capture) = vlm_mock();
    let (url, server) = spawn_router(app).await;

    let out = run_cli(
        &[
            "observe",
            &video,
            "--provider",
            "openai-compatible",
            "--base-url",
            &url,
            "--model",
            "mock-vlm",
            "--max-frames",
            "3",
            "--no-transcribe",
            "--memory",
            "--force",
            "--json",
        ],
        &[("OPENVISION_HOME", &home_s)],
    )
    .await;
    assert!(
        out.status.success(),
        "observe --memory failed: stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let observed = stdout_json(&out);
    assert_eq!(observed["stages"]["memory"]["status"], "completed", "observe: {observed}");

    let envs = [("OPENVISION_HOME", home_s.as_str())];
    // search
    let out = run_cli(&["memory", "search", "error box", "--json"], &envs).await;
    assert!(out.status.success(), "memory search failed");
    let hits = stdout_json(&out);
    let hits = hits.as_array().expect("search hits array");
    assert!(!hits.is_empty(), "memory search should find indexed visual evidence");
    assert!(hits[0].get("visual_evidence").is_some());

    // outline
    let out = run_cli(&["memory", "outline", "--video", &video, "--json"], &envs).await;
    assert!(out.status.success(), "memory outline failed");
    let nodes = stdout_json(&out);
    let nodes = nodes.as_array().expect("outline nodes array");
    assert!(nodes.iter().any(|n| n["kind"] == "root"), "outline missing root: {nodes:?}");
    assert!(nodes.iter().any(|n| n["kind"] == "chunk"), "outline missing chunk: {nodes:?}");

    // status / sources
    let out = run_cli(&["memory", "status", "--json"], &envs).await;
    assert!(out.status.success());
    let status = stdout_json(&out);
    assert_eq!(status["sources"], json!(1), "status: {status}");
    let out = run_cli(&["memory", "sources", "--json"], &envs).await;
    assert!(out.status.success());
    let sources = stdout_json(&out);
    assert_eq!(sources.as_array().unwrap().len(), 1);

    // note / notes
    let out = run_cli(
        &["memory", "note", &video, "operator flagged the red dialog", "--at", "0:12", "--json"],
        &envs,
    )
    .await;
    assert!(out.status.success(), "memory note failed: {}", String::from_utf8_lossy(&out.stdout));
    let noted = stdout_json(&out);
    assert_eq!(noted["at_seconds"], json!(12.0));
    let out = run_cli(&["memory", "notes", "--json"], &envs).await;
    assert!(out.status.success());
    let notes = stdout_json(&out);
    assert_eq!(notes.as_array().unwrap().len(), 1);
    assert!(notes[0]["text"].as_str().unwrap_or("").contains("operator flagged"));

    // ask from memory, verified against saved frames by the mock VLM
    let out = run_cli(
        &[
            "memory", "ask", &video, "When did the error appear?",
            "--provider", "openai-compatible",
            "--base-url", &url,
            "--model", "mock-vlm",
            "--json",
        ],
        &envs,
    )
    .await;
    assert!(
        out.status.success(),
        "memory ask failed: stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let answer = stdout_json(&out);
    assert!(answer["answer"].as_str().unwrap_or("").contains("Mock VLM"), "answer: {answer}");
    assert_eq!(answer["confidence"], "medium");
    let evidence = answer["evidence"].as_array().expect("ask evidence");
    assert!(!evidence.is_empty());
    assert_eq!(evidence[0]["visual_frame_verified"], json!(true));
    server.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn observe_runs_overlapping_stt_and_reports_audio_segments() {
    let home = TempDir::new().unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let app = Router::new()
        .route("/inference", post(stt_whisper))
        .with_state(calls.clone());
    let (base, server) = spawn_router(app).await;

    let out = run_cli(
        &[
            "observe",
            &fixture("screen_recording.mp4"),
            "--raw-frames",
            "--max-frames",
            "2",
            "--force",
            "--json",
        ],
        &[
            ("OPENVISION_HOME", home.path().to_str().unwrap()),
            ("OPENVISION_STT_URL", &base),
        ],
    )
    .await;
    assert!(
        out.status.success(),
        "observe with STT failed: {}",
        String::from_utf8_lossy(&out.stdout)
    );
    let json = stdout_json(&out);
    assert_eq!(json["stages"]["transcription"]["status"], "completed", "stages: {}", json["stages"]);
    let segments = json["audio_segments"].as_array().expect("audio_segments array");
    assert_eq!(segments.len(), 2);
    assert_eq!(segments[0]["text"], "Hello world");
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    server.abort();
}

async fn mcp_next(reader: &mut Lines<BufReader<tokio::process::ChildStdout>>) -> Value {
    let line = tokio::time::timeout(std::time::Duration::from_secs(90), reader.next_line())
        .await
        .expect("timed out waiting for MCP response")
        .expect("failed to read MCP stdout")
        .expect("MCP server closed stdout");
    serde_json::from_str(&line).unwrap_or_else(|e| panic!("invalid MCP JSON ({e}): {line}"))
}

async fn mcp_send(
    stdin: &mut tokio::process::ChildStdin,
    value: &Value,
) {
    stdin
        .write_all(format!("{}\n", value).as_bytes())
        .await
        .expect("write to MCP stdin");
    stdin.flush().await.expect("flush MCP stdin");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn mcp_stdio_lists_tools_runs_probe_and_job_tools() {
    async fn job_get() -> Json<Value> {
        Json(json!({"job_id": "abc", "state": "running", "events": []}))
    }
    async fn job_cancel() -> Json<Value> {
        Json(json!({"job_id": "abc", "state": "cancelled"}))
    }
    let app = Router::new()
        .route("/v1/jobs/abc", get(job_get))
        .route("/v1/jobs/abc/cancel", post(job_cancel));
    let (server_url, server) = spawn_router(app).await;

    let home = TempDir::new().unwrap();
    let mut cmd = tokio::process::Command::new(BIN);
    cmd.arg("mcp").env("OPENVISION_HOME", home.path());
    for key in [
        "OPENVISION_VLM_BASE_URL",
        "OPENVISION_VLM_MODEL",
        "OPENVISION_VLM_API_KEY",
        "OPENVISION_STT_URL",
        "OPENVISION_STT_MODEL",
        "OPENVISION_SERVER_TOKEN",
    ] {
        cmd.env_remove(key);
    }
    cmd.stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true);
    let mut child = cmd.spawn().expect("spawn openvision mcp");
    let mut stdin = child.stdin.take().unwrap();
    let mut reader = BufReader::new(child.stdout.take().unwrap()).lines();

    mcp_send(
        &mut stdin,
        &json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "test-client", "version": "0.1"}
            }
        }),
    )
    .await;
    let init = mcp_next(&mut reader).await;
    assert_eq!(init["id"], json!(1));
    assert_eq!(init["result"]["protocolVersion"], "2024-11-05");
    assert_eq!(init["result"]["serverInfo"]["name"], "openvision");
    assert!(init["result"]["capabilities"]["tools"].is_object());

    // Notification: no response should be emitted.
    mcp_send(
        &mut stdin,
        &json!({"jsonrpc": "2.0", "method": "notifications/initialized"}),
    )
    .await;

    mcp_send(&mut stdin, &json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})).await;
    let list = mcp_next(&mut reader).await;
    assert_eq!(list["id"], json!(2));
    let tools = list["result"]["tools"].as_array().expect("tools array");
    let names: Vec<&str> = tools.iter().filter_map(|t| t["name"].as_str()).collect();
    for required in [
        "probe",
        "observe",
        "transcribe",
        "ask",
        "memory_search",
        "memory_ask",
        "inspect_interval",
        "models",
        "job_status",
        "job_cancel",
    ] {
        assert!(names.contains(&required), "missing MCP tool {required}: {names:?}");
    }
    assert!(tools.iter().all(|t| t["inputSchema"]["type"] == "object"));

    // Model discovery tool returns the models report JSON for explicit directories.
    let model_root = TempDir::new().unwrap();
    std::fs::write(model_root.path().join("ggml-test.bin"), b"placeholder whisper model").unwrap();
    mcp_send(
        &mut stdin,
        &json!({
            "jsonrpc": "2.0",
            "id": 30,
            "method": "tools/call",
            "params": {
                "name": "models",
                "arguments": {
                    "directories": [model_root.path().to_string_lossy()]
                }
            }
        }),
    )
    .await;
    let models = mcp_next(&mut reader).await;
    assert_eq!(models["id"], json!(30));
    assert_eq!(models["result"]["isError"], json!(false), "models failed: {models}");
    let models_json: Value =
        serde_json::from_str(models["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(models_json["counts"]["total"], json!(1));
    assert_eq!(models_json["counts"]["whisper"], json!(1));
    assert_eq!(models_json["models"][0]["id"], json!("ggml-test"));

    // Invalid directories type is reported as a tool error, not a transport error.
    mcp_send(
        &mut stdin,
        &json!({
            "jsonrpc": "2.0",
            "id": 31,
            "method": "tools/call",
            "params": {"name": "models", "arguments": {"directories": "not-an-array"}}
        }),
    )
    .await;
    let bad_models = mcp_next(&mut reader).await;
    assert_eq!(bad_models["id"], json!(31));
    assert_eq!(bad_models["result"]["isError"], json!(true));

    mcp_send(
        &mut stdin,
        &json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "probe", "arguments": {"path": fixture("still.png")}}
        }),
    )
    .await;
    let probe = mcp_next(&mut reader).await;
    assert_eq!(probe["id"], json!(3));
    assert_eq!(probe["result"]["isError"], json!(false), "probe failed: {probe}");
    let text = probe["result"]["content"][0]["text"].as_str().expect("probe text");
    let parsed: Value = serde_json::from_str(text).expect("probe output JSON");
    assert_eq!(parsed["width"], json!(1280));
    assert_eq!(parsed["height"], json!(720));
    assert_eq!(parsed["codec"], json!("png"));

    // Tool errors are reported as isError content, not transport failures.
    mcp_send(
        &mut stdin,
        &json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "probe", "arguments": {}}
        }),
    )
    .await;
    let bad = mcp_next(&mut reader).await;
    assert_eq!(bad["id"], json!(4));
    assert_eq!(bad["result"]["isError"], json!(true));

    // Job status and cancellation talk to the localhost service HTTP API.
    mcp_send(
        &mut stdin,
        &json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "job_status",
                "arguments": {"server_url": server_url, "job_id": "abc"}
            }
        }),
    )
    .await;
    let status = mcp_next(&mut reader).await;
    assert_eq!(status["id"], json!(5));
    assert_eq!(status["result"]["isError"], json!(false), "job_status failed: {status}");
    let status_json: Value = serde_json::from_str(status["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(status_json["state"], json!("running"));

    mcp_send(
        &mut stdin,
        &json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "job_cancel",
                "arguments": {"server_url": server_url, "job_id": "abc"}
            }
        }),
    )
    .await;
    let cancel = mcp_next(&mut reader).await;
    assert_eq!(cancel["id"], json!(6));
    assert_eq!(cancel["result"]["isError"], json!(false), "job_cancel failed: {cancel}");
    let cancel_json: Value = serde_json::from_str(cancel["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(cancel_json["state"], json!("cancelled"));

    mcp_send(
        &mut stdin,
        &json!({"jsonrpc": "2.0", "id": 7, "method": "does/not/exist"}),
    )
    .await;
    let unknown = mcp_next(&mut reader).await;
    assert_eq!(unknown["id"], json!(7));
    assert_eq!(unknown["error"]["code"], json!(-32601));

    drop(stdin);
    let exit = tokio::time::timeout(std::time::Duration::from_secs(20), child.wait())
        .await
        .expect("mcp server did not exit after stdin closed")
        .expect("wait for mcp server");
    assert!(exit.success(), "mcp server exited with {exit}");
    server.abort();
}

fn write_gguf_fixture(path: &std::path::Path, entries: &[(&str, &str, &str)]) {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&0u64.to_le_bytes());
    buf.extend_from_slice(&(entries.len() as u64).to_le_bytes());
    let push_str = |buf: &mut Vec<u8>, s: &str| {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    };
    for (key, kind, value) in entries {
        push_str(&mut buf, key);
        match *kind {
            "str" => {
                buf.extend_from_slice(&8u32.to_le_bytes());
                push_str(&mut buf, value);
            }
            "u32" => {
                buf.extend_from_slice(&4u32.to_le_bytes());
                buf.extend_from_slice(&value.parse::<u32>().unwrap().to_le_bytes());
            }
            other => panic!("unsupported fixture kv type {other}"),
        }
    }
    std::fs::write(path, buf).unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn models_command_discovers_cached_gguf_and_whisper_models() {
    let root = TempDir::new().unwrap();
    let smol = root.path().join("lm-studio").join("smolvlm");
    std::fs::create_dir_all(&smol).unwrap();
    write_gguf_fixture(
        &smol.join("SmolVLM-500M-Instruct-Q8_0.gguf"),
        &[
            ("general.architecture", "str", "llama"),
            ("general.type", "str", "model"),
            ("general.name", "str", "SmolVLM 500M Instruct"),
            ("general.license", "str", "apache-2.0"),
            ("general.file_type", "u32", "7"),
            ("llama.context_length", "u32", "8192"),
        ],
    );
    write_gguf_fixture(
        &smol.join("mmproj-SmolVLM-500M-Instruct-Q8_0.gguf"),
        &[
            ("general.architecture", "str", "clip"),
            ("general.type", "str", "clip-vision"),
            ("general.name", "str", "SmolVLM 500M Instruct"),
        ],
    );
    write_gguf_fixture(
        &root.path().join("Qwen2.5-7B-Instruct-Q4_K_M.gguf"),
        &[
            ("general.architecture", "str", "qwen2"),
            ("general.name", "str", "Qwen2.5 7B Instruct"),
            ("general.file_type", "u32", "15"),
        ],
    );
    std::fs::write(
        root.path().join("ggml-base.en-q5_1.bin"),
        b"synthetic whisper model placeholder",
    )
    .unwrap();

    let root_arg = root.path().to_string_lossy().to_string();
    let out = run_cli(&["models", "--json", &root_arg], &[]).await;
    assert!(
        out.status.success(),
        "models command failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let report = stdout_json(&out);
    assert_eq!(report["schema_version"], json!("2.0"));
    assert_eq!(report["counts"]["total"], json!(4));
    assert_eq!(report["counts"]["vlm"], json!(1));
    assert_eq!(report["counts"]["llm"], json!(1));
    assert_eq!(report["counts"]["projector"], json!(1));
    assert_eq!(report["counts"]["whisper"], json!(1));

    let models = report["models"].as_array().expect("models array");
    let vlm = models.iter().find(|m| m["kind"] == json!("vlm")).expect("vlm entry");
    assert_eq!(vlm["name"], json!("SmolVLM 500M Instruct"));
    assert_eq!(vlm["architecture"], json!("llama"));
    assert_eq!(vlm["quantization"], json!("Q8_0"));
    assert_eq!(vlm["context_length"], json!(8192));
    assert_eq!(vlm["license"], json!("apache-2.0"));
    assert!(vlm["projector_path"]
        .as_str()
        .unwrap()
        .ends_with("mmproj-SmolVLM-500M-Instruct-Q8_0.gguf"));

    let llm = models.iter().find(|m| m["kind"] == json!("llm")).expect("llm entry");
    assert_eq!(llm["quantization"], json!("Q4_K_M"));
    assert!(llm.get("projector_path").is_none());

    let whisper = models
        .iter()
        .find(|m| m["kind"] == json!("whisper"))
        .expect("whisper entry");
    assert_eq!(whisper["id"], json!("ggml-base.en-q5_1"));
    assert_eq!(whisper["format"], json!("whisper-ggml"));

    // Human output and --root spelling also work.
    let human = run_cli(&["models", "--root", &root_arg], &[]).await;
    assert!(human.status.success());
    let text = String::from_utf8_lossy(&human.stdout);
    assert!(text.contains("Models: 4 (vlm 1, llm 1, projector 1, whisper 1)"), "stdout: {text}");
    assert!(text.contains("SmolVLM 500M Instruct"), "stdout: {text}");
    assert!(text.contains("projector:"), "stdout: {text}");

    // A missing explicit root is reported as a warning without failing.
    let missing = root.path().join("does-not-exist");
    let missing_arg = missing.to_string_lossy().to_string();
    let out = run_cli(&["models", "--json", &missing_arg], &[]).await;
    assert!(out.status.success());
    let report = stdout_json(&out);
    assert_eq!(report["counts"]["total"], json!(0));
    assert_eq!(report["warnings"].as_array().unwrap().len(), 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn managed_provider_without_local_models_reports_clear_error() {
    let home = TempDir::new().unwrap();
    let empty_models = TempDir::new().unwrap();
    let out = run_cli(
        &[
            "observe",
            &fixture("still.png"),
            "--provider",
            "local-managed",
            "--model-dir",
            empty_models.path().to_str().unwrap(),
            "--no-transcribe",
            "--json",
        ],
        &[("OPENVISION_HOME", home.path().to_str().unwrap())],
    )
    .await;
    assert_eq!(out.status.code(), Some(1));
    let json = stdout_json(&out);
    assert_eq!(json["error"], json!("BACKEND_UNAVAILABLE"));
    assert!(
        json["message"]
            .as_str()
            .unwrap()
            .contains("No local VLM model with a paired mmproj/projector"),
        "unexpected error: {json}"
    );

    let out = run_cli(
        &[
            "transcribe",
            &fixture("spoken_slides.mp4"),
            "--provider",
            "local-managed",
            "--model-dir",
            empty_models.path().to_str().unwrap(),
            "--json",
        ],
        &[("OPENVISION_HOME", home.path().to_str().unwrap())],
    )
    .await;
    assert_eq!(out.status.code(), Some(1));
    let json = stdout_json(&out);
    assert_eq!(json["error"], json!("BACKEND_UNAVAILABLE"));
    assert!(
        json["message"]
            .as_str()
            .unwrap()
            .contains("No local whisper.cpp model"),
        "unexpected error: {json}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn doctor_reports_managed_backends_and_model_discovery() {
    let home = TempDir::new().unwrap();
    let out = run_cli(
        &["doctor", "--json"],
        &[("OPENVISION_HOME", home.path().to_str().unwrap())],
    )
    .await;
    assert!(
        out.status.success(),
        "doctor failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let report = stdout_json(&out);
    let backends = report["backends"].as_array().expect("backends array");
    for name in ["local-managed VLM", "local-managed STT"] {
        let entry = backends
            .iter()
            .find(|b| b["name"] == json!(name))
            .unwrap_or_else(|| panic!("missing backend {name}: {report}"));
        assert!(entry["note"].is_string());
        assert!(entry["status"].is_string());
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn sbom_command_emits_embedded_cyclonedx_and_licenses() {
    let out = run_cli(&["sbom", "--json"], &[]).await;
    assert!(out.status.success(), "sbom --json failed: {}", String::from_utf8_lossy(&out.stderr));
    let json = stdout_json(&out);
    assert_eq!(json["bomFormat"], json!("CycloneDX"));
    assert_eq!(json["specVersion"], json!("1.5"));
    assert_eq!(json["metadata"]["component"]["name"], json!("openvision"));
    let components = json["components"].as_array().expect("components array");
    assert!(components.len() > 100, "expected dependency components, got {}", components.len());
    assert!(components.iter().any(|c| c["name"] == json!("rusqlite")));

    let out = run_cli(&["sbom", "--licenses"], &[]).await;
    assert!(out.status.success(), "sbom --licenses failed: {}", String::from_utf8_lossy(&out.stderr));
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("# Third-Party Licenses"));
    assert!(text.contains("| rusqlite |"));
    assert!(text.contains("| openvision |") == false);

    let out = run_cli(&["sbom"], &[]).await;
    assert!(out.status.success());
    let human = String::from_utf8_lossy(&out.stdout);
    assert!(human.contains("CycloneDX 1.5"));

    let out = run_cli(&["sbom", "--json", "--licenses"], &[]).await;
    assert_eq!(out.status.code(), Some(2));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn skill_prints_embedded_agent_guide() {
    let out = run_cli(&["skill"], &[]).await;
    assert!(out.status.success(), "skill failed: {}", String::from_utf8_lossy(&out.stderr));
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("# openvision -- Video Perception CLI for AI Agents"));
    assert!(text.contains("## Quick Reference"));
    assert!(text.contains("openvision observe"));
}

#[tokio::test]
async fn url_download_invokes_external_ytdlp_and_returns_local_path() {
    use openvision::media::download::{download_url, DownloadOptions};

    let dir = TempDir::new().unwrap();
    let target = dir.path().join("clip.mp4");
    std::fs::copy(fixture("static_slide.mp4"), &target).unwrap();

    #[cfg(windows)]
    let script = {
        let path = dir.path().join("fake-ytdlp.cmd");
        std::fs::write(&path, format!("@echo off\r\necho {}\r\n", target.display())).unwrap();
        path
    };
    #[cfg(unix)]
    let script = {
        use std::os::unix::fs::PermissionsExt;
        let path = dir.path().join("fake-ytdlp.sh");
        std::fs::write(&path, format!("#!/bin/sh\necho '{}'\n", target.display())).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        path
    };

    let opts = DownloadOptions {
        ytdlp: Some(script.to_string_lossy().to_string()),
        download_dir: Some(dir.path().join("downloads")),
        ..DownloadOptions::default()
    };
    let media = download_url("https://example.com/watch?v=abc", &opts)
        .await
        .expect("fake yt-dlp should succeed");
    assert_eq!(media.path, target);
    assert_eq!(media.source_url, "https://example.com/watch?v=abc");
    assert!(media.work_dir.starts_with(dir.path().join("downloads")));

    let err = download_url("file:///etc/passwd", &opts).await.unwrap_err();
    assert_eq!(err.code, "INVALID_CONFIG");
}

#[test]
fn fixture_checksums_match_manifest() {
    use sha2::{Digest, Sha256};

    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("benchmarks")
        .join("fixtures");
    let manifest = std::fs::read_to_string(root.join("CHECKSUMS.txt")).expect("read CHECKSUMS.txt");
    let mut count = 0usize;
    for line in manifest.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        let expected_hash = parts.next().expect("hash column");
        let name = parts.next().expect("file column");
        let expected_size: u64 = parts.next().expect("size column").parse().expect("size integer");
        let bytes = std::fs::read(root.join(name)).unwrap_or_else(|e| panic!("read {name}: {e}"));
        assert_eq!(bytes.len() as u64, expected_size, "{name} byte size");
        let actual_hash = hex::encode(Sha256::digest(&bytes));
        assert_eq!(actual_hash, expected_hash, "{name} SHA-256");
        count += 1;
    }
    assert!(count >= 10, "expected at least 10 checksummed fixtures, found {count}");
}
