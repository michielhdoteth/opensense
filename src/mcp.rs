//! Stdio Model Context Protocol (MCP) adapter.
//!
//! `openvision mcp` speaks newline-delimited JSON-RPC 2.0 on stdin/stdout and
//! exposes OpenVision's public CLI and localhost service as agent tools. It is
//! a thin adapter: analysis and model discovery run through the existing
//! `openvision` binary (or the localhost HTTP API for job
//! status/cancellation), so the core is not coupled to any agent framework.
//! Stdout carries protocol messages only; diagnostics belong on stderr.

use std::process::Stdio;
use std::time::Duration;

use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::Command;

use crate::core::error::{OvError, OvResult};
use crate::VERSION;

/// Global options forwarded to child CLI invocations.
#[derive(Debug, Clone, Default)]
pub struct McpOptions {
    pub ffmpeg: Option<String>,
    pub ffprobe: Option<String>,
}

const PROTOCOL_VERSION: &str = "2024-11-05";

fn tool_defs() -> Vec<Value> {
    vec![
        json!({
            "name": "probe",
            "description": "Extract metadata (duration, dimensions, codec, fps, audio/video streams, rotation) from a local video or image without processing it.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Local path to a video or image file"}
                },
                "required": ["path"],
                "additionalProperties": false
            }
        }),
        json!({
            "name": "observe",
            "description": "Analyze a local video or image and return timestamped observations or raw frame evidence. Pass raw_frames=true to skip VLM analysis and return frame paths for vision-capable agents.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "question": {"type": "string"},
                    "prompt": {"type": "string"},
                    "mode": {"type": "string", "description": "fast, balanced, deep, exhaustive or query"},
                    "max_frames": {"type": "integer", "minimum": 1},
                    "start": {"type": "string", "description": "Range start (MM:SS, HH:MM:SS or seconds)"},
                    "end": {"type": "string", "description": "Range end (MM:SS, HH:MM:SS or seconds)"},
                    "raw_frames": {"type": "boolean"},
                    "memory": {"type": "boolean", "description": "Index evidence in local audiovisual memory"},
                    "transcribe": {"type": "boolean", "description": "Transcribe audio when present (default true)"},
                    "force": {"type": "boolean", "description": "Bypass the result cache"},
                    "provider": {"type": "string", "description": "VLM provider: auto, raw, openai-compatible, llamacpp, lmstudio, ..."},
                    "base_url": {"type": "string"},
                    "model": {"type": "string"},
                    "artifacts_dir": {"type": "string"}
                },
                "required": ["path"],
                "additionalProperties": false
            }
        }),
        json!({
            "name": "transcribe",
            "description": "Transcribe speech from a local audio/video file using the configured STT endpoint and return timestamped segments.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "from": {"type": "string", "description": "Window start (MM:SS, HH:MM:SS or seconds)"},
                    "to": {"type": "string", "description": "Window end (MM:SS, HH:MM:SS or seconds)"}
                },
                "required": ["path"],
                "additionalProperties": false
            }
        }),
        json!({
            "name": "ask",
            "description": "Ask a targeted question about one local video or image and return the answer with verified evidence.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "question": {"type": "string"},
                    "mode": {"type": "string"},
                    "max_frames": {"type": "integer", "minimum": 1}
                },
                "required": ["path", "question"],
                "additionalProperties": false
            }
        }),
        json!({
            "name": "memory_search",
            "description": "Search the local time-grounded audiovisual memory database (SQLite FTS5) across indexed videos.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "video": {"type": "string", "description": "Optional source path filter"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 50}
                },
                "required": ["query"],
                "additionalProperties": false
            }
        }),
        json!({
            "name": "memory_ask",
            "description": "Answer a question from local memory evidence and verify retrieved intervals against saved source frames with the configured VLM.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "video": {"type": "string"},
                    "question": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 12},
                    "provider": {"type": "string"},
                    "base_url": {"type": "string"},
                    "model": {"type": "string"}
                },
                "required": ["video", "question"],
                "additionalProperties": false
            }
        }),
        json!({
            "name": "inspect_interval",
            "description": "Re-examine a specific time range of a local video at higher temporal detail (time windowing) and return evidence for that interval.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start": {"type": "string", "description": "Range start (MM:SS, HH:MM:SS or seconds)"},
                    "end": {"type": "string", "description": "Range end (MM:SS, HH:MM:SS or seconds)"},
                    "question": {"type": "string"},
                    "mode": {"type": "string", "description": "Defaults to deep"},
                    "max_frames": {"type": "integer", "minimum": 1},
                    "raw_frames": {"type": "boolean"},
                    "transcribe": {"type": "boolean"},
                    "force": {"type": "boolean"}
                },
                "required": ["path", "start", "end"],
                "additionalProperties": false
            }
        }),
        json!({
            "name": "models",
            "description": "List local model files (GGUF LLMs/VLMs with paired mmproj projectors, and whisper.cpp ggml models) discovered read-only in OpenVision, LM Studio, llama.cpp, whisper.cpp and Hugging Face caches. Optional directories override the default cache roots. No files are downloaded, copied or launched.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "directories": {
                        "type": "array",
                        "items": {"type": "string"},
                        "maxItems": 32,
                        "description": "Optional directories to scan instead of the default cache roots"
                    }
                },
                "additionalProperties": false
            }
        }),
        json!({
            "name": "job_status",
            "description": "Fetch status and events for a job from a running localhost `openvision serve` instance.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "server_url": {"type": "string", "description": "Base URL, e.g. http://127.0.0.1:8765"},
                    "job_id": {"type": "string"},
                    "token": {"type": "string", "description": "Bearer token if the server requires authentication"}
                },
                "required": ["server_url", "job_id"],
                "additionalProperties": false
            }
        }),
        json!({
            "name": "job_cancel",
            "description": "Request cancellation of a job on a running localhost `openvision serve` instance.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "server_url": {"type": "string"},
                    "job_id": {"type": "string"},
                    "token": {"type": "string"}
                },
                "required": ["server_url", "job_id"],
                "additionalProperties": false
            }
        }),
    ]
}

fn require_str(args: &Value, key: &str) -> Result<String, String> {
    args.get(key)
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| format!("missing required string argument '{key}'"))
}

fn opt_str(args: &Value, key: &str) -> Option<String> {
    args.get(key)
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .filter(|s| !s.is_empty())
}

fn opt_bool(args: &Value, key: &str) -> bool {
    args.get(key).and_then(|v| v.as_bool()).unwrap_or(false)
}

fn opt_u64(args: &Value, key: &str) -> Result<Option<u64>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_u64()
            .map(Some)
            .ok_or_else(|| format!("argument '{key}' must be a positive integer")),
    }
}

fn push_str_arg(out: &mut Vec<String>, flag: &str, args: &Value, key: &str) {
    if let Some(v) = opt_str(args, key) {
        out.push(flag.to_string());
        out.push(v);
    }
}

fn push_num_arg(out: &mut Vec<String>, flag: &str, args: &Value, key: &str) -> Result<(), String> {
    if let Some(v) = opt_u64(args, key)? {
        out.push(flag.to_string());
        out.push(v.to_string());
    }
    Ok(())
}

fn observe_args(args: &Value, default_mode: Option<&str>) -> Result<Vec<String>, String> {
    let path = require_str(args, "path")?;
    let mut out = vec!["observe".to_string(), path, "--json".to_string()];
    if let Some(mode) = opt_str(args, "mode").or_else(|| default_mode.map(|s| s.to_string())) {
        out.push("--mode".into());
        out.push(mode);
    }
    if let Some(question) = opt_str(args, "question") {
        out.push("--question".into());
        out.push(question);
    }
    if let Some(prompt) = opt_str(args, "prompt") {
        out.push("--prompt".into());
        out.push(prompt);
    }
    push_num_arg(&mut out, "--max-frames", args, "max_frames")?;
    push_str_arg(&mut out, "--start", args, "start");
    push_str_arg(&mut out, "--end", args, "end");
    if opt_bool(args, "raw_frames") {
        out.push("--raw-frames".into());
    }
    if opt_bool(args, "memory") {
        out.push("--memory".into());
    }
    if args.get("transcribe").and_then(|v| v.as_bool()) == Some(false) {
        out.push("--no-transcribe".into());
    }
    if opt_bool(args, "force") {
        out.push("--force".into());
    }
    push_str_arg(&mut out, "--provider", args, "provider");
    push_str_arg(&mut out, "--base-url", args, "base_url");
    push_str_arg(&mut out, "--model", args, "model");
    push_str_arg(&mut out, "--artifacts-dir", args, "artifacts_dir");
    Ok(out)
}

fn cli_args_for_tool(name: &str, args: &Value) -> Result<Option<Vec<String>>, String> {
    let out: Vec<String> = match name {
        "probe" => {
            let path = require_str(args, "path")?;
            vec!["probe".into(), path, "--json".into()]
        }
        "observe" => observe_args(args, None)?,
        "inspect_interval" => {
            require_str(args, "start")?;
            require_str(args, "end")?;
            observe_args(args, Some("deep"))?
        }
        "transcribe" => {
            let path = require_str(args, "path")?;
            let mut v = vec!["transcribe".into(), path, "--json".into()];
            push_str_arg(&mut v, "--from", args, "from");
            push_str_arg(&mut v, "--to", args, "to");
            v
        }
        "ask" => {
            let path = require_str(args, "path")?;
            let question = require_str(args, "question")?;
            let mut v = vec!["ask".into(), path, question, "--json".into()];
            push_str_arg(&mut v, "--mode", args, "mode");
            push_num_arg(&mut v, "--max-frames", args, "max_frames")?;
            v
        }
        "memory_search" => {
            let query = require_str(args, "query")?;
            let mut v = vec!["memory".into(), "search".into(), query, "--json".into()];
            push_str_arg(&mut v, "--video", args, "video");
            push_num_arg(&mut v, "--limit", args, "limit")?;
            v
        }
        "memory_ask" => {
            let video = require_str(args, "video")?;
            let question = require_str(args, "question")?;
            let mut v = vec!["memory".into(), "ask".into(), video, question, "--json".into()];
            push_num_arg(&mut v, "--limit", args, "limit")?;
            push_str_arg(&mut v, "--provider", args, "provider");
            push_str_arg(&mut v, "--base-url", args, "base_url");
            push_str_arg(&mut v, "--model", args, "model");
            v
        }
        "models" => {
            let mut v = vec!["models".into(), "--json".into()];
            match args.get("directories") {
                None | Some(Value::Null) => {}
                Some(Value::Array(items)) => {
                    if items.len() > 32 {
                        return Err("directories accepts at most 32 entries".into());
                    }
                    for item in items {
                        let dir = item
                            .as_str()
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .ok_or_else(|| "directories entries must be non-empty strings".to_string())?;
                        v.push(format!("--root={dir}"));
                    }
                }
                Some(_) => return Err("directories must be an array of strings".into()),
            }
            v
        }
        "job_status" | "job_cancel" => return Ok(None),
        other => return Err(format!("unknown tool '{other}'")),
    };
    Ok(Some(out))
}

struct Runner {
    exe: std::path::PathBuf,
    opts: McpOptions,
}

impl Runner {
    async fn run_cli(&self, args: &[String]) -> Result<String, String> {
        let mut cmd = Command::new(&self.exe);
        cmd.stdin(Stdio::null());
        if let Some(ffmpeg) = &self.opts.ffmpeg {
            cmd.arg("--ffmpeg").arg(ffmpeg);
        }
        if let Some(ffprobe) = &self.opts.ffprobe {
            cmd.arg("--ffprobe").arg(ffprobe);
        }
        cmd.args(args);
        let output = cmd
            .output()
            .await
            .map_err(|e| format!("failed to run openvision CLI: {e}"))?;
        let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        if !output.status.success() {
            let code = output.status.code().unwrap_or(-1);
            let detail = match (stderr.is_empty(), stdout.is_empty()) {
                (false, false) => format!("{stderr}\n{stdout}"),
                (false, true) => stderr,
                (true, false) => stdout,
                (true, true) => "no output".to_string(),
            };
            return Err(format!(
                "openvision {} failed (exit {code}): {detail}",
                args.first().map(|s| s.as_str()).unwrap_or("command")
            ));
        }
        if stdout.is_empty() {
            return Err("openvision CLI returned an empty response".to_string());
        }
        Ok(stdout)
    }

    async fn job_request(&self, args: &Value, cancel: bool) -> Result<String, String> {
        let base = require_str(args, "server_url")?;
        if !(base.starts_with("http://") || base.starts_with("https://")) {
            return Err("server_url must start with http:// or https://".into());
        }
        let job_id = require_str(args, "job_id")?;
        if !job_id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
        {
            return Err("job_id contains unsupported characters".into());
        }
        let url = if cancel {
            format!(
                "{}/v1/jobs/{}/cancel",
                base.trim_end_matches('/'),
                job_id
            )
        } else {
            format!("{}/v1/jobs/{}", base.trim_end_matches('/'), job_id)
        };
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(30))
            .build()
            .map_err(|e| format!("failed to build HTTP client: {e}"))?;
        let mut req = if cancel {
            client.post(&url)
        } else {
            client.get(&url)
        };
        if let Some(token) = opt_str(args, "token") {
            req = req.bearer_auth(token);
        }
        let resp = req
            .send()
            .await
            .map_err(|e| format!("request to {url} failed: {e}"))?;
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            return Err(format!("{url} returned {status}: {}", body.trim()));
        }
        let trimmed = body.trim().to_string();
        if trimmed.is_empty() {
            return Err(format!("{url} returned an empty body"));
        }
        Ok(trimmed)
    }

    async fn call(&self, name: &str, args: &Value) -> Result<String, String> {
        if name == "job_status" {
            return self.job_request(args, false).await;
        }
        if name == "job_cancel" {
            return self.job_request(args, true).await;
        }
        let Some(cli_args) = cli_args_for_tool(name, args)? else {
            return Err(format!("unknown tool '{name}'"));
        };
        self.run_cli(&cli_args).await
    }
}

fn tool_result(text: String, is_error: bool) -> Value {
    json!({
        "content": [{"type": "text", "text": text}],
        "isError": is_error
    })
}

async fn handle_request(runner: &Runner, request: &Value) -> Option<Value> {
    let id = request.get("id").cloned();
    let method = request.get("method").and_then(|m| m.as_str()).unwrap_or("");
    // Notifications carry no id and must not receive a response.
    let is_notification = id.is_none() || method.starts_with("notifications/");
    if is_notification && method == "notifications/initialized" {
        return None;
    }
    let params = request.get("params").cloned().unwrap_or_else(|| json!({}));
    let response = match method {
        "initialize" => {
            let result = json!({
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "openvision", "version": VERSION},
                "instructions": "OpenVision local multimodal perception. Use observe with raw_frames=true for vision-capable agents, or observe/ask/transcribe with a configured local VLM/STT endpoint. Memory tools query the shared local timeline database."
            });
            Some(json!({"jsonrpc": "2.0", "id": id, "result": result}))
        }
        "ping" => Some(json!({"jsonrpc": "2.0", "id": id, "result": {}})),
        "tools/list" => Some(json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {"tools": tool_defs()}
        })),
        "tools/call" => {
            let name = params.get("name").and_then(|n| n.as_str()).unwrap_or("");
            let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
            let (text, is_error) = match runner.call(name, &args).await {
                Ok(text) => (text, false),
                Err(msg) => (msg, true),
            };
            Some(json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": tool_result(text, is_error)
            }))
        }
        _ if is_notification => None,
        _ => Some(json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": {"code": -32601, "message": format!("method not found: {method}")}
        })),
    };
    response
}

/// Serve newline-delimited JSON-RPC 2.0 MCP messages until stdin closes.
pub async fn serve_stdio(opts: McpOptions) -> OvResult<()> {
    let exe = std::env::current_exe()
        .map_err(|e| OvError::new("MCP_ERROR", format!("failed to resolve current executable: {e}")))?;
    let runner = Runner { exe, opts };
    let stdin = tokio::io::stdin();
    let mut lines = BufReader::new(stdin).lines();
    let mut stdout = tokio::io::stdout();
    while let Some(line) = lines
        .next_line()
        .await
        .map_err(|e| OvError::new("MCP_ERROR", format!("failed to read stdin: {e}")))?
    {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let response = match serde_json::from_str::<Value>(trimmed) {
            Ok(request) => {
                // Support JSON-RPC batch arrays as well as single requests.
                if let Some(batch) = request.as_array() {
                    let mut responses = Vec::new();
                    for item in batch {
                        if let Some(resp) = handle_request(&runner, item).await {
                            responses.push(resp);
                        }
                    }
                    if responses.is_empty() {
                        None
                    } else {
                        Some(Value::Array(responses))
                    }
                } else {
                    handle_request(&runner, &request).await
                }
            }
            Err(e) => Some(json!({
                "jsonrpc": "2.0",
                "id": Value::Null,
                "error": {"code": -32700, "message": format!("parse error: {e}")}
            })),
        };
        if let Some(resp) = response {
            let mut payload = serde_json::to_string(&resp)
                .map_err(|e| OvError::new("MCP_ERROR", format!("failed to encode response: {e}")))?;
            payload.push('\n');
            stdout
                .write_all(payload.as_bytes())
                .await
                .map_err(|e| OvError::new("MCP_ERROR", format!("failed to write stdout: {e}")))?;
            stdout
                .flush()
                .await
                .map_err(|e| OvError::new("MCP_ERROR", format!("failed to flush stdout: {e}")))?;
        }
    }
    Ok(())
}
