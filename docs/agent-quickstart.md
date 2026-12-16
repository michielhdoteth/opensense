# Agent Integration and MCP Quickstart

The native `opensense` binary can act as a Model Context Protocol (MCP) server
over stdio, so agent hosts can call local media perception, transcription,
memory, local model discovery, and localhost job tools without an OpenSense-specific SDK. The adapter
is a thin layer over the public CLI and localhost HTTP API; the core runtime is
not tied to any agent framework.

## Start the MCP server

```powershell
# Build once (Rust stable + FFmpeg/ffprobe on PATH)
cargo build --release --locked

# Run the stdio MCP server (normally launched by an agent host, not by hand)
.\target\release\opensense.exe mcp
```

Example MCP host configuration (use the absolute path to the binary):

```json
{
  "mcpServers": {
    "opensense": {
      "command": "C:\\path\\to\\opensense.exe",
      "args": ["mcp"],
      "env": {
        "OPENSENSE_HOME": "C:\\Users\\you\\.opensense",
        "OPENSENSE_VLM_BASE_URL": "http://127.0.0.1:8080/v1",
        "OPENSENSE_VLM_MODEL": "your-local-model",
        "OPENSENSE_STT_URL": "http://127.0.0.1:8082",
        "OPENSENSE_STT_MODEL": "ggml-base.en-q5_1.bin"
      }
    }
  }
}
```

Model endpoints are optional for `probe`, raw-frame `observe`,
`inspect_interval` (with `raw_frames: true`), and `memory_search`;
model-backed tools inherit the same `OPENSENSE_VLM_*` / `OPENSENSE_STT_*`
environment variables as the CLI. No paid API key is required for local use.
To let MCP-launched `observe`/`transcribe`/`ask`/`memory_ask` calls start
managed loopback sidecars from discovered models, set
`OPENSENSE_MODEL_DIRS` (or use default model caches) plus
`OPENSENSE_LLAMA_SERVER` / `OPENSENSE_WHISPER_SERVER` when the binaries are
not on PATH, and pass `provider: "local-managed"` to `observe`/`memory_ask`
(or export `OPENSENSE_STT_PROVIDER=local-managed`). `OPENSENSE_HOME`
controls where cache artifacts and the memory database are stored; the default
is `~/.opensense`.

## Protocol summary

- Transport: newline-delimited JSON-RPC 2.0 on stdin/stdout (protocol version
  `2024-11-05`). Stdout carries only protocol messages; diagnostics go to
  stderr.
- Methods: `initialize`, `notifications/initialized`, `ping`, `tools/list`,
  `tools/call`. Batch arrays and invalid-JSON parse errors are handled.
- `tools/call` returns `content: [{type: "text", text: "<JSON or error>"}]`
  with `isError` set when the underlying command or HTTP request fails.
- `--ffmpeg` / `--ffprobe` global flags placed before `mcp` are forwarded to
  every child CLI call.

## Tools

| MCP tool | Action | Arguments (required in bold) | Underlying API |
|----------|--------|------------------------------|----------------|
| `probe` | Media metadata | **path** | `opensense probe <path> --json` |
| `observe` | Analyze or extract raw frames, optionally memory-index | **path**, `question`, `prompt`, `mode`, `max_frames`, `start`, `end`, `raw_frames`, `memory`, `transcribe`, `force`, `provider`, `base_url`, `model`, `artifacts_dir` | `opensense observe <path> --json ...` |
| `transcribe` | Speech-to-text with segments | **path**, `from`, `to` | `opensense transcribe <path> --json ...` |
| `ask` | Targeted question with evidence | **path**, **question**, `mode`, `max_frames` | `opensense ask <path> <question> --json ...` |
| `memory_search` | Search indexed audiovisual memory | **query**, `video`, `limit` | `opensense memory search <query> --json ...` |
| `memory_ask` | Retrieved-memory Q&A verified against saved frames | **video**, **question**, `limit`, `provider`, `base_url`, `model` | `opensense memory ask <video> <question> --json ...` |
| `inspect_interval` | Re-examine a time range at higher detail (default `deep` mode) | **path**, **start**, **end**, `question`, `mode`, `max_frames`, `raw_frames`, `transcribe`, `force` | `opensense observe <path> --start <start> --end <end> --json ...` |
| `models` | Read-only discovery of local GGUF/whisper model caches | `directories` (optional array of paths overriding default roots) | `opensense models --json ...` |
| `job_status` | Status/events of a localhost server job | **server_url**, **job_id**, `token` | `GET {server_url}/v1/jobs/{id}` |
| `job_cancel` | Request cancellation of a server job | **server_url**, **job_id**, `token` | `POST {server_url}/v1/jobs/{id}/cancel` |

`server_url` must start with `http://` or `https://`; `job_id` is restricted
to ASCII letters, digits, `-` and `_`. Pass `token` when the server was started
with `--token` (or bind loopback only, which is the default).

### Example tool call (raw frames, no model server needed)

```json
{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{
  "name":"observe",
  "arguments":{"path":"video.mp4","raw_frames":true,"transcribe":false}
}}
```

For vision-capable agents, call `observe` with `raw_frames: true`; it returns
frame paths and an audio timeline so the agent can inspect the original
images. For text-only agents, configure a local or hosted VLM endpoint and omit
`raw_frames`.

## CLI fallback for agents without MCP

Any agent that can run a command can use the same JSON contracts directly:

```powershell
opensense.exe probe video.mp4 --json
opensense.exe observe video.mp4 --raw-frames --no-transcribe --json
opensense.exe observe video.mp4 --raw-frames --no-transcribe --jsonl
opensense.exe observe video.mp4 --start 0:10 --end 0:20 --json
opensense.exe ask video.mp4 "When did the error first appear?" --json
opensense.exe transcribe video.mp4 --json
opensense.exe memory search "error dialog" --json
opensense.exe models --json
```

JSONL `observe` streams events in the order `start`, `probe`, `stage`,
`sampling`, `frame`, `result`, `summary`, `done`; each line is a complete JSON
object with `event`, `data`, `ts`, `schema_version`, `job_id`, and `event_id`.
Error runs emit `error` then `done` with `status: "error"`. The JSON and JSONL
shapes are the integration contract and are covered by the integration tests.

For long-running jobs, start the localhost service and use its HTTP API:

```powershell
opensense.exe serve --host 127.0.0.1 --port 8765
# POST /v1/jobs with {"source":"video.mp4","raw_frames":true}
# GET /v1/jobs/{id}, GET /v1/jobs/{id}/events, POST /v1/jobs/{id}/cancel
```

## Validation status

- Automated: `cargo test --locked --test rust_runtime
  mcp_stdio_lists_tools_runs_probe_and_job_tools` starts `opensense mcp` over
  stdio, checks initialization and `tools/list`, runs `probe` on
  `benchmarks/fixtures/still.png`, checks a tool-error response, exercises
  `models` on a temporary model directory (and rejects an invalid `directories`
  argument), and exercises `job_status` / `job_cancel` against an in-process
  HTTP mock server.
- The other tools forward to the same CLI/HTTP paths tested by the CLI
  integration tests (mock VLM/STT servers) and the recorded local validations;
  the MCP wrapper itself was not re-run with real model servers on this host.
- `SKILL.md` is also printed by the native `opensense skill` command; the
  native MCP adapter is the only agent integration surface in this release.
