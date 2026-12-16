# Agent Integration and MCP Quickstart

The native `openvision` binary can act as a Model Context Protocol (MCP) server
over stdio, so agent hosts can call local media perception, transcription,
memory, local model discovery, and localhost job tools without an OpenVision-specific SDK. The adapter
is a thin layer over the public CLI and localhost HTTP API; the core runtime is
not tied to any agent framework.

## Start the MCP server

```powershell
# Build once (Rust stable + FFmpeg/ffprobe on PATH)
cargo build --release --locked

# Run the stdio MCP server (normally launched by an agent host, not by hand)
.\target\release\openvision.exe mcp
```

Example MCP host configuration (use the absolute path to the binary):

```json
{
  "mcpServers": {
    "openvision": {
      "command": "C:\\path\\to\\openvision.exe",
      "args": ["mcp"],
      "env": {
        "OPENVISION_HOME": "C:\\Users\\you\\.openvision",
        "OPENVISION_VLM_BASE_URL": "http://127.0.0.1:8080/v1",
        "OPENVISION_VLM_MODEL": "your-local-model",
        "OPENVISION_STT_URL": "http://127.0.0.1:8082",
        "OPENVISION_STT_MODEL": "ggml-base.en-q5_1.bin"
      }
    }
  }
}
```

Model endpoints are optional for `probe`, raw-frame `observe`,
`inspect_interval` (with `raw_frames: true`), and `memory_search`;
model-backed tools inherit the same `OPENVISION_VLM_*` / `OPENVISION_STT_*`
environment variables as the CLI. No paid API key is required for local use.
To let MCP-launched `observe`/`transcribe`/`ask`/`memory_ask` calls start
managed loopback sidecars from discovered models, set
`OPENVISION_MODEL_DIRS` (or use default model caches) plus
`OPENVISION_LLAMA_SERVER` / `OPENVISION_WHISPER_SERVER` when the binaries are
not on PATH, and pass `provider: "local-managed"` to `observe`/`memory_ask`
(or export `OPENVISION_STT_PROVIDER=local-managed`). `OPENVISION_HOME`
controls where cache artifacts and the memory database are stored; the default
is `~/.openvision`.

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
| `probe` | Media metadata | **path** | `openvision probe <path> --json` |
| `observe` | Analyze or extract raw frames, optionally memory-index | **path**, `question`, `prompt`, `mode`, `max_frames`, `start`, `end`, `raw_frames`, `memory`, `transcribe`, `force`, `provider`, `base_url`, `model`, `artifacts_dir` | `openvision observe <path> --json ...` |
| `transcribe` | Speech-to-text with segments | **path**, `from`, `to` | `openvision transcribe <path> --json ...` |
| `ask` | Targeted question with evidence | **path**, **question**, `mode`, `max_frames` | `openvision ask <path> <question> --json ...` |
| `memory_search` | Search indexed audiovisual memory | **query**, `video`, `limit` | `openvision memory search <query> --json ...` |
| `memory_ask` | Retrieved-memory Q&A verified against saved frames | **video**, **question**, `limit`, `provider`, `base_url`, `model` | `openvision memory ask <video> <question> --json ...` |
| `inspect_interval` | Re-examine a time range at higher detail (default `deep` mode) | **path**, **start**, **end**, `question`, `mode`, `max_frames`, `raw_frames`, `transcribe`, `force` | `openvision observe <path> --start <start> --end <end> --json ...` |
| `models` | Read-only discovery of local GGUF/whisper model caches | `directories` (optional array of paths overriding default roots) | `openvision models --json ...` |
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
openvision.exe probe video.mp4 --json
openvision.exe observe video.mp4 --raw-frames --no-transcribe --json
openvision.exe observe video.mp4 --raw-frames --no-transcribe --jsonl
openvision.exe observe video.mp4 --start 0:10 --end 0:20 --json
openvision.exe ask video.mp4 "When did the error first appear?" --json
openvision.exe transcribe video.mp4 --json
openvision.exe memory search "error dialog" --json
openvision.exe models --json
```

JSONL `observe` streams events in the order `start`, `probe`, `stage`,
`sampling`, `frame`, `result`, `summary`, `done`; each line is a complete JSON
object with `event`, `data`, `ts`, `schema_version`, `job_id`, and `event_id`.
Error runs emit `error` then `done` with `status: "error"`. See
`docs/migration.md` for the full contract summary.

For long-running jobs, start the localhost service and use its HTTP API:

```powershell
openvision.exe serve --host 127.0.0.1 --port 8765
# POST /v1/jobs with {"source":"video.mp4","raw_frames":true}
# GET /v1/jobs/{id}, GET /v1/jobs/{id}/events, POST /v1/jobs/{id}/cancel
```

## Validation status

- Automated: `cargo test --locked --test rust_runtime
  mcp_stdio_lists_tools_runs_probe_and_job_tools` starts `openvision mcp` over
  stdio, checks initialization and `tools/list`, runs `probe` on
  `benchmarks/fixtures/still.png`, checks a tool-error response, exercises
  `models` on a temporary model directory (and rejects an invalid `directories`
  argument), and exercises `job_status` / `job_cancel` against an in-process
  HTTP mock server.
- The other tools forward to the same CLI/HTTP paths tested by the CLI
  integration tests (mock VLM/STT servers) and the recorded local validations;
  the MCP wrapper itself was not re-run with real model servers on this host.
- `SKILL.md` is also printed by the native `openvision skill` command; the
  native MCP adapter is the only agent integration surface in this release.
