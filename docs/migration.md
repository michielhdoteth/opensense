# Migration Guide: Python CLI to OpenVision 2.0 Rust Runtime

## Status of the Rust runtime

The Rust runtime is the `openvision` CLI. The legacy Python implementation
has been removed as of 2.0.0; this guide records how the old Python command
surface maps onto the native binary. The SQLite/FTS5 memory database format is
shared, and no data migration is destructive.

## Building and running the native binary

```powershell
# Rust toolchain (stable) and FFmpeg/ffprobe must be on PATH.
cargo build --release --locked
.\target\release\openvision.exe --help
.\target\release\openvision.exe doctor --json
```

The binary needs `ffmpeg`/`ffprobe` at runtime; override with global
`--ffmpeg`/`--ffprobe`. `OPENVISION_HOME` selects the state directory (default
`~/.openvision`); cache artifacts live under `<home>/cache` and the memory
database at `<home>/runs/runs.db`, matching the legacy layout.

### Local speech via whisper.cpp (validated)

```powershell
# whisper.cpp release b5907: whisper-server.exe + ggml-base.en-q5_1.bin
.\whisper-server.exe -m ggml-base.en-q5_1.bin --host 127.0.0.1 --port 8082 -t 4
$env:OPENVISION_STT_URL = "http://127.0.0.1:8082"
$env:OPENVISION_STT_MODEL = "ggml-base.en-q5_1.bin"
.\target\release\openvision.exe transcribe your_video.mp4 --json
```

A base URL without `/v1` targets whisper.cpp `POST /inference`; a base URL
ending in `/v1` targets OpenAI-style `POST /v1/audio/transcriptions`
(mock-tested only; whisper.cpp `whisper-server` b5907 returns 404 on that
route).

### Managed local sidecars (`local-managed`)

Instead of starting a server by hand, point OpenVision at already-downloaded
models and let it manage a loopback server for the duration of one command:

```powershell
$env:OPENVISION_LLAMA_SERVER = "C:\tools\llama.cpp\bin\llama-server.exe"
$env:OPENVISION_WHISPER_SERVER = "C:\tools\whisper.cpp\whisper-server.exe"
.\target\release\openvision.exe observe your_video.mp4 `
  --provider local-managed --stt-provider local-managed `
  --model-dir C:\path\to\models --json
```

- Models are found by the same read-only discovery as `openvision models`
  (explicit `--model-dir`/positional dirs override default cache roots, which
  also read `OPENVISION_MODEL_DIRS`). No model is downloaded, copied or edited.
- `--model` (VLM) / `transcribe --model` (STT) select a discovered model id,
  name, file name or path; otherwise the first discovered VLM (with paired
  `mmproj`/projector) or whisper model is used. Missing models return
  `BACKEND_UNAVAILABLE` with the available ids; missing binaries return
  `BACKEND_UNAVAILABLE` naming `OPENVISION_LLAMA_SERVER` /
  `OPENVISION_WHISPER_SERVER` and PATH.
- The servers bind only to `127.0.0.1` on ephemeral ports and are killed when
  the run finishes, fails or is cancelled. Child stderr goes to a temporary log
  whose tail is included in startup errors and which is removed at exit.
  `OPENVISION_SIDECAR_STARTUP_TIMEOUT_MS` overrides the 120 s readiness
  timeout. There is no silent fallback to a remote endpoint.
- For managed runs, the loopback URL is used only transiently; cache keys
  identify the selected model id/path instead of the ephemeral port.

### CI and release artifacts

`.github/workflows/test.yml` runs the native test suite and release-binary
smoke checks on `ubuntu-latest` (linux-x64), `windows-latest` (windows-x64)
and `macos-latest` (macos-arm64). `.github/workflows/release.yml` additionally
packages `openvision-<version>-<target>.tar.gz` (Linux/macOS) or `.zip`
(Windows) containing the binary, `README.md`, `LICENSE` and `SHA256SUMS.txt`,
and attaches them to the GitHub release for `v*` tags. Locally, only the
Windows x86_64 steps were executed before CI; GitHub Actions run `49680668711`
(push commit `610b1b6`) then completed with success for all six `test.yml`
jobs: the Rust jobs on Ubuntu, Windows and macOS and the legacy Python jobs on
Ubuntu, Windows and macOS. Release workflow run `49683486720` (workflow
dispatch, commit `8009d68`) also completed with success: all three native
packaging jobs, the gitleaks check and the Python wheel/sdist build passed, and
the three per-target archives plus checksums were downloaded and verified
locally. Tag-gated `release-assets` and `publish` jobs were skipped; see
`docs/compatibility-matrix.md`.

## Command mapping

| Legacy Python | Native Rust | Notes |
|---------------|-------------|-------|
| `openvision probe <video> --json` | `openvision probe <video> --json` | Same core fields; JSONL emits `probe` + `done {"type":"probe"}` |
| `openvision observe <video> ...` | `openvision observe <video> ...` | Legacy flags and aliases accepted; result has additive `schema_version`, `job_id`, `timings`, `cached`. Still images emit legacy `ImageResult` JSON and JSONL (`start`, `probe`, `stage`, `result`, `done`) |
| `openvision ask <video> <question>` | `openvision ask <video> <question>` | Video result uses legacy `AskResult` (`answer`, `evidence` items with `timestamp`/`time_seconds`/`answer`/`confidence`, `confidence`, `tokens`). Still images use the same legacy `ImageResult` path as `observe`; `--tier decision`/`--decision` reuses the configured chat backend with a typed JSON instruction (noul/choice/score) instead of the legacy specialized decision providers |
| `openvision transcribe <video>` | `openvision transcribe <video>` | Requires an STT endpoint (`OPENVISION_STT_URL`) or `--provider local-managed`; legacy JSON shape preserved |
| `openvision diarize` (inside observe) | `openvision diarize <media> [--json]` (new standalone command) and `observe --diarize` | Native speaker diarization via sherpa-onnx (`--features diarize`); observe labels transcript segments by maximum time overlap |
| `observe --dnn-model PATH` | `observe ... --dnn-model PATH` | Native in-process YOLOv8-style ONNX detection (`--features onnx`) writes `detections.json`; the legacy FFmpeg `dnn_detect` stderr path is no longer needed |
| `openvision memory ...` | `openvision memory ...` | Same SQLite/FTS5 database; can open legacy databases |
| `openvision status --json` | `openvision status --json` | |
| `openvision observations list/view` | `openvision observations list/view` | Basic compatibility |
| `openvision serve` / HTTP API | `openvision serve` (new route set) | Localhost job API; see below. Managed-provider sidecars are kept warm across jobs until shutdown (`--no-reuse-managed` disables). Legacy `openvision.api` Python module remains |
| Agent skill / MCP | `openvision mcp` (new) | Stdio MCP adapter over the public CLI and localhost job API; see `docs/agent-quickstart.md`. Legacy `SKILL.md` and `openvision skill` remain available |
| Local model cache inspection | `openvision models [DIR...] [--root DIR] [--json]` (new) | Read-only discovery of GGUF/whisper models already on disk in OpenVision, LM Studio, llama.cpp, whisper.cpp and Hugging Face caches (plus `OPENVISION_MODEL_DIRS`). Reports paths/metadata only; does not download, copy or modify models |
| SBOM / license inventory | `openvision sbom [--json] [--licenses]` (new) | Embedded CycloneDX 1.5 SBOM and Markdown third-party license inventory generated deterministically from `cargo metadata --locked` + `Cargo.lock`; `cargo run --locked --example generate_sbom -- --check` verifies committed files |
| Managed local model run | `--provider local-managed` (VLM), `--stt-provider local-managed` or `transcribe --provider local-managed` | Launches a loopback `llama-server`/`whisper-server` from a discovered model for the run and shuts it down on exit; existing HTTP providers and explicit endpoints are unchanged |
| Observe side outputs | `observe ... --grid [--grid-size N] --keep-audio --report` | Native Rust equivalents of the legacy contact sheet, soundtrack copy and keep/drop report, written into the run artifacts directory and reported in `stages` |
| `openvision segment` | `openvision segment <image-or-video> --point X,Y [--negative-point X,Y] [--start/--end] [--max-frames N] [--json]` | Point-prompted segmentation through the native MobileSAM ONNX pipeline (`--features onnx`), including sampled video frames with per-frame mask artifacts; text-prompted segmentation uses native SAM 3 ONNX graphs (`OPENVISION_SAM3_MODELS_DIR`) |
| `openvision track` | `openvision track <video> --point X,Y [--max-frames N] [--json]` | SAM mask segmentation per sampled frame plus IoU track association (native, `--features onnx`); text-prompted tracking still uses legacy Python |
| `openvision ground` | `openvision ground <image-or-video> <query> [--base-url URL] [--model NAME] [--json]` | Native LocateAnything-compatible worker client (HTTP, no Python); video inputs sample frames through the Rust pipeline. Text-prompted SAM 3 segmentation is still legacy |
| `openvision skill` | `openvision skill` | Prints the same `SKILL.md` guide embedded in the native binary |
| `openvision install` | `openvision install [SIZE] [--list] [--json]` | Native installer for the whisper.cpp model cache under `$OPENVISION_HOME/models` (`OPENVISION_MODELS_DIR` or `--model-dir` override): lists presets/install state and streams `ggml-*.bin` files with a size cap and atomic rename. It does not replace the Python faster-whisper/Parakeet catalog |
| Remote URLs / yt-dlp / cookies | URL input on `probe`/`observe`/`ask`/`transcribe` | Native CLI validates http/https against the configured scheme allowlist, downloads through the external `yt-dlp` binary (`OPENVISION_YTDLP` or PATH; optional `--cookies`/`--cookies-from-browser` on observe, `OPENVISION_COOKIES`/`OPENVISION_COOKIES_FROM_BROWSER` env) into `$OPENVISION_HOME/downloads`, then processes the local file. The localhost server still rejects URL sources; no Python is invoked by the runtime |

## Output contract compatibility

- JSON object fields emitted by the legacy CLI for probe, observe, ask,
  transcribe and memory are preserved; 2.0 adds `schema_version: "2.0"` and
  runtime metadata (`job_id`, `timings`, `cached`). Consumers that ignore
  unknown fields need no changes.
- JSONL stream order for `observe` is `start`, `probe`, `stage`, `sampling`,
  `frame`, `result`, `summary`, `done`; each line has `event`, `data`, `ts`,
  `schema_version`, `job_id`, `event_id`. Error runs emit `error` then `done`
  with `status: "error"`.
- Exit codes: `0` success, `1` runtime error (with structured JSON
  `{error, message, suggested_retry}` when `--json`/`--jsonl` is set), `2`
  conflicting flags such as `--json` together with `--jsonl`.
- `transcribe --json` returns `language: "unknown"` when the backend does not
  report one, and `confidence: null` when unavailable, matching legacy shape.

## Configuration

| Variable | Purpose |
|----------|---------|
| `OPENVISION_HOME` | State directory (cache, runs DB, observations) |
| `OPENVISION_VLM_BASE_URL` | OpenAI-compatible base URL for vision analysis (e.g. local llama.cpp server) |
| `OPENVISION_VLM_MODEL` | Model name sent to the VLM endpoint |
| `OPENVISION_VLM_API_KEY` | Optional bearer token for the VLM endpoint |
| `OPENVISION_STT_URL` | whisper.cpp-compatible server root or OpenAI-style `.../v1` base URL |
| `OPENVISION_STT_PROVIDER` | STT provider: `auto` (default) or `local-managed` |
| `OPENVISION_STT_MODEL` | Optional model name or managed whisper model selector |
| `OPENVISION_MODEL_DIRS` | Extra model directories for `openvision models` and `local-managed` discovery (OS path-list separator) |
| `OPENVISION_LLAMA_SERVER` | Path to `llama-server` binary for `local-managed` VLM (falls back to PATH) |
| `OPENVISION_WHISPER_SERVER` | Path to `whisper-server` binary for `local-managed` STT (falls back to PATH) |
| `OPENVISION_SIDECAR_STARTUP_TIMEOUT_MS` | Optional readiness timeout for managed sidecars (default 120000, minimum 1000) |

CLI flags `--provider`, `--stt-provider`, `--base-url`, `--model` and global
`--model-dir` override environment values.

## Rollback

Keep invoking the Python CLI (`python -m openvision ...` or the installed
`openvision` console script from the legacy environment) for any unsupported
command or for real local model workflows validated only on Python. The native
runtime does not delete or rewrite legacy tables or caches, so switching back
is safe. The server job API is a new route surface; it does not modify the
legacy Python API.

## Known migration gaps

- No in-process model runtime or persistent model daemon is included.
  `openvision models` discovers existing local GGUF/whisper model caches
  read-only, and `local-managed` launches per-run loopback `llama-server` /
  `whisper-server` children, but inference still goes through the HTTP
  adapters and requires those binaries. The adapters were validated with a
  local SmolVLM-500M-Instruct `llama-server` (OpenAI-compatible VLM),
  `whisper-server.exe` b5907 with `ggml-base.en-q5_1.bin`, and a local
  Parakeet TDT 0.6B v3 HTTP harness (whisper.cpp `/inference` shape); other
  servers/models are untested. Use a compatible local HTTP server or stay on
  the legacy Python path.
- No native `segment`, `track`, `ground` or `install`.
- Python bindings (`ov-python`) are not implemented. The stdio MCP adapter
  (`openvision mcp`) is implemented and covered by a stdio integration test;
  see `docs/agent-quickstart.md` for tools and configuration.
- See `docs/compatibility-matrix.md` for the complete verified/unverified list.
