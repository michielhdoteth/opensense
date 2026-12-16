# OpenVision 2.0 Runtime Architecture

This document describes the native Rust runtime implemented in the single
`openvision` crate (`Cargo.toml` at the repository root). The legacy Python
package under `openvision/` is untouched and remains callable as a baseline.

## Goals and non-goals

- One binary (`openvision`) provides the native CLI and localhost HTTP service.
- FFmpeg/ffprobe are external media tools; the runtime shells out to them for
  probing and CPU decode. No media library is linked into the binary.
- Model inference stays behind a backend trait. The runtime ships remote/HTTP
  adapters (`openai-compatible`, `whisper.cpp`-compatible and OpenAI-style
  transcription) plus a `raw` raw-frames backend. Local HTTP servers were
  validated with real SmolVLM-500M, Parakeet and whisper.cpp runs on Windows;
  no in-process model runtime is included. See `docs/compatibility-matrix.md`.
- No paid service or cloud dependency is required. Endpoints are configured by
  the user through environment variables or CLI flags.

## Module map

```text
src/
  core/        contracts: types, errors, events, config, capability probe
  media/       ffprobe wrapper, ffmpeg decode, audio/soundtrack, contact sheet, viewer, yt-dlp download
  perception/  cheap frame features, deterministic novelty, temporal coverage
  inference/   Backend trait, resource-aware scheduler, shared preprocessing,
               keyed session pool, optional ONNX Runtime backend and
               YOLOv8-style detector (--features onnx)
  backends/    raw, openai-compatible VLM, whisper.cpp / OpenAI STT adapters
  memory/      fingerprinting, artifact cache, SQLite + FTS5 video memory
  models.rs    read-only local model cache discovery (GGUF + whisper.cpp)
  sidecar.rs   managed local llama-server / whisper-server lifecycle + serve pool
  sbom.rs      deterministic CycloneDX SBOM + license inventory generator
  diarization.rs  native speaker diarization via sherpa-onnx (--features diarize)
  grounding.rs    LocateAnything-compatible grounding worker client
  runtime/     observe, ask, transcribe, benchmark pipelines
  server/      axum localhost HTTP API
  cli/         clap command tree matching the legacy CLI contracts
```

| Module | Responsibility |
|--------|----------------|
| `core` | Shared serde types, structured `OvError` codes, JSONL event sink with schema version, `RuntimeConfig` resolution (flags > env > defaults), `doctor` capability probe. |
| `media` | `probe` via ffprobe JSON (duration, dimensions, rotation/display dimensions, VFR detection, stream presence, cost estimate); decode to PNG frames or in-memory RGB for novelty via ffmpeg; audio extraction for STT; full soundtrack save (`--keep-audio`) with codec copy and AAC fallback; contact-sheet composition (`--grid`) with a built-in bitmap timestamp font; self-contained HTML viewer generation (`--viewer`); remote HTTP(S) ingestion through an optional external `yt-dlp` binary with scheme allowlisting and a downloads cache (the runtime itself never performs network media fetches). |
| `perception` | Decode downscaled frames incrementally, compute cheap features (luma histogram, grayscale thumbnail difference), novelty scores, and select frames with coverage anchors and a bounded max-frame budget. Modes: `balanced`, `fast`, `accurate`, `transcript`. |
| `inference` | `InferenceBackend` trait (`capabilities`, `estimate_resources`, `health`, `load`, `submit`, `unload`) with capability metadata, model specs and typed inputs. `Scheduler` bounds concurrent model work using a semaphore and memory admission estimate, with cancellation tokens. |
| `backends` | `raw` returns frame evidence without a model; `openai_compatible` sends base64 data-URL images to `/chat/completions`; `whisper_server` supports whisper.cpp `/inference` and OpenAI `/v1/audio/transcriptions` (multipart). |
| `memory` | SQLite database at `$OPENVISION_HOME/runs/runs.db` using the legacy schema and FTS5 index; builds hierarchical root / 5-minute section / 30-second chunk nodes from visual observations, transcript segments and notes; `search`, `outline`, `ask`, `note`. |
| `models` | Read-only discovery of local model caches (`openvision models`): scans OpenVision, LM Studio, llama.cpp, whisper.cpp and Hugging Face locations plus `OPENVISION_MODEL_DIRS`/explicit roots, parses GGUF metadata, pairs VLM weights with `mmproj`/clip projectors in the same directory, and reports paths without copying or launching files. |
| `sidecar` | Managed local sidecar lifecycle for `local-managed` providers: selects a discovered VLM (weights + projector) or whisper model, resolves the server binary from env/PATH, allocates a free loopback port, launches `llama-server`/`whisper-server` with loopback-only arguments and captured stderr, polls `/health`, injects the transient endpoint into the run config, and kills the child on drop, shutdown, error or cancellation. Discovery/fingerprinting stays read-only for stable cache keys. |
| `sbom` | Deterministic CycloneDX 1.5 SBOM and Markdown third-party license inventory generation from `cargo metadata --locked` and `Cargo.lock` checksums; embedded in the binary via `include_str!` and exposed by `openvision sbom`. No timestamps or host data, so committed files can be drift-checked in CI. |
| `runtime` | `observe` orchestrates probe, sampling, optional VLM and overlapping STT stages, caches results by fingerprint+options+backend, emits result/summary/done. `ask_video` and `ask_memory` answer with evidence frames verified by a VLM when configured. `benchmark_fixture` measures probe and decode/select stages separately. |
| `server` | Localhost-only HTTP service (`/health`, `/v1/jobs`, `/v1/jobs/{id}`, `/v1/jobs/{id}/events`, `/v1/jobs/{id}/cancel`). Refuses non-loopback binds without a bearer token; rejects URL sources (`remote_ingestion: false`); bounded active jobs and total jobs. |
| `cli` | Legacy-compatible command names and flags; JSON/JSONL shapes; exit codes (0 success, 1 runtime error, 2 CLI usage/conflict). |

## Data flow: observe

```text
input path
  -> probe (ffprobe)
  -> sampling plan (duration, fps, mode, max_frames, --start/--end)
  -> incremental decode + cheap features -> novelty/coverage selection
  -> [VLM stage] analyze selected frames (bounded concurrency via Scheduler)
  -> [STT stage] overlapping transcription when audio + endpoint configured
  -> timeline + evidence + totals
  -> cache write + optional memory index + JSON/JSONL/human output
```

JSONL event order is `start`, `probe`, `stage`, `sampling`, `frame`...,
`result`, `summary`, `done`; errors emit `error` and `done` with
`status: "error"` and exit 1. `result` carries additive fields
`schema_version: "2.0"`, `job_id`, `timings`, `cached` while preserving legacy
field names.

## Architectural decisions

### ADR-001: Single crate with module boundaries

The PRD sketched multiple crates. The implementation uses one package with
module directories to keep the build simple and avoid cross-crate boilerplate
during this release. Boundaries are enforced by module visibility and the
`Backend` trait, not by separate compilers. Splitting later is mechanical if
needed for feature-gated binaries.

### ADR-002: External FFmpeg instead of linked media stack

Decoding and probing shell out to `ffmpeg`/`ffprobe` (overridable with global
`--ffmpeg`/`--ffprobe`). This keeps the binary small, avoids LGPL/GPL linking
questions in the crate itself, and leverages hardware decoders where FFmpeg
supports them. Cost: process spawn overhead per decode (~40-100 ms measured),
and FFmpeg must be installed by the user. The runtime reports a structured
`MEDIA_TOOL_MISSING`/`PROBE_FAILED` error when tools are absent or input is
malformed.

### ADR-003: Backend trait over in-process model runtimes

The runtime defines one async `Backend` contract for vision and transcription and
ships HTTP adapters (`openai-compatible`, `whisper_server`, `raw`). A native
in-process llama.cpp/ONNX adapter is not included; `doctor` labels the GPU as
"detected (execution not validated by doctor)" because the runtime itself does
not execute CUDA kernels. The HTTP adapters were validated against a real local
`llama-server` serving SmolVLM-500M-Instruct-Q8_0 (with CUDA offload), a real
`whisper-server.exe` b5907 serving `ggml-base.en-q5_1.bin` on CPU, and a
local HTTP harness serving Parakeet TDT 0.6B v3 INT8; see
`docs/compatibility-matrix.md`. This lets users plug any compatible local
server (llama.cpp server, vLLM, whisper.cpp server, faster-whisper server). No
backend is invoked unless configured.

### ADR-004: Bounded scheduling and memory admission

Frame analysis and transcription run under an async `Scheduler` with a
semaphore limiting concurrency and a configurable memory budget. Admission is
estimated from frame count and pixel dimensions; waiting tasks are cancellable.
The scheduler is in-process and does not control external model server
scheduling, so admission is advisory for HTTP backends. Overlapping STT and
VLM stages is supported by running both futures concurrently.

### ADR-005: Deterministic perception policy

Novelty selection is deterministic (luma histogram distance, blockwise
mean-absolute-difference, dHash Hamming distance, and a coarse grid-based
motion direction estimate), combined with temporal coverage anchors so gaps
never exceed the policy's maximum interval. Strong localised changes (brief
UI flashes/error popups), large histogram shifts, and motion direction
reversals bypass the minimum interval and are logged with `brief_event` /
`motion_reversal` selection reasons; frame decisions include the reasons each
frame was selected or dropped. No learned policy or scene-cut detector is in
this release, and the motion estimate is a lightweight direction proxy rather than
dense optical flow. Transcript detail mode bypasses visual selection and sets
raw frames + STT.

### ADR-006: Legacy-compatible memory, additive schema

`memory/store.rs` preserves the legacy SQLite tables and FTS5 index so a
database written by the Python CLI can be read and extended. New information
is additive (`schema_version`, `job_id`, `timings`, `cached`, JSONL envelope
fields). Migration is forward-only in the sense that legacy Python ignores
unknown JSON fields; no destructive schema rewrite is performed.

### ADR-007: Localhost service with explicit security defaults

The server binds to loopback by default, refuses non-loopback bind without a
bearer token, rejects URL sources (no remote ingestion), caps active and total
jobs, supports cancellation, and exposes job events via polling/wait. There is
no authentication layer when bound to loopback (documented); no remote
multi-tenant deployment is claimed.

### ADR-009: Stdio MCP adapter over the public interfaces

`src/mcp.rs` implements `openvision mcp` as a newline-delimited JSON-RPC 2.0
server (MCP protocol `2024-11-05`) on stdio. `probe`, `observe`, `transcribe`,
`ask`, memory search/ask, `inspect_interval` and `models` spawn the same
executable's CLI with `--json` and return its output as text content;
`job_status` and `job_cancel` call the localhost service HTTP API. The adapter has no access to
internal runtime state and does not add dependencies to the core. Stdout is
reserved for protocol messages. Tool failures are returned as `isError: true`
content, and malformed requests/unknown methods use JSON-RPC errors.
Configuration and examples are in `docs/agent-quickstart.md`.

### ADR-008: Tests use mock providers and synthetic fixtures

All integration tests run against in-process axum mock VLM/STT servers and
locally generated FFmpeg lavfi fixtures produced by the Rust generator
(`cargo run --example generate_fixtures`) plus the pre-generated committed
`spoken_slides.mp4` speech fixture, so CI is deterministic and offline. Real-model
validation is kept separate as reproducible local runs
(`benchmarks/tools/benchmark_legacy.py`, `benchmarks/reports/legacy-baseline.json`)
so automated tests do not require model downloads or GPU availability.

### ADR-010: Read-only model cache discovery before managed execution

`src/models.rs` discovers existing local model files in place rather than
downloading or copying weights. It parses only the GGUF metadata with bounded
entry/string/array limits, skips tokenizer arrays without loading the model,
and pairs each non-projector GGUF in a directory with a `mmproj`/clip
projector in the same directory when present. Paths and detected metadata
(for example size, architecture, quantization, context length and license) are
reported as JSON by `openvision models` (and used in-process by
`src/sidecar.rs` for model selection); no model is modified and discovery
itself launches nothing. Managed execution layers on top of this registry
while keeping the existing HTTP adapters unchanged.

### ADR-011: Managed loopback sidecars reuse the HTTP adapters

`src/sidecar.rs` implements `local-managed` VLM/STT execution without adding
in-process model runtimes. Before a run resolves its backend, the runtime
selects a discovered model, starts `llama-server` or `whisper-server` bound to
`127.0.0.1` on an ephemeral port, waits for `GET /health`, and writes the
loopback URL into the run's `RuntimeConfig` so the existing OpenAI-compatible
and whisper.cpp adapters are reused unchanged. Child stderr is captured to a
temporary log for startup diagnostics; children are owned by RAII handles with
`kill_on_drop` plus explicit shutdown on drop, error and cancellation, so no
background server survives a run. The ephemeral endpoint is excluded from
cache keys and replaced by the selected model id/path; `ask_memory`, `observe`
and `transcribe` start sidecars at most once per run (guarded by a config flag
so nested calls such as `ask_video -> observe` do not double-start). Failures
(missing model, missing projector, missing binary, early exit, readiness
timeout) are structured `BACKEND_UNAVAILABLE`/`BACKEND_TIMEOUT` errors with no
silent fallback to remote endpoints. Persistent model residency and
in-process runtimes remain out of scope.

### ADR-012: Deterministic embedded SBOM and license inventory

`src/sbom.rs` and `examples/generate_sbom.rs` generate `docs/sbom.cdx.json`
(CycloneDX 1.5) and `docs/third-party-licenses.md` from `cargo metadata
--locked` plus `Cargo.lock` SHA-256 checksums. The serial number is derived
from the sorted component list and no timestamp or host-specific data is
emitted, so regenerating on another machine produces identical files and
`generate_sbom --check` can fail CI on drift. The generated files are embedded
with `include_str!` for `openvision sbom --json/--licenses` and copied into
native release archives; the release-assets job also attaches them on tagged
releases. External tools (FFmpeg, llama.cpp/whisper.cpp servers) and model
weights are not redistributed and therefore intentionally excluded from the
inventory.

### ADR-013: Server-scoped managed sidecar pool

`openvision serve` keeps a `ManagedSidecarPool` in the axum application state
instead of starting and stopping `local-managed` children for every job. The
pool is keyed by modality, selected model id/path, projector, device and CPU
thread count; a job that matches a healthy child reuses its loopback endpoint,
while a job that selects a different model for the same modality shuts the old
child down and starts the new one. A child that exited is detected with
`try_wait` and restarted on demand. On graceful shutdown (Ctrl-C, SIGTERM, or
CTRL_BREAK on Windows) the server cancels active jobs, waits up to 10 seconds
for them to release resources, then kills every pooled child. `--no-reuse-managed`
disables the pool and restores per-job startup. The pool is per server process:
it is not a cross-process daemon, and a hard-killed server can orphan children,
which is documented rather than hidden.
