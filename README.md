# Open Vision

![Open Vision - local vision for AI agents](.github/banner.png)

Open Vision is a local-first video and image analysis CLI for AI agents. Give it a video file, URL, or still image to extract frames, transcribe audio, and return timestamped evidence as JSON, JSONL, and files. Vision-capable agents can inspect the frames directly; other agents can use results from a configured vision model. Transcripts are persisted to a local SQLite index and become searchable for their video.

The flow is simple: **video or URL → Open Vision → visual and audio evidence → JSON, JSONL, and files → agent.** The CLI works with any agent that can run a command and consume its output. No framework-specific SDK is required.

Open Vision is local-first. Local video, local models, and the local SQLite index stay on your machine. Nothing is uploaded unless you use a remote source such as a video URL or configure a hosted model provider. Local providers need no API key or cloud account.

```
openvision observe video.mp4
openvision observe screenshot.png
openvision ask video.mp4 "what color is the car?"
openvision ask screenshot.png "what text is on this form?"
openvision transcribe video.mp4
openvision ask video.mp4 "is there a person?" --decision noul
```

## For Agents

Choose the handoff that matches your agent. Vision-capable agents can inspect the original frame images; text-only agents can use observations from a configured local or hosted VLM.

### Vision-capable agents

```bash
openvision observe video.mp4 --raw-frames --transcribe --json
```

This skips local VLM analysis and returns frame paths with the audio timeline, so your agent can do the visual reasoning. Use `--jsonl` for incremental events in streaming pipelines:

```bash
openvision observe video.mp4 --raw-frames --transcribe --jsonl
```

### Text-only agents

```bash
openvision observe video.mp4 --json
```

Open Vision analyzes the sampled frames with a configured vision model and returns structured observations and time-grounded evidence. Machine-readable output can be saved, passed to another tool, or consumed directly by the agent.

### Video memory for agents

Open Vision can turn separate observations into a persistent, searchable timeline. Successful `observe` runs index available evidence in a local SQLite database. `transcribe` runs are also persisted and merged into the same index, so speech becomes searchable alongside visual evidence. Agents can search across videos, inspect a video's time hierarchy, or ask a question about one source and have retrieved intervals checked against stored evidence frames.

This gives agents a way to return to specific moments across long recordings and multiple videos, instead of relying on a single summary or reprocessing the source from scratch. Speech, visual notes, speakers, and frame or mask references remain distinct and time-grounded. Speaker labels are associated with nearby visual events by time; they do not identify a visible person.

```bash
openvision memory sources
openvision memory search "when does the speaker demonstrate the setup?"
openvision memory ask lecture.mp4 "What happens during the setup demonstration?"
```

The index uses SQLite full-text search, not embeddings. `memory ask` uses the configured VLM to verify retrieved intervals against stored evidence frames.

## Install

```bash
pip install -e .
```

That's it. yt-dlp is included for YouTube URLs. Speech-model weights are installed separately. No GPU required (but it helps with vision and diarization).

**Optional extras:**

```bash
uv sync --extra diarize     # Local pyannote Community-1 + CUDA PyTorch (Windows/Linux)
uv sync --extra segment     # Ultralytics segmentation support
```

Transcription uses a locally installed Parakeet or Whisper model. Install Parakeet with `openvision install parakeet`. Optional pyannote Community-1 diarization requires the `diarize` extra, Hugging Face access approval, and `hf auth login`. Use `--no-transcribe` or `--no-diarize` to skip those stages. Segmentation is on demand with `--segment` (or follows the selected processing profile); SAM 3 requires its package and gated weights. The CLI reports unavailable stages instead of pretending they ran.

## 30-Second Start

```bash
# Check that everything works
openvision status

# Analyze a video
openvision observe video.mp4

# Ask a specific question
openvision ask video.mp4 "is there a dog in this video?"

# Typed decision (cheaper, returns probability)
openvision ask video.mp4 "is there a dog?" --decision noul --provider clef

# Transcribe with speaker labels
openvision transcribe video.mp4 --diarize

# Works with YouTube too
openvision observe "https://youtube.com/watch?v=..."
```

## What It Does

**Observe:** Extracts keyframes from video or analyzes a still image, runs a vision model, and builds a cross-modal timeline (visual + audio). Returns a structured summary. Use `observe --read-text` to ask the VLM to quote clearly legible text.

**Ask:** Targeted question about video or image content. "What color is the car?" returns a direct answer with evidence frames. Use `--decision noul|choice|score` for typed answers (probabilities instead of prose) — cheaper and faster for classification. Decision models include Luna (OpenAI/OpenRouter), Clef, Clef Flash, Clef Omni, Jev (OpenRouter), and Jev via OpenCode Zen (text-only, free). Select with `--provider clef`, `--provider jev`, `--provider zen`, or `--provider luna-decisions`.

**Transcribe:** Speech-to-text using Parakeet (default, fast, runs on CPU) or Whisper. Supports speaker diarization. Every run is persisted to the local SQLite index and becomes searchable for its video.

**Segment:** Text-prompt object segmentation. "person" returns masked regions with bounding boxes.

**Video memory:** Successful video `observe` runs automatically index their available evidence into the local SQLite database and report the indexing result in `stages.memory`. `--memory` requests denser long-video coverage (about one visual sample per 30 seconds, capped at 300 frames), transcription/diarization, and sampled segmentation. The database keeps a whole-video root, five-minute sections, and thirty-second evidence windows.

**Track:** Frame-by-frame object tracking across a video.

**Probe:** Video metadata: duration, resolution, FPS, codec, estimated processing cost.

## Features

### Long-video memory details

```bash
# Run a higher-coverage analysis. Its transcript and visual evidence join the
# same local index used by every other successful observe run.
openvision observe lecture.mp4 --memory

# Discover indexed videos, inspect the hierarchy, search across all sources,
# or ask about one source video.
openvision memory status
openvision memory sources
openvision memory outline --video lecture.mp4
openvision memory search "when does the speaker demonstrate the setup?"
openvision memory search "red dial" --video lecture.mp4
openvision memory ask lecture.mp4 "What happens during the setup demonstration?"
```

`observe` saves run artifacts and indexes the evidence it produced in `~/.openvision/runs/runs.db` (or the configured cache directory). `--save-observations` is separate: it writes a human-readable Markdown note under `~/.openvision/observations/videos/`; it is not required for database search. `memory search` works across all indexed sources; add `--video` to filter. `memory sources` lists what is available, and `memory outline` shows its time hierarchy. `memory ask VIDEO QUESTION` retrieves matching intervals and asks the configured VLM to verify them against stored evidence frames; it needs a reachable VLM. Retrieval uses SQLite full-text search, not embeddings.

Raw-frame mode is an agent handoff: its transcript can be indexed, but its images have no searchable visual descriptions until a vision-capable agent analyzes them. Use normal `observe` (or `observe --memory`) when you want visual evidence indexed for later retrieval. Re-running an unchanged observation uses its cache and refreshes its memory index; `--force` recomputes it.

| Feature | Command |
|---------|---------|
| Visual analysis | `observe video.mp4` or `observe image.png` |
| Targeted Q&A | `ask video.mp4 "question"` or `ask image.png "question"` |
| Typed decisions (noul/choice/score) | `ask video.mp4 "question" --decision noul --provider clef` |
| Read visible text with the VLM | `observe video.mp4 --read-text` |
| Speech-to-text (persisted) | `transcribe video.mp4` |
| Speaker labels | `transcribe video.mp4 --diarize` |
| Automatic memory indexing | `observe video.mp4` |
| Higher-coverage long-video memory | `observe video.mp4 --memory` |
| Browse indexed videos | `memory sources` |
| Memory retrieval | `memory search "query"` / `memory ask video.mp4 "question"` |
| Object segmentation | `segment video.mp4 "prompt"` |
| Object tracking | `track video.mp4 "prompt"` |
| YouTube support | `observe "https://..."` |
| Time windowing | `observe video.mp4 --start 1:30 --end 2:00` |
| Contact sheets | `observe video.mp4 --grid` |
| HTML viewer | `observe video.mp4 --viewer` |
| Frame selection report | `observe video.mp4 --report` |
| Keep audio | `observe video.mp4 --keep-audio` |
| Cookie auth | `observe "url" --cookies-from-browser chrome` |
| Inline DNN inference | `observe video.mp4 --dnn-model yolov8n.onnx` |
| Streaming JSONL | `observe video.mp4 --jsonl` |
## Agent integration

The CLI is the stable, framework-independent agent interface. Any agent that can invoke a command and read standard output can integrate through JSON for one-shot calls or JSONL for incremental events:

```bash
openvision observe video.mp4 --json
openvision memory search "the presenter changes the setting" --json
```

The automated tests exercise both machine-output protocols and check that JSONL output contains only parseable events. This validates the integration contract without tying Open Vision to a particular agent framework.

## Backends

Open Vision auto-detects what's running. No config needed.

**Vision models:** LM Studio, llama.cpp, Gemini (video-capable), OpenAI, Groq, Together AI, vLLM. Auto-detects what's running — no port or URL configuration needed. For a non-standard port, set `models.vlm.<provider>.base_url` once in `~/.openvision/config.yaml`.

**Decision models:** Luna (OpenAI/OpenRouter), Clef, Clef Flash, Clef Omni, Jev (OpenRouter), Jev via OpenCode Zen (text-only, free). Typed answers (noul/choice/score) return probabilities instead of prose — cheaper and faster for classification. Use `--provider clef`, `--provider jev`, `--provider zen`, or `--provider luna-decisions`. Zen is text-only (frames rejected with `DECISION_TEXT_ONLY`).

**Speech-to-text:** Parakeet TDT 0.6B v3 (default, INT8, ~640MB, CPU), Whisper (optional). Every transcript is persisted to the local SQLite index and becomes searchable.

**Hardware:** Works on CPU. GPU (CUDA) is faster for VLM inference. Parakeet runs efficiently on CPU. Text-only models are detected before inference and fail fast with an actionable message.

## Configuration

Defaults work out of the box. Customize via `~/.openvision/config.yaml` or environment variables:

```bash
export OPENVISION_CONFIG=my_config.yaml
export OPENVISION_HOME=/path/to/data
export OPENVISION_VLM_BASE_URL=http://127.0.0.1:9999/v1
export OPENVISION_VLM_MODEL=google/gemma-4-e2b
```

Three processing modes:

| Mode | Best for |
|------|----------|
| `fast` | Quick inspection, low resource usage |
| `balanced` (default) | Most workflows |
| `detailed` | High-value clips, maximum detail |

All data lives in `~/.openvision` (override with `OPENVISION_HOME`).

## Rust runtime (2.0 beta)

The native Rust runtime is an additive beta on branch `feat/openvision-rust-runtime`. It builds as one binary (`openvision`) from a single crate at the repository root, preserves legacy command names, flags, JSON field names, JSONL event semantics and exit codes for the ported commands, and leaves the Python CLI untouched and callable. It requires `ffmpeg` and `ffprobe` on PATH and does not require Python.

```powershell
# Build (Rust stable; Windows x86_64 was the platform validated locally for the beta report,
# and the CI test workflow also passed the Rust test/smoke jobs on Linux x86_64 and macOS ARM64)
cargo build --release --locked

# Capability check
.\target\release\openvision.exe doctor --json

# Probe and observe a local video with raw frame evidence (no model server required)
.\target\release\openvision.exe probe your_video.mp4 --json
.\target\release\openvision.exe observe your_video.mp4 --raw-frames --no-transcribe --json
.\target\release\openvision.exe observe your_video.mp4 --raw-frames --no-transcribe --jsonl

# Discover already-downloaded GGUF/whisper models in OpenVision, LM Studio, llama.cpp
# and whisper.cpp caches without downloading, copying or launching anything
.\target\release\openvision.exe models --json
.\target\release\openvision.exe models --root C:\path\to\models

# Managed local sidecars: reuse discovered models and launch llama-server /
# whisper-server on loopback for this run only (no download or copy; children exit with the command)
$env:OPENVISION_LLAMA_SERVER = "C:\path\to\llama-server.exe"
$env:OPENVISION_WHISPER_SERVER = "C:\path\to\whisper-server.exe"
.\target\release\openvision.exe observe your_video.mp4 --provider local-managed --stt-provider local-managed --model-dir C:\path\to\models --json

# With an OpenAI-compatible local VLM server (for example llama.cpp server)
$env:OPENVISION_VLM_BASE_URL = "http://127.0.0.1:8080/v1"
$env:OPENVISION_VLM_MODEL = "your-local-model"
.\target\release\openvision.exe observe your_video.mp4 --json --memory

# With a real whisper.cpp server (validated: whisper-server b5907 + ggml-base.en-q5_1.bin)
# whisper-server.exe -m ggml-base.en-q5_1.bin --host 127.0.0.1 --port 8082 -t 4
$env:OPENVISION_STT_URL = "http://127.0.0.1:8082"
$env:OPENVISION_STT_MODEL = "ggml-base.en-q5_1.bin"
.\target\release\openvision.exe transcribe your_video.mp4 --json

# OpenAI-style speech servers use a /v1 base URL (mock-tested only so far)
$env:OPENVISION_STT_URL = "http://127.0.0.1:8081/v1"

# Localhost service, stdio MCP agent adapter, and offline benchmark
.\target\release\openvision.exe serve --host 127.0.0.1 --port 8765
.\target\release\openvision.exe mcp
.\target\release\openvision.exe benchmark --scenario screen-recording --repeats 5 --json --output benchmarks\reports

# SBOM and third-party license inventory (embedded in the binary and committed under docs/)
.\target\release\openvision.exe sbom --json
.\target\release\openvision.exe sbom --licenses

# Optional Python adapter (additive; legacy openvision.api remains unchanged).
# Finds the native binary via OPENVISION_BIN, PATH, or target/{release,debug}.
.\.venv\Scripts\python.exe -c "from openvision import native; print(native.observe('video.mp4', provider='local-managed')['summary'])"

# Tests (75 total: 61 unit + 14 integration using local mock servers and synthetic fixtures)
cargo test --locked
```

Sample (abridged) `observe --raw-frames --no-transcribe --json` result fields on the 20 s synthetic fixture `benchmarks/fixtures/screen_recording.mp4`; the timing values shown are the benchmark medians below:

```json
{
  "duration_seconds": 20.0,
  "timeline": ["..."],
  "raw_frames": ["..."],
  "sampling": {
    "frames": 5,
    "duration_seconds": 20.0,
    "sampled_start_seconds": 0.0,
    "sampled_end_seconds": 19.5,
    "coverage_percent": 97.5,
    "frames_decoded": 40,
    "frames_dropped": 35,
    "max_gap_seconds": 10.0
  },
  "schema_version": "2.0",
  "job_id": "...",
  "timings": { "probe_ms": 50.1, "decode_select_ms": 452.3, "inference_ms": 0.0, "total_ms": 504.0 },
  "cached": false
}
```

Measured on Windows x86_64 (FFmpeg 9.0.1 CPU decode, no VLM/STT calls), release build, 5 repeats, `balanced` mode: median total time was 504.0 ms for the 20 s screen-recording fixture (probe 50.1 ms + decode/select 452.3 ms), selecting 5 frames from 40 observed with 97.5% coverage. Full tables, methodology and caveats are in `docs/benchmark-methodology.md` and `benchmarks/reports/`.

Hardware support is deliberately narrow in the beta: Windows x86_64 with CPU FFmpeg decode was built and validated locally; the CI test workflow passed the Rust test/smoke jobs on Ubuntu (linux-x64), Windows (windows-x64) and macOS (macos-arm64), but no real-model validation was run on Linux or macOS and GPU media decoding was not validated. Still-image `observe`/`ask` runs emit the legacy `ImageResult` shape (`description`, `objects`, `text_detected`, `confidence`, `tokens`, `stages`). Vision and speech run through HTTP-compatible backends validated by automated tests against in-process mock servers and by recorded local runs against a real SmolVLM-500M-Instruct `llama-server` (CUDA offload on RTX 4050), a real Parakeet TDT 0.6B v3 local HTTP STT harness, and a real whisper.cpp `whisper-server.exe` b5907 + `ggml-base.en-q5_1.bin` CPU server. On the synthetic `spoken_slides.mp4` fixture the native full `observe` run selected all 3 critical events (3/3 recall) and transcribed with WER 0.0. On the synthetic `ocr_card.png` fixture (`ERROR 503` / `SERVER DOWN`) the same 500M model failed the OCR and answer gates for both native and legacy CLIs (it answered "Server down." without the status code); stronger VLMs are untested. See `docs/benchmark-methodology.md`, `benchmarks/reports/legacy-baseline.json`, and `benchmarks/reports/real/whisper-server-validation.json`. Local model cache discovery (`openvision models`) reads GGUF metadata and pairs `mmproj` projectors for models already present in OpenVision, LM Studio, llama.cpp, whisper.cpp, Hugging Face and `OPENVISION_MODEL_DIRS` locations; it only reports paths and metadata (no download, copy or delete). The `local-managed` VLM/STT provider uses that discovery to launch a loopback `llama-server` or `whisper-server` child process for the run (binary from PATH or `OPENVISION_LLAMA_SERVER`/`OPENVISION_WHISPER_SERVER`, model selected by `--model` or first discovered, killed on exit/cancel). There is no in-process model runtime, persistent model daemon or model downloader, and no real-model validation on other platforms. `segment`, `track`, `ground`, remote URL ingestion and Python bindings are not ported to Rust; use the Python CLI for those. `openvision mcp` is a stdio MCP adapter exposing probe, observe, transcribe, ask, memory, interval-inspection, and localhost job status/cancellation tools; see `docs/agent-quickstart.md`. See `docs/compatibility-matrix.md`, `docs/beta-readiness.md` (PRD beta checklist and deferred scope), `docs/migration.md`, and `docs/architecture/overview.md`.

`cargo install --path .` works for local installation once FFmpeg is present. Release CI packages `openvision-<version>-<target>` archives (binary, README, LICENSE, `SHA256SUMS.txt`) for linux-x64, windows-x64 and macos-arm64; workflow-dispatch run `49683486720` built and uploaded all three archives and their checksums were verified locally (tag-gated public release publishing was not triggered). See `docs/compatibility-matrix.md` and `docs/beta-readiness.md`.

## Contributing

```bash
git clone https://github.com/michielhdoteth/openvision.git
cd openvision
pip install -e ".[test]"
pytest tests/ -v
```

Architecture: `openvision/` (public Python API and schemas), `cli/` (Typer commands), `core/` (video, audio, sampling, streaming), `providers/` (VLM and STT backends), and `storage/` (SQLite cache and paths). The command-line interface and its JSON and JSONL output are the agent integration contract.

If Open Vision makes video useful to your agent, [give the project a star](https://github.com/michielhdoteth/openvision). It helps more people discover the project and tells us what to keep building.

## License

MIT
