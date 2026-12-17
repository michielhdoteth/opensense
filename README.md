# OpenSense

**Give your AI agents eyes and ears: OpenSense turns video, images and media URLs into timestamped, machine-readable evidence - frames, transcripts, speaker labels, detections and searchable memory - as JSON, JSONL and files.**

[![Tests](https://github.com/michielhdoteth/opensense/actions/workflows/test.yml/badge.svg)](https://github.com/michielhdoteth/opensense/actions/workflows/test.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Platforms](https://img.shields.io/badge/platforms-linux%20%7C%20macOS%20%7C%20Windows-lightgrey)
![MCP](https://img.shields.io/badge/agent%20interface-CLI%20%2B%20MCP-6f42c1)

![OpenSense - local vision for AI agents](.github/banner.png)

OpenSense is a local-first perception CLI for agents and the people who build them. Point it at a video, a still image or a URL; it probes the media, samples the meaningful frames, transcribes speech, and returns a structured timeline your agent can quote, store and search. It works with any agent that can run a command and read stdout - no framework SDK required - and ships a stdio MCP adapter for tool-calling agents.

Local media, local models and the local SQLite index stay on your machine. Nothing is uploaded unless you fetch a remote URL or point it at a hosted model.

```bash
opensense observe video.mp4
opensense ask video.mp4 "what color is the car?"
opensense transcribe video.mp4 --diarize
opensense memory search "when does the speaker open the settings panel?"
opensense segment video.mp4 "person"
```

## Why agents use it

- **One binary, many jobs** - probe, observe, ask, transcribe, diarize, segment, track, ground, remember, serve and speak MCP.
- **Evidence, not vibes** - every answer carries timestamps, frame paths and a JSON schema (`schema_version: "2.0"`), so downstream tools can verify instead of trusting.
- **Local-first** - no account, no API key for local providers, no media leaving the machine.
- **Built for long recordings** - automatic frame selection with coverage reporting, plus a SQLite/FTS5 memory index that keeps a whole-video hierarchy searchable across sessions.
- **Agent-native output** - JSON for one-shot calls, JSONL for streaming pipelines, files for artifacts, and MCP tools for tool-calling agents.

## Quick start

```bash
# 1. Check the environment (FFmpeg, models, backends)
opensense status

# 2. Analyze a video, an image or a URL
opensense observe video.mp4

# 3. Ask a targeted question about the result
opensense ask video.mp4 "is there a dog?"
```

`observe` prints a summary and stores its artifacts under `~/.opensense` (override with `OPENSENSE_HOME`). Add `--json` for the full machine-readable result or `--jsonl` for incremental events:

```bash
opensense observe video.mp4 --json
opensense observe video.mp4 --jsonl
```

Sample (abridged) `observe --raw-frames --no-transcribe --json` fields on the 20 s fixture `benchmarks/fixtures/screen_recording.mp4`:

```json
{
  "duration_seconds": 20.0,
  "raw_frames": ["..."],
  "sampling": {
    "frames": 5,
    "coverage_percent": 97.5,
    "frames_decoded": 40,
    "frames_dropped": 35
  },
  "schema_version": "2.0",
  "timings": { "probe_ms": 50.1, "decode_select_ms": 452.3, "inference_ms": 0.0, "total_ms": 504.0 },
  "cached": false
}
```

## Install

```bash
cargo install --path .
```

Requirements:

- **FFmpeg and FFprobe** on `PATH` - media probing and decoding.
- **`yt-dlp`** (optional) - YouTube and other remote URLs.
- **Model weights** (optional) - `opensense install` manages whisper.cpp models; `opensense models` discovers GGUF/whisper models you already have in OpenSense, LM Studio, llama.cpp, whisper.cpp and Hugging Face caches. In-process segmentation, detection and diarization additionally need the `onnx`/`diarize` build features and user-provided ONNX weights.

No GPU is required. If your vision or speech server uses one, that server gets the speedup.

Prebuilt archives for linux-x64, windows-x64 and macos-arm64 are produced by the release workflow; see [Releases](https://github.com/michielhdoteth/opensense/releases).

## What it does

| Capability | Command |
|---|---|
| Visual analysis of video or image | `opensense observe video.mp4` |
| Targeted Q&A with evidence frames | `opensense ask video.mp4 "question"` |
| Typed decisions (noul / choice / score) | `opensense ask video.mp4 "is there a dog?" --decision noul` |
| Read visible text | `opensense observe video.mp4 --read-text` |
| Speech-to-text, persisted to memory | `opensense transcribe video.mp4` |
| Speaker labels | `opensense transcribe video.mp4 --diarize` |
| Automatic memory indexing | `opensense observe video.mp4` |
| Higher-coverage long-video memory | `opensense observe video.mp4 --memory` |
| Browse and search indexed videos | `opensense memory sources` / `opensense memory search "query"` |
| Ask across stored evidence | `opensense memory ask video.mp4 "question"` |
| Object segmentation | `opensense segment video.mp4 "person"` |
| Object tracking | `opensense track video.mp4 "person"` |
| Grounding worker query | `opensense ground video.mp4 "person holding a cup"` |
| Remote URL ingestion | `opensense observe "https://youtube.com/watch?v=..."` |
| Time window | `opensense observe video.mp4 --start 1:30 --end 2:00` |
| Contact sheet / HTML viewer / report | `opensense observe video.mp4 --grid --viewer --report` |
| Streaming events | `opensense observe video.mp4 --jsonl` |
| Local job service | `opensense serve --host 127.0.0.1 --port 8765` |
| Agent tool adapter | `opensense mcp` |

### Video memory

Every successful `observe` indexes its evidence in a local SQLite database, and `transcribe` runs are merged into the same index, so speech is searchable next to visual evidence. The index is full-text (FTS5), not embeddings; `memory ask` retrieves matching intervals and asks the configured vision model to verify them against the stored evidence frames.

```bash
opensense observe lecture.mp4 --memory
opensense memory status
opensense memory outline --video lecture.mp4
opensense memory search "red dial" --video lecture.mp4
opensense memory ask lecture.mp4 "What happens during the setup demonstration?"
```

Raw-frame runs hand original images to a vision-capable agent; their transcript is indexed, but the images stay unlabeled until an agent describes them. Re-running an unchanged observation uses the cache and refreshes its index; `--force` recomputes.

## For agents

The CLI is the stable interface; the MCP adapter wraps it for tool-calling agents.

- **Vision-capable agents** can take frames directly: `opensense observe video.mp4 --raw-frames --json` returns frame paths plus the audio timeline, and `--jsonl` streams events as they happen.
- **Text-only agents** can rely on a configured vision model: `opensense observe video.mp4 --json`.
- **Tool-calling agents** can run `opensense mcp` and get probe, observe, transcribe, ask, memory, interval inspection and localhost job status/cancellation tools over stdio.
- **Pipelines** can post jobs to `opensense serve` and poll `/v1/jobs/{id}` or stream `/v1/jobs/{id}/events`.

See `docs/agent-quickstart.md` for the MCP tool list and argument schemas.

## Backends

OpenSense auto-detects what is running; no configuration is needed for the common cases.

- **Vision (VLM):** any OpenAI-compatible chat endpoint - llama.cpp server, LM Studio, vLLM, LocalAI and similar - plus managed local sidecars (`--provider local-managed`) that start a discovered `llama-server` on loopback for the run.
- **Speech (STT):** whisper.cpp-compatible servers (`/inference`), OpenAI-style transcription endpoints (`/v1/audio/transcriptions`), and managed `whisper-server` sidecars.
- **Decisions:** typed `noul` / `choice` / `score` answers run through the configured chat backend with a JSON instruction, returning probabilities instead of prose.
- **Diarization:** native speaker turns through sherpa-onnx when the `diarize` feature and models are present.
- **Grounding:** a LocateAnything-compatible worker over `POST /v1/grounding`.
- **In-process ONNX:** MobileSAM point prompts, SAM 3 text prompts, a YOLOv8-style detector and greedy IoU tracking behind the `onnx` feature.

Set `OPENSENSE_VLM_BASE_URL`, `OPENSENSE_STT_URL` and friends for non-standard ports, or put them in `~/.opensense/config.yaml`.

## Configuration

Defaults work out of the box. Override with environment variables or `~/.opensense/config.yaml`:

```bash
export OPENSENSE_CONFIG=my_config.yaml
export OPENSENSE_HOME=/path/to/data
export OPENSENSE_VLM_BASE_URL=http://127.0.0.1:9999/v1
export OPENSENSE_VLM_MODEL=my-local-model
```

Three processing modes:

| Mode | Best for |
|------|----------|
| `fast` | Quick inspection, low resource usage |
| `balanced` (default) | Most workflows |
| `detailed` | High-value clips, maximum detail |

All data lives in `~/.opensense` (override with `OPENSENSE_HOME`).

## Contributing

```bash
git clone https://github.com/michielhdoteth/opensense.git
cd opensense
cargo test --locked --all-targets
```

`src/` is organized by job: `cli/` (command surface), `runtime/` (observe, ask, transcribe, benchmark pipelines), `media/` (probing, decoding, viewer), `inference/` (backend contract, scheduler, ONNX, SAM/SAM 3, tracking, detection), `memory/`, `server/`, `mcp/`, plus the grounding, diarization, decision, install, models, sidecar and skill modules. The CLI and its JSON/JSONL output are the agent integration contract. See `CONTRIBUTING.md` and `docs/architecture/overview.md`. Reproducible measurements and their limitations are in `BENCHMARKS.md`.

If OpenSense makes video useful for your agent, [give the project a star](https://github.com/michielhdoteth/opensense) - it helps more people discover it.

## License

MIT
