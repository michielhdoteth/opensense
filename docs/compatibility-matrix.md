# Compatibility Matrix (OpenVision 2.0)

See `docs/release-readiness.md` for the PRD definition-of-done checklist and
the explicitly deferred scope.

Status legend:

- **Validated** - exercised by automated tests or recorded CLI runs in this
  repository on the stated environment.
- **Implemented, not validated with a real model** - code path exists and is
  covered against a mock server, but no real model was run for this report.
- **Not supported** - command or flag returns a structured `NOT_SUPPORTED`
  error or is documented as unimplemented by the native runtime.

Recorded environment: Windows 11 (`windows` / `x86_64`), 22 logical cores,
NVIDIA GeForce RTX 4050 Laptop GPU (6141 MB, driver-reported), FFmpeg/ffprobe
9.0.1 essentials, Rust 1.100.1 stable-x86_64-pc-windows-msvc, Python `.venv`
for the legacy baseline. Linux and macOS builds were not run here.

## OS / architecture targets

| Target | Build | Test suite | Notes |
|--------|-------|------------|-------|
| Windows x86_64 (MSVC) | Validated locally (`cargo build --release`) and CI | Validated (111 tests total: 95 unit + 16 integration) locally and in CI | Local smoke/package checks also executed on Windows; release packaging verified in run 49683486720 |
| Linux x86_64 | CI (test + release build + smoke + package) | CI (test + release build + smoke) | `rust (ubuntu-latest, linux-x64)` passed runs 49680668711 and release run 49683486720; archive checksum verified locally; no local or real-model run recorded |
| macOS ARM64 | CI (test + release build + smoke + package) | CI (test + release build + smoke) | `rust (macos-latest, macos-arm64)` passed runs 49680668711 and release run 49683486720; archive checksum verified locally; no local or real-model run recorded |
| Other targets | Not run | Not run | Unsupported claims withheld |

GitHub Actions run `49680668711` (push commit `610b1b6`, branch
`feat/openvision-rust-runtime`) completed with success for all six `test.yml`
jobs: Rust tests/smoke on Ubuntu, Windows and macOS, and legacy Python tests on
Ubuntu, Windows and macOS. Only the Windows x86_64 build, tests, smoke steps
and package layout were executed locally before that run.

## Media formats and inputs

| Input | Probe | Observe | Notes |
|-------|-------|---------|-------|
| H.264 MP4 synthetic screen recording (1280x720, 30 fps, 20 s) | Validated | Validated | `benchmarks/fixtures/screen_recording.mp4` |
| Static H.264 slide (15 s, no audio) | Validated | Validated | Skips transcription cleanly when audio absent |
| Rotated phone capture (rotation 270, display 360x640) | Validated | Validated | `probe` reports coded vs display dimensions and rotation |
| VFR capture (mixed 10/30 fps, 240 frames, 18 s) | Validated | Validated | `vfr_mode: "vfr"`; timestamps monotonic |
| Short silent clip (8 s) | Validated | Validated | |
| PNG still image (1280x720) | Validated | Validated | Single frame selected, duration 0; `observe --json` and `ask --json` emit the legacy `ImageResult` shape (`description`, `objects`, `text_detected`, `confidence`, `tokens`, `stages`) |
| OCR card PNG (`ocr_card.png`, 1280x720, `ERROR 503` / `SERVER DOWN`) | Validated (`0.0` duration, `png`, `1280x720`) | Validated with mock VLM; real SmolVLM-500M ran but failed OCR quality gate | Both native and legacy CLIs missed `ERROR 503`; `text_detected` was empty under `--read-text`. Evaluator `examples/evaluate_ocr.rs` reports OCR string accuracy 0.5 (native) / 0.0 (legacy) and answer accuracy 0.5 for both against 1.0 gates in `benchmarks/reports/real/quality-ocr-card.json`; raw reports in `benchmarks/reports/real/*-ocr-*.json` |
| Spoken synthetic slides (`spoken_slides.mp4`, 16.9 s, 640x360, SAPI TTS audio + timed red/green/blue boxes) | Validated | Validated with real VLM + real STT | Critical event recall 3/3, visual keyword accuracy 3/3, STT WER 0.0 (number-normalized) |
| Audio-only AAC `.m4a` (12 s) | Validated | Fails with `MEDIA_ERROR` ("No video stream found") | `transcribe` is the applicable command; no STT endpoint was configured in recorded runs |
| Corrupted MP4 (missing moov atom) | Fails with `PROBE_FAILED`, exit 1 | Fails with `PROBE_FAILED`, error+done JSONL, exit 1 | Structured error, no hang |
| Missing file | Fails with `VIDEO_NOT_FOUND`, exit 1 | Same | |
| URL sources (http/https) | Supported on the native CLI for `probe`/`observe`/`ask`/`transcribe` via external `yt-dlp` | Validated with real `yt-dlp.exe` on 2026-12-15: `probe https://www.w3schools.com/html/mov_bbb.mp4 --json` downloaded 788,493 bytes into `$OPENVISION_HOME/downloads` and returned a 320x176 h264 probe. Schemes outside the allowlist (e.g. `file://`) are rejected before spawning; the localhost server still rejects URL sources (`NOT_SUPPORTED`, `remote_ingestion: false`) |
| Live/non-seekable streams, YouTube/diag URLs | Not supported natively | Not supported natively | Not supported natively | Ingest URLs with yt-dlp through the CLI where the URL is downloadable to a local file; live/non-seekable streams are unsupported |

## Commands and flags

| Command | Status | Evidence / notes |
|---------|--------|------------------|
| `doctor` (`--json`) | Validated | Reports tools, GPU detected state, backends configured, cache paths |
| `probe` (`--json`, `--jsonl`) | Validated | JSONL emits `probe` then `done {"type":"probe"}` |
| `observe` (`--json`, `--jsonl`, `--force`, `--no-transcribe`, `--start/--end`, `--timestamps`, `--max-frames`, `--raw-frames`, `--memory`, `--detail`, `--mode`, `-d/--device`, `--max-tokens`, `--read-text` on images, `--provider`, `--stt-provider`, `--model-dir`, `--grid`, `--grid-size`, `--keep-audio`, `--report`, `--viewer`, `--dnn-model`, `--diarize`) | Validated | Legacy aliases accepted; video result includes additive 2.0 fields; still images emit legacy `ImageResult` in JSON and legacy image JSONL order. `--provider local-managed` / `--stt-provider local-managed` launch local loopback sidecars from discovered models for the run. `--dnn-model PATH` runs a YOLOv8-style ONNX detector in-process on source-resolution frames (requires `--features onnx`) and writes `detections.json` plus a `dnn` stage; validated against Ultralytics YOLOv8n on `bus.jpg` (native: 3 persons 0.895/0.882/0.874, bus 0.836, person 0.423; reference: 3 persons 0.866/0.853/0.825, bus 0.873, person 0.261 - same objects, near-identical boxes). `--grid` (1-12) writes `contact_sheet.jpg`, `--keep-audio` writes `audio.m4a`, `--report` writes `selection-report.md`, and `--viewer` writes a self-contained `viewer.html` (base64 keyframes, summary, transcript) into the run artifacts directory, each reported in `stages`; these options bypass the observation cache. Validated on `screen_recording.mp4`: 2x2 sheet (27,775 bytes), AAC audio 20.0 s, report listing 5 selected frames and 35 `no_change` drops |
| `ask <video> <question>` (`--raw-frames`, mock VLM, `--tier`) and still-image `ask` | Validated with mock VLM; real VLM on still image | Video result preserves legacy `AskResult` fields; still images emit legacy `ImageResult`. Real SmolVLM-500M `ask` on `ocr_card.png` ran (exit 0) but failed the OCR/answer gate (`ERROR 503` missing); see real-model section. `--tier decision`/`--decision` (noul/choice/score with `--choices`/`--levels`/`--min-confidence`) now runs through the configured chat backend with a typed JSON instruction and normalizes the reply; the 500M local model returned non-JSON on a real `noul` run (exit 0, answer kept verbatim, confidence low) |
| `transcribe` (`--json`, `--jsonl`, `--from/--to`, `--provider`, `--model`, whisper.cpp and OpenAI-style endpoints) | Validated with mock servers, real local Parakeet via whisper.cpp-compatible `/inference`, real `whisper-server` b5907 (direct HTTP and `local-managed` sidecar) | Returns `BACKEND_UNAVAILABLE` exit 1 when no STT endpoint is configured or managed models/binaries are missing; real OpenAI-style endpoint not run |
| `diarize` (`--segmentation-model`, `--embedding-model`, `--num-speakers`, `--threshold`, `--json`) | Validated locally with sherpa-onnx (requires `--features diarize`) | Speaker-turn segmentation using the pyannote segmentation-3.0 ONNX model plus a NeMo TitaNet speaker-embedding model and fast clustering; audio is decoded by FFmpeg at the diarizer's sample rate, no Python. Real run on `spoken_slides.mp4`: 1 speaker, 5 segments spanning 0.03-16.11 s, exit 0. Confidence is omitted when sherpa-onnx reports its negative sentinel. `observe --diarize` is wired natively too: on `spoken_slides.mp4` with real whisper.cpp STT it completed in 1,672.8 ms (5 segments) and labeled all five transcript segments `speaker_0`; model paths come from `OPENVISION_DIARIZATION_SEGMENTATION_MODEL`/`..._EMBEDDING_MODEL` or the OpenVision home |
| `memory` (`search`, `outline`, `ask`, `import`, `note`, `notes`, `status`, `sources`) | Validated (mock VLM for `ask`) | SQLite + FTS5; `memory ask` verifies against saved frames via configured VLM |
| `serve` (`--host`, `--port`, `--token`, `--no-reuse-managed`) | Validated (integration test + local real-model run) | Loopback default; refuses non-loopback without token. With managed providers, a per-server sidecar pool keeps `llama-server`/`whisper-server` alive across jobs (warm reuse) until graceful shutdown; `/health` reports pooled sidecars, and `--no-reuse-managed` restores per-job startup. Local run on 2026-12-15: two consecutive `local-managed` jobs reused both child PIDs; the second job finished in 3.67 s versus 6.98 s for the first (cold) job; CTRL_BREAK shutdown exited 0 and left no sidecar processes |
| `mcp` (stdio MCP: `initialize`, `tools/list`, `tools/call`) | Validated (integration test) | Tools: `probe`, `observe`, `transcribe`, `ask`, `memory_search`, `memory_ask`, `inspect_interval`, `models`, `job_status`, `job_cancel`; see `docs/agent-quickstart.md`. Model-backed tools inherit CLI integration tests; `models` is exercised over stdio with a temporary model directory; real-model MCP calls were not separately recorded |
| `models` (`--json`, positional `DIR`, `--root DIR`) | Validated (unit + integration tests; local scan) | Read-only discovery of GGUF LLM/VLM weights with paired `mmproj`/clip projectors, standalone projectors, and whisper.cpp `ggml-*.bin` models. Scans OpenVision, LM Studio, llama.cpp, whisper.cpp and Hugging Face cache roots by default, or explicit directories; emits paths, size, architecture, quantization, context length and license metadata. Local scan of `models/smolvlm-500m` detected the SmolVLM-500M VLM + projector (Q8_0, context 8192, apache-2.0). No download, copy or launch |
| `sbom` (`--json`, `--licenses`) | Validated (integration test + generator drift check) | Prints the embedded CycloneDX 1.5 JSON SBOM (`docs/sbom.cdx.json`) or Markdown third-party license inventory (`docs/third-party-licenses.md`); generator reads `cargo metadata --locked` + `Cargo.lock` checksums deterministically, and CI/workflow release checks fail on drift |
| `benchmark` (`--scenario`, `--fixture`, `--mode`, `--repeats`, `--output`, `--json`, `--compare legacy`) | Validated | Reports in `benchmarks/reports/` |
| `status` (`--json`, `--doctor`, `--timeout`) | Validated (`--json`) | |
| `observations` (`list`, `view`) | Implemented | Basic legacy JSON-shape compatibility; not exhaustively tested |
| `segment` (`--point`, `--negative-point`, `--encoder`, `--decoder`, `--start`, `--end`, `--max-frames`, `--device`, `--json`) | Validated locally with MobileSAM ONNX (requires `--features onnx`) | Point-prompted segmentation for images and sampled video frames through the native SAM encoder/decoder; saves per-frame mask PNGs under the run cache. Video run on `spoken_slides.mp4` (0-3 s, 2 frames at 0.0/2.5 s) exited 0 with per-frame scores 0.876/0.896, though both masks were empty (area 0) for the center prompt. Text-prompted segmentation now runs through native SAM 3 ONNX graphs (`OPENVISION_SAM3_MODELS_DIR`, default `$OPENVISION_HOME/models/sam3`): real run on `bus.jpg` with prompt `person` returned 4 instances (scores 0.942-0.969) whose boxes match the YOLO person detections, exit 0. The image encoder takes ~55 s and the decoder ~8 s on CPU, so video text segmentation is wired but slow. Embeddings are cached per process: on `bus.jpg`, prompts `person`, `bus`, `person` took 124.5 s (cold, incl. load), 18.2 s (image reused), and 8.9 s (image + text reused), with 1 image and 2 text embeddings cached. SAM 3 weights are under Meta's SAM License and are not redistributed. Parity check against Ultralytics MobileSAM on `still.png` at point 640,360: IoU 0.9362 with stability-weighted multimask selection (native area 586,548 vs reference 625,984); predicted-IoU-only selection scored IoU 0.6839 because it picked an over-segmented mask. Recorded in `benchmarks/reports/real/sam-parity.json`; the reference script is `benchmarks/tools/sam_reference.py` |
| `track` (same flags as `segment`) | Validated locally with MobileSAM ONNX (requires `--features onnx`) | Segments sampled video frames and associates masks into tracks with a greedy IoU tracker (short gaps survive, long gaps expire). Real run on `screen_recording.mp4` (3 max frames, point 640,360): 2 frames, both masks assigned to track 1 (hits 2, 0.0-3.5 s). Empty masks produce no tracks (observed on `spoken_slides.mp4`) |
| `ground` (`--base-url`, `--model`, `--max-frames`, `--start`, `--end`, `--json`) | Validated against a mock LocateAnything-compatible worker; real grounding model server not available | Sends base64 JPEG frames plus the text query to `POST /v1/grounding` and emits normalized boxes in the legacy `GroundingResult` shape. Mock-worker runs: image `still.png` returned 2 boxes (exit 0); video `spoken_slides.mp4` grounded 2 sampled frames (00:00, 00:17) with 2 boxes each. Base URL is SSRF-checked (http/https only, public IP literals rejected). No real LocateAnything-3B weights/server were available here |
| `skill` | Validated (integration test) | Prints the embedded agent guide (`SKILL.md`) from the binary, no Python needed |
| `install` (`SIZE`, `--list`, `--json`) | Validated with mock HTTP server; real download blocked by network | Installs whisper.cpp `ggml-*.bin` presets into `$OPENVISION_HOME/models` (or `OPENVISION_MODELS_DIR`/`--model-dir`), streaming to a `.part` file with a size cap and atomic rename. Attempted real `install tiny` on 2026-12-16 failed with `BACKEND_UNAVAILABLE` because huggingface.co was unreachable from this environment (no partial file left); the HTTP path is covered by local mock-server tests |
| `--cookies`, `--read-text` | Accepted as legacy flags; some note-only | `--read-text` rejected with `--raw-frames` (exit 2); unimplemented legacy side outputs are surfaced as notes rather than silently claimed. `--grid`/`--grid-size`/`--keep-audio`/`--report`/`--viewer` are now implemented natively |

## Backends and model configurations

| Backend / path | Status | Notes |
|----------------|--------|-------|
| `raw` (frame evidence, no model) | Validated | Used for all raw benchmark measurements; no VLM/STT latency included |
| `openai-compatible` VLM (`/chat/completions`, base64 data URLs) | Validated against in-process mock server and real `llama-server` (build 12211, CUDA package) serving SmolVLM-500M-Instruct-Q8_0 + mmproj-Q8_0 with `-ngl 99` | Real run used RTX 4050 GPU offload (CUDA0 listed; llama-server shown as GPU compute process). Other models/servers (vLLM, LM Studio, Qwen-VL, llava) not run |
| whisper.cpp-compatible STT (`POST /inference`) | Validated against in-process mock server, real `whisper-server.exe` b5907 CPU build (`whisper-bin-x64.zip`) with `ggml-base.en-q5_1.bin`, and local `benchmarks/tools/parakeet_stt_server.py` wrapping NVIDIA Parakeet TDT 0.6B v3 INT8 via sherpa-onnx CPU (4 threads) | Real whisper.cpp server run: 5 segments, WER 0.0, median 4029.7 ms `transcribe` wall (3 runs), 3998.4 ms raw-frames `observe` wall; see `benchmarks/reports/real/whisper-server-validation.json`. Whisper server ran on CPU (4 threads) |
| OpenAI-style STT (`POST /v1/audio/transcriptions`, multipart) | Validated against in-process mock server | Real OpenAI-style STT model/endpoint not validated: whisper.cpp `whisper-server` b5907 returned 404 for this route, so the OpenAI branch has mock coverage only. A duplicate multipart `file` text field in that branch was removed on 2026-12-15 |
| Discovery of existing local GGUF / whisper.cpp model caches (`openvision models`) | Implemented and validated | Read-only metadata scan across OpenVision, LM Studio, llama.cpp, whisper.cpp, Hugging Face cache roots and `OPENVISION_MODEL_DIRS`; no files are copied or moved. Files are referenced in place by `local-managed` execution |
| Managed local sidecars (`--provider local-managed`, `--stt-provider local-managed`) | Validated locally on Windows with real `llama-server` (SmolVLM-500M-Instruct-Q8_0 + mmproj) and real `whisper-server` b5907 (`ggml-base.en-q5_1.bin`) | Reuses `openvision models` discovery, allocates a free loopback port, launches `llama-server`/`whisper-server` (from `OPENVISION_LLAMA_SERVER`/`OPENVISION_WHISPER_SERVER` or PATH) with stderr captured to a temp log, waits for `/health`, routes existing HTTP adapters to it, and kills the child on completion, error or cancellation. In `serve`, healthy children are pooled across jobs for the server lifetime (see the `serve` row). Local runs on 2026-12-15: still-image `observe` exit 0 (4.3 s); `transcribe` on `spoken_slides.mp4` exit 0 (3.9 s, 5 segments, expected text); combined VLM+STT `observe` exit 0; no sidecar processes left running after exit. `doctor` reports `local-managed VLM`/`local-managed STT` readiness. No downloads, copies, remote fallback or cross-server daemon. Verified against the specific local binary builds only; flag compatibility with other llama.cpp/whisper.cpp releases is untested |
| Native in-process VLM / STT (llama.cpp FFI, ONNX, etc.) | Partially implemented | No model auto-download; no mandatory Python. VLM/STT inference still goes through the HTTP adapters (local sidecars or remote). An optional ONNX Runtime session backend behind `--features onnx` drives native in-process `segment`/`track` (MobileSAM, SAM 3), `observe --dnn-model` (YOLOv8-style detector) and the sherpa-onnx diarizer path; it has shared preprocessing, a keyed session pool and a lazily loaded runtime. `--device` selects an ONNX execution provider: `cpu`/`auto` always work, while `cuda`, `directml` and `coreml` require building with `onnx-cuda`, `onnx-directml` or `onnx-coreml` and an ONNX Runtime library that ships that provider |
| TensorRT / OpenVINO / other accelerators | Not validated | ONNX execution-provider selection is compiled behind optional features, but no accelerator provider was exercised on hardware in this environment (the local ONNX Runtime is CPU-only) |

Environment variables: `OPENVISION_HOME`, `OPENVISION_MODEL_DIRS`,
`OPENVISION_VLM_BASE_URL`, `OPENVISION_VLM_MODEL`, `OPENVISION_VLM_API_KEY`,
`OPENVISION_STT_URL`, `OPENVISION_STT_PROVIDER`, `OPENVISION_STT_MODEL`,
`OPENVISION_LLAMA_SERVER`, `OPENVISION_WHISPER_SERVER`,
`OPENVISION_SIDECAR_STARTUP_TIMEOUT_MS`.

## Hardware / acceleration

| Hardware path | Status | Notes |
|---------------|--------|-------|
| CPU decode via external FFmpeg | Validated | All benchmark runs used CPU FFmpeg decode |
| NVIDIA CUDA GPU (VLM inference) | Validated externally for one configuration | `llama-server` with SmolVLM-500M-Instruct-Q8_0 ran with CUDA offload on RTX 4050 Laptop (6140 MiB); the Rust runtime has no validated in-process CUDA kernels (the ONNX CUDA execution provider is only compile-checked behind `onnx-cuda`) |
| NVIDIA CUDA GPU (media decode) | Not validated | FFmpeg CPU decode used in all reported runs; `doctor` lists possible hwaccels but no hardware-decode run was recorded |
| FFmpeg hardware decode flags (`-d/--device`, `--raw-frames`) | Flag plumbed for device selection | Hardware decode itself not benchmarked or validated |
| Apple Metal / VideoToolbox, Intel QSV, VAAPI | Not tested | |

## Security and privacy

| Item | Status |
|------|--------|
| Local files only in native runtime | Validated |
| Managed sidecar binds only to `127.0.0.1` on an ephemeral free port | Validated (unit argument tests + local run) | `llama-server`/`whisper-server` are launched with `--host 127.0.0.1`; child stderr goes to a temporary log removed on shutdown; no remote fallback when `local-managed` fails |
| Localhost bind default; non-loopback requires bearer token | Implemented and checked by `validate_bind`; default path tested |
| Remote URL ingestion in server | Rejected (`NOT_SUPPORTED`) |
| Secrets in logs/output | Not printed; API keys read from env or config, never echoed in JSON output |
| Dependency licenses | MIT/Apache-2.0 style crates plus `rusqlite` bundled SQLite (public domain); FFmpeg is external under its own build license; no third-party media fixtures redistributed. `docs/sbom.cdx.json` (CycloneDX 1.5, 367 third-party crates with declared license expressions and Cargo.lock SHA-256 checksums) and `docs/third-party-licenses.md` are generated deterministically by `examples/generate_sbom.rs`, checked in CI/release workflows, embedded via `openvision sbom`, and packaged into future native archives; FFmpeg, llama.cpp/whisper.cpp binaries and model weights are explicitly out of scope because the repository does not redistribute them |
| Release key scan | `.github/workflows/release.yml` runs `gitleaks/gitleaks-action@v3` over full history; root `.gitleaks.toml` extends the default rules and allowlists three known pre-existing false positives (`TRACES.md` prose, fixture string `testkey1234567890` in two legacy cache tests) |

## Real-model validation run (2026-12-15)

Two real local models were exercised end-to-end through the native release binary, with the harness and raw outputs committed under `benchmarks/tools/` and `benchmarks/reports/real/`:

- **VLM:** `ggml-org/SmolVLM-500M-Instruct-GGUF` (`SmolVLM-500M-Instruct-Q8_0.gguf` + `mmproj-SmolVLM-500M-Instruct-Q8_0.gguf`) served by `C:\Users\michi\tools\llama.cpp\bin\llama-server.exe` build 12211, CUDA 12.4 package, `-ngl 99`, `-c 4096`, on `127.0.0.1:8080/v1`.
- **STT (Parakeet harness):** `models/parakeet-tdt-0.6b-v3-int8` served on `127.0.0.1:8081` by `benchmarks/tools/parakeet_stt_server.py` (sherpa-onnx CPU provider, 4 threads), implementing both whisper.cpp `/inference` and OpenAI-style `/v1/audio/transcriptions`.
- **STT (whisper.cpp binary):** `C:\Users\michi\tools\whisper.cpp\b5907\Release\whisper-server.exe` (release `b5907`, asset `whisper-bin-x64.zip`, CPU build) with `ggml-base.en-q5_1.bin` (SHA-256 `4baf70dd0d7c4247ba2b81fafd9c01005ac77c2f9ef064e00dcf195d0e2fdd2f`) on `127.0.0.1:8082`, `-t 4`, no Python wrapper.
- **Fixture:** `benchmarks/fixtures/spoken_slides.mp4`, a pre-generated committed synthetic fixture (English narration + FFmpeg video), 16.89 s, 640x360, three timed colored boxes at 2 s / 6 s / 11 s and known English transcript. Scenario/ground truth: `benchmarks/scenarios/spoken-slides.json`.

Measured results (full details in `docs/benchmark-methodology.md` and `benchmarks/reports/legacy-baseline.json`):

| Check | Result |
|-------|--------|
| Native full `observe` (real VLM + real STT, 3 runs) | median 6066.8 ms wall (runs 6091.2, 6066.8, 4176.1); 6 VLM calls, 1 STT call, 6 frames from 34 decoded, 97.7% coverage |
| Critical event recall (selected frame at red/green/blue times) | 3/3 (1.0) native default selection; 3/3 in equal-evidence forced-timestamp run |
| VLM visual keyword match on event frames (red, green, blue) | 3/3 on the recorded run (small 500M model; frame 0 produced a hallucinated UI description, so this is not a general accuracy result) |
| STT WER vs reference transcript | 0.0 (32/32 tokens after casefold and number-word normalization; raw had "2/6/11" for "two/six/eleven") |
| Legacy Python default observe on same fixture (no `--no-diarize`) | 73392.7 ms, 1 frame, 0% coverage, 0/3 recall; diarization stage attempted to require a Hugging Face token |
| Legacy Python `observe --no-diarize` | 29626.0 ms, 1 frame, 0% coverage, 0/3 recall, STT WER 0.0 (4 segments) |
| Legacy Python `transcribe` (Parakeet, 4 timed runs) | 8102.2, 19712.3, 25965.6, 22132.2 ms (median 20922.25 ms; cold in-process model load + variance under concurrent servers) |
| Native `transcribe` via warm HTTP server (3 runs) | 3405.4, 3325.5, 3048.8 ms (median 3325.5 ms), WER 0.0, 1 segment returned by harness |
| Native `transcribe` against real `whisper-server.exe` b5907 + `ggml-base.en-q5_1.bin` (3 runs) | 5668.6, 3647.0, 4029.7 ms (median 4029.7 ms), 5 timestamped segments, WER 0.0 (32/32 tokens), exit 0 |
| Native `observe --raw-frames` with real whisper.cpp STT | 3998.4 ms wall, transcription stage 3426.4 ms (1 call, backend `whisper-server`), 5 audio segments, WER 0.0; quality report `quality-whisper-server-observe.json` |
| Equal-evidence VLM observe (forced timestamps 0,2,6,11; 4 frames; `--max-tokens 256`; 3 runs) | legacy median 1674.1 ms (first run 13281.3 ms) vs native median 1901.9 ms (1774.0/1901.9/1913.0); both 3/3 recall; tokens legacy 1699 vs native 1184 on last run |
| Default-selection VLM observe on spoken fixture (no transcription) | legacy 10533.2 ms, 1 frame, 0/3 recall; native 2922.2 ms, 6 frames, 3/3 recall |

Interpretation constraints:

- The native runtime is clearly faster on raw media extraction and selects event-bearing frames where the legacy default misses them on these synthetic fixtures; on warm equal-evidence forced-timestamp VLM calls the native client was slightly slower than legacy (different prompts and token counts), so no blanket VLM speedup claim is made.
- Legacy first runs were several times slower than warm runs (model/server warmup), and legacy transcribe timings varied widely under concurrent local servers; medians with ranges are reported rather than a single cherry-picked number.
- The real VLM validation covers one small 500M model via llama.cpp; stronger vision models, real VLM `ask` on video, multi-image batching, and long/real-world videos are not validated. On still-image `ask`/`observe --read-text` the same 500M model failed the synthetic OCR card gate (`ERROR 503` / `SERVER DOWN`: native and legacy answers omitted `ERROR 503`, `text_detected` empty), so OCR accuracy is not established.
- The Parakeet STT validation used a local HTTP harness (1 whole-clip segment); the whisper.cpp validation used the real `whisper-server.exe` binary (5 sentence segments). OpenAI hosted STT and the OpenAI-style `/v1/audio/transcriptions` route were not validated against a real server.
- No real-model validation was run on Linux or macOS. `docs/architecture/overview.md` ADR-003/ADR-008 still apply to the in-process adapters and automated tests.

## CI and release packaging

- `.github/workflows/test.yml` now runs a `rust` matrix job on `ubuntu-latest`
  (linux-x64), `windows-latest` (windows-x64) and `macos-latest` (macos-arm64):
  installs FFmpeg, runs `cargo test --locked --all-targets`, builds
  `cargo build --release --locked`, checks SBOM/license drift with
  `cargo run --locked --example generate_sbom -- --check`, and smoke-tests the
  release binary (`--version`, `doctor --json`, `status --json`, raw-frames
  `observe` on `benchmarks/fixtures/static_slide.mp4`).
- `.github/workflows/release.yml` adds a `native` job with the same test/smoke
  steps plus artifact packaging: `openvision-<cargo-version>-<target>.tar.gz`
  (Linux/macOS) or `.zip` (Windows) containing the binary, `README.md`,
  `LICENSE`, `sbom.cdx.json`, `third-party-licenses.md` and a per-archive
  `SHA256SUMS.txt`. On `v*` tags a `release-assets` job combines archives into
  a single `SHA256SUMS.txt` and attaches them plus the SBOM/license files to
  the GitHub release. The Python wheel/PyPI jobs were removed with the Python
  implementation in 2.0.0. The SBOM/license
  packaging step was added after workflow run 49683486720, so the downloaded
  artifacts recorded below predate it and were not re-verified after this
  change.
- GitHub Actions release workflow run `49683486720` (workflow dispatch on
  `feat/openvision-rust-runtime`, commit `8009d68`) completed with success:
  `check` (gitleaks full-history scan including the `.gitleaks.toml`
  allowlist, then the Python tests that existed at the time), `build` (Python wheel/sdist build and
  wheel smoke), and all three `native` jobs
  (`ubuntu-latest` linux-x64, `windows-latest` windows-x64,
  `macos-latest` macos-arm64) passed. `release-assets` and `publish` were
  skipped as intended because branch workflow-dispatch refs do not match the
  `refs/tags/v*` gate; no tag, GitHub Release, or PyPI publication was created.
- Downloaded workflow artifacts from run `49683486720` and verified contents:
  - `openvision-2.0.0-beta.1-linux-x64.tar.gz`: contains binary, `README.md`,
    `LICENSE`, `SHA256SUMS.txt`; binary SHA-256
    `96204add936953d75b95ffd4972536846989c4b8b0a78f34f1f84f76b07d2dd3`
    matches the archive checksum file and the extracted archive hash.
  - `openvision-2.0.0-beta.1-windows-x64.zip`: binary SHA-256
    `5820c079e9a11a3bb8cd5a401afb87d58f1673a084c4d0165085ee91cd8d23b5`
    matches `SHA256SUMS.txt` and the extracted archive hash. Extracted
    `openvision.exe` ran `--version`, `doctor --json`, `status --json` and
    raw-frames `observe` on `static_slide.mp4` with exit 0 on Windows x86_64.
  - `openvision-2.0.0-beta.1-macos-arm64.tar.gz`: binary SHA-256
    `5fef6ba5dd8e33ad120d6d248f7ef97350f325e328fd56789524935151a62f57`
    matches `SHA256SUMS.txt` and the extracted archive hash. The macOS binary
    was only smoke-tested in CI, not executed locally.
- Locally verified on Windows x86_64 before CI: the smoke commands above, and
  the Windows packaging layout (archive + `SHA256SUMS.txt` containing the
  actual `openvision.exe` SHA-256). Tag-triggered `release-assets` combined
  `SHA256SUMS.txt` creation and PyPI publish jobs remain unexecuted (they
  require a `v*` tag and maintainer release approval).
