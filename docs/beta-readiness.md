# OpenVision 2.0 Beta Readiness

This document maps the PRD's "Definition of done for the initial public beta"
to evidence in the repository and states what is intentionally deferred. It is
an honest scope record, not a marketing claim. `docs/compatibility-matrix.md`
has the detailed per-command and per-backend status.

Status values: **Met** (evidence committed and reproduced), **Partial**
(some evidence or only part of the requirement), **Not met** (gap remains for
the initial beta), **Deferred** (explicitly outside the initial beta scope).

| # | PRD beta requirement | Status | Evidence and remaining gaps |
|---|----------------------|--------|-----------------------------|
| 1 | Reproducible legacy performance baseline and quality dataset documented | Partial | `benchmarks/reports/legacy-baseline.json`, `benchmarks/tools/benchmark_legacy.py`, `benchmarks/tools/evaluate_quality.py`, `benchmarks/scenarios/spoken-slides.json`, `benchmarks/scenarios/ocr-card.json`, and raw reports in `benchmarks/reports/real/` record the legacy Python baseline and synthetic quality set on one Windows machine. No real-world or long-video corpus is included, and the legacy baseline used local HTTP model servers rather than legacy-managed model weights. |
| 2 | Rust-native, bounded streaming execution pipeline available with CPU fallback | Met | `openvision` single binary: probe, incremental FFmpeg CPU decode, bounded frame selection, JSONL event stream, cache, memory, localhost jobs service, cancellation. `cargo test --locked` covers 111 tests (95 unit + 16 integration) and CI smoke tests run on Linux, Windows and macOS. Local model cache discovery (`openvision models`) and managed loopback `llama-server`/`whisper-server` sidecars (`local-managed`) are included; in-process model runtimes and a persistent model daemon are not part of the pipeline. |
| 3 | At least one validated local VLM path and one validated local speech path without mandatory Python | Met (with model-quality caveat) | Real local `llama-server` serving SmolVLM-500M-Instruct-Q8_0 + mmproj (CUDA offload), real `whisper-server.exe` b5907 + `ggml-base.en-q5_1.bin` (CPU), and a local Parakeet TDT 0.6B v3 INT8 HTTP harness all ran through the native binary. The same models also ran end-to-end through `--provider local-managed` / `--stt-provider local-managed` with child processes started from discovered local files on loopback and killed on exit. Native `observe` on `spoken_slides.mp4`: 3/3 critical event recall, STT WER 0.0. Caveat: the same 500M model failed the synthetic OCR card gate (`ERROR 503` missing) for both native and legacy CLIs; stronger VLMs were not tested. |
| 4 | Resource-aware model scheduling, batching where supported, streaming evidence, and cancellation operational | Partial | `Scheduler` bounds VLM/STT concurrency with a semaphore and memory admission estimate; VLM and STT stages overlap; jobs API and scheduler tasks are cancellable; JSONL evidence streams incrementally. `serve` keeps healthy `local-managed` sidecars pooled across jobs (keyed by model/device/threads) until graceful shutdown, so model load latency is paid once per configuration; a local two-job run reused both child PIDs and cut the warm job from 6.98 s to 3.67 s. Admission is advisory for external HTTP servers, in-flight HTTP model calls cannot interrupt the server-side computation, independent multi-frame batching is not implemented (the OpenAI-compatible backend sends one image per request), and the pool is per server process rather than a cross-process daemon. |
| 5 | Adaptive perception reduces redundant work while passing task-specific quality gates | Partial | Deterministic novelty/coverage selection reduced `spoken_slides.mp4` to 6 frames from 34 decoded while retaining 3/3 critical events; observation cache avoids duplicate inference on repeat runs (`cached: true`); legacy default selected 1 frame and recalled 0/3 on the same fixture. The synthetic OCR quality gate in `benchmarks/scenarios/ocr-card.json` is not passed with the tested SmolVLM-500M model, so task-specific gates are not fully met. |
| 6 | Existing P0 CLI/API/output/memory contracts preserved or explicitly bridged | Met (with documented bridges) | Ported commands preserve legacy names, flags, JSON field names, JSONL semantics and exit codes (`docs/migration.md`): `probe`, `observe`, `ask`, `transcribe`, `memory`, `doctor`, `status`, `serve`. Still-image `observe`/`ask` emit legacy `ImageResult`; video `ask` emits legacy `AskResult`; SQLite/FTS5 memory schema is shared. Remote URL ingestion is implemented natively through an optional external `yt-dlp` binary (no Python invoked by the runtime). A native `install` manages the whisper.cpp model cache (mock-server tested; real download blocked because huggingface.co is unreachable here). Native `diarize` and `observe --diarize` use sherpa-onnx models when the `diarize` feature and model files are present. Text-prompted segmentation runs natively through SAM 3 ONNX graphs. Not ported natively and bridged to the legacy Python CLI: `--tier decision`. |
| 7 | Supported OS/architecture binaries and optional accelerator paths tested and documented; unsupported combinations labeled | Partial | CI test and release workflows build and smoke-test `linux-x64`, `windows-x64` and `macos-arm64`; local real-model validation ran on Windows x86_64 only. GPU inference was validated externally via `llama-server` CUDA offload, not inside the Rust binary; FFmpeg hardware decode, whisper.cpp GPU builds, Metal/VideoToolbox and other accelerators were not validated. Unsupported combinations are labeled in `docs/compatibility-matrix.md`. |
| 8 | Measured performance improvements reported by workload and platform, with regressions and limitations disclosed | Met (narrow synthetic workload) | Raw-frame benchmarks per fixture in `benchmarks/reports/`; real-model comparison in `benchmarks/reports/real/` and `docs/benchmark-methodology.md`: native full `observe` median 6066.8 ms with 3/3 recall versus legacy default 73392.7 ms and 0/3 recall; legacy `--no-diarize` 29626.0 ms and 0/3 recall. Regression disclosed: on equal-evidence forced-timestamp VLM calls legacy median 1674.1 ms was slightly faster than native median 1901.9 ms (different prompts and token counts). No speedup claim is generalized beyond the recorded fixture, model and machine. |
| 9 | Licensing, dependency, model acquisition, security, and privacy requirements reviewed | Met (with documented model-binary caveats) | Repository MIT license preserved; crates are pinned by `Cargo.lock`; FFmpeg/ffprobe, llama.cpp/whisper.cpp server binaries and all model weights are external/user-provided and not redistributed; no third-party media is redistributed; local-first defaults, loopback server bind with bearer-token requirement for non-loopback, remote-URL rejection, and gitleaks full-history scan are in place (`.gitleaks.toml` allowlists three known historical false positives). `docs/sbom.cdx.json` (CycloneDX 1.5, 243 third-party crates, declared license expressions and Cargo.lock SHA-256 checksums) and `docs/third-party-licenses.md` are generated deterministically by the Rust `generate_sbom` example, checked for drift in CI/release workflows, exposed by `openvision sbom`, and packaged into native archives. `openvision models` finds existing local model files read-only and reports GGUF license metadata when present. Caveats: there is no automated model downloader/verifier (models remain user-provided), external binary and model-weight licenses are not audited by the SBOM, and model-specific licenses are recorded only when present in GGUF metadata or validated locally. |
| 10 | Documentation, quickstart, agent integration and reproducible release artifacts available | Partial (branch artifacts verified; tagged public release pending maintainer approval) | `README.md`, `docs/migration.md`, `docs/compatibility-matrix.md`, `docs/benchmark-methodology.md`, `docs/architecture/overview.md`, `docs/agent-quickstart.md` (stdio MCP, 10 tools including read-only `models` discovery) and this checklist are committed. Release workflow run `49683486720` built and uploaded linux-x64 `.tar.gz`, windows-x64 `.zip` and macos-arm64 `.tar.gz` archives with per-archive `SHA256SUMS.txt` (all downloaded and checksum-verified locally; Windows binary smoke-tested, macOS/CI smoke-tested). `release-assets` combined checksums and PyPI publish remain tag-gated and unexecuted; no tagged public release or package-manager publication was performed in this branch. |

## Explicitly deferred beyond the initial beta

- Embedded/in-process VLM and STT execution (llama.cpp/whisper.cpp FFI) and a
  persistent model residency daemon. Read-only local model cache discovery
  (`openvision models`) and per-run managed loopback sidecars (`local-managed`)
  are implemented, but execution still uses the HTTP adapters and the beta
  remains a lean CPU-capable core without a long-lived model service.
- Multi-frame independent batching, visual encoder embedding reuse, and
  cross-run persistent model sessions.
- Native `ground`, text-prompted SAM 3,
  Python bindings, and `--tier decision`.
- Validated capable-VLM OCR quality, real-world and long-video corpora,
  whisper.cpp GPU builds, real OpenAI-style hosted STT, and real-model runs on
  Linux/macOS.
- Signed releases, tagged public beta publication, and Phase 5 extensibility
  work. Automated SBOM and third-party license inventory generation is
  implemented (`openvision sbom`, `examples/generate_sbom.rs`, `docs/sbom.cdx.json`,
  `docs/third-party-licenses.md`); external FFmpeg/server binaries and model
  weights remain outside that inventory because they are not redistributed.

## Bottom line

The beta demonstrates the Rust runtime, local VLM/STT interoperability, legacy
contract compatibility, adaptive framing, memory, agent integration and CI
packaging. It does **not** claim Phase 5 completeness: the OCR quality gate
fails with the tested small model, in-process runtimes and several legacy
commands are deferred, and task-specific quality/real-world coverage remains
the main gap before calling the beta broadly quality-validated.
