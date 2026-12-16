# OpenVision 2.0
## Product Requirements Document: Rust-native multimodal perception runtime

**Status:** Proposed implementation specification  
**Audience:** Coding agent, maintainers, contributors  
**Repository:** https://github.com/michielhdoteth/openvision  
**Scope:** Cross-platform runtime, inference optimization, developer experience, and open-source adoption  
**Migration strategy:** Incremental, benchmark-driven, backward-compatible where practical

---

## 1. Executive summary

OpenVision converts video, images, audio, and streams into structured evidence that humans, applications, and AI agents can inspect, search, and reason over. The current implementation is Python-based and already integrates media processing, visual language models, speech recognition, segmentation, grounding, sampling, caching, and audiovisual memory.

OpenVision 2.0 shall replace the performance-critical execution path with a Rust-native runtime. This is **not a line-by-line language translation**. The project must redesign decoding, scheduling, model execution, memory movement, adaptive perception, persistence, and result delivery as a coherent asynchronous system.

The desired result is a fast, portable, local-first perception engine that works on ordinary computers, scales to workstations and servers, and supports external model providers without forcing users to adopt a specific vendor or accelerator.

**Product thesis:** OpenVision should make multimodal perception for agents as straightforward to deploy and integrate as a mature local language-model runtime. Its differentiator is not owning every model. It is extracting the maximum useful audiovisual evidence per unit of latency, compute, memory, and cost.

## 2. Problem statement and existing implementation

The existing repository contains several candidate bottlenecks identified through static inspection of the main branch. The inspected tree was commit `ce4b49609e1a7b555e1d365cfdb19b6569780ff8`. These are observations about the inspected implementation, not measured runtime bottlenecks; the first implementation task is profiling and reproducing them.

| Existing behavior | Consequence to investigate | Source |
|---|---|---|
| Default frame-based visual inference calls `provider.describe_image` sequentially in a frame loop | Model prefill/generation and network round trips can serialize end-to-end latency | [`observe.py`, lines 1312–1347](https://github.com/michielhdoteth/openvision/blob/ce4b49609e1a7b555e1d365cfdb19b6569780ff8/openvision/cli/commands/observe.py#L1312-L1347) |
| Audio transcription follows visual inference and summarization in the default path | Independent stages do not overlap | [`observe.py`, lines 1349–1389](https://github.com/michielhdoteth/openvision/blob/ce4b49609e1a7b555e1d365cfdb19b6569780ff8/openvision/cli/commands/observe.py#L1349-L1389) |
| Sampled images are persisted as JPEGs before the visual analysis loop | Encoding, filesystem writes, and memory retention can delay first inference | [`observe.py`, lines 1178–1187](https://github.com/michielhdoteth/openvision/blob/ce4b49609e1a7b555e1d365cfdb19b6569780ff8/openvision/cli/commands/observe.py#L1178-L1187) |
| Frame extraction uses repeated `CAP_PROP_POS_FRAMES` seeks on several paths | Interframe codecs may require redundant decoding from preceding keyframes | [`video.py`, lines 337–418](https://github.com/michielhdoteth/openvision/blob/ce4b49609e1a7b555e1d365cfdb19b6569780ff8/openvision/core/video.py#L337-L418) |
| VFR and color-range detection involve separate subprocess calls | Potential duplicate media inspection and startup overhead | [`video.py`, lines 135–228](https://github.com/michielhdoteth/openvision/blob/ce4b49609e1a7b555e1d365cfdb19b6569780ff8/openvision/core/video.py#L135-L228) |
| Balanced analysis uses adaptive sampling for videos over 120 seconds, with a coarse pass of up to 300 frames | Candidate extraction and sampling may be expensive before VLM inference starts | [`sampling.py`, lines 265–300](https://github.com/michielhdoteth/openvision/blob/ce4b49609e1a7b555e1d365cfdb19b6569780ff8/openvision/core/sampling.py#L265-L300), [`observe.py`, lines 996–1002](https://github.com/michielhdoteth/openvision/blob/ce4b49609e1a7b555e1d365cfdb19b6569780ff8/openvision/cli/commands/observe.py#L996-L1002) |

The current project also has established CLI commands, public Python APIs, provider abstractions, JSON/JSONL outputs, storage formats, memory functionality, and tests. Preserve their useful semantics. Do not remove working features solely to make the Rust implementation simpler.

## 3. Objectives and non-goals

### Objectives

1. Reduce time to first useful observation and total processing latency.
2. Improve throughput without sacrificing meaningful evidence coverage or timestamp accuracy.
3. Support CPU-only systems, heterogeneous GPU systems, and high-performance multi-GPU hosts through capability negotiation and backend-specific acceleration.
4. Make model loading, scheduling, inference, caching, and result streaming explicit runtime concerns.
5. Avoid unnecessary inference, media decoding, serialization, and device-memory transfers.
6. Provide a native CLI and reusable Rust library, plus a stable agent-facing API and compatibility with existing consumers.
7. Lower installation friction and make performance reproducible on other people's computers.
8. Maintain local-first operation and user control over remote providers.

### Non-goals

- Training a new foundation model as a prerequisite for the rewrite.
- Reimplementing FFmpeg, CUDA, llama.cpp, ONNX Runtime, or vendor inference kernels in Rust when mature native implementations exist.
- Requiring a particular GPU, OS, model family, paid API, Python environment, or container for the core release.
- Claiming universal zero-copy, acceleration support, real-time operation, or a speedup independent of model, codec, hardware, and workload.
- Replacing the current release before compatibility and quality gates pass.
- Adding a mandatory GUI, cloud service, or hosted account.

## 4. Users and use cases

| Persona | Primary job |
|---|---|
| Coding agent | Inspect screen recordings, UI regressions, demonstrations, error states, terminal output, and interaction sequences. |
| Researcher or knowledge worker | Ingest lectures, interviews, presentations, podcasts, and videos into searchable memory. |
| Developer | Embed image, audio, and video perception into applications without a heavy bespoke ML stack. |
| Local AI enthusiast | Run visual and speech models privately with the resources already available on their machine. |
| Infrastructure operator | Process batches of media or continuous streams with predictable resource consumption and observability. |

Example user journey: pass a recording and a question to OpenVision; receive timestamped evidence while analysis is running; ask a follow-up without rerunning the original video; request a deeper inspection of one interval only when necessary.

## 5. System architecture

```mermaid
flowchart TD
    A[File / URL / Image / Audio / Live stream] --> B[Source manager and capability probe]
    B --> C[Demux and hardware-aware decoding]
    C --> D[Visual perception cascade]
    C --> E[Audio extraction and speech detection]
    D --> F[Inference scheduler]
    E --> F
    F --> G[Vision and language backends]
    F --> H[Speech backends]
    F --> I[OCR / Detection / Segmentation / Embeddings]
    G --> J[Temporal evidence fusion]
    H --> J
    I --> J
    J --> K[Streaming events and structured results]
    J --> L[Content-addressed cache and searchable memory]
    L --> F
    K --> M[CLI / Rust SDK / HTTP / Python / MCP adapter]
```

All queues are bounded. Each unit of work carries source identity, timestamps, priority, estimated resource requirements, cancellation context, and provenance. The runtime must support both finite files and incremental streaming sources without forcing the entire input into memory.

### Proposed workspace organization

The agent may adjust crate names or boundaries after auditing dependencies. Maintain separation between contracts, orchestration, media, inference, and public interfaces.

```text
crates/
  ov-core/          # Shared contracts, timestamps, errors, events, config
  ov-media/         # Demux, decode, resampling, hardware surfaces
  ov-perception/    # Sampling, novelty, scene segmentation, deduplication
  ov-inference/     # Backend traits, scheduler, resource management
  ov-backends/      # Feature-gated local/native and remote adapters
  ov-memory/        # Artifact store, cache, timeline index, retrieval
  ov-runtime/       # Pipeline execution and lifecycle
  ov-cli/           # Native CLI
  ov-server/        # Optional local service and API
  ov-python/        # Optional compatibility bindings
benchmarks/
  fixtures/
  scenarios/
  reports/
```

Use stable Rust, a Cargo workspace, typed errors, structured tracing, explicit unsafe boundaries, and feature-gated native dependencies. Tokio is a candidate for I/O and orchestration; blocking codecs and model inference belong on bounded dedicated workers rather than the asynchronous executor. CPU parallelism may use Rayon or a dedicated thread pool with a shared concurrency budget.

## 6. Functional requirements

### FR-01: Cross-platform hardware discovery and execution

**P0.** Detect OS, architecture, logical CPU cores, available RAM, GPU adapters, backend availability, supported decoding capabilities, available memory where measurable, and runtime initialization failures. Distinguish hardware presence from actually usable acceleration.

| Environment | Desired execution paths |
|---|---|
| Linux, Windows, macOS | CPU baseline for supported models and codecs; native binaries for supported targets |
| x86-64 and ARM64 | Native builds where dependencies are available; portable CPU fallback |
| NVIDIA | Optional CUDA model execution and NVDEC decoding |
| AMD | Optional Vulkan and/or ROCm model execution where backend and OS support it; hardware decoding where supported |
| Intel | Optional Vulkan, OpenVINO or other supported inference paths; Quick Sync/oneVPL or platform decoder integration |
| Apple Silicon | Optional Metal inference and VideoToolbox decoding |
| Other systems | CPU baseline, with unsupported features reported explicitly |

This table describes the target ecosystem, not an assertion that every combination is presently supported by every model or library. The agent must validate the actual matrix against pinned backend releases and test hardware. Treat Vulkan, ROCm, Metal, CUDA, DirectML, OpenVINO, and vendor decoding APIs as optional capabilities, not universal equivalents.

Requirements:

- Automatic device and backend selection with manual overrides by workload and device.
- Configurable memory, thread, concurrency, and inference budgets.
- Graceful fallback from unavailable accelerators, with a visible reason; allow strict mode to fail instead of falling back.
- Do not silently offload media to a remote provider when local acceleration fails.
- Provide a diagnostic command exposing selected backends and capabilities, including machine-readable output.
- CPU-only CI must exercise the core runtime. Label accelerator paths as tested, experimental, or unavailable based on evidence.

### FR-02: Unified streaming media pipeline

**P0.** Implement a native media abstraction over a mature decoder stack. Prefer FFmpeg/libav bindings for direct demux and decode; a well-controlled subprocess adapter is acceptable as an interim or portability fallback. Compare maintenance, distribution, and licensing costs before selecting the binding.

- Consolidate metadata extraction, orientation, stream selection, color metadata, codec information, and timestamp handling where possible.
- Decode media incrementally and emit frames/audio chunks with original presentation timestamps and timebase. Handle variable frame rate, reordered frames, rotation, nonzero stream start times, and missing audio tracks.
- Choose sequential decoding or indexed/keyframe-assisted seeking based on requested coverage and codec characteristics. Avoid repeated seeks when a sequential pass is cheaper; avoid decoding an entire long video when only a few distant timestamps are requested.
- Rescale and normalize as early as beneficial, without destroying details needed for OCR or visual evidence.
- Use buffer pools, shared ownership, and lazy format conversion. Keep frames in memory by default; write artifacts only when requested, needed for compatibility, or required by a backend.
- Use native GPU surfaces and compatible device buffers where possible. If a copy is unavoidable, minimize and measure it. Zero-copy must not be claimed without verified end-to-end interoperability.
- Support cancellation, seekable and non-seekable inputs, backpressure, and explicit end-of-stream events.

### FR-03: Adaptive perception and compute budgeting

**P0.** Replace the batch-first sampling architecture with an incremental, multi-stage perception cascade. Retain the current sampling modes as baselines and compatibility modes.

1. **Cheap observation:** low-resolution pixel differences, motion, scene changes, perceptual hashes, temporal sampling, and optional codec motion hints.
2. **Selective perception:** OCR, embeddings, object or UI-change detection when available and justified by the task.
3. **Generative interpretation:** VLM inference only for selected frames or temporal windows.
4. **Deep inspection:** query-conditioned refinement, high-resolution crops, dense sampling, or specialized detection/segmentation on demand.

The default policy must include periodic coverage anchors and a maximum interval between observations, even when novelty is low. Never treat a static frame or perceptual similarity as proof that no important event occurred. Small UI changes, brief flashes, numerical/text changes, and subtle motion require special handling. Permit forced timestamps and interval refinement. Log why frames were selected or dropped.

Suggested policy modes (names are proposed, not existing CLI guarantees): `fast`, `balanced`, `deep`, `exhaustive`, `query`, plus existing legacy mode aliases. Expose coverage, maximum gap, resolution, frame budget, inference budget, and optional wall-clock/cost limits. Exhaustive mode must disclose what it does and does not sample.

A learned selection policy may be explored later, after deterministic baselines and quality tests exist. Do not train one simply to ship the rewrite. The objective is useful information per compute, not maximum frame rejection.

### FR-04: Unified inference backend contract

**P0.** Design a capability-driven contract for providers and models. The runtime must support both embedded native engines and out-of-process services behind the same orchestration layer.

```rust
// Illustrative interface, not a final ABI.
pub trait InferenceBackend: Send + Sync {
    fn capabilities(&self) -> BackendCapabilities;
    fn estimate_resources(&self, request: &InferenceRequest) -> ResourceEstimate;
    fn load(&self, spec: &ModelSpec) -> Result<ModelHandle, BackendError>;
    fn submit(&self, batch: InferenceBatch) -> Result<InferenceTicket, BackendError>;
    fn unload(&self, handle: &ModelHandle) -> Result<(), BackendError>;
}
```

Define completion/event handling, deadlines, cancellation, health checks, structured failures, model lifecycle and batch compatibility. Support typed inputs and outputs for VLM observations, native video requests, speech segments, OCR, grounding, tracking, segmentation, and embeddings. Preserve modality-specific capabilities rather than pretending all models are interchangeable.

Candidate integrations, to validate against current licenses, stable APIs, model compatibility and actual performance:

| Engine or provider | Role | Priority |
|---|---|---|
| llama.cpp / libmtmd or llama.cpp server | Local GGUF multimodal and language inference | P0 reference VLM integration; embedded if stable and maintainable, otherwise service adapter |
| whisper.cpp or existing native-accelerated Whisper provider | Offline speech recognition | P0 reference speech integration |
| ONNX Runtime | Portable model execution, OCR, embeddings, detection and supported speech models | P1, potentially P0 if needed by chosen reference model |
| Parakeet-compatible inference | Efficient speech transcription | P1; preserve existing provider through compatibility layer until equivalent path is validated |
| OpenAI-compatible and existing remote/native-video providers | External inference with capability and rate-limit awareness | P0 compatibility, staged by provider |
| TensorRT / OpenVINO / other specialized runtimes | Optional optimization for compatible models and hardware | P2, justified by benchmarks |
| Existing SAM, grounding, tracking, diarization providers | Specialized perception | Preserve via adapters; native ports prioritized by usage and profiles |

Do not force model conversion to ONNX or GGUF when the resulting model lacks equivalent functionality. Keep an optional Python worker for unsupported model families until a tested native path exists. Make the minimal core installation independent of Python; disclose optional Python requirements for features that need it.

### FR-05: High-performance inference scheduler

**P0.** This is a central component of the rewrite, not a wrapper around blocking API calls.

- Maintain persistent model sessions within each run and optionally across runs through a local daemon. Separate model load latency from warm inference latency.
- Use resource-aware admission control, bounded queues, job priorities, batching windows, and fairness. Separate CPU worker limits, GPU execution lanes, and remote request limits.
- Estimate weight residency, activation buffers, multimodal inputs, context/KV memory, decoder surfaces, and scratch allocations. Use backend-reported capacities where available; measured memory use must correct unreliable estimates.
- Dynamically select batch size and context length within explicit user budgets. Split incompatible requests; prevent OOM retry loops and provide CPU/fallback options when configured.
- Use compatible vision encoder batching, language-model prefill/continuous batching, and concurrent remote requests where supported. Distinguish these three mechanisms. A multi-image prompt is not automatically equivalent to independent batched predictions.
- Overlap decoding, preprocessing, inference, audio transcription, and persistence when independent and when shared resource contention does not increase latency. Support serialized model residency on low-memory systems and concurrent execution on capable systems.
- Keep frames and tensors resident on the appropriate device where backend interoperability allows; eliminate avoidable JPEG/base64 conversions for local inference.
- Support model-specific quantization, optimized attention/kernels, execution-provider selection, pinned memory, I/O binding, and reusable tensor buffers through mature backend facilities. Do not introduce a custom kernel without a measured reason and a correctness reference.
- Cache reusable visual embeddings or encoder outputs only when the backend exposes stable, compatible representations. Key by model and projector revisions, input preprocessing, precision/backend requirements, and media identity. Do not reuse incompatible representations.
- Separate local and remote policies. Respect external rate limits, timeouts, retry budgets, user cost caps and explicit data-sharing settings.
- Provide per-stage statistics and queue wait time. Cancel pending work promptly; report when a backend cannot interrupt an in-flight operation.

### FR-06: Temporal audiovisual understanding

**P0.** Emit timestamped visual and speech evidence independently and merge by time rather than by completion order. Preserve source references and modality. Support final synthesis as a distinct optional stage, not a blocker for streaming raw evidence.

- Maintain monotonic source timestamps within each stream; permit out-of-order completion across workers using explicit sequence identifiers and a final chronological index.
- Produce timeline entries, transcript segments, optional speaker labels, visible text, entities, observations, and pointers to source intervals or persisted frames.
- Support incremental, provisional, corrected and final observations. Mark incomplete or failed stages honestly.
- Keep evidence distinct from generated interpretations. Do not describe unobserved intervals as known facts.
- Provide query-conditioned retrieval and interval refinement. Reuse indexed evidence for follow-up questions and re-infer only missing coverage when appropriate.
- Retain native-video model support where existing providers support it; do not force all video understanding into independent frame captions.

### FR-07: Cache, memory, and persistence

**P0.** Preserve existing caching and audiovisual memory use cases. Design a content-addressed store with SQLite metadata (or a justified equivalent), an artifact directory, and an optional embedding index.

- Cache source fingerprints, probe results, sampling decisions, model outputs and derived indexes separately, with versioned keys and explicit invalidation.
- Distinguish source-independent reusable features from prompt-dependent answers. A cache hit must never silently return an answer generated for a different query or model.
- Use file hashing strategies that balance validation with I/O, and support full hash verification for persisted artifacts. For mutable URLs, account for resource identity/version and retrieval time.
- Persist incrementally and transactionally; allow crash recovery, bounded cache sizes, eviction, deletion, and opt-out.
- Migrate or read existing observation formats without destructive modification. Document any unavoidable incompatibility and provide a converter or compatibility adapter.
- Treat original source files as read-only unless the user explicitly requests otherwise.

### FR-08: CLI, API, agent integration, and interoperability

**P0.** Maintain stable machine-readable interfaces. Audit the current public surface before deciding which names and defaults to preserve. Existing command families include `observe`, `ask`, `probe`, `transcribe`, `ground`, `segment`, `track`, `memory`, `observations`, `install`, `status`, and `skill`; verify actual behavior against the current source and tests.

- Retain existing CLI flags, JSON fields, JSONL event semantics, exit codes, and Python API compatibility where practical. Add versioned extensions instead of silently changing contracts.
- Provide a native executable and reusable Rust API. Provide optional PyO3/maturin bindings or a compatible Python adapter for current integrations.
- Provide an optional localhost inference service for persistent workers, health checks, cancellation, structured events and client integration. Bind locally by default; require authentication for exposed interfaces.
- Provide an MCP adapter or agent skill using the public API, rather than coupling the core to a particular agent framework. Agent actions should include probe, observe, transcribe, query memory, inspect interval, job status, and cancellation.
- Separate progress logs from machine-readable stdout. Include protocol/schema version, job ID, event ID, source identity, timestamp, modality, stage, and status in new event contracts. Validate compatibility against existing JSONL outputs.

Illustrative new UX (implement only after reconciling the existing CLI grammar):

```bash
openvision doctor --json
openvision observe recording.mp4 --mode fast --jsonl
openvision observe lecture.mp4 --memory --device auto
openvision ask recording.mp4 "When did the UI error first appear?"
openvision serve --host 127.0.0.1
openvision benchmark --scenario screen-recording --compare legacy
```

Existing command modes and argument order take precedence during migration. Do not copy these examples into release docs until they are implemented and tested.

### FR-09: Observability, robustness, and security

**P0.** Instrument probe, decode, sampling, transfer, preprocessing, queueing, model load, inference, transcript, synthesis, cache, and persistence durations. Collect memory high-water marks, frames decoded/selected, model call counts, cache hit rates, transferred bytes where measurable, model/version, backend, and quality metadata.

- Provide structured logs and per-run performance reports. Use opt-in diagnostics; no default telemetry or upload of user media.
- Treat media, subtitles, OCR, remote outputs and model artifacts as untrusted data. They must not become tool instructions or executable commands.
- Enforce resource limits for media dimensions, duration where configured, download size, queue size, retries, and network access. Protect against malformed media and decompression/resource exhaustion.
- Avoid shell interpolation, validate paths and URL schemes, protect credentials, redact secrets from logs, and restrict optional network ingestion/server access to configured policies. Guard server-side URL ingestion against SSRF.
- Validate model downloads with available integrity hashes and licenses; never silently run arbitrary remote Python/model code.
- Local service must have request isolation, safe concurrent cache access, and explicit shutdown semantics.

## 7. Performance and quality requirements

Performance is an acceptance criterion, not marketing copy. Establish the legacy Python baseline before coding the optimized pipeline. Record cold and warm runs separately, with at least three repetitions per scenario and enough runs to characterize latency distributions. Use identical source files, model versions, provider settings, resolution, and inference budgets for parity tests. Record hardware, OS, codec, acceleration, backend versions, prompt, thread counts, and test revision.

### Proposed engineering targets

These are hypotheses and release goals, not observed results or guarantees. Establish hardware-tier-specific targets after baseline measurements.

| Metric | Initial target |
|---|---|
| End-to-end wall time, selected representative warm workloads | At least 2x faster than legacy at comparable quality; aim for 3–10x where redundant requests or serialized stages dominate |
| Time to first useful observation | At least 50% lower on selected reference scenarios; aspirational under 2 seconds for suitable short clips with a warm capable local backend |
| Media pipeline throughput | At least 2x baseline on selected decode/sampling-bound workloads, or document that the existing native path is already near the ceiling |
| VLM calls, redundant/static workloads | At least 60% fewer in adaptive mode with no material loss of task-relevant evidence |
| Memory | Stay within configured admission budgets; no unbounded growth with video duration; record CPU RSS and accelerator memory independently |
| Repeat observation/query | Avoid redundant model inference for compatible cached evidence; report cache hits and time saved |
| Stability | No unrecovered OOM or crashes in supported reference scenarios; explicit errors for unsupported models/configurations |

Do not aggregate CPU-only, remote API, mobile-class and high-end GPU runs into one misleading speedup. Compare throughput and quality by hardware, input class, and backend. Report regressions as well as improvements.

### Benchmark suite

Include redistributable fixtures or scripted synthetic fixtures with recorded checksums and licenses:

- Short 15–60 second screen recording containing a brief UI change, text change, or error.
- Static slide presentation, dynamic tutorial, action-heavy footage and mixed scene content.
- Short social clip, 10-minute video and hour-long lecture or podcast.
- Audio-only file, silent clip, image, VFR capture, rotated phone video, and corrupted input.
- Live or non-seekable stream with controlled arrival rate.
- Repeated ingestion, concurrent jobs, cancellation, and memory-constrained runs.
- CPU-only reference, at least one validated GPU platform, and additional platform/backend combinations as hardware becomes available.

Measure p50/p95 latency, first evidence latency, real-time factor (wall time divided by media duration), throughput, CPU RSS, VRAM where measurable, model load time, call count, tokens, and cost for remote providers. Use independent stage timing and critical-path timing; overlapping stage durations cannot simply be added to obtain total latency.

### Quality gates

- Annotate relevant event intervals, short-lived events, OCR strings, and question-answer ground truth for a reference dataset.
- Compare event recall/precision, timestamp error, OCR accuracy, transcription WER where reference transcripts exist, and answer correctness with source attribution.
- At equivalent evidence settings, preserve output quality and timestamp correctness relative to the reference implementation within documented tolerances.
- For adaptive speed modes, require at least 95% of baseline task-relevant event recall on the reference set and no more than 2 percentage points of absolute answer-accuracy loss as initial targets. Require no missed designated critical events on a small, explicit regression fixture set. Reassess thresholds once the baseline is measured; do not optimize solely against these fixtures.
- Separate model quality differences from scheduler differences. If batching changes semantics, validate against independent calls before enabling it by default.
- Fail a release gate when measured quality regressions exceed agreed thresholds, regardless of throughput improvement.

### Amdahl's law and inference optimization discipline

If model execution accounts for 90% of wall time, accelerating all remaining work tenfold yields only about 1.10x overall speedup. Profile before prioritizing. The largest improvements may come from eliminating redundant inference, reducing prefill or visual token counts, using appropriate quantization, enabling supported batching, and overlapping independent stages, rather than making Rust loops faster. Never attribute a speedup to Rust alone when the benchmark also changed models, sampling, or quality settings.

## 8. Open-source adoption and distribution strategy

The rewrite should make OpenVision accessible to developers and agents beyond the original machine and improve the project's distribution surface.

### Release and packaging

- Publish versioned prebuilt CLI artifacts for validated OS/architecture targets, with checksums and reproducible build instructions. Initial target: Linux x86-64, Windows x86-64, macOS ARM64; expand to Linux ARM64, macOS x86-64, and Windows ARM64 as dependencies and CI permit. This ordering is proposed, not a decision to exclude other platforms.
- Ship a lean CPU-capable core with optional acceleration/model packs or clearly documented installation variants. Avoid forcing every GPU runtime into one enormous download.
- Offer `cargo install` where dependencies make it practical, Python packaging for existing consumers, and package-manager releases once stable. Provide optional containers for servers, not as the only supported install method.
- Audit the actual repository license and all redistributed binaries/models. Preserve applicable MIT notices if confirmed; document FFmpeg build licensing (LGPL/GPL/nonfree components), dynamic/static linking implications, vendor runtime redistribution and model licenses. Do not distribute restricted or incompatible binaries.
- Pin dependency and model versions, create an SBOM where practical, publish checksums, and automate CI/release verification.

### Developer experience

- README: clear one-sentence positioning, a tested installation command, a local video example, sample output, hardware support matrix, and transparent benchmark methodology.
- Provide a quickstart that can run without a paid API key, using a compatible downloadable/local model and small fixture; show expected downloads and disk/RAM requirements. No mandatory model auto-download without clear user control.
- Provide concise examples for screen-recording inspection, transcript extraction, video Q&A, memory, and agent integration. Publish an agent skill/MCP quickstart and stable JSONL schema docs.
- Maintain a public compatibility matrix with verified backend/model/hardware combinations. Clearly label experimental paths and community-submitted reports.
- Provide `doctor` output, issue templates, contribution guidelines, modular provider examples, reproducible benchmark commands, and a performance regression dashboard/report.
- Publish benchmark comparisons and a short before/after demo only when reproducible; never advertise universal speed claims. Encourage contributors to submit hardware benchmark reports with environment details.

### Product adoption metrics

Track release download counts where publicly available, installation success on CI targets, number of verified hardware configurations, GitHub issues resolved, external contributors, reproducible community benchmarks, and agent integrations. Avoid mandatory tracking of user behavior. Initial release success is demonstrated by an external developer installing and processing a video without custom environment repair, not by star count alone.

## 9. Implementation roadmap and acceptance gates

### Phase 0: Audit and profile (mandatory before rewrite)

- Inspect current main branch, all CLI/API entry points, providers, packaging, output schemas, tests, cache/storage, and license.
- Capture the exact baseline commit, dependency versions, representative run commands and fixture hashes.
- Add stage timing to the legacy path if missing. Identify the actual critical path for CPU, available GPU, remote provider, cold/warm, and memory workloads.
- Create feature parity matrix and ADRs for media library, backend FFI strategy, packaging, model distribution and compatibility plan.
- Establish benchmark and quality test harness with baseline reports.

**Gate:** Reproducible baseline, ranked measured bottlenecks, versioned schema inventory, and migration decisions. If physical test hardware is unavailable, label it; do not fabricate benchmark results.

### Phase 1: Rust core and media execution

- Create workspace, core types, runtime, bounded channels, cancellation, tracing, and capability probe.
- Implement portable media source handling and CPU decode with timestamp correctness; add optional hardware decode only after fallback is tested.
- Implement incremental sampling, buffer reuse, raw observations and JSONL streaming.
- Establish contract tests comparing media and sample output to the legacy path.

**Gate:** Native CLI can probe and stream evidence frames from supported media without Python; timestamp, orientation, memory-bound and cancellation tests pass. Measure decoding/sampling performance against the baseline.

### Phase 2: Native inference and scheduler

- Implement reference local VLM and STT adapters, plus existing compatible service providers.
- Implement model residency, batch/queue management, resource admission, transfer instrumentation, and parallel audio/visual execution when appropriate.
- Stream timestamped observations and transcript events; preserve full final results.
- Benchmark sequential vs. overlapping and batched modes independently with fixed evidence budgets.

**Gate:** End-to-end local operation for at least one compatible VLM and STT configuration; no mandatory Python for the reference path; observable fallback, predictable resource use and demonstrated performance improvement or an evidence-backed explanation.

### Phase 3: Adaptive perception, memory, and parity

- Implement deterministic novelty and temporal coverage policy; query-aware refinement; specialized adapters and persistent artifact/cache layers.
- Preserve existing memory/query flows, outputs and advanced commands via native implementations or explicit compatibility adapters.
- Validate against quality fixtures and legacy contracts. Benchmark inference reduction separately from native execution improvements.

**Gate:** No blocking P0 compatibility gaps, documented optional feature gaps, quality thresholds met on reference fixtures, and meaningful end-to-end speed improvements on targeted workloads.

### Phase 4: Cross-platform distribution and public beta

- Validate native builds and smoke tests across priority targets; add tested acceleration variants and CPU fallback.
- Finalize packaging, model installation, docs, skill/MCP adapter, examples, and benchmark reports.
- Publish as a beta alongside the legacy release, with a documented rollback path and known limitations.

**Gate:** Clean installation on validated platforms, passing contract and quality tests, explicit hardware matrix, licensing review, and independently reproducible benchmarks.

### Phase 5: Stable release and extensibility

- Resolve blocking beta issues, complete documented parity commitments, stabilize public API/schema versions, and automate release/regression tests.
- Expand additional model/accelerator integrations only where useful and testable. Explore learned perception policies, multi-GPU scheduling, richer tracking and live real-time workloads as separate benchmarked workstreams.

**Gate:** Maintainer approval after review of performance, compatibility, security, packaging and known limitations. Do not delete or replace the legacy implementation prematurely.

## 10. Agent execution instructions

1. Begin with a repository audit and Phase 0. Work on a dedicated branch, proposed `feat/openvision-rust-runtime`; do not push directly to the default branch or delete Python code.
2. Treat this PRD as the desired outcome, not an excuse to assume a library supports a feature. Verify backend APIs, versions, supported models, accelerator paths, redistribution rights, and platform builds through primary documentation and executable tests.
3. Preserve existing tests; add Rust tests, cross-language contract fixtures, fuzz/property tests for media metadata and timestamps, and regression scenarios. Mock external providers for deterministic CI; separately test real models where resources permit.
4. Implement small reviewable vertical slices. Keep the legacy executable callable as a baseline. Prefer replacing a bottleneck behind an existing contract before rewriting unrelated commands.
5. Maintain `docs/architecture/`, `docs/compatibility-matrix.md`, `docs/benchmark-methodology.md`, and `docs/migration.md` or equivalent. Record architectural decisions and measurable outcomes, including failed experiments.
6. For each phase, provide changed files, exact test commands, actual test outputs, benchmark commands/results, remaining limitations, and next steps. Distinguish tests run from tests planned. No fabricated numbers, placeholder benchmarks presented as facts, or unsupported hardware claims.
7. Do not add a paid dependency, mandatory cloud service, irreversible data migration, secret exposure, or production deployment without explicit maintainer approval. Use available local/CI resources; report unavailable hardware or model access instead of assuming support.
8. Prioritize portable correctness and meaningful latency reductions. If a faster backend breaks a model or platform, make it optional until the compatibility problem is solved.

### Definition of done for the initial public beta

- [ ] Reproducible legacy performance baseline and quality dataset documented.
- [ ] Rust-native, bounded streaming execution pipeline available with CPU fallback.
- [ ] At least one validated local VLM path and one validated local speech path without mandatory Python.
- [ ] Resource-aware model scheduling, batching where supported, streaming evidence, and cancellation operational.
- [ ] Adaptive perception reduces redundant work while passing task-specific quality gates.
- [ ] Existing P0 CLI/API/output/memory contracts preserved or explicitly bridged.
- [ ] Supported OS/architecture binaries and optional accelerator paths tested and documented; unsupported combinations labeled.
- [ ] Measured performance improvements reported by workload and platform, with regressions and limitations disclosed.
- [ ] Licensing, dependency, model acquisition, security, and privacy requirements reviewed.
- [ ] Documentation, quickstart, agent integration and reproducible release artifacts available.

## 11. Decisions and open questions

This document proposes architecture and priorities rather than certifying feasibility. Resolve during Phase 0:

- Direct libav binding versus subprocess-based compatibility path, and binary redistribution implications.
- Embedded llama.cpp/libmtmd integration versus a local server adapter for the first release; assess stability, batching support and API coverage.
- Reference local models, including license, quality and memory footprint, and optional model packs.
- Backend selection policy and which accelerators can be tested on actual available hardware.
- Exact existing JSONL schema, cache migration strategy, and compatibility scope of advanced Python providers.
- Which representative workloads are the release performance gates and which target numbers need revision after measurement.
- Whether a daemon is necessary for first beta or can follow the in-process persistent runtime.

**Final instruction:** Build a perception engine that is fast because it makes better computational decisions, not merely because it is written in Rust. Make it easy for someone on a different computer to install, verify, use, and extend. The durable value of OpenVision is portable, efficient, trustworthy multimodal evidence for agents.
