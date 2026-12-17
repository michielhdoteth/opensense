# BENCHMARKS

Reproducible measurement of OpenSense against baselines, plus an honest record
of what could and could not be measured. No number here is extrapolated or
fabricated; every claim names its source.

## Commercial summary

Zero-budget view on one Windows laptop (RTX 4050, 15.5 GB RAM), December 2026.

| Question | Answer | Basis |
|---|---|---|
| Is OpenSense accurate on real data? | Yes for the measured paths: COCO detection AP 0.3582 vs published YOLOv8n 0.373; LibriSpeech WER 5.21% / 9.72% vs published base.en 4.70% / 10.49% | Measured, full COCO val2017 and 50 utterances per LibriSpeech split |
| Is it faster than a script pipeline? | No for one-shot STT: RTF 0.977 vs 0.834 (test-clean) and 1.079 vs 0.806 (test-other) - OpenSense adds 17-34% wall time for orchestration, structured output and persistence | Measured, identical model/server/media |
| Where does it win? | Repeated queries: ingest once (6.7 s) then ~70 ms per query vs ~4.4 s per re-run - about 63x cheaper per follow-up query, and the gap grows with query count | Measured |
| Local cost | About $0.003 per video hour in electricity (modeled: 0.41 h compute per video hour at 45 W and $0.17/kWh) plus hardware amortization | Modeled from measured wall time; power draw assumed |
| VideoDB cost | About $1.13 per video hour (published rates: $0.09/GB upload, $0.01/min transcription, $0.003/scene, $1.50/1k searches, $0.03/GB/month storage) | Modeled from published pricing |
| Bottom line | Roughly 12-30x cheaper per processed hour than the modeled cloud baseline, at the cost of slower one-shot latency and unvalidated video-QA accuracy | See the economics section for assumptions |

---

## Environment

| Item | Value |
|---|---|
| OS / arch | Windows 11, x86_64 |
| CPU | Intel Core Ultra 7 155H, 22 logical cores |
| RAM | 15.5 GB |
| GPU | NVIDIA GeForce RTX 4050 Laptop, 6141 MiB, driver 610.91 |
| FFmpeg / ffprobe | 9.0.1 essentials |
| yt-dlp | 2026.08.19 |
| OpenSense | 2.0.0 (release build) |
| Disk free | 111.2 GB |

Only Windows x86_64 was executed locally. Linux and macOS are covered by CI
builds and smoke tests, not by real-model runs.

## Baseline and competitor audit

Verified on 2026-12-16. Per the revised scope no competitor software was
installed, no API credits were purchased and no additional inference framework
was introduced. A baseline that cannot be run is listed as unavailable instead
of being estimated.

| Baseline | Verified | Runnable here | Why |
|---|---|---|---|
| VideoDB | Yes - commercial video perception/indexing API. Published pricing: $20 free credits, then file uploads $0.09/GB, transcription $0.01/min, scene processing $0.003/scene, search $1.50/1k queries, VLM tokens $0.0016-$0.00875/1k | No | Needs an API key and paid credits; purchasing credits is not authorized |
| Gemini (native video) | Yes - frontier native video understanding | No | Needs an API key and paid quota; no credits authorized |
| VideoIndex | Yes - open-source (Apache-2.0) agentic video platform: Rust core, ONNX CPU/GPU, HTTP/SSE/MCP. Published results: LVBench 84.1%, MINERVA 78.1% (vs Gemini agentic video 80.8% / 76.5%) | No | Not installed, per the revised scope |
| Conventional local pipeline | Yes - FFmpeg 9.0.1, whisper.cpp `whisper-server` b5907, `llama-server` 12211 with a local VLM, YOLOv8n ONNX, MobileSAM ONNX | Yes | All components present locally; not yet benchmarked head-to-head |
| OpenSense legacy pipeline | Recorded reports only | No | The Python implementation was removed from the repository in 2.0.0; 35 recorded JSON reports remain under `benchmarks/reports/` |

## Dataset audit

| Dataset | Evaluation | Status here |
|---|---|---|
| COCO val2017 | Object detection | Downloaded (5000 images + instance annotations) under the gitignored `benchmarks/data/coco/` |
| LibriSpeech test-clean / test-other | Transcription accuracy | Downloaded (2620 + 2939 utterances) under the gitignored `benchmarks/data/librispeech/` |
| Video-MME | Audiovisual understanding | Not downloaded. HF `lmms-lab/Video-MME` is public and split into QA parquet + chunked video zips, so a selective subset is possible; needs a capable VLM to be meaningful |
| EgoSchema | Temporal reasoning | Not downloaded. HF `lmms-lab/EgoSchema` is public with a `Subset` parquet and chunked video zips |
| LongVideoBench | Long-video understanding | Not downloaded. HF `longvideobench/LongVideoBench` is gated (`gated=auto`) and split into tar parts |
| MVBench | Temporal video understanding | Not downloaded. The Hugging Face id was not verified (guessed ids returned nothing) |
| DAVIS | Segmentation / tracking | Deferred: the SAM path is point-prompted, not box-prompted, so a valid J&F evaluation needs prompting support (a feature change) |
| AMI Meeting Corpus | Speaker diarization | Not downloaded (very large, gated) |

## Pilot: synthetic fixtures

Command:

```
cargo run --release --locked --example run_benchmark_suite -- \
  --suite benchmarks/suites/pilot.json --output benchmarks/results/pilot
```

3 repeats per case; wall time is the full process lifetime; peak working set
is sampled every 25 ms on Windows. Raw data: `benchmarks/results/pilot/results.json`.

| Case | Wall median (ms) | p95 (ms) | Peak WS (MB) | Quality |
|---|---|---|---|---|
| probe-screen-recording | 232.7 | 232.7 | 9.1 | pass |
| probe-audio-only | 241.1 | 241.1 | 9.0 | pass |
| observe-raw-screen-recording | 2970.4 | 2970.4 | 17.9 | pass |
| observe-raw-static-slide | 1256.0 | 1256.0 | 15.9 | pass |
| observe-raw-vfr-capture | 923.2 | 923.2 | 15.8 | pass |
| observe-raw-silent-clip | 912.0 | 912.0 | 17.4 | pass |
| observe-jsonl-screen-recording | 1690.6 | 1690.6 | 18.0 | pass |
| benchmark-screen-recording | 2732.4 | 2732.4 | 17.9 | pass |

With 3 repeats the p95 equals the maximum; treat spread as indicative only.

Reproducibility check: a repeat of the same command on the same binary later in
the session measured 38-69% lower wall times (probe 233 -> 132 ms,
observe-raw-screen-recording 2970 -> 933 ms) with identical quality results.
Absolute wall times are load-sensitive (background jobs, antivirus); compare
cases within one run, not across runs.

## COCO object detection (real dataset)

The in-process ONNX detector (`observe --dnn-model`) was evaluated on COCO
val2017 with the COCO-trained `models/yolo/yolov8n.onnx` weights, 640 input,
score threshold 0.001, COCO 101-point AP, crowd regions ignored, and the
official cap of 100 detections per image and category. Category averaging
covers all 80 classes that have ground truth in the evaluated set.

Command:

```
cargo run --release --locked --features onnx --example evaluate_coco -- \
  --instances benchmarks/data/coco/annotations/instances_val2017.json \
  --images benchmarks/data/coco/val2017 --model models/yolo/yolov8n.onnx \
  --max-images 5000 --output benchmarks/results/coco-detection-full.json
```

| Subset | mAP@[.5:.95] | mAP50 | Classes |
|---|---|---|---|
| 200 images | 0.3933 | 0.5395 | 76 |
| 1000 images | 0.3818 | 0.5348 | 80 |
| 4952 images (full val2017, max-100 cap) | 0.3582 | 0.5179 | 80 |
| Published YOLOv8n (Ultralytics, full val2017) | 0.373 | 0.502 | 80 |

The published numbers are the reference implementation's; ours come from our
own preprocessing, decoding, NMS and box mapping. On the full set our AP is
0.0148 lower and AP50 0.0159 higher than published - within about 4% relative
AP, consistent with export/NMS differences. This validates the native detector
integration against the reference; it is not a claim that OpenSense is better
than YOLO, because the weights are YOLOv8n's.

Resource profile of the full run (`benchmarks/results/coco-detection-full.json`):

| Metric | Value |
|---|---|
| Cold inference (first image, includes model load) | 502.0 ms |
| Warm inference median / mean / p95 | 104.9 / 116.7 / 174.4 ms |
| Warm throughput | 8.6 images/s |
| Peak working set | 251.4 MB |
| VRAM | not applicable - CPU execution provider |
| Total wall time | 636.3 s |

## LibriSpeech transcription (real dataset)

`whisper-server` b5907 with `ggml-base.en-q5_1.bin` (CPU, 4 threads) served as the
STT backend through the OpenSense CLI. 50 utterances per split, deterministically
spaced (step 52 of 2620 for test-clean, 58 of 2939 for test-other). WER uses a
simple normalizer (uppercase, punctuation stripped, whitespace collapsed), not
OpenAI's official English text normalizer, so small differences from published
numbers are expected.

Command:

```
$env:OPENSENSE_STT_URL='http://127.0.0.1:8082'
$env:OPENSENSE_STT_MODEL='ggml-base.en-q5_1.bin'
cargo run --release --locked --example evaluate_librispeech -- \
  --split-dir benchmarks/data/librispeech/LibriSpeech/test-clean \
  --max-utterances 50 --output benchmarks/results/librispeech-test-clean.json
```

| Split | WER (aggregate) | Mean utterance WER | RTF | Throughput | Failures |
|---|---|---|---|---|---|
| test-clean | 5.21% | 5.54% | 0.977 | 1.02x audio | 0/50 |
| test-other | 9.72% | 12.58% | 1.079 | 0.93x audio | 0/50 |

Published Whisper baselines for the same model family:

| Source | test-clean | test-other |
|---|---|---|
| Whisper perf sheet, base.en (full precision) | 4.70% | 10.49% |
| Hugging Face model card, base (multilingual) | 5.009% | - |
| Picovoice benchmark, Whisper Base | 4.3% | 10.4% |
| Apple M2 Pro on-device run, Whisper Base | 5.42% | 12.51% |

Our 5.21% / 9.72% sits inside the spread of published base/base.en numbers: the
clean split is slightly worse than the full-precision 4.70% (expected from
q5_1 quantization) and the other split is slightly better than 10.49%
(subset variance on 50 utterances). RTF includes per-utterance process
startup and FFmpeg decode, so it is a conservative end-to-end figure; the
whisper-server process itself used about 71 MB working set.

## Head-to-head: conventional local pipeline vs OpenSense (STT)

Same whisper-server, same `ggml-base.en-q5_1.bin`, same 50 utterances per split,
same FFmpeg binary and decode arguments, same WER code. The conventional path
runs FFmpeg -> WAV -> direct multipart POST to `/inference`; OpenSense runs
`opensense transcribe <flac> --json`, which adds the scheduler, structured
output and memory persistence.

Command (per split):

```
$env:OPENSENSE_STT_URL='http://127.0.0.1:8082'
cargo run --release --locked --example evaluate_librispeech -- \
  --split-dir benchmarks/data/librispeech/LibriSpeech/test-clean \
  --max-utterances 50 --pipeline conventional \
  --output benchmarks/results/librispeech-test-clean-conventional.json
```

| Split | Pipeline | WER | RTF | Processing (s) | Audio (s) |
|---|---|---|---|---|---|
| test-clean | conventional script | 5.21% | 0.834 | 328.17 | 393.72 |
| test-clean | OpenSense | 5.21% | 0.977 | 384.65 | 393.72 |
| test-other | conventional script | 9.72% | 0.806 | 256.76 | 318.49 |
| test-other | OpenSense | 9.72% | 1.079 | 343.50 | 318.49 |

Accuracy is identical (same model). OpenSense costs 56.5 s more on test-clean
(+17%) and 86.7 s more on test-other (+34%) - about 1.1-1.7 s per utterance -
in exchange for persisted, searchable transcripts, JSON output and the
scheduler. The whisper-server memory (about 71 MB working set) is shared by
both pipelines.

## Persistent perception (process once, query many times)

Multi-step support was added to the harness (`steps` in a suite case): the
repeat's wall time is the sum of its steps and each step is recorded
individually. Suite: `benchmarks/suites/persistent.json`; raw data:
`benchmarks/results/persistent/results.json`.

| Step | Wall (ms) |
|---|---|
| `transcribe spoken_slides.mp4` (ingest once) | 6653 |
| `memory search "blue box"` | 88 |
| `memory search "recording verifies"` | 63 |
| `memory search "eleven seconds"` | 64 |
| `observe ... --force` (recompute) | 1085 |
| `observe ...` (observation cache hit) | 238 |
| `observe ...` (observation cache hit) | 217 |

After one ingest, follow-up retrieval costs 60-90 ms per query (roughly 1% of
the ingest) on this fixture. A cached observation costs about 20% of a forced
one.

Conventional comparison - a script pipeline has no index, so every query is a
full re-run. Three repeated `opensense transcribe spoken_slides.mp4 --json`
runs (the cheapest possible re-query) took 5038, 4194 and 4442 ms (median
4442, total 13,674 ms):

| Queries after ingest | OpenSense (measured ingest + marginal) | Conventional re-runs | Speedup |
|---|---|---|---|
| 3 | 6.9 s | 13.7 s | 2.0x |
| 10 | ~7.4 s (projected) | ~44.4 s (projected) | ~6x |
| 100 | ~14 s (projected) | ~444 s (projected) | ~32x |
| 1000 | ~77 s (projected) | ~4442 s (projected) | ~58x |

Measured rows use the numbers above; projections are linear extrapolations
from the measured marginal query cost (70 ms) and median re-run (4442 ms), not
independent runs. OpenSense's marginal cost will also grow with index size,
which the small fixture cannot show.

## Optimization ablations

Measured through the harness (`benchmarks/suites/ablations.json`, 3 repeats,
raw data `benchmarks/results/ablations/results.json`) on
`screen_recording.mp4` with raw-frame output:

| Mode | Frames selected | Frames decoded | Dropped | Coverage | Wall median (ms) | Peak WS (MB) |
|---|---|---|---|---|---|---|
| fast | 4 | 20 | 16 | 95.0% | 1003.7 | 12.6 |
| balanced | 5 | 40 | 35 | 97.5% | 1514.1 | 17.9 |
| detailed | 6 | 80 | 74 | 98.8% | 1985.8 | 26.6 |

Adaptive sampling is the largest ablatable factor here: `detailed` decodes 4x
the frames of `fast` for 1.5 more selected frames and 98% more wall time.
Observation-cache contribution is in the persistent table above (~80% wall
reduction on a hit).

Not ablated, with reasons:

- **Concurrent VLM/STT stages** - needs a running VLM to overlap with; only the STT
  side was available here.
- **SAM 3 image/text embedding caching** - recorded earlier on `bus.jpg`:
  prompts `person`, `bus`, `person` took 124.5 s (cold), 18.2 s (image reused),
  8.9 s (image + text reused). Not re-run in this pass because each cold run
  costs minutes.
- **Session pooling / persistent model residency** - the CLI is one process per
  command; within-process pooling is covered by unit tests, not by an
  end-to-end ablation.
- **Hardware decode, zero-copy, SIMD transforms, quantization, true multi-image
  batching** - not implemented, so there is nothing to ablate. They are marked
  unimplemented rather than estimated.

## Commercial economics (modeled)

No paid API was called. Cloud costs apply published rates to the same
workload; local costs apply measured wall time to stated power and price
assumptions. Measured inputs are marked; everything else is an assumption.

Assumptions: one video hour is 1 GB of 720p media, 1 scene per 30 s (120/h),
10 search queries per hour, one month of storage, and local CPU-only compute
for the full observe path at the measured 0.41 real-time factor
(`spoken_slides.mp4`: 6.87 s wall for 16.89 s of media). Local power draw
(45 W) and electricity price ($0.17/kWh) are assumptions, not measurements.

### VideoDB (published rates, videodb.io/pricing, checked 2026-12-16)

| Component | Rate | Per video hour |
|---|---|---|
| Upload | $0.09/GB | $0.090 |
| Transcription | $0.01/min | $0.600 |
| Scene processing | $0.003/scene | $0.360 |
| Search | $1.50/1k queries | $0.015 |
| Storage (media + spoken index, 1 month) | $0.03/GB/mo + $0.0005/min/mo | $0.060 |
| **Total (excludes VLM token charges)** | | **$1.125** |

| Workload | VideoDB (modeled) | OpenSense local (modeled) |
|---|---|---|
| 1 hour | $1.13 | ~$0.04 |
| 100 hours | $112.50 | ~$3.70 |
| 1,000 hours | $1,125 | ~$37 |
| 10,000 hours | $11,250 | ~$370 |

OpenSense local per 10,000 video hours: electricity $31 (4100 compute hours at
45 W, $0.17/kWh), hardware amortization ~$187 (a $1,200 machine over 3 years),
plus storage (10 TB at $15-70/TB = $150-700). The range in the table uses the
low storage estimate.

Gemini was not modeled: its current video pricing was not verified in this
pass, and using an old rate card would misrepresent it.

Caveats: the cloud figure excludes VLM token charges, so it is a floor; the
local figure excludes your time and assumes the laptop is otherwise idle.
Query costs: $0.0015 per cloud search versus about 70 ms of local compute.

## Release verification

- `v2.0.0` on GitHub: three archives plus `SHA256SUMS.txt`.
- Downloaded `opensense-2.0.0-windows-x64.zip` from the release and hashed it:
  expected `519fc38...` = actual `519fc38...`.
- Extracted binary reports `opensense 2.0.0` and passed the raw-frame smoke
  test (`Raw frames extracted: 3 frames from static_slide.mp4`).
- Documentation: README links only to files present in the repository;
  `docs/agent-quickstart.md` and `docs/architecture/overview.md` are the
  remaining technical guides.
- Reproducibility: every suite in `benchmarks/suites/` re-runs with the
  commands in this file; wall times vary with machine load as noted above.

## Hardware portability

Executed: Windows x86_64, CPU decode, CPU ONNX. The RTX 4050 was exercised
earlier through `llama-server` CUDA offload (recorded in
`benchmarks/reports/real/`), not by in-process kernels. Apple Silicon, AMD
GPUs and Linux/macOS real-model runs are unvalidated here.

## Failure analysis

- The first COCO run scored mAP50-95 0.0668 because predictions were mapped to
  COCO category ids as `class_index + 1`; COCO's 80 classes have non-contiguous
  ids (1..90). Mapping through the class name fixed it to 0.3933 (200 images).
- Adding the official max-100 detections cap changed full-set AP by 0.0001
  (0.3583 -> 0.3582), so the earlier number was not materially wrong.
- The two initial pilot "failures" were assertion-shape bugs in the harness
  (boolean `has_audio`, array `frames_selected`), fixed before the table above.
- `benchmark` reports `available_ram_mb: 1643` in its environment block; that
  is system-reported available memory at run time and is not used to derive
  any result.
- The SAM 3 text path is CPU-slow (~55 s image encoder, ~8 s decoder), so it is
  excluded from the pilots and remains a documented limitation.

## Reproduce

```
cargo build --release --locked

# synthetic pipeline pilot
cargo run --release --locked --example run_benchmark_suite -- \
  --suite benchmarks/suites/pilot.json --output benchmarks/results/pilot

# persistent workloads
cargo run --release --locked --example run_benchmark_suite -- \
  --suite benchmarks/suites/persistent.json --output benchmarks/results/persistent

# sampling ablations
cargo run --release --locked --example run_benchmark_suite -- \
  --suite benchmarks/suites/ablations.json --output benchmarks/results/ablations

# COCO detection (needs benchmarks/data/coco and ORT_DYLIB_PATH)
cargo run --release --locked --features onnx --example evaluate_coco -- \
  --instances benchmarks/data/coco/annotations/instances_val2017.json \
  --images benchmarks/data/coco/val2017 --model models/yolo/yolov8n.onnx \
  --max-images 5000 --output benchmarks/results/coco-detection-full.json

# LibriSpeech WER (needs a running STT server)
cargo run --release --locked --example evaluate_librispeech -- \
  --split-dir benchmarks/data/librispeech/LibriSpeech/test-clean \
  --max-utterances 50 --output benchmarks/results/librispeech-test-clean.json

# same utterances through the conventional script pipeline
cargo run --release --locked --example evaluate_librispeech -- \
  --split-dir benchmarks/data/librispeech/LibriSpeech/test-clean \
  --max-utterances 50 --pipeline conventional \
  --output benchmarks/results/librispeech-test-clean-conventional.json
```

Suite format: JSON list of cases with `id`, optional `bin`, `args` or `steps`,
`quality { field, contains[], min, max }`. Metrics are extracted from the
command's JSON output (`timings.*`, `sampling.*`, `tokens.total_tokens`,
`cached`). Any external CLI can be measured with `--bin`.

## Limitations

- Real datasets were run for COCO detection and LibriSpeech ASR only; the
  video QA benchmarks were not downloaded and no stronger VLM was introduced.
- The conventional-pipeline head-to-head covers STT only (identical model,
  server and media). A video-observation head-to-head was not run.
- The legacy OpenSense pipeline cannot be re-run: the Python implementation was
  removed in 2.0.0, so only its recorded reports remain.
- Subsets are deterministic samples (200/1000/4952 COCO images, 50 LibriSpeech
  utterances per split); the full COCO val2017 set was run.
- WER uses a simple normalizer, not OpenAI's official English normalizer.
- Local power draw and electricity price are assumptions; only wall time and
  memory are measured.
- Query-count projections are linear extrapolations from measured marginal
  costs, not independent runs.
- One machine, one OS, CPU-only in-process inference.
- No paid API baseline was run: VideoDB and Gemini comparisons are modeled from
  published pricing (Gemini not modeled).
- VideoIndex and the conventional local video pipeline are audited but not
  measured against OpenSense beyond the STT comparison.
