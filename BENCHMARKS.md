# BENCHMARKS

Reproducible measurement of OpenSense against baselines, plus an honest record
of what could and could not be measured. No number here is extrapolated or
fabricated; every claim names its source.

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

Verified on 2026-12-16 before any comparison. A baseline that cannot be run is
listed as unavailable instead of being estimated.

| Baseline | Verified | Runnable here | Why |
|---|---|---|---|
| VideoDB | Yes - commercial video perception/indexing API. Pricing published (free $20 credits, then file uploads $0.09/GB, transcription $0.01/min, scene processing $0.003/scene, search $1.50/1k queries, VLM tokens $0.0016-$0.00875/1k) | No | Needs an API key and paid credits; purchasing credits is not authorized |
| Gemini (native video) | Yes - frontier native video understanding | No | Needs an API key and paid quota; no credits authorized |
| VideoIndex | Yes - open-source (Apache-2.0) agentic video platform: Rust core, ONNX CPU/GPU, HTTP/SSE/MCP, Python/Node bindings. Published results: LVBench 84.1%, MINERVA 78.1% (vs Gemini agentic video 80.8% / 76.5%) | Not yet | Installable in principle; needs its own models, index build and GPU budget - not attempted in this pilot |
| Conventional local pipeline | Yes - FFmpeg 9.0.1, whisper.cpp `whisper-server` b5907, `llama-server` 12211 with a local VLM, YOLOv8-style ONNX detector, MobileSAM ONNX | Yes | All components present locally |
| OpenSense legacy pipeline | Recorded reports only | No | The Python implementation was removed from the repository in 2.0.0; 35 recorded JSON reports remain under `benchmarks/reports/` |

## Dataset audit

None of the requested datasets is present locally (the only Hugging Face
dataset cached is `Salesforce/wikitext`).

| Dataset | Evaluation | Practical here | Note |
|---|---|---|---|
| Video-MME | Audiovisual understanding | No | Tens of GB, gated on Hugging Face |
| LongVideoBench | Long-video understanding | No | Very large, gated |
| EgoSchema | Temporal reasoning | No | Large, gated |
| LibriSpeech | Transcription accuracy | No | ~60 GB |
| COCO | Object detection | Yes (downloaded) | val2017 images + annotations under `benchmarks/data/coco/` (gitignored) |
| DAVIS | Segmentation / tracking | Feasible | Under 1 GB |
| AMI Meeting Corpus | Speaker diarization | No | Very large, gated |

The pilot below therefore uses only the synthetic fixtures committed under
`benchmarks/fixtures/`. It is a harness validation, not a claim about
Video-MME-class performance.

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

All 8 cases passed their quality assertions (non-empty frame selection,
20 s duration within 0.1 s, audio detected). With 3 repeats the p95 equals the
maximum; treat spread as indicative only.

## COCO object detection (real dataset)

The in-process ONNX detector (`observe --dnn-model`) was evaluated on COCO
val2017 with the COCO-trained `models/yolo/yolov8n.onnx` weights, 640 input,
score threshold 0.001, COCO 101-point AP, crowd regions ignored.

Command:

```
cargo run --release --locked --features onnx --example evaluate_coco -- \
  --instances benchmarks/data/coco/annotations/instances_val2017.json \
  --images benchmarks/data/coco/val2017 --model models/yolo/yolov8n.onnx \
  --max-images 1000 --output benchmarks/results/coco-detection-1000.json
```

| Subset | mAP@[.5:.95] | mAP50 | Classes |
|---|---|---|---|
| 200 images | 0.3933 | 0.5395 | 76 |
| 1000 images | 0.3818 | 0.5348 | 80 |
| 4952 images (full val2017) | 0.3583 | 0.5180 | 80 |
| Published YOLOv8n (Ultralytics, full val2017) | 0.373 | 0.502 | 80 |

The published numbers are the reference implementation's; ours come from our
own decoding, NMS and box mapping in Rust. On the full set our AP is 0.0147
lower and AP50 0.016 higher than published - within about 4% relative AP,
consistent with export/NMS differences. This validates the native detector
integration against the reference; it is not a claim that OpenSense is better
than YOLO, because the weights are YOLOv8n's.

Not yet measured for COCO: instance segmentation (the SAM path is point-
prompted, not box-prompted, so COCO mask AP is out of reach without new
prompting support). Wall time: about 2 minutes for 1000 images on this
machine.

## Persistent perception (process once, query many times)

Not measured yet. The harness does not yet model multi-step cases
(index once, then 1/10/100/1000 queries), and the only queryable index path
(memory) needs real media and a running VLM server. Recorded earlier runs do
show the mechanism: a warm `serve` job reused pooled sidecars and dropped from
6.98 s to 3.67 s (`docs/architecture/overview.md`).

## Optimization ablation

Not measured yet. Implemented today and therefore ablatable: adaptive frame
selection, concurrent VLM/STT stages, session pooling, SAM 3 image/text
embedding caching, managed-sidecar reuse. Not implemented: hardware decode in
the binary, zero-copy processing, SIMD transforms, quantization, true
multi-image batching, persistent model residency across runs. These are marked
unimplemented, not estimated.

## Commercial economics

Not computed yet: the only costed baseline (VideoDB) cannot be run without
authorized credits, and electricity/compute costs need a measured power draw
that this laptop does not expose reliably. Local runs cost $0 in API charges
by construction.

## Hardware portability

Executed: Windows x86_64, CPU decode, CPU ONNX. The RTX 4050 was exercised
earlier through `llama-server` CUDA offload (recorded in
`benchmarks/reports/real/`), not by in-process kernels. Apple Silicon, AMD
GPUs and Linux/macOS real-model runs are unvalidated here.

## Failure analysis

- The first COCO run scored mAP50-95 0.0668 because predictions were mapped to
  COCO category ids as `class_index + 1`; COCO's 80 classes have non-contiguous
  ids (1..90). Mapping through the class name fixed it to 0.3933 (200 images).
- The two initial pilot "failures" were assertion-shape bugs in the harness
  (boolean `has_audio`, array `frames_selected`), fixed before the table above.
- `benchmark` reports `available_ram_mb: 1643` in its environment block; that
  is system-reported available memory at run time and is not used to derive
  any result.
- The SAM 3 text path is CPU-slow (~55 s image encoder, ~8 s decoder), so it is
  excluded from the pilot and remains a documented limitation.

## Reproduce

```
cargo build --release --locked
cargo run --release --locked --example run_benchmark_suite -- \
  --suite benchmarks/suites/pilot.json --output benchmarks/results/pilot
```

Suite format: JSON list of cases with `id`, optional `bin`, `args`,
`quality { field, contains[], min, max }`. Metrics are extracted from the
command's JSON output (`timings.*`, `sampling.*`, `tokens.total_tokens`,
`cached`). Any external CLI can be measured with `--bin`.

## Limitations

- Only COCO val2017 is present locally; the other datasets listed in the audit
  were not downloaded.
- One machine, one OS, CPU-only in-process inference.
- No paid API baseline was run: VideoDB and Gemini comparisons require
  authorized credits.
- VideoIndex and the conventional local pipeline are audited but not measured
  against OpenSense.
