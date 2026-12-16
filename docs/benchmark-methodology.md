# Benchmark Methodology

## Scope

The benchmark harness measures the native Rust `observe` pipeline with the
`raw` backend (no VLM, no transcription) on deterministic synthetic fixtures.
It reports stage timings separated into `probe` and `decode_select` and the
total wall time observed by the harness. Model inference and speech latency are
**not** included in the raw-frame reports in `benchmarks/reports/`; a separate
real-model validation (SmolVLM-500M + Parakeet) and legacy baseline are
recorded in `benchmarks/reports/real/` and `benchmarks/reports/legacy-baseline.json`
and summarized below.

## Fixtures

All fixtures live in `benchmarks/fixtures/` and are original works under the
repository MIT license. No third-party media is redistributed. Most fixtures
are generated locally from FFmpeg `lavfi` sources by the Rust generator
(`cargo run --example generate_fixtures`, source
`examples/generate_fixtures.rs`). SHA-256 checksums and byte sizes are recorded
in `benchmarks/fixtures/CHECKSUMS.txt` and verified by a Rust integration test.

| Fixture | Description |
|---------|-------------|
| `screen_recording.mp4` | 20 s 1280x720 30 fps H.264 CFR, synthetic dashboard, red error dialog at 12 s, green box at 14 s, 440 Hz tone audio |
| `static_slide.mp4` | 15 s 1280x720 30 fps static slide, no audio |
| `rotated_phone.mp4` | 10 s 640x360 coded, rotation 270 (display 360x640), box appears at 5 s, no audio |
| `vfr_capture.mp4` | 18 s 640x360 variable frame rate (10 fps then 30 fps), 240 frames, boxes at 3 s and 9 s, no audio |
| `silent_clip.mp4` | 8 s 640x360 30 fps with brief colored boxes, no audio |
| `still.png` | 1280x720 PNG still |
| `ocr_card.png` | 1280x720 PNG still rendered in Rust with bitmap text: white `ERROR 503` on the upper line and amber `SERVER DOWN` below on a dark background; ground truth and gates in `benchmarks/scenarios/ocr-card.json` |
| `audio_only.m4a` | 12 s AAC tone, no video (probe succeeds; observe fails with `MEDIA_ERROR` as expected) |
| `corrupted.mp4` | Malformed MP4 missing moov atom (fails with `PROBE_FAILED`, exit 1) |
| `spoken_slides.mp4` | 16.89 s 640x360 30 fps H.264 + AAC 16 kHz: pre-generated synthetic English narration and red/green/blue boxes at 2 s / 6 s / 11 s. Committed binary fixture with ground truth in `benchmarks/scenarios/spoken-slides.json`; left untouched by `generate_fixtures`. |

Scenario definitions, event annotations, expected probe metadata and quality
gates are in `benchmarks/scenarios/<name>.json`.

## Procedure

```powershell
# From repository root with FFmpeg/ffprobe on PATH and Rust on PATH.
$env:OPENVISION_HOME = (Join-Path $PWD '.workspace\bench-home')
.\target\release\openvision.exe benchmark --scenario screen-recording `
  --mode balanced --repeats 5 --compare legacy --json --output benchmarks\reports
```

Each repeat calls the native probe and decode/select pipeline on the same
fixture in-process and records wall-clock milliseconds. The median is reported
as `median_*_ms` (p50); `p95_total_ms` is reported across repeats (with 5
repeats, this is the maximum sample; interpret accordingly). `selected_frames_per_second`
is `frames_selected / duration_seconds` for the fixture.

`--compare legacy` runs `python -m openvision probe <fixture> --json` three
times via `.venv\Scripts\python.exe` (falling back to `python`) and records
subprocess wall time. Its scope is a legacy probe-only baseline including
Python startup, **not** a full observe comparison. If no Python interpreter is
available the comparison is recorded with `status: "unavailable"` rather than a
fabricated number.

## Recorded results

Environment: Windows x86_64, 22 logical cores, 3127 MB available RAM reported at
benchmark time, NVIDIA GeForce RTX 4050 Laptop GPU (detected, not used for
execution), FFmpeg/ffprobe 9.0.1 essentials, OpenVision 2.0.0-beta.1 release
build, mode `balanced`, 5 repeats each. Raw reports are stored verbatim in
`benchmarks/reports/`.

| Scenario | Probe median (ms) | Decode/select median (ms) | Total median (ms) | Total p95 (ms, n=5) | Frames observed | Frames selected | Coverage % |
|----------|------------------:|--------------------------:|------------------:|-------------------:|----------------:|----------------:|-----------:|
| screen-recording | 50.1 | 452.3 | 504.0 | 525.5 | 40 | 5 | 97.5 |
| static-slide | 110.7 | 644.9 | 762.3 | 812.7 | 30 | 3 | 96.7 |
| rotated | 104.5 | 388.7 | 496.2 | 529.9 | 20 | 3 | 95.0 |
| vfr | 101.4 | 439.3 | 550.9 | 585.3 | 36 | 5 | 97.2 |
| silent | 104.3 | 418.7 | 521.6 | 584.1 | 16 | 6 | 93.8 |
| image | 0.3 | 150.4 | 153.9 | 163.4 | 1 | 1 | 0.0 |

(`image` has duration 0, so coverage is defined as 0; probe is skipped or
near-zero in the image path and the 150 ms covers image decode/selection.)

Legacy comparison recorded for `screen-recording`:

| Metric | Value |
|--------|-------|
| Legacy command | `python -m openvision probe <fixture> --json` |
| Interpreter | `.venv\Scripts\python.exe` |
| Runs (ms) | 5048.98, 1597.46, 1191.84 |
| Median (ms) | 1597.46 |
| Native `probe` median (ms) | 50.1 (same fixture) |
| Scope caveat | Probe-only legacy subprocess wall time including Python startup; not comparable to a full observe run or model inference |

A legacy `observe` baseline was captured separately on the synthetic
`spoken_slides.mp4` fixture with the same local VLM/STT servers; see
`benchmarks/reports/legacy-baseline.json` and the real-model section below. It
is a single-machine synthetic baseline, not a real-world corpus baseline.

## Selection quality check (measured frame timestamps)

Recorded selected frame timestamps from debug CLI runs with
`observe --raw-frames --no-transcribe --json --force`:

| Fixture | Selected timestamps (s) | Critical event(s) | Hit within 0.5 s? |
|---------|-------------------------|-------------------|-------------------|
| screen_recording.mp4 | 0, 10, 12, 14 (4 frames in an earlier run); benchmark balanced run selected 5 frames covering 97.5% | red dialog at 12 s; green box at 14 s | Yes: 12 and 14 selected |
| static_slide.mp4 | 0, 7.5, 15 (3 frames) | none | n/a |
| rotated_phone.mp4 | 0, 5, 10 (3 frames) | blue box at 5 s | Yes: 5 selected |
| vfr_capture.mp4 | 0, 3, 9, 13.5, 17.5 (5 frames) | green at 3 s; orange at 9 s | Yes: both selected; timestamps monotonic |
| silent_clip.mp4 | 0, 1.5, 3, 4, 6, 7.5 (6 frames) | red 1-3 s; green 4-6 s | Yes: frames inside both intervals |
| still.png | 0 (1 frame) | none | n/a |

This is a small synthetic regression set, not a general quality benchmark.

## Real-model validation and legacy baseline (2026-12-15)

### Setup

- **VLM:** `llama-server.exe` build 12211 (Windows CUDA 12.4 package) serving
  `SmolVLM-500M-Instruct-Q8_0.gguf` + `mmproj-SmolVLM-500M-Instruct-Q8_0.gguf`
  from `ggml-org/SmolVLM-500M-Instruct-GGUF` on `127.0.0.1:8080/v1` with
  `-ngl 99 -c 4096`. `--list-devices` reported `CUDA0: NVIDIA GeForce RTX 4050
  Laptop GPU (6140 MiB)` and `nvidia-smi` listed `llama-server` as a GPU
  compute process (~963 MiB total GPU memory at idle), so the VLM ran with GPU
  offload. The model files under `models/smolvlm-500m/` are not committed
  (models/ is gitignored).
- **STT (Parakeet harness):** `benchmarks/tools/parakeet_stt_server.py` using
  the repository's existing `models/parakeet-tdt-0.6b-v3-int8` via
  `sherpa-onnx` CPU provider (4 threads) on `127.0.0.1:8081`, exposing
  `/inference` (whisper.cpp style) and `/v1/audio/transcriptions` (OpenAI
  style). The Rust release binary used
  `OPENVISION_STT_URL=http://127.0.0.1:8081` and
  `OPENVISION_STT_MODEL=parakeet-tdt-0.6b-v3-int8`.
- **STT (real whisper.cpp binary):** `whisper-server.exe` from whisper.cpp
  release `b5907` (`whisper-bin-x64.zip`, SHA-256
  `ecca07b277d943e9b9f4712856a144b857271a6b333104e511e1988e80db582b`, CPU
  build) serving `ggml-base.en-q5_1.bin` (59,721,011 bytes, SHA-256
  `4baf70dd0d7c4247ba2b81fafd9c01005ac77c2f9ef064e00dcf195d0e2fdd2f`) on
  `127.0.0.1:8082` with `-t 4`. No Python wrapper was involved. The server log
  reports CPU backend (`ggml-cpu-alderlake.dll`), 4 threads, no GPU.
- **Fixture and ground truth:** `benchmarks/fixtures/spoken_slides.mp4` is a
  pre-generated committed synthetic fixture (offline-synthesized English
  narration plus FFmpeg video); reference transcript and event annotations are
  in `benchmarks/scenarios/spoken-slides.json`.
- **Harness:** `benchmarks/tools/benchmark_legacy.py` runs both CLIs via
  subprocess with separate `OPENVISION_HOME` directories and records wall-clock
  milliseconds; `benchmarks/tools/evaluate_quality.py` computes critical-event
  recall and WER using the scenario's stated normalization (casefold, strip
  punctuation, map number words two/six/eleven to 2/6/11). Raw sample outputs
  and quality reports are in `benchmarks/reports/real/`; the full machine-readable
  summary is `benchmarks/reports/legacy-baseline.json`.
- **Environment caveat:** the Windows host had other applications running and
  the two local model servers alive during all runs. No CPU pinning or thermal
  control was applied, so prepare for variance, especially on cold legacy runs.

### Result 1: raw-evidence observe (no models), 3 repeats each

Legacy command: `python -m openvision observe <fixture> --raw-frames --json`.

> Note: the legacy Python implementation was removed in 2.0.0. Commands in this
> document that invoke `python -m openvision` describe how the recorded reports
> under `benchmarks/reports/` were produced; they no longer run from this
> repository.
Native command: `openvision observe <fixture> --raw-frames --no-transcribe --json --force`.
All values are CLI subprocess wall time in ms (median of 3; full run lists in
the JSON report). Legacy sampled 1 frame (0% coverage) on every video fixture
and 0 frames on the image; native sampled event-bearing frames (see selection
table above).

| Fixture | Legacy median (ms) | Legacy frames / coverage | Native median (ms) | Native frames / coverage |
|---------|-------------------:|--------------------------|-------------------:|--------------------------|
| screen_recording.mp4 | 1920.9 | 1 / 0% | 1093.1 | 5 / 97.5% |
| static_slide.mp4 | 2336.7 | 1 / 0% | 1060.2 | 3 / 96.7% |
| rotated_phone.mp4 | 2938.6 | 1 / 0% | 552.4 | 3 / 95.0% |
| vfr_capture.mp4 | 2415.1 | 1 / 0% | 660.3 | 5 / 97.2% |
| silent_clip.mp4 | 1855.1 | 1 / 0% | 598.2 | 6 / 93.8% |
| still.png | 9235.1 | 0 / n/a | 131.4 | 1 / 0% (duration 0) |

First-run legacy raw timings were 10.8-17.9 s on several fixtures (cold
startup initialization in the legacy process), then settled; the medians above
still include the noise of only 3 runs. These CLI timings include cache/artifact
writes and JSON output, and are larger than the in-process benchmark harness
totals in the table above.

### Result 2: real VLM + STT end-to-end on `spoken_slides.mp4`

Native full command: `openvision observe benchmarks/fixtures/spoken_slides.mp4
--provider openai-compatible --base-url http://127.0.0.1:8080/v1 --model smolvlm --json`
with `OPENVISION_STT_URL` set, `--force` (no cache). 3 repeats:

- Wall time: 6091.2, 6066.8, 4176.1 ms; median 6066.8 ms.
- Sampling: 6 of 34 decoded frames, 97.7% coverage, max gap 5.5 s; selected
  timestamps 0, 2, 6, 8.5, 11, 16.5 s (includes all three critical event times).
- Stages on the last run: probe 173.6 ms, decode/select 625.6 ms, VLM 6 calls,
  STT 1 call; VLM and STT overlapped (inference stage 3323.1 ms while visual
  and transcription both ~3.3 s; total internal 4129.1 ms).
- Tokens on the last run: 1214 prompt, 134 completion, 1348 total (the model
  output length varies between runs; an earlier run produced 2637 total tokens).
  Token counts are as reported by the llama.cpp usage block.
- Quality (`quality-spoken-slides.json`): critical event recall 3/3 = 1.0;
  visual keyword match on event frames 3/3 (red at 2 s, green at 6 s, blue at
  11 s); STT WER 0.0 after number-word normalization (32 reference tokens;
  unnormalized output says "2/6/11 seconds").
- Caveat: the 500M VLM produced a hallucinated UI description for frame 0 (no
  boxes yet) and located the red box loosely, so 3/3 keyword match is a tiny
  smoke-level quality check, not a general VLM quality claim. The harness STT
  server returns one whole-clip segment; native `transcribe` therefore reports
  1 segment with `confidence: null` while legacy Parakeet splits into 4
  sentence segments.

### Result 2b: standalone whisper.cpp server binary on `spoken_slides.mp4`

- `openvision transcribe benchmarks/fixtures/spoken_slides.mp4 --json` with
  `OPENVISION_STT_URL=http://127.0.0.1:8082` (POST `<base>/inference`, real
  `whisper-server.exe` b5907 + `ggml-base.en-q5_1.bin`, CPU 4 threads), 3
  runs: exit 0 each; wall 5668.6, 3647.0, 4029.7 ms; median 4029.7 ms
  (first run includes whisper server warmup). Output has 5 timestamped
  segments (0-2.86, 2.86-6.1, 6.1-9.42, 9.42-12.84, 12.84-16.5 s) whose text
  matches the reference; WER 0.0 (32/32 tokens after number normalization).
  Saved outputs: `benchmarks/reports/real/transcribe-whisper-server.json`,
  `quality-whisper-server-transcribe.json`.
- `openvision observe benchmarks/fixtures/spoken_slides.mp4 --raw-frames
  --json --force` with the same STT endpoint and model label
  `ggml-base.en-q5_1.bin`: exit 0, 3998.4 ms wall; transcription stage
  completed in 3426.4 ms (1 call, backend `whisper-server`), 5 audio segments,
  WER 0.0; probe 91.3 ms, decode/select 390.1 ms, total internal 3911.5 ms.
  Saved outputs: `benchmarks/reports/real/observe-raw-whisper-server.json`,
  `quality-whisper-server-observe.json`.
- Summary with binary/model hashes and commands:
  `benchmarks/reports/real/whisper-server-validation.json`.
- Note: this whisper.cpp build did not implement `/v1/audio/transcriptions`
  (404), so only the `/inference` adapter path was validated against a real
  whisper.cpp server. No whisper.cpp GPU build was tested; this run used CPU.

### Result 3: legacy Python baseline on the same fixture and servers

- `python -m openvision observe spoken_slides.mp4 --json` (default, one run):
  73392.7 ms, 1 frame, 0% coverage, 0/3 critical recall, 0/3 visual keywords;
  STT text matched (WER 0.0 in the `--no-diarize` sample below). The diarization
  stage failed because it required a Hugging Face token that is not configured,
  and wall time includes that failed attempt. Tokens: 1968 total (583 prompt,
  1385 completion).
- `python -m openvision observe spoken_slides.mp4 --no-diarize --json` (one
  run): 29626.0 ms, 1 frame, 0% coverage, 0/3 critical recall; 4 STT segments,
  WER 0.0; tokens 1058 total (581 prompt, 477 completion).
- Default-selection VLM comparison (no transcription): legacy 10533.2 ms,
  1 frame at 0 s, 0/3 recall, 1109 tokens; native 2922.2 ms, 6 frames (0, 2,
  6, 8.5, 11, 16.5 s), 3/3 recall, 1728 tokens. The legacy default frame
  extractor selected only the first frame on these synthetic low-motion
  fixtures, so its miss is a legacy selection limitation on this fixture, not
  evidence that legacy cannot understand events when given the right frames.
- Equal-evidence forced timestamps (`--timestamps 0,2,6,11 --no-transcribe
  --max-tokens 256`, 3 runs): legacy median 1674.1 ms (runs 13281.3, 1674.1,
  1665.5 ms; tokens on last run 1699 total) vs native median 1901.9 ms (runs
  1774.0, 1901.9, 1913.0 ms; 4 frames via `--max-frames 4`, tokens on last run
  1184 total). Both achieved 3/3 recall and 3/3 visual keywords. Native was
  slightly slower here; prompts and completion lengths differ (legacy uses its
  own longer prompt, native uses a concise prompt), so this is not a pure HTTP
  client comparison.
- `transcribe` comparison on `spoken_slides.mp4` with the same Parakeet model:
  legacy in-process cold CLI: 8102.2, 19712.3, 25965.6, 22132.2 ms (median
  20922.25 ms; high variance while both model servers were running; each fresh
  process reloads the model); native against the warm HTTP harness: 3405.4,
  3325.5, 3048.8 ms (median 3325.5 ms). WER 0.0 for both. The native adapter
  benefits from a persistent model server here; it does not prove faster
  in-process inference.

### Result 4: real-model `ask` / OCR card (`ocr_card.png`)

Fine-tuned fixture `benchmarks/fixtures/ocr_card.png` (synthetic 1280x720 PNG,
white `ERROR 503` upper line, amber `SERVER DOWN` lower line; ground truth and
gates in `benchmarks/scenarios/ocr-card.json`) was run against the same
SmolVLM-500M-Instruct `llama-server` on `127.0.0.1:8080/v1` with the debug
native binary (fresh, `--force --json --max-frames 1`) and the untouched legacy
Python CLI (`--provider llamacpp --json`, `OPENVISION_VLM_BASE_URL`). Commands:

- Native: `openvision ask benchmarks/fixtures/ocr_card.png "<question>"
  --provider openai-compatible --base-url http://127.0.0.1:8080/v1 --model
  smolvlm --force --json --max-frames 1`
- Native read-text: `openvision observe benchmarks/fixtures/ocr_card.png
  --read-text --no-transcribe --provider openai-compatible --base-url
  http://127.0.0.1:8080/v1 --model smolvlm --force --json`
- Legacy: `python -m openvision ask benchmarks/fixtures/ocr_card.png
  "<question>" --provider llamacpp --json` and `python -m openvision observe
  benchmarks/fixtures/ocr_card.png --provider llamacpp --read-text
  --no-transcribe --json`

| Run | Report | Result (exit 0 for all) | Gate |
|-----|--------|-------------------------|------|
| Native ask Q1 "What exact error text and status code are shown in the image?" | `ask-ocr-q1-native.json` | `description: "Server Down."`, 238 total tokens | FAIL: expected `ERROR`, `503`; neither present |
| Native ask Q2 "What message appears on the lower line of the image?" | `ask-ocr-q2-native.json` | `description: "Server Down."`, 236 total tokens | PASS for `SERVER`/`DOWN` (case-insensitive) but misses Q1 gate; answer accuracy 1/2 |
| Native `observe --read-text` | `observe-readtext-ocr-native.json` | `description: "Server down."`, `text_detected: []`, `stages.text_reading = completed (vlm_prompt)`, 276 total tokens | FAIL: OCR strings 1/2 (case-insensitive `SERVER DOWN` appears in the description as "Server down."; `ERROR 503` missing) |
| Native plain `observe` | `observe-ocr-native.json` | `description: "Server down."`, 250 total tokens | n/a (no read-text) |
| Legacy ask Q1 / Q2 | `ask-ocr-q1-legacy.json`, `ask-ocr-q2-legacy.json` | both `"The server is down."` (263 / 261 total tokens) | FAIL Q1 (`ERROR`/`503` missing); PASS Q2 (`server`/`down` present); legacy `text_detected` empty |
| Legacy `observe --read-text` | `observe-readtext-ocr-legacy.json` | `"The server is down."`, `text_detected: []`, 301 total tokens | FAIL: OCR strings 0/2 ("The server is down." does not contain the contiguous strings `ERROR 503` or `SERVER DOWN`) |

Machine-readable gate evaluation: `cargo run --locked --example evaluate_ocr`
reads `benchmarks/scenarios/ocr-card.json` and the reports above and writes
`benchmarks/reports/real/quality-ocr-card.json` (pure Rust, no network/model
needed). It computes answer accuracy 1/2 (0.5) and OCR string accuracy 0.5 for
native, and answer accuracy 1/2 (0.5) and OCR string accuracy 0.0 for legacy;
both variants fail the 1.0 thresholds and `overall.passed` is `false`.

Interpretation: the 500M SmolVLM model ignored the large synthetic `ERROR 503`
line in all native and legacy prompts; this is a model-capability failure on
the OCR gate, not a runtime crash (all commands exited 0, produced the legacy
JSON shape, and `--read-text` correctly parsed `Visible text:` when a mock VLM
emitted one, as covered by the image integration test). The OCR/answer gate in
`benchmarks/scenarios/ocr-card.json` remains failed with this model; stronger
VLMs were not tested. No token or latency speedup claim is derived from these
single runs.

### What these results do and do not establish

- Established on this machine: real local VLM (SmolVLM-500M Q8 via llama.cpp
  CUDA offload) and real local STT (Parakeet TDT 0.6B v3 INT8 via sherpa-onnx
  CPU over HTTP, and whisper.cpp `whisper-server.exe` b5907 + `ggml-base.en-q5_1`
  on CPU over `/inference`) complete end-to-end through the native release binary with
  measured latency, call counts, tokens, frame coverage and quality on one
  synthetic annotated fixture; the native runtime's perception/selection and
  raw media pipeline outperform the legacy default on this fixture set. Real
  VLM `ask`/`observe --read-text` on a still image executes and returns the
  legacy `ImageResult` shape, but the 500M model failed the synthetic OCR
  quality gate documented above.
- Not established: general VLM/STT accuracy, WER on real speech corpora,
  answer-correctness benchmarks beyond 3 keyword hits, OCR accuracy with
  capable VLMs, long videos, multiple models/backends, Linux/macOS local runs,
  FFmpeg hardware decode, whisper.cpp GPU builds or hosted OpenAI-style STT,
  real VLM `ask` on video, or MCP/Python bindings. Do not generalize these
  numbers beyond the recorded synthetic set.

## Limitations and honesty notes

- With 5 repeats, p95 equals the maximum and has weak statistical meaning.
- Timings include process startup of FFmpeg/ffprobe per run and were taken on
  one machine under light load; no CPU pinning or thermal control was applied.
- First-evidence latency, RSS, VRAM, model load time, call count, tokens and
  remote cost are not measured by the raw-frame benchmark.
- The `--compare legacy` baseline measures `probe` only.
- No benchmark claims are made for Linux, macOS, GPU media decoding, or
  VLM/STT backends other than the single SmolVLM-500M llama.cpp and Parakeet
  HTTP harness configurations described above.
