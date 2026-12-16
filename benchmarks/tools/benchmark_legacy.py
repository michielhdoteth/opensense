"""Reproducible legacy vs native baseline harness for OpenVision 2.0 beta.

Measures, on this machine with the local SmolVLM-500M-Instruct llama.cpp server
and the local Parakeet TDT 0.6B v3 HTTP server:
  1. raw-evidence observe (no model) legacy vs native across synthetic fixtures
  2. equal-evidence VLM observe on spoken_slides (forced timestamps 0,2,6,11)
  3. default-selection quality on spoken_slides (legacy vs native)
  4. full native observe with real VLM + real STT, and one legacy full run

Writes benchmarks/reports/legacy-baseline.json. No numbers are synthesized:
every value is parsed from a subprocess output or wall-clock measurement.
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = [
    "screen_recording.mp4",
    "static_slide.mp4",
    "rotated_phone.mp4",
    "vfr_capture.mp4",
    "silent_clip.mp4",
    "still.png",
    "spoken_slides.mp4",
]
MEDIA_ONLY_FIXTURES = [f for f in FIXTURES if f != "spoken_slides.mp4"]


def run(cmd, env, timeout=300):
    started = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    payload = None
    try:
        payload = json.loads(proc.stdout)
    except Exception:  # noqa: BLE001
        payload = None
    return proc, elapsed_ms, payload


def summarize(payload):
    if not isinstance(payload, dict):
        return {}
    sampling = payload.get("sampling") or {}
    visual = (payload.get("stages") or {}).get("visual") or {}
    transcript = (payload.get("stages") or {}).get("transcription") or {}
    timeline = payload.get("timeline") or []
    return {
        "frames": sampling.get("frames", len(payload.get("raw_frames") or timeline)),
        "coverage_percent": sampling.get("coverage_percent"),
        "timeline_entries": len(timeline),
        "tokens": payload.get("tokens"),
        "timings": payload.get("timings"),
        "visual_calls": visual.get("calls", visual.get("frames")),
        "visual_duration_ms": visual.get("duration_ms"),
        "stt_calls": transcript.get("calls"),
        "stt_duration_ms": transcript.get("duration_ms"),
        "stt_text": (payload.get("audio_segments") or [{}])[0].get("text")
        if isinstance(payload.get("audio_segments"), list) and payload.get("audio_segments")
        else None,
        "selected_timestamps": [
            t.get("time_seconds")
            for t in timeline
            if isinstance(t, dict) and t.get("modality") != "audio" and isinstance(t.get("time_seconds"), (int, float))
        ],
    }


def event_recall(payload, scenario):
    times = []
    for item in payload.get("timeline", []) or []:
        if item.get("modality") == "audio" or item.get("evidence_kind") == "transcript":
            continue
        if isinstance(item.get("time_seconds"), (int, float)):
            times.append(float(item["time_seconds"]))
    if not times:
        for item in payload.get("raw_frames", []) or []:
            if isinstance(item.get("timestamp"), (int, float)):
                times.append(float(item["timestamp"]))
    events = []
    for ev in scenario["annotations"]["events"]:
        tol = float(ev.get("tolerance_seconds", 0.0))
        lo, hi = float(ev["start_seconds"]) - tol, float(ev["end_seconds"]) + tol
        hits = [t for t in times if lo <= t <= hi]
        events.append({"id": ev["id"], "critical": bool(ev.get("critical")), "recalled": bool(hits), "matching_timestamps": hits[:3]})
    critical = [e for e in events if e["critical"]]
    return {
        "events": events,
        "critical_total": len(critical),
        "critical_recalled": sum(1 for e in critical if e["recalled"]),
        "critical_event_recall": (sum(1 for e in critical if e["recalled"]) / len(critical)) if critical else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--python", default=str(ROOT / ".venv" / "Scripts" / "python.exe"))
    parser.add_argument("--native", default=str(ROOT / "target" / "release" / "openvision.exe"))
    parser.add_argument("--vlm-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--vlm-model", default="smolvlm")
    parser.add_argument("--stt-url", default="http://127.0.0.1:8081")
    parser.add_argument("--stt-model", default="parakeet-tdt-0.6b-v3-int8")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", default=str(ROOT / "benchmarks" / "reports" / "legacy-baseline.json"))
    args = parser.parse_args()

    legacy_home = ROOT / ".workspace" / "legacy-baseline-home"
    native_home = ROOT / ".workspace" / "native-baseline-home"
    real_samples = ROOT / "benchmarks" / "reports" / "real"
    legacy_home.mkdir(parents=True, exist_ok=True)
    native_home.mkdir(parents=True, exist_ok=True)
    real_samples.mkdir(parents=True, exist_ok=True)

    base_env = os.environ.copy()
    base_env.pop("OPENVISION_STT_URL", None)
    base_env.pop("OPENVISION_VLM_BASE_URL", None)
    legacy_env = {**base_env, "OPENVISION_HOME": str(legacy_home)}
    native_env = {**base_env, "OPENVISION_HOME": str(native_home)}
    vlm_legacy_env = {
        **legacy_env,
        "OPENVISION_VLM_BASE_URL": args.vlm_url,
        "OPENVISION_VLM_MODEL": args.vlm_model,
    }
    vlm_native_env = {
        **native_env,
        "OPENVISION_VLM_BASE_URL": args.vlm_url,
        "OPENVISION_VLM_MODEL": args.vlm_model,
    }
    stt_native_env = {
        **vlm_native_env,
        "OPENVISION_STT_URL": args.stt_url,
        "OPENVISION_STT_MODEL": args.stt_model,
    }
    stt_legacy_env = {**legacy_env, "OPENVISION_VLM_BASE_URL": args.vlm_url, "OPENVISION_VLM_MODEL": args.vlm_model}

    report = {
        "schema_version": "2.0",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": {
            "platform": sys.platform,
            "python": sys.version.split()[0],
            "native": args.native,
            "vlm_server": "llama-server (SmolVLM-500M-Instruct-Q8_0 + mmproj-Q8_0)",
            "vlm_endpoint": args.vlm_url,
            "vlm_model": args.vlm_model,
            "stt_server": "benchmarks/tools/parakeet_stt_server.py (sherpa-onnx Parakeet TDT 0.6B v3 INT8, CPU)",
            "stt_endpoint": args.stt_url,
            "stt_model": args.stt_model,
            "repeats": args.repeats,
        },
        "raw_observe_no_model": {},
        "equal_evidence_vlm": {},
        "default_selection_vlm": {},
        "full_observe_real_vlm_stt": {},
        "legacy_full_observe_once": {},
    }

    # 1. Raw-evidence observe without models.
    for name in MEDIA_ONLY_FIXTURES:
        fixture = f"benchmarks/fixtures/{name}"
        entry = {}
        for label, cmd, env in (
            (
                "legacy",
                [args.python, "-m", "openvision", "observe", fixture, "--raw-frames", "--json"],
                legacy_env,
            ),
            (
                "native",
                [args.native, "observe", fixture, "--raw-frames", "--no-transcribe", "--json", "--force"],
                native_env,
            ),
        ):
            walls, summaries = [], []
            last_proc = None
            for _ in range(args.repeats):
                proc, elapsed, payload = run(cmd, env)
                last_proc = proc
                if proc.returncode != 0 or payload is None:
                    entry[label] = {"error": proc.stderr[-400:], "exit_code": proc.returncode}
                    break
                walls.append(round(elapsed, 1))
                summaries.append(summarize(payload))
            else:
                entry[label] = {
                    "wall_ms": walls,
                    "median_wall_ms": round(statistics.median(walls), 1),
                    "frames": summaries[-1]["frames"],
                    "coverage_percent": summaries[-1]["coverage_percent"],
                }
        report["raw_observe_no_model"][name] = entry
        print(f"[raw] {name}: legacy={entry.get('legacy', {}).get('median_wall_ms')}ms native={entry.get('native', {}).get('median_wall_ms')}ms", flush=True)

    scenario = json.loads((ROOT / "benchmarks" / "scenarios" / "spoken-slides.json").read_text(encoding="utf-8"))
    spoken = "benchmarks/fixtures/spoken_slides.mp4"

    # 2. Equal-evidence VLM: forced timestamps, capped frames, same max tokens.
    equal_entry = {"command_legacy": "python -m openvision observe spoken_slides.mp4 --no-transcribe --timestamps 0,2,6,11 --max-tokens 256 --json", "command_native": "openvision observe spoken_slides.mp4 --no-transcribe --timestamps 0,2,6,11 --max-frames 4 --max-tokens 256 --json"}
    legacy_cmd = [args.python, "-m", "openvision", "observe", spoken, "--no-transcribe", "--timestamps", "0,2,6,11", "--max-tokens", "256", "--json"]
    native_cmd = [args.native, "observe", spoken, "--no-transcribe", "--timestamps", "0,2,6,11", "--max-frames", "4", "--max-tokens", "256", "--provider", "openai-compatible", "--base-url", args.vlm_url, "--model", args.vlm_model, "--force", "--json"]
    for label, cmd, env in (("legacy", legacy_cmd, vlm_legacy_env), ("native", native_cmd, vlm_native_env)):
        walls, summaries, last_payload = [], [], None
        for i in range(args.repeats):
            proc, elapsed, payload = run(cmd, env, timeout=600)
            if proc.returncode != 0 or payload is None:
                equal_entry[label] = {"exit_code": proc.returncode, "stderr": proc.stderr[-400:]}
                break
            walls.append(round(elapsed, 1))
            summaries.append(summarize(payload))
            last_payload = payload
        else:
            equal_entry[label] = {
                "wall_ms": walls,
                "median_wall_ms": round(statistics.median(walls), 1),
                "frames": summaries[-1]["frames"],
                "tokens": summaries[-1]["tokens"],
                "visual_calls": summaries[-1]["visual_calls"],
                "visual_duration_ms": summaries[-1]["visual_duration_ms"],
                "timings": summaries[-1]["timings"],
                "quality": event_recall(last_payload, scenario),
            }
            (real_samples / f"vlm-equal-{label}.json").write_text(json.dumps(last_payload, indent=2), encoding="utf-8")
    report["equal_evidence_vlm"] = equal_entry
    print(f"[vlm-equal] {json.dumps({k: {kk: vv for kk, vv in (v or {}).items() if kk in ('median_wall_ms', 'frames', 'tokens')} for k, v in equal_entry.items() if isinstance(v, dict)}, ensure_ascii=False)}", flush=True)

    # 3. Default-selection quality (single run, no transcription to isolate visuals).
    default_entry = {"command_legacy": "python -m openvision observe spoken_slides.mp4 --no-transcribe --json", "command_native": "openvision observe spoken_slides.mp4 --no-transcribe --json"}
    legacy_cmd = [args.python, "-m", "openvision", "observe", spoken, "--no-transcribe", "--json"]
    native_cmd = [args.native, "observe", spoken, "--no-transcribe", "--provider", "openai-compatible", "--base-url", args.vlm_url, "--model", args.vlm_model, "--force", "--json"]
    for label, cmd, env in (("legacy", legacy_cmd, vlm_legacy_env), ("native", native_cmd, vlm_native_env)):
        proc, elapsed, payload = run(cmd, env, timeout=600)
        if proc.returncode != 0 or payload is None:
            default_entry[label] = {"exit_code": proc.returncode, "stderr": proc.stderr[-400:]}
        else:
            s = summarize(payload)
            default_entry[label] = {
                "wall_ms": round(elapsed, 1),
                "frames": s["frames"],
                "coverage_percent": s["coverage_percent"],
                "tokens": s["tokens"],
                "visual_calls": s["visual_calls"],
                "selected_timestamps": s["selected_timestamps"],
                "quality": event_recall(payload, scenario),
            }
            (real_samples / f"vlm-default-{label}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    report["default_selection_vlm"] = default_entry
    print(f"[vlm-default] legacy frames={default_entry.get('legacy', {}).get('frames')} native frames={default_entry.get('native', {}).get('frames')}", flush=True)

    # 4. Full native observe with real VLM + real STT, 3 repeats.
    full_cmd = [args.native, "observe", spoken, "--provider", "openai-compatible", "--base-url", args.vlm_url, "--model", args.vlm_model, "--force", "--json"]
    walls, summaries, last_payload = [], [], None
    for _ in range(args.repeats):
        proc, elapsed, payload = run(full_cmd, stt_native_env, timeout=600)
        if proc.returncode != 0 or payload is None:
            report["full_observe_real_vlm_stt"] = {"exit_code": proc.returncode, "stderr": proc.stderr[-400:]}
            break
        walls.append(round(elapsed, 1))
        summaries.append(summarize(payload))
        last_payload = payload
    else:
        report["full_observe_real_vlm_stt"] = {
            "command": "openvision observe spoken_slides.mp4 --provider openai-compatible --base-url ... --model smolvlm [STT via OPENVISION_STT_URL] --json",
            "wall_ms": walls,
            "median_wall_ms": round(statistics.median(walls), 1),
            "frames": summaries[-1]["frames"],
            "coverage_percent": summaries[-1]["coverage_percent"],
            "tokens": summaries[-1]["tokens"],
            "visual_calls": summaries[-1]["visual_calls"],
            "visual_duration_ms": summaries[-1]["visual_duration_ms"],
            "stt_calls": summaries[-1]["stt_calls"],
            "stt_duration_ms": summaries[-1]["stt_duration_ms"],
            "stt_text": summaries[-1]["stt_text"],
            "timings": summaries[-1]["timings"],
            "quality": event_recall(last_payload, scenario),
        }
        (real_samples / "observe-real-vlm-stt.json").write_text(json.dumps(last_payload, indent=2), encoding="utf-8")
    print(f"[full-native] median={report['full_observe_real_vlm_stt'].get('median_wall_ms')}ms", flush=True)

    # 5. One legacy full observe (default VLM + default Parakeet transcription).
    legacy_full_cmd = [args.python, "-m", "openvision", "observe", spoken, "--json"]
    proc, elapsed, payload = run(legacy_full_cmd, stt_legacy_env, timeout=900)
    if proc.returncode != 0 or payload is None:
        report["legacy_full_observe_once"] = {"exit_code": proc.returncode, "stderr": proc.stderr[-400:]}
    else:
        s = summarize(payload)
        report["legacy_full_observe_once"] = {
            "command": "python -m openvision observe spoken_slides.mp4 --json",
            "wall_ms": round(elapsed, 1),
            "frames": s["frames"],
            "coverage_percent": s["coverage_percent"],
            "tokens": s["tokens"],
            "visual_calls": s["visual_calls"],
            "stt_calls": s["stt_calls"],
            "stt_text": s["stt_text"],
            "selected_timestamps": s["selected_timestamps"],
            "quality": event_recall(payload, scenario),
        }
        (real_samples / "legacy-full-observe-spoken.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[legacy-full] wall={report['legacy_full_observe_once'].get('wall_ms')}ms", flush=True)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
