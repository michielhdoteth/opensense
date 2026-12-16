"""Evaluate recorded OpenVision JSON outputs against scenario annotations.

Computes:
  - critical-event recall: an annotated event is recalled when a selected
    timeline frame timestamp falls inside [start - tolerance, end + tolerance]
  - word error rate (WER) for spoken-slides against the reference transcript,
    using the scenario's stated normalization (casefold, number words mapped
    to digits, punctuation stripped, whitespace collapsed)

Usage:
  python benchmarks/tools/evaluate_quality.py --scenario spoken-slides \
      --observe benchmarks/reports/real/observe-real-vlm-stt.json \
      --transcript benchmarks/reports/real/transcribe-parakeet.json
"""
import argparse
import json
import re
from pathlib import Path

NUMBER_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10", "eleven": "11", "twelve": "12",
}


def normalize(text: str) -> list[str]:
    text = text.casefold()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    tokens = []
    for tok in text.split():
        tokens.append(NUMBER_WORDS.get(tok, tok))
    return tokens


def wer(reference: str, hypothesis: str) -> float:
    ref = normalize(reference)
    hyp = normalize(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cost = 0 if r == h else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[-1] / len(ref)


def _entry_time(item: dict):
    for key in ("time_seconds", "timestamp"):
        value = item.get(key)
        if isinstance(value, (int, float)):
            return float(value)
    return None


def visual_entries(observe: dict) -> list[tuple[float, str]]:
    entries = []
    for item in observe.get("timeline", []) or []:
        if item.get("modality") == "audio" or item.get("evidence_kind") == "transcript":
            continue
        ts = _entry_time(item)
        if ts is not None:
            entries.append((ts, str(item.get("observation") or "")))
    if not entries:
        for item in observe.get("raw_frames", []) or []:
            ts = _entry_time(item)
            if ts is not None:
                entries.append((ts, str(item.get("observation") or "")))
    return entries


def selected_timestamps(observe: dict) -> list[float]:
    return sorted({ts for ts, _ in visual_entries(observe)})


def evaluate_events(scenario: dict, observe: dict) -> dict:
    entries = visual_entries(observe)
    times = sorted({ts for ts, _ in entries})
    events = []
    for ev in scenario.get("annotations", {}).get("events", []):
        tol = float(ev.get("tolerance_seconds", 0.0))
        lo, hi = float(ev["start_seconds"]) - tol, float(ev["end_seconds"]) + tol
        hits = [t for t in times if lo <= t <= hi]
        keyword = ev.get("visual_keyword")
        keyword_match = None
        if keyword is not None:
            observations = [obs.casefold() for ts, obs in entries if lo <= ts <= hi]
            keyword_match = any(keyword.casefold() in obs for obs in observations)
        event = {
            "id": ev["id"],
            "critical": bool(ev.get("critical", False)),
            "start_seconds": ev["start_seconds"],
            "end_seconds": ev["end_seconds"],
            "tolerance_seconds": tol,
            "recalled": bool(hits),
            "matching_timestamps": hits[:3],
        }
        if keyword is not None:
            event["visual_keyword"] = keyword
            event["visual_keyword_match"] = keyword_match
        events.append(event)
    critical = [e for e in events if e["critical"]]
    recalled = [e for e in critical if e["recalled"]]
    keyword_events = [e for e in critical if e.get("visual_keyword_match") is not None]
    keyword_matched = [e for e in keyword_events if e["visual_keyword_match"]]
    result = {
        "selected_timestamps": times,
        "events": events,
        "critical_total": len(critical),
        "critical_recalled": len(recalled),
        "critical_event_recall": (len(recalled) / len(critical)) if critical else None,
    }
    if keyword_events:
        result["visual_keyword_total"] = len(keyword_events)
        result["visual_keyword_matched"] = len(keyword_matched)
        result["visual_keyword_accuracy"] = len(keyword_matched) / len(keyword_events)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--observe")
    parser.add_argument("--transcript")
    parser.add_argument("--output")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    scenario_path = root / "benchmarks" / "scenarios" / f"{args.scenario}.json"
    scenario = json.loads(scenario_path.read_text(encoding="utf-8"))
    report = {"scenario": args.scenario, "fixture": scenario.get("fixture")}

    if args.observe:
        observe = json.loads(Path(args.observe).read_text(encoding="utf-8"))
        report["events"] = evaluate_events(scenario, observe)
        report["sampling"] = observe.get("sampling")
        report["timings"] = observe.get("timings")
        report["cached"] = observe.get("cached")
        report["vlm_calls"] = (observe.get("stages", {}).get("visual") or {}).get("calls")
        report["stt_calls"] = (observe.get("stages", {}).get("transcription") or {}).get("calls")

    if args.transcript:
        transcript = json.loads(Path(args.transcript).read_text(encoding="utf-8"))
        reference = scenario.get("annotations", {}).get("transcript_reference")
        hypothesis = transcript.get("full_text") or transcript.get("text") or ""
        if not hypothesis and isinstance(transcript.get("audio_segments"), list):
            hypothesis = " ".join(
                str(seg.get("text") or "") for seg in transcript["audio_segments"]
            )
        if reference is not None:
            report["wer"] = {
                "reference": reference,
                "hypothesis": hypothesis,
                "reference_tokens": len(normalize(reference)),
                "hypothesis_tokens": len(normalize(hypothesis)),
                "wer": round(wer(reference, hypothesis), 4),
            }
        report["transcript_language"] = transcript.get("language")
        report["transcript_segments"] = len(transcript.get("segments") or [])

    text = json.dumps(report, indent=2)
    print(text)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
