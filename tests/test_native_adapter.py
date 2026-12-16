"""Tests for the additive Python adapter around the native Rust binary."""

from __future__ import annotations

import json
import subprocess

import pytest

from openvision import native


def _completed(args, returncode=0, stdout="", stderr=""):
    return subprocess.CompletedProcess(args=args, returncode=returncode, stdout=stdout, stderr=stderr)


def test_observe_builds_native_cli_args(monkeypatch):
    captured = {}

    def fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["kwargs"] = kwargs
        return _completed(cmd, stdout=json.dumps({"summary": "ok"}))

    monkeypatch.setattr(native, "find_binary", lambda: "openvision")
    monkeypatch.setattr(native.subprocess, "run", fake_run)

    result = native.observe(
        "video.mp4",
        question="what happened?",
        provider="local-managed",
        stt_provider="local-managed",
        model_dir=["models/a", "models/b"],
        transcribe=False,
        max_frames=3,
        force=True,
        timeout=42,
    )

    assert result == {"summary": "ok"}
    cmd = captured["cmd"]
    assert cmd[:2] == ["openvision", "--model-dir"]
    assert cmd.count("--model-dir") == 2
    assert cmd.index("observe") < cmd.index("video.mp4") < cmd.index("--json")
    assert "--question" in cmd and "what happened?" in cmd
    assert "--stt-provider" in cmd and "local-managed" in cmd
    assert "--no-transcribe" in cmd
    assert "--force" in cmd
    assert cmd[cmd.index("--max-frames") + 1] == "3"
    assert captured["kwargs"]["timeout"] == 42
    assert captured["kwargs"]["check"] is False
    assert captured["kwargs"]["text"] is True


def test_ask_and_transcribe_forward_provider_and_selection(monkeypatch):
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        return _completed(cmd, stdout=json.dumps({"answer": "yes"}))

    monkeypatch.setattr(native, "find_binary", lambda: "openvision")
    monkeypatch.setattr(native.subprocess, "run", fake_run)

    answer = native.ask("clip.mp4", "is there a dog?", provider="lmstudio", model="m1")
    assert answer["answer"] == "yes"
    assert calls[-1][:4] == ["openvision", "ask", "clip.mp4", "is there a dog?"]

    native.transcribe(
        "clip.mp4",
        provider="local-managed",
        model="ggml-base.en-q5_1",
        model_dir="models",
        device="cpu",
        language="en",
        from_time=1.5,
        to="0:03",
    )
    cmd = calls[-1]
    assert cmd[0] == "openvision"
    assert cmd[1:3] == ["--model-dir", "models"]
    assert "transcribe" in cmd
    assert cmd[cmd.index("--provider") + 1] == "local-managed"
    assert cmd[cmd.index("--model") + 1] == "ggml-base.en-q5_1"
    assert cmd[cmd.index("--from") + 1] == "1.5"
    assert cmd[cmd.index("--to") + 1] == "0:03"
    assert cmd[cmd.index("--language") + 1] == "en"


def test_structured_native_error_is_raised(monkeypatch):
    def fake_run(cmd, **kwargs):
        payload = {
            "error": "BACKEND_UNAVAILABLE",
            "message": "No local VLM model",
            "suggested_retry": {"action": "openvision models"},
        }
        return _completed(cmd, returncode=1, stdout=json.dumps(payload))

    monkeypatch.setattr(native, "find_binary", lambda: "openvision")
    monkeypatch.setattr(native.subprocess, "run", fake_run)

    with pytest.raises(native.NativeOpenVisionError) as excinfo:
        native.observe("clip.mp4", provider="local-managed")
    err = excinfo.value
    assert err.code == "BACKEND_UNAVAILABLE"
    assert err.message == "No local VLM model"
    assert err.suggested_retry == {"action": "openvision models"}
    assert err.returncode == 1


def test_timeout_error(monkeypatch):
    def fake_timeout(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=1)

    monkeypatch.setattr(native, "find_binary", lambda: "openvision")
    monkeypatch.setattr(native.subprocess, "run", fake_timeout)
    with pytest.raises(native.NativeOpenVisionError) as excinfo:
        native.probe("clip.mp4", timeout=1)
    assert excinfo.value.code == "TIMEOUT"


def test_missing_binary_error(monkeypatch):
    monkeypatch.delenv("OPENVISION_BIN", raising=False)
    monkeypatch.setattr(native.shutil, "which", lambda name: None)
    monkeypatch.setattr(native, "_repo_binary_candidates", lambda: [])
    with pytest.raises(native.NativeBinaryNotFound):
        native.find_binary()
    assert native.available() is False

    monkeypatch.setenv("OPENVISION_BIN", "/definitely/not/here/openvision")
    with pytest.raises(native.NativeBinaryNotFound):
        native.find_binary()


def test_models_and_sbom_and_memory_commands(monkeypatch):
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        return _completed(cmd, stdout=json.dumps({"ok": True}))

    monkeypatch.setattr(native, "find_binary", lambda: "openvision")
    monkeypatch.setattr(native.subprocess, "run", fake_run)

    native.models(["a", "b"])
    assert calls[-1][:2] == ["openvision", "models"]
    assert calls[-1][-3:] == ["a", "b", "--json"]

    native.memory_search("error", video="clip.mp4", limit=4)
    cmd = calls[-1]
    assert cmd[:4] == ["openvision", "memory", "search", "error"]
    assert cmd[cmd.index("--video") + 1] == "clip.mp4"
    assert cmd[cmd.index("--limit") + 1] == "4"

    native.sbom()
    assert calls[-1] == ["openvision", "sbom", "--json"]

    def fake_markdown(cmd, **kwargs):
        calls.append(cmd)
        return _completed(cmd, stdout="# Third-Party Licenses\n")

    monkeypatch.setattr(native.subprocess, "run", fake_markdown)
    text = native.sbom(licenses=True)
    assert text.startswith("# Third-Party Licenses")
    assert calls[-1] == ["openvision", "sbom", "--licenses"]
