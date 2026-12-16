"""Optional Python adapter for the native OpenVision 2.0 Rust binary.

This module is additive: it does not replace the legacy Python API in
``openvision.api``. Each function invokes the native ``openvision`` executable
with ``--json``, parses the result, and raises ``NativeOpenVisionError`` when
the command fails. No shell is used; arguments are passed as a list.

Typical use::

    from openvision import native

    result = native.observe("video.mp4", provider="local-managed", model_dir=["models"])
    hits = native.memory_search("error dialog")
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Mapping, Sequence

__all__ = [
    "NativeOpenVisionError",
    "NativeBinaryNotFound",
    "find_binary",
    "available",
    "doctor",
    "probe",
    "observe",
    "ask",
    "transcribe",
    "models",
    "memory_search",
    "memory_ask",
    "sbom",
]

_ENV_BIN = "OPENVISION_BIN"


class NativeOpenVisionError(RuntimeError):
    """Structured failure reported by the native OpenVision binary."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        suggested_retry: Any = None,
        returncode: int | None = None,
        stderr: str = "",
    ) -> None:
        self.code = code
        self.message = message
        self.suggested_retry = suggested_retry
        self.returncode = returncode
        self.stderr = stderr
        text = f"{code}: {message}"
        if suggested_retry is not None:
            text += f" (suggested_retry={suggested_retry!r})"
        super().__init__(text)


class NativeBinaryNotFound(NativeOpenVisionError):
    """Raised when the native OpenVision binary cannot be located."""

    def __init__(self, message: str) -> None:
        super().__init__("BINARY_NOT_FOUND", message)


def _repo_binary_candidates() -> list[Path]:
    root = Path(__file__).resolve().parent.parent
    names = ["openvision.exe", "openvision"] if os.name == "nt" else ["openvision", "openvision.exe"]
    candidates: list[Path] = []
    for profile in ("release", "debug"):
        for name in names:
            candidates.append(root / "target" / profile / name)
    return candidates


def find_binary() -> str:
    """Resolve the native binary from ``OPENVISION_BIN``, PATH, or local target dirs."""
    override = os.environ.get(_ENV_BIN, "").strip()
    if override:
        candidate = Path(override).expanduser()
        if candidate.is_file():
            return str(candidate)
        found = shutil.which(override)
        if found:
            return found
        raise NativeBinaryNotFound(
            f"{_ENV_BIN} points to {override!r}, which was not found. "
            "Build with `cargo build --release --locked` or point OPENVISION_BIN at the binary."
        )
    for name in ("openvision.exe", "openvision"):
        found = shutil.which(name)
        if found:
            return found
    for candidate in _repo_binary_candidates():
        if candidate.is_file():
            return str(candidate)
    raise NativeBinaryNotFound(
        "Native openvision binary not found. Set OPENVISION_BIN, add it to PATH, "
        "or run `cargo build --release --locked` from the repository root."
    )


def available() -> bool:
    """Return True when a native binary can be located."""
    try:
        find_binary()
        return True
    except NativeBinaryNotFound:
        return False


def _run(
    args: Sequence[str],
    *,
    timeout: float | None = None,
    env: Mapping[str, str] | None = None,
) -> Any:
    binary = find_binary()
    cmd = [binary, *args]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=None if env is None else {**os.environ, **env},
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise NativeOpenVisionError(
            "TIMEOUT",
            f"Native command timed out after {timeout} seconds: {' '.join(cmd)}",
            stderr=(exc.stderr or "") if isinstance(exc.stderr, str) else "",
        ) from exc
    except OSError as exc:
        raise NativeOpenVisionError("EXECUTION_FAILED", f"Could not run {binary!r}: {exc}") from exc

    stdout = (proc.stdout or "").strip()
    stderr = (proc.stderr or "").strip()
    parsed: Any = None
    if stdout:
        try:
            parsed = json.loads(stdout)
        except json.JSONDecodeError:
            parsed = None

    if proc.returncode != 0:
        if isinstance(parsed, Mapping) and "error" in parsed:
            raise NativeOpenVisionError(
                str(parsed.get("error", "UNKNOWN")),
                str(parsed.get("message", "")),
                suggested_retry=parsed.get("suggested_retry"),
                returncode=proc.returncode,
                stderr=stderr,
            )
        detail = stderr or stdout or f"exit code {proc.returncode}"
        raise NativeOpenVisionError(
            "NATIVE_COMMAND_FAILED",
            detail,
            returncode=proc.returncode,
            stderr=stderr,
        )
    if parsed is None:
        raise NativeOpenVisionError(
            "INVALID_OUTPUT",
            f"Native command did not return valid JSON: {stdout[:200]!r}",
            returncode=proc.returncode,
            stderr=stderr,
        )
    return parsed


def _add_flag(args: list[str], flag: str, enabled: bool) -> None:
    if enabled:
        args.append(flag)


def _add_option(args: list[str], flag: str, value: Any) -> None:
    if value is not None:
        args.extend([flag, str(value)])


def _add_model_dirs(args: list[str], model_dir: Sequence[str | os.PathLike[str]] | str | os.PathLike[str] | None) -> None:
    if model_dir is None:
        return
    if isinstance(model_dir, (str, os.PathLike)):
        dirs = [model_dir]
    else:
        dirs = list(model_dir)
    for directory in dirs:
        args.extend(["--model-dir", os.fspath(directory)])


def _global_prefix(model_dir: Sequence[str | os.PathLike[str]] | str | os.PathLike[str] | None) -> list[str]:
    args: list[str] = []
    _add_model_dirs(args, model_dir)
    return args


def doctor(
    *,
    device: str | None = None,
    timeout: float | None = None,
) -> dict[str, Any]:
    args: list[str] = ["doctor", "--json"]
    _add_option(args, "--device", device)
    return _run(args, timeout=timeout)


def probe(path: str | os.PathLike[str], *, deep: bool = False, timeout: float | None = None) -> dict[str, Any]:
    args: list[str] = ["probe", os.fspath(path), "--json"]
    _add_flag(args, "--deep", deep)
    return _run(args, timeout=timeout)


def observe(
    path: str | os.PathLike[str],
    *,
    question: str | None = None,
    prompt: str | None = None,
    mode: str | None = None,
    detail: str | None = None,
    fps: float | None = None,
    max_frames: int | None = None,
    max_tokens: int | None = None,
    device: str | None = None,
    start: str | float | None = None,
    end: str | float | None = None,
    transcribe: bool | None = None,
    stt_provider: str | None = None,
    provider: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    model_dir: Sequence[str | os.PathLike[str]] | str | os.PathLike[str] | None = None,
    raw_frames: bool = False,
    memory: bool = False,
    read_text: bool = False,
    force: bool = False,
    no_cache: bool = False,
    timestamps: str | None = None,
    artifacts_dir: str | os.PathLike[str] | None = None,
    timeout: float | None = None,
) -> dict[str, Any]:
    args = _global_prefix(model_dir)
    args.extend(["observe", os.fspath(path), "--json"])
    _add_option(args, "--question", question)
    _add_option(args, "--prompt", prompt)
    _add_option(args, "--mode", mode)
    _add_option(args, "--detail", detail)
    _add_option(args, "--fps", fps)
    _add_option(args, "--max-frames", max_frames)
    _add_option(args, "--max-tokens", max_tokens)
    _add_option(args, "--device", device)
    _add_option(args, "--start", start)
    _add_option(args, "--end", end)
    if transcribe is True:
        args.append("--transcribe")
    elif transcribe is False:
        args.append("--no-transcribe")
    _add_option(args, "--stt-provider", stt_provider)
    _add_option(args, "--provider", provider)
    _add_option(args, "--base-url", base_url)
    _add_option(args, "--model", model)
    _add_flag(args, "--raw-frames", raw_frames)
    _add_flag(args, "--memory", memory)
    _add_flag(args, "--read-text", read_text)
    _add_flag(args, "--force", force)
    _add_flag(args, "--no-cache", no_cache)
    _add_option(args, "--timestamps", timestamps)
    if artifacts_dir is not None:
        _add_option(args, "--artifacts-dir", os.fspath(artifacts_dir))
    return _run(args, timeout=timeout)


def ask(
    path: str | os.PathLike[str],
    question: str,
    *,
    mode: str | None = None,
    max_frames: int | None = None,
    max_tokens: int | None = None,
    device: str | None = None,
    provider: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    model_dir: Sequence[str | os.PathLike[str]] | str | os.PathLike[str] | None = None,
    raw_frames: bool = False,
    force: bool = False,
    timeout: float | None = None,
) -> dict[str, Any]:
    args = _global_prefix(model_dir)
    args.extend(["ask", os.fspath(path), question, "--json"])
    _add_option(args, "--mode", mode)
    _add_option(args, "--max-frames", max_frames)
    _add_option(args, "--max-tokens", max_tokens)
    _add_option(args, "--device", device)
    _add_option(args, "--provider", provider)
    _add_option(args, "--base-url", base_url)
    _add_option(args, "--model", model)
    _add_flag(args, "--raw-frames", raw_frames)
    _add_flag(args, "--force", force)
    return _run(args, timeout=timeout)


def transcribe(
    path: str | os.PathLike[str],
    *,
    provider: str | None = None,
    model: str | None = None,
    model_dir: Sequence[str | os.PathLike[str]] | str | os.PathLike[str] | None = None,
    device: str | None = None,
    language: str | None = None,
    from_time: str | float | None = None,
    to: str | float | None = None,
    save_to: str | os.PathLike[str] | None = None,
    timeout: float | None = None,
) -> dict[str, Any]:
    args = _global_prefix(model_dir)
    args.extend(["transcribe", os.fspath(path), "--json"])
    _add_option(args, "--provider", provider)
    _add_option(args, "--model", model)
    _add_option(args, "--device", device)
    _add_option(args, "--language", language)
    _add_option(args, "--from", from_time)
    _add_option(args, "--to", to)
    if save_to is not None:
        _add_option(args, "--save-to", os.fspath(save_to))
    return _run(args, timeout=timeout)


def models(
    directories: Sequence[str | os.PathLike[str]] | str | os.PathLike[str] | None = None,
    *,
    timeout: float | None = None,
) -> dict[str, Any]:
    args: list[str] = ["models"]
    if directories is not None:
        if isinstance(directories, (str, os.PathLike)):
            dirs = [directories]
        else:
            dirs = list(directories)
        for directory in dirs:
            args.append(os.fspath(directory))
    args.append("--json")
    return _run(args, timeout=timeout)


def memory_search(
    query: str,
    *,
    video: str | os.PathLike[str] | None = None,
    limit: int | None = None,
    timeout: float | None = None,
) -> Any:
    args: list[str] = ["memory", "search", query, "--json"]
    if video is not None:
        _add_option(args, "--video", os.fspath(video))
    _add_option(args, "--limit", limit)
    return _run(args, timeout=timeout)


def memory_ask(
    video: str | os.PathLike[str],
    question: str,
    *,
    limit: int | None = None,
    provider: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    model_dir: Sequence[str | os.PathLike[str]] | str | os.PathLike[str] | None = None,
    timeout: float | None = None,
) -> dict[str, Any]:
    args = _global_prefix(model_dir)
    args.extend(["memory", "ask", os.fspath(video), question, "--json"])
    _add_option(args, "--limit", limit)
    _add_option(args, "--provider", provider)
    _add_option(args, "--base-url", base_url)
    _add_option(args, "--model", model)
    return _run(args, timeout=timeout)


def sbom(*, licenses: bool = False, timeout: float | None = None) -> Any:
    args: list[str] = ["sbom", "--json"]
    if licenses:
        args = ["sbom", "--licenses"]
        # The license inventory is Markdown, not JSON; read stdout directly.
        binary = find_binary()
        proc = subprocess.run(
            [binary, *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if proc.returncode != 0:
            raise NativeOpenVisionError(
                "NATIVE_COMMAND_FAILED",
                (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip(),
                returncode=proc.returncode,
                stderr=proc.stderr or "",
            )
        return proc.stdout
    return _run(args, timeout=timeout)
