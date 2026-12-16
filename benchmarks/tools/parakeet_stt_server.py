"""Local whisper.cpp-compatible / OpenAI-compatible STT test server.

Wraps the locally installed NVIDIA Parakeet TDT 0.6B v3 INT8 model via
sherpa-onnx (the same model the legacy Python CLI uses) behind the two HTTP
contracts the native Rust runtime speaks:

  POST /inference                  (whisper.cpp style multipart "file")
  POST /v1/audio/transcriptions    (OpenAI style multipart "file")
  GET  /                           (health)

This is a validation harness for the benchmark report, not part of the shipped
runtime. Run with the repository virtual environment:

  .venv\\Scripts\\python.exe benchmarks\\tools\\parakeet_stt_server.py --port 8081
"""
import argparse
import json
import re
import struct
import tempfile
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

MODEL_FILES = ["encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt"]


def read_wav_float32(wav_path: str):
    with wave.open(wav_path, "rb") as wf:
        sample_rate = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sampwidth != 2:
        raise ValueError(f"Unsupported WAV bit depth: {sampwidth * 8}")
    samples = struct.unpack(f"<{len(raw) // 2}h", raw)
    audio = [s / 32768.0 for s in samples]
    if n_channels > 1:
        audio = audio[::n_channels]
    return audio, sample_rate


def extract_multipart_file(body: bytes, content_type: str) -> bytes:
    m = re.search(r"boundary=(?:\"([^\"]+)\"|([^;]+))", content_type)
    if not m:
        raise ValueError("multipart boundary missing")
    boundary = (m.group(1) or m.group(2)).strip().encode()
    for part in body.split(b"--" + boundary):
        if b"Content-Disposition" not in part or b"filename=" not in part:
            continue
        header, _, data = part.partition(b"\r\n\r\n")
        if b'name="file"' in header or b"name=file" in header:
            return data.rstrip(b"\r\n")
    raise ValueError("multipart 'file' part missing")


class TranscribeHandler(BaseHTTPRequestHandler):
    recognizer = None
    model_name = "parakeet-tdt-0.6b-v3-int8"
    calls = 0
    total_audio_seconds = 0.0

    def log_message(self, fmt, *args):
        print(f"[stt-server] {fmt % args}", flush=True)

    def _send(self, code: int, payload: dict):
        data = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._send(200, {"status": "ok", "model": self.model_name})

    def do_POST(self):
        if self.path.rstrip("/") not in ("/inference", "/v1/audio/transcriptions"):
            self._send(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
            wav_bytes = extract_multipart_file(body, self.headers.get("Content-Type", ""))
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp.write(wav_bytes)
                tmp_path = tmp.name
            try:
                audio, sample_rate = read_wav_float32(tmp_path)
            finally:
                Path(tmp_path).unlink(missing_ok=True)
            duration = len(audio) / sample_rate if sample_rate else 0.0
            started = time.perf_counter()
            stream = self.recognizer.create_stream()
            stream.accept_waveform(sample_rate, audio)
            self.recognizer.decode_stream(stream)
            text = (stream.result.text or "").strip()
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            TranscribeHandler.calls += 1
            TranscribeHandler.total_audio_seconds += duration
            segments = []
            if text:
                segments.append({"start": 0.0, "end": round(duration, 3), "text": " " + text})
            self._send(
                200,
                {
                    "text": text,
                    "language": "en",
                    "duration": duration,
                    "segments": segments,
                    "model": self.model_name,
                    "decode_ms": round(elapsed_ms, 2),
                },
            )
        except Exception as exc:  # noqa: BLE001 - return structured error
            self._send(500, {"error": str(exc)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument(
        "--model-dir",
        default=str(Path(__file__).resolve().parents[2] / "models" / "parakeet-tdt-0.6b-v3-int8"),
    )
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    missing = [f for f in MODEL_FILES if not (model_dir / f).exists()]
    if missing:
        raise SystemExit(f"missing parakeet model files in {model_dir}: {missing}")

    import sherpa_onnx

    started = time.perf_counter()
    TranscribeHandler.recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(model_dir / "encoder.int8.onnx"),
        decoder=str(model_dir / "decoder.int8.onnx"),
        joiner=str(model_dir / "joiner.int8.onnx"),
        tokens=str(model_dir / "tokens.txt"),
        num_threads=4,
        sample_rate=16000,
        feature_dim=80,
        decoding_method="greedy_search",
        model_type="nemo_transducer",
        provider=args.device,
    )
    print(
        f"[stt-server] loaded {args.device} in {(time.perf_counter() - started) * 1000.0:.1f} ms",
        flush=True,
    )
    server = ThreadingHTTPServer((args.host, args.port), TranscribeHandler)
    print(f"[stt-server] listening on http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
