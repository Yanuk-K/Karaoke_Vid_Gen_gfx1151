"""Qwen3-ASR through Gufo, the native Strix Halo (gfx1151) inference engine.

Gufo serves an OpenAI-compatible ``/v1/audio/transcriptions`` endpoint. This
backend either talks to a server the user already runs (``GUFO_ASR_URL``) or
starts a private one on a free port for the duration of a transcription, so it
never competes with other tools that start and stop a shared Gufo service.

Gufo returns text only. Timestamps come from the forced aligner afterwards.
"""
from __future__ import annotations

import io
import logging
import os
import shutil
import socket
import subprocess
import time
from pathlib import Path

import httpx
import numpy as np
import soundfile as sf

logger = logging.getLogger(__name__)

SERVED_MODEL_NAME = "qwen3-asr-1.7b"
_DEFAULT_GUFO_HOME = Path.home() / "ai" / "gufo"


def resolve_gufo_bin() -> str | None:
    explicit = os.getenv("GUFO_BIN", "").strip()
    if explicit:
        return explicit if Path(explicit).is_file() else None
    found = shutil.which("gufo")
    if found:
        return found
    candidate = _DEFAULT_GUFO_HOME / "result" / "bin" / "gufo"
    return str(candidate) if candidate.is_file() else None


def resolve_gufo_model() -> str | None:
    for candidate in (
        os.getenv("GUFO_ASR_MODEL", "").strip(),
        os.getenv("QWEN_ASR_MODEL_PATH", "").strip(),
        str(_DEFAULT_GUFO_HOME / "models" / "Qwen3-ASR-1.7B"),
    ):
        if candidate and Path(candidate).exists():
            return candidate
    return None


def gufo_available() -> bool:
    if os.getenv("GUFO_ASR_URL", "").strip():
        return True
    return bool(resolve_gufo_bin() and resolve_gufo_model())


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class GufoASRBackend:
    """Context manager: ``with GufoASRBackend() as asr: asr.transcribe(...)``."""

    def __init__(self, startup_timeout: float = 60.0) -> None:
        self._url = os.getenv("GUFO_ASR_URL", "").strip().rstrip("/")
        self._proc: subprocess.Popen | None = None
        self._client: httpx.Client | None = None
        self._model_name = SERVED_MODEL_NAME
        self._startup_timeout = startup_timeout

    def __enter__(self) -> "GufoASRBackend":
        self._client = httpx.Client(timeout=httpx.Timeout(300.0, connect=5.0))
        if self._url:
            if not self._reachable():
                raise RuntimeError(f"GUFO_ASR_URL is set but {self._url} is not reachable")
            self._model_name = self._first_model() or SERVED_MODEL_NAME
            return self

        gufo_bin = resolve_gufo_bin()
        model = resolve_gufo_model()
        if not gufo_bin or not model:
            raise RuntimeError(
                "Gufo ASR is not configured: set GUFO_BIN and GUFO_ASR_MODEL, or GUFO_ASR_URL"
            )
        port = _free_port()
        self._url = f"http://127.0.0.1:{port}"
        cmd = [
            gufo_bin, "serve", "--host", "127.0.0.1", "--port", str(port),
            "--max-request-bytes", str(64 * 1024 * 1024), "--log-level", "warn",
            "asr", "--model", model, "--context", "4096", "--served-model-name", SERVED_MODEL_NAME,
        ]
        logger.info("Starting private Gufo ASR server on port %d", port)
        self._proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        deadline = time.time() + self._startup_timeout
        while time.time() < deadline:
            if self._proc.poll() is not None:
                err = (self._proc.stderr.read() or b"").decode(errors="replace")[-800:]
                self._proc = None
                raise RuntimeError(f"Gufo ASR server exited during startup: {err}")
            if self._reachable():
                return self
            time.sleep(0.1)
        self.__exit__(None, None, None)
        raise RuntimeError("Gufo ASR server did not become ready in time")

    def __exit__(self, *exc) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None
        if self._proc is not None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self._proc.kill()
            self._proc = None

    def _reachable(self) -> bool:
        try:
            return self._client.get(f"{self._url}/v1/models", timeout=1.0).status_code == 200
        except httpx.HTTPError:
            return False

    def _first_model(self) -> str | None:
        try:
            data = self._client.get(f"{self._url}/v1/models", timeout=2.0).json().get("data", [])
            return data[0]["id"] if data else None
        except Exception:
            return None

    def transcribe(
        self,
        audio_16k: np.ndarray,
        language: str | None = None,
        prompt: str | None = None,
    ) -> str:
        """Transcribe one mono 16 kHz float chunk and return its text."""
        buf = io.BytesIO()
        sf.write(buf, audio_16k, 16000, format="FLAC", subtype="PCM_16")
        data = {"model": self._model_name, "response_format": "json", "temperature": "0"}
        if language and language != "auto":
            data["language"] = language
        if prompt:
            data["prompt"] = prompt
        resp = self._client.post(
            f"{self._url}/v1/audio/transcriptions",
            data=data,
            files={"file": ("chunk.flac", buf.getvalue(), "audio/flac")},
        )
        if resp.status_code != 200:
            raise RuntimeError(f"Gufo ASR request failed ({resp.status_code}): {resp.text[:300]}")
        return str(resp.json().get("text", "")).strip()
