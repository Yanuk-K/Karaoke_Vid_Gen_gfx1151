from __future__ import annotations

import logging
import threading

import numpy as np

logger = logging.getLogger(__name__)

# Language mapping: project language codes -> qwen-asr language names
_LANGUAGE_MAP = {
    "auto": None,
    "en": "English",
    "zh": "Chinese",
    "ja": "Japanese",
    "ko": "Korean",
    "yue": "Cantonese",
}

_lock = threading.Lock()
_models: dict[str, object] = {}


class QwenASRBackend:
    """Qwen3-ASR-1.7B in-process through PyTorch.

    This is the fallback when Gufo is not installed. It returns text only;
    timestamps come from the forced aligner, same as the Gufo path.
    """

    def __init__(self, model_path: str | None = None):
        self._model_path = model_path or "Qwen/Qwen3-ASR-1.7B"

    def _load_model(self):
        with _lock:
            model = _models.get(self._model_path)
            if model is None:
                try:
                    import torch
                    from qwen_asr import Qwen3ASRModel
                except ImportError as e:
                    raise RuntimeError(
                        "qwen-asr is required for Qwen3-ASR. Install it with: pip install qwen-asr"
                    ) from e

                device = "cuda:0" if torch.cuda.is_available() else "cpu"
                dtype = torch.float16 if device != "cpu" else torch.float32
                logger.info("Loading Qwen3-ASR from %s (%s)", self._model_path, device)
                model = Qwen3ASRModel.from_pretrained(
                    self._model_path,
                    dtype=dtype,
                    device_map=device,
                    max_new_tokens=512,
                )
                _models[self._model_path] = model
            return model

    def transcribe_chunks(
        self,
        chunks: list[np.ndarray],
        language: str | None = None,
        prompt: str | None = None,
    ) -> list[str]:
        """Transcribe mono 16 kHz chunks; returns one text per chunk."""
        if not chunks:
            return []
        model = self._load_model()
        results = model.transcribe(
            audio=[(np.asarray(c, dtype=np.float32), 16000) for c in chunks],
            context=prompt or "",
            language=_LANGUAGE_MAP.get(language or "auto"),
            return_time_stamps=False,
        )
        return [(r.text or "").strip() for r in results]
