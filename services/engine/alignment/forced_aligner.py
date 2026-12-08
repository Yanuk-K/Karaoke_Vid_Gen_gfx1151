"""Qwen3-ForcedAligner wrapper tuned for lyric alignment.

Differences from ``qwen_asr.Qwen3ForcedAligner.align``:

* the caller supplies the token list, so tokens never straddle lyric lines;
* the model runs in bfloat16 (float16 collapses every timestamp to zero on
  this model; bfloat16 matches fp32 output exactly and is about 4x faster);
* the model is loaded once per process;
* windows are batched.
"""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)

MAX_WINDOW_SECONDS = 170.0
DEFAULT_ALIGNER = "Qwen/Qwen3-ForcedAligner-0.6B"

LANGUAGE_NAMES = {
    "en": "English",
    "zh": "Chinese",
    "ja": "Japanese",
    "ko": "Korean",
    "yue": "Cantonese",
}

_lock = threading.Lock()
_cached: dict[str, object] = {}


@dataclass
class TimedToken:
    text: str
    start: float
    end: float


def _load(model_path: str):
    with _lock:
        aligner = _cached.get(model_path)
        if aligner is None:
            import torch
            from qwen_asr import Qwen3ForcedAligner

            device = "cuda:0" if torch.cuda.is_available() else "cpu"
            dtype = torch.bfloat16 if device != "cpu" else torch.float32
            logger.info("Loading Qwen3-ForcedAligner from %s (%s, %s)", model_path, device, dtype)
            aligner = Qwen3ForcedAligner.from_pretrained(model_path, dtype=dtype, device_map=device)
            _cached[model_path] = aligner
        return aligner


class ForcedAligner:
    def __init__(self, model_path: str | None = None) -> None:
        self._aligner = _load(model_path or DEFAULT_ALIGNER)
        self._proc = self._aligner.aligner_processor

    def tokenize(self, text: str, language: str) -> list[str]:
        """Aligner tokens for ``text`` (punctuation dropped, CJK split by the model's rules)."""
        name = LANGUAGE_NAMES.get(language, language or "English").lower()
        if name == "japanese":
            return self._proc.tokenize_japanese(text)
        if name == "korean":
            if self._proc.ko_tokenizer is None:
                from soynlp.tokenizer import LTokenizer

                self._proc.ko_tokenizer = LTokenizer(scores=self._proc.ko_score)
            return self._proc.tokenize_korean(self._proc.ko_tokenizer, text)
        return self._proc.tokenize_space_lang(text)

    def is_kept_char(self, ch: str) -> bool:
        return self._proc.is_kept_char(ch)

    def align_tokens(
        self,
        windows: list[tuple[np.ndarray, list[str]]],
        batch_size: int = 8,
    ) -> list[list[TimedToken]]:
        """Align each (audio_16k, tokens) window. Times are relative to the window start."""
        import torch

        results: list[list[TimedToken]] = [[] for _ in windows]
        order = [i for i, (audio, tokens) in enumerate(windows) if tokens and len(audio) >= 1600]
        order.sort(key=lambda i: len(windows[i][0]))
        model = self._aligner.model

        for b in range(0, len(order), batch_size):
            idxs = order[b : b + batch_size]
            texts = []
            for i in idxs:
                joined = "<timestamp><timestamp>".join(windows[i][1]) + "<timestamp><timestamp>"
                texts.append("<|audio_start|><|audio_pad|><|audio_end|>" + joined)
            inputs = self._aligner.processor(
                text=texts,
                audio=[np.asarray(windows[i][0], dtype=np.float32) for i in idxs],
                return_tensors="pt",
                padding=True,
            )
            inputs = inputs.to(model.device).to(model.dtype)
            with torch.inference_mode():
                output_ids = model.thinker(**inputs).logits.argmax(dim=-1)

            for row, i in enumerate(idxs):
                tokens = windows[i][1]
                mask = inputs["input_ids"][row] == self._aligner.timestamp_token_id
                stamps_ms = (output_ids[row][mask] * self._aligner.timestamp_segment_time).float().cpu().numpy()
                if len(stamps_ms) < 2 * len(tokens):
                    logger.warning("Aligner returned %d stamps for %d tokens", len(stamps_ms), len(tokens))
                    continue
                parsed = self._proc.parse_timestamp(tokens, stamps_ms)
                duration = len(windows[i][0]) / 16000.0
                results[i] = [
                    TimedToken(
                        text=item["text"],
                        start=min(duration, max(0.0, item["start_time"] / 1000.0)),
                        end=min(duration, max(0.0, item["end_time"] / 1000.0)),
                    )
                    for item in parsed
                ]
        return results
