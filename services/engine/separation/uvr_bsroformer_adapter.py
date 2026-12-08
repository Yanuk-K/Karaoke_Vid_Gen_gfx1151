"""Vocal / instrumental separation with UVR RoFormer checkpoints.

Two model families are supported and picked with ``SEPARATION_MODEL``:

* ``bs_roformer`` (default): BS-RoFormer vocal model. Removes every voice.
  Lyric timing needs this stem, because it contains everything that is sung.
* ``karaoke``: Mel-Band RoFormer karaoke checkpoint. Removes only the lead
  vocal and leaves backing and group vocals in the instrumental, the way
  commercial karaoke tracks are mixed. About 3x cheaper, but lines sung by a
  group stay out of the vocal stem and therefore cannot be timed.
* ``hybrid``: both. Timing, ASR and melody use the BS-RoFormer vocal stem;
  the backing track is the mix minus the karaoke model's lead vocal.

Inference runs through ``FastRoformer`` (fp16 on GPU), on chunks of the
length the checkpoint was trained with, cross-faded over a preset overlap.
"""
from __future__ import annotations

import logging
import os
import shutil
import sys
import threading
from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf

from app.core import config

logger = logging.getLogger(__name__)

# fraction of each chunk that overlaps the next one
_PRESET_OVERLAP = {"fast": 0.125, "balanced": 0.25, "quality": 0.5, "safe": 0.5}

_model_lock = threading.Lock()
_model_cache: dict[tuple[str, str], tuple[object, dict]] = {}


def resolve_model() -> tuple[str, Path, Path] | None:
    """(kind, checkpoint, yaml) of the separation model to use, or None."""
    choice = getattr(config, "SEPARATION_MODEL", "auto")
    candidates = {
        "karaoke": (config.UVR_KARAOKE_CKPT, config.UVR_KARAOKE_YAML),
        "bs_roformer": (config.UVR_BSROFORMER_CKPT, config.UVR_BSROFORMER_YAML),
    }
    order = [choice] if choice in candidates else ["bs_roformer", "karaoke"]
    for kind in order:
        ckpt, yaml_path = candidates[kind]
        if ckpt.exists() and yaml_path.exists():
            return kind, ckpt, yaml_path
    return None


def _load_model(ckpt_path: Path, yaml_path: Path):
    import torch
    import yaml

    key = (str(ckpt_path), str(yaml_path))
    with _model_lock:
        cached = _model_cache.get(key)
        if cached is not None:
            return cached

        uvr_repo = config.UVR_REPO_PATH
        for path in (uvr_repo, uvr_repo / "lib_v5"):
            if str(path) not in sys.path:
                sys.path.insert(0, str(path))

        with open(yaml_path, "r") as f:
            cfg = yaml.load(f, Loader=yaml.FullLoader)

        if "num_bands" in cfg["model"]:
            from lib_v5.mel_band_roformer import MelBandRoformer as model_cls
        else:
            from lib_v5.bs_roformer import BSRoformer as model_cls

        model = model_cls(**cfg["model"])
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        state = state.get("state_dict", state)
        model.load_state_dict(state, strict=False)

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = model.to(device).eval()

        from services.engine.separation.fast_roformer import FastRoformer

        dtype = torch.float16 if device == "cuda" else torch.float32
        try:
            runner = FastRoformer(model, dtype=dtype)
        except ValueError as exc:
            logger.warning("Fast path unavailable for this checkpoint (%s); using reference forward", exc)

            def runner(x, _model=model, _device=device):  # type: ignore[misc]
                with torch.inference_mode(), torch.autocast(_device, dtype=torch.float16, enabled=_device == "cuda"):
                    return _model(x).float()

        _model_cache[key] = (runner, cfg)
        return runner, cfg


def _run_model(ckpt_path: Path, yaml_path: Path, mix, progress, lo: float, hi: float):
    """Chunked overlap-add inference. Returns the vocal stem as a (2, samples) tensor."""
    import torch

    runner, cfg = _load_model(ckpt_path, yaml_path)
    device = mix.device
    n_samples = mix.shape[1]

    inference_cfg = cfg.get("inference", {})
    hop = int(cfg["audio"]["hop_length"])
    chunk = hop * (int(inference_cfg.get("dim_t", 801)) - 1)
    preset = getattr(config, "BSROFORMER_SPEED_PRESET", "balanced")
    overlap = int(chunk * _PRESET_OVERLAP.get(preset, 0.25))
    step = chunk - overlap

    target_instrument = cfg["training"].get("target_instrument")
    instruments = [str(i).lower() for i in cfg["training"].get("instruments", [])]
    vocals_idx = 0
    if not target_instrument and "vocals" in instruments:
        vocals_idx = instruments.index("vocals")

    fade_in = torch.linspace(0.0, 1.0, overlap, device=device)
    fade_out = torch.linspace(1.0, 0.0, overlap, device=device)
    result = torch.zeros((2, n_samples), dtype=torch.float32, device=device)
    weight = torch.zeros(n_samples, dtype=torch.float32, device=device)

    starts = list(range(0, max(n_samples - overlap, 1), step))
    for idx, start in enumerate(starts):
        part = mix[:, start : start + chunk]
        length = part.shape[-1]
        if length < chunk:
            pad_mode = "reflect" if length > chunk // 2 + 1 else "constant"
            part = torch.nn.functional.pad(part, (0, chunk - length), mode=pad_mode)

        out = runner(part.unsqueeze(0))[0].float()
        if out.ndim == 3:  # (stems, channels, samples)
            out = out[vocals_idx]
        out = torch.nan_to_num(out)
        valid = min(length, out.shape[-1])

        window = torch.ones(valid, device=device)
        if idx > 0:
            n = min(overlap, valid)
            window[:n] *= fade_in[:n]
        if idx < len(starts) - 1 and valid == chunk:
            window[-overlap:] *= fade_out

        result[:, start : start + valid] += out[:, :valid] * window
        weight[start : start + valid] += window
        if progress:
            progress(lo + (hi - lo) * (idx + 1) / len(starts), f"Separating chunk {idx + 1}/{len(starts)}")

    return result / weight.clamp(min=1e-6)


def separate_with_bsroformer(
    input_wav: Path,
    vocals_out: Path,
    instrumental_out: Path,
    progress: Callable[[float, str], None] | None = None,
) -> str:
    """Separate ``input_wav``. Returns the model kind used ("passthrough" if none)."""
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    choice = getattr(config, "SEPARATION_MODEL", "auto")
    resolved = resolve_model() if config.UVR_REPO_PATH.exists() else None
    if resolved is None:
        logger.warning("No separation model configured; copying the mix to both stems")
        _passthrough_separation(input_wav, vocals_out, instrumental_out)
        return "passthrough"
    kind, ckpt_path, yaml_path = resolved
    hybrid = (
        choice == "hybrid"
        and config.UVR_KARAOKE_CKPT.exists()
        and config.UVR_KARAOKE_YAML.exists()
        and config.UVR_BSROFORMER_CKPT.exists()
        and config.UVR_BSROFORMER_YAML.exists()
    )

    try:
        import torch

        if progress:
            progress(2, "Loading separation model...")

        audio, sr = sf.read(input_wav, dtype="float32", always_2d=True)
        audio = audio.T  # (channels, samples)
        if audio.shape[0] == 1:
            audio = np.repeat(audio, 2, axis=0)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        mix = torch.from_numpy(np.ascontiguousarray(audio[:2])).to(device)

        if hybrid:
            kind = "hybrid"
            vocals_t = _run_model(config.UVR_BSROFORMER_CKPT, config.UVR_BSROFORMER_YAML, mix, progress, 5, 70)
            lead_t = _run_model(config.UVR_KARAOKE_CKPT, config.UVR_KARAOKE_YAML, mix, progress, 70, 95)
            instrumental_t = mix - lead_t
        else:
            vocals_t = _run_model(ckpt_path, yaml_path, mix, progress, 5, 95)
            instrumental_t = mix - vocals_t
    except ImportError as exc:
        logger.warning("Could not import the UVR model code (%s); copying the mix to both stems", exc)
        _passthrough_separation(input_wav, vocals_out, instrumental_out)
        return "passthrough"

    vocals = vocals_t.clamp(-1.0, 1.0).T.cpu().numpy()
    instrumental = instrumental_t.clamp(-1.0, 1.0).T.cpu().numpy()
    del vocals_t, instrumental_t, mix
    if device == "cuda":
        torch.cuda.empty_cache()

    writers = [
        threading.Thread(target=sf.write, args=(str(vocals_out), vocals, sr)),
        threading.Thread(target=sf.write, args=(str(instrumental_out), instrumental, sr)),
    ]
    for w in writers:
        w.start()
    for w in writers:
        w.join()
    return kind


def _passthrough_separation(
    input_wav: Path,
    vocals_out: Path,
    instrumental_out: Path,
) -> None:
    """Fallback: copy input as both stems so the pipeline can continue."""
    shutil.copy2(input_wav, vocals_out)
    shutil.copy2(input_wav, instrumental_out)
