from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchcrepe

logger = logging.getLogger(__name__)


CREPE_SR = 16000
CREPE_WINDOW = 1024
CREPE_HOP = 160  # 10 ms
CREPE_BATCH = 1024


def extract_f0(
    audio_path: str | Path,
    sample_rate: int = 44100,
    threshold: float = 0.22,
) -> dict:
    """Extract the F0 contour of the vocal stem with CREPE (full model).

    Compared with calling ``torchcrepe.predict`` directly this:
      - only runs the network on frames where the stem has energy,
      - runs in half precision with one fixed batch shape, so MIOpen never
        has to tune a second convolution shape,
      - decodes on the GPU instead of running librosa's Viterbi on the CPU.

    Returns dict with:
      - sample_rate: F0 frame rate (100 Hz)
      - values: list of {time, f0_hz, voiced}
    """
    from scipy.signal import resample_poly

    audio, sr = sf.read(audio_path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    duration = len(audio) / sr
    logger.info("F0 extraction: loaded %.1fs audio at %d Hz", duration, sr)

    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    if peak > 0:
        audio = audio / peak
    if sr != CREPE_SR:
        g = np.gcd(int(sr), CREPE_SR)
        audio = resample_poly(audio, CREPE_SR // g, int(sr) // g).astype(np.float32)

    n_frames = 1 + len(audio) // CREPE_HOP
    times = np.arange(n_frames) * (CREPE_HOP / CREPE_SR)
    f0 = np.zeros(n_frames, dtype=np.float32)
    if peak <= 0 or n_frames < 2:
        return _f0_payload(times, f0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    wav = torch.from_numpy(np.ascontiguousarray(audio)).to(device)
    wav = torch.nn.functional.pad(wav, (CREPE_WINDOW // 2, CREPE_WINDOW // 2))
    frames = wav.unfold(0, CREPE_WINDOW, CREPE_HOP)[:n_frames]  # view, no copy
    n_frames = frames.shape[0]

    # Energy gate: silence between phrases cannot carry pitch.
    rms_db = 10.0 * torch.log10(frames.pow(2).mean(dim=1) + 1e-12)
    gate = max(float(torch.quantile(rms_db[:: max(1, n_frames // 20000)], 0.99)) - 45.0, -60.0)
    active = torch.nonzero(rms_db >= gate).squeeze(1)
    logger.info("F0 extraction: %d/%d frames above the energy gate", active.numel(), n_frames)

    if getattr(torchcrepe.infer, "model", None) is None or getattr(torchcrepe.infer, "capacity", None) != "full":
        torchcrepe.load.model(device, "full")
    model = torchcrepe.infer.model.to(device).to(dtype).eval()

    probs = torch.zeros((n_frames, torchcrepe.PITCH_BINS), dtype=torch.float32, device=device)
    with torch.inference_mode():
        for start in range(0, active.numel(), CREPE_BATCH):
            idx = active[start : start + CREPE_BATCH]
            batch = frames[idx]
            batch = batch - batch.mean(dim=1, keepdim=True)
            batch = batch / batch.std(dim=1, keepdim=True).clamp(min=1e-10)
            if batch.shape[0] < CREPE_BATCH:  # keep one batch shape
                batch = torch.nn.functional.pad(batch, (0, 0, 0, CREPE_BATCH - batch.shape[0]))
            out = model(batch.to(dtype)).float()
            probs[idx] = out[: idx.numel()]

        # torchcrepe expects (batch, bins, time)
        f0_t, periodicity = torchcrepe.postprocess(
            probs.T.unsqueeze(0),
            fmin=50.0,
            fmax=1100.0,
            decoder=torchcrepe.decode.weighted_argmax,
            return_periodicity=True,
        )
        f0_t = f0_t.squeeze(0)
        periodicity = periodicity.squeeze(0)
        gated = torch.zeros(n_frames, dtype=torch.bool, device=device)
        gated[active] = True
        voiced = gated & (periodicity >= threshold) & (f0_t > 0)
        # 3-frame median removes single-frame octave flips without smearing note edges
        padded = torch.nn.functional.pad(f0_t[None, None], (1, 1), mode="replicate")[0, 0]
        f0_t = padded.unfold(0, 3, 1).median(dim=1).values
        f0_t = torch.where(voiced, f0_t, torch.zeros_like(f0_t))

    f0 = f0_t.cpu().numpy()
    # restore the model to fp32 so other torchcrepe users in this process are unaffected
    torchcrepe.infer.model.float()
    return _f0_payload(times[:n_frames], f0)


def _f0_payload(times: np.ndarray, f0: np.ndarray) -> dict:
    voiced = f0 > 0
    values = [
        {"time": round(float(t), 4), "f0_hz": round(float(f), 2) if v else 0.0, "voiced": bool(v)}
        for t, f, v in zip(times, f0, voiced)
    ]
    pct = float(voiced.mean() * 100) if len(voiced) else 0.0
    logger.info("F0 extraction complete: %d frames, %.1f%% voiced", len(values), pct)
    return {"sample_rate": 100, "values": values}


def f0_to_notes(f0_data: dict, min_note_duration: float = 0.05) -> list[dict]:
    """Convert F0 contour to MIDI note events.

    Args:
        f0_data: Output from extract_f0()
        min_note_duration: Minimum note length in seconds (merge short fragments)

    Returns:
        List of note dicts with pitch, start, end, velocity, confidence
    """
    values = f0_data["values"]
    if not values:
        return []

    # Find voiced regions
    notes = []
    current_note = None

    for i, v in enumerate(values):
        if v["voiced"]:
            if current_note is None:
                # Start new note
                current_note = {
                    "start_time": v["time"],
                    "end_time": v["time"] + 0.01,
                    "f0_sum": v["f0_hz"],
                    "count": 1,
                    "confidence_sum": v["f0_hz"] / 1100.0,  # normalize confidence
                }
            else:
                prev_avg = current_note["f0_sum"] / max(current_note["count"], 1)
                jump = _semitone_distance(prev_avg, v["f0_hz"])
                if jump >= 0.8:
                    _finalize_note(current_note, min_note_duration)
                    notes.append(current_note)
                    current_note = {
                        "start_time": v["time"],
                        "end_time": v["time"] + 0.01,
                        "f0_sum": v["f0_hz"],
                        "count": 1,
                        "confidence_sum": v["f0_hz"] / 1100.0,
                    }
                else:
                    current_note["end_time"] = v["time"] + 0.01
                    current_note["f0_sum"] += v["f0_hz"]
                    current_note["count"] += 1
                    current_note["confidence_sum"] += v["f0_hz"] / 1100.0
        else:
            if current_note is not None:
                # End current note
                _finalize_note(current_note, min_note_duration)
                notes.append(current_note)
                current_note = None

    # Handle trailing voiced region
    if current_note is not None:
        _finalize_note(current_note, min_note_duration)
        notes.append(current_note)

    # Merge short fragments
    notes = _merge_short_notes(notes, min_note_duration)

    # Convert to MIDI note format
    midi_notes = []
    for note in notes:
        avg_f0 = note["f0_sum"] / note["count"]
        midi_pitch = _f0_to_midi_pitch(avg_f0)
        velocity = max(1, min(127, int(60 + note["confidence_sum"] / note["count"] * 60)))

        midi_notes.append({
            "pitch": midi_pitch,
            "start": round(note["start_time"], 3),
            "end": round(note["end_time"], 3),
            "velocity": velocity,
            "confidence": round(note["confidence_sum"] / note["count"], 3),
        })

    if midi_notes:
        pitches = [n["pitch"] for n in midi_notes]
        logger.info("F0 -> MIDI notes: %d notes, pitch range %d-%d (MIDI)", len(midi_notes), min(pitches), max(pitches))
    else:
        logger.info("F0 -> MIDI notes: 0 notes (no voiced regions detected)")

    return midi_notes


def _finalize_note(note: dict, min_duration: float) -> None:
    """Ensure note meets minimum duration requirement."""
    duration = note["end_time"] - note["start_time"]
    if duration < min_duration:
        # Extend to minimum
        note["end_time"] = note["start_time"] + min_duration


def _merge_short_notes(notes: list, min_duration: float) -> list:
    """Merge adjacent notes that are too short."""
    if len(notes) <= 1:
        return notes

    merged = [notes[0]]
    for note in notes[1:]:
        prev = merged[-1]
        gap = note["start_time"] - prev["end_time"]
        prev_f0 = prev["f0_sum"] / max(prev["count"], 1)
        note_f0 = note["f0_sum"] / max(note["count"], 1)
        pitch_diff = _semitone_distance(prev_f0, note_f0)

        if (
            gap < 0.02
            and (note["end_time"] - prev["start_time"]) < min_duration * 3
            and pitch_diff < 0.5
        ):
            # Merge: extend previous note
            prev["end_time"] = note["end_time"]
            prev["f0_sum"] += note["f0_sum"]
            prev["count"] += note["count"]
            prev["confidence_sum"] += note["confidence_sum"]
        else:
            merged.append(note)

    return merged


def _f0_to_midi_pitch(f0_hz: float) -> int:
    """Convert frequency in Hz to MIDI note number (rounded)."""
    if f0_hz <= 0:
        return 60  # default middle C
    midi = 69 + 12 * np.log2(f0_hz / 440.0)
    return int(round(midi))


def _semitone_distance(f0_a: float, f0_b: float) -> float:
    if f0_a <= 0 or f0_b <= 0:
        return 999.0
    return abs(12.0 * np.log2(f0_b / f0_a))
