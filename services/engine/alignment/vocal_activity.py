"""Energy-based vocal activity detection on the separated vocal stem.

The stem is already isolated, so a robust energy gate is enough to find sung
phrases. The phrases drive three things: ASR chunking (short chunks cut at
real pauses transcribe far better than one long song), forced-alignment
windows, and snapping line boundaries to where the voice actually is.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ASR_SAMPLE_RATE = 16000
FRAME_HOP_S = 0.01


@dataclass(frozen=True)
class Region:
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


def load_mono_16k(path: Path | str) -> np.ndarray:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)
    if sr != ASR_SAMPLE_RATE:
        g = np.gcd(int(sr), ASR_SAMPLE_RATE)
        mono = resample_poly(mono, ASR_SAMPLE_RATE // g, int(sr) // g).astype(np.float32)
    return np.ascontiguousarray(mono, dtype=np.float32)


def frame_energy_db(audio: np.ndarray, sr: int = ASR_SAMPLE_RATE) -> np.ndarray:
    """RMS level in dB per 10 ms hop (20 ms window)."""
    hop = int(sr * FRAME_HOP_S)
    n = len(audio) // hop
    if n <= 1:
        return np.full(max(n, 1), -120.0, dtype=np.float32)
    sq = (audio[: n * hop].astype(np.float64) ** 2).reshape(n, hop).sum(axis=1)
    win = sq.copy()
    win[1:] += sq[:-1]
    return (10.0 * np.log10(win / (2 * hop) + 1e-12)).astype(np.float32)


def detect_regions(
    audio: np.ndarray,
    sr: int = ASR_SAMPLE_RATE,
    min_gap: float = 0.30,
    min_region: float = 0.12,
    pad: float = 0.08,
) -> list[Region]:
    db = frame_energy_db(audio, sr)
    if db.size == 0 or float(db.max()) < -70.0:
        return []
    peak = float(np.percentile(db, 99))
    floor = float(np.percentile(db, 10))
    threshold = max(floor + 12.0, peak - 38.0, -60.0)
    active = db >= threshold

    edges = np.flatnonzero(np.diff(np.concatenate(([0], active.view(np.int8), [0]))))
    spans = [(int(s), int(e)) for s, e in zip(edges[::2], edges[1::2])]

    merged: list[list[int]] = []
    gap_frames = int(min_gap / FRAME_HOP_S)
    for s, e in spans:
        if merged and s - merged[-1][1] < gap_frames:
            merged[-1][1] = e
        else:
            merged.append([s, e])

    total = len(audio) / sr
    regions = []
    for s, e in merged:
        if (e - s) * FRAME_HOP_S < min_region:
            continue
        regions.append(Region(max(0.0, s * FRAME_HOP_S - pad), min(total, e * FRAME_HOP_S + pad)))
    return regions


def group_into_chunks(
    regions: list[Region],
    audio: np.ndarray,
    sr: int = ASR_SAMPLE_RATE,
    max_len: float = 8.0,
    pad: float = 0.25,
) -> list[Region]:
    """Group phrases into chunks of at most ``max_len`` seconds, cut at pauses."""
    if not regions:
        return []
    total = len(audio) / sr
    db = frame_energy_db(audio, sr)

    pieces: list[Region] = []
    for region in regions:
        # A single phrase longer than max_len: cut at its quietest interior points.
        stack = [region]
        while stack:
            r = stack.pop()
            if r.duration <= max_len:
                pieces.append(r)
                continue
            lo = int((r.start + r.duration * 0.3) / FRAME_HOP_S)
            hi = int((r.start + r.duration * 0.7) / FRAME_HOP_S)
            hi = min(hi, len(db) - 1)
            if hi <= lo:
                pieces.append(r)
                continue
            smooth = np.convolve(db[lo:hi], np.ones(15) / 15, mode="same")
            cut = (lo + int(np.argmin(smooth))) * FRAME_HOP_S
            stack.append(Region(cut, r.end))
            stack.append(Region(r.start, cut))
    pieces.sort(key=lambda r: r.start)

    chunks: list[Region] = []
    cur_start, cur_end = pieces[0].start, pieces[0].end
    for r in pieces[1:]:
        gap = r.start - cur_end
        if r.end - cur_start > max_len or gap > 4.0:
            chunks.append(Region(cur_start, cur_end))
            cur_start, cur_end = r.start, r.end
        else:
            cur_end = r.end
    chunks.append(Region(cur_start, cur_end))

    padded = []
    for i, c in enumerate(chunks):
        prev_end = chunks[i - 1].end if i else 0.0
        next_start = chunks[i + 1].start if i + 1 < len(chunks) else total
        start = max(c.start - pad, (prev_end + c.start) / 2, 0.0)
        end = min(c.end + pad, (c.end + next_start) / 2, total)
        padded.append(Region(round(start, 3), round(end, 3)))
    return padded
