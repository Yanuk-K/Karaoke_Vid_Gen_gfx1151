"""Pitch guide overlay: scoring-style note bars across the top of the screen.

Japanese karaoke machines show the melody as horizontal bars on a staff that
is read left to right, one page at a time, with a cursor marking "now". The
bars are built straight from the F0 contour of the vocal stem.
"""
from __future__ import annotations

import logging
import math
from pathlib import Path

logger = logging.getLogger(__name__)

RES_X, RES_Y = 1280, 720
PANEL_X0, PANEL_X1 = 150, 1130
PANEL_Y0, PANEL_Y1 = 56, 236
PAGE_SECONDS = 8.0
SEMITONE_SPAN = 24          # rows on the staff
MIN_NOTE_SECONDS = 0.10
BAR_COLOR = "E6C8A0"        # resting bars (BGR)
PASSED_COLOR = "FF8C3C"     # bars the cursor has passed


def _fmt_ts(seconds: float) -> str:
    cs = int(round(max(0.0, seconds) * 100))
    h, rem = divmod(cs, 360000)
    m, rem = divmod(rem, 6000)
    s, cs = divmod(rem, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _notes_from_f0(values: list[dict], exclusion_ranges: list[dict] | None) -> list[tuple[float, float, int]]:
    """(start, end, midi) runs of constant semitone, short blips removed."""
    ranges = [(float(r["start"]), float(r["end"])) for r in exclusion_ranges or []]

    def excluded(t: float) -> bool:
        return any(s <= t <= e for s, e in ranges)

    notes: list[list[float]] = []
    for item in values:
        hz = float(item.get("f0_hz", 0.0)) if item.get("voiced") else 0.0
        t = float(item.get("time", 0.0))
        if hz <= 0 or excluded(t):
            continue
        midi = int(round(69.0 + 12.0 * math.log2(hz / 440.0)))
        if notes and notes[-1][2] == midi and t - notes[-1][1] <= 0.035:
            notes[-1][1] = t + 0.01
        else:
            notes.append([t, t + 0.01, midi])

    # bridge one-frame dropouts between identical pitches, then drop blips
    merged: list[list[float]] = []
    for note in notes:
        if merged and merged[-1][2] == note[2] and note[0] - merged[-1][1] <= 0.08:
            merged[-1][1] = note[1]
        else:
            merged.append(note)
    return [(n[0], n[1], int(n[2])) for n in merged if n[1] - n[0] >= MIN_NOTE_SECONDS]


def _rect(x0: float, y0: float, x1: float, y1: float) -> str:
    return f"m {x0:.0f} {y0:.0f} l {x1:.0f} {y0:.0f} {x1:.0f} {y1:.0f} {x0:.0f} {y1:.0f}"


def write_melody_ass(f0_data: dict, ass_path: Path, exclusion_ranges: list[dict] | None = None) -> None:
    header = (
        "[Script Info]\n"
        "Title: Melody Guide\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {RES_X}\n"
        f"PlayResY: {RES_Y}\n"
        "ScaledBorderAndShadow: yes\n"
        "\n[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        "Style: Shape,Arial,20,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1\n"
        "\n[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )

    notes = _notes_from_f0(f0_data.get("values", []), exclusion_ranges)
    if not notes:
        ass_path.write_text(header, encoding="utf-8")
        return

    pitches = sorted(n[2] for n in notes)
    centre = pitches[len(pitches) // 2]
    low = centre - SEMITONE_SPAN // 2
    row_h = (PANEL_Y1 - PANEL_Y0) / SEMITONE_SPAN
    px_per_s = (PANEL_X1 - PANEL_X0) / PAGE_SECONDS

    def y_of(midi: int) -> float:
        # fold octaves so stray high/low notes stay on the staff
        while midi < low:
            midi += 12
        while midi >= low + SEMITONE_SPAN:
            midi -= 12
        return PANEL_Y1 - (midi - low + 1) * row_h

    pages: dict[int, list[tuple[float, float, int]]] = {}
    for start, end, midi in notes:
        page = int(start // PAGE_SECONDS)
        page_end = (page + 1) * PAGE_SECONDS
        pages.setdefault(page, []).append((start, min(end, page_end), midi))
        if end > page_end + MIN_NOTE_SECONDS:
            pages.setdefault(page + 1, []).append((page_end, end, midi))

    panel = _rect(PANEL_X0 - 14, PANEL_Y0 - 10, PANEL_X1 + 14, PANEL_Y1 + 10)
    staff = " ".join(
        _rect(PANEL_X0, PANEL_Y0 + k * (PANEL_Y1 - PANEL_Y0) / 4 - 0.5, PANEL_X1, PANEL_Y0 + k * (PANEL_Y1 - PANEL_Y0) / 4 + 0.5)
        for k in range(5)
    )

    events: list[str] = []
    for page in sorted(pages):
        t0 = page * PAGE_SECONDS
        t1 = t0 + PAGE_SECONDS
        ts = f"{_fmt_ts(t0)},{_fmt_ts(t1)}"
        bars = " ".join(
            _rect(
                PANEL_X0 + (s - t0) * px_per_s,
                y_of(m) + 1,
                max(PANEL_X0 + (e - t0) * px_per_s, PANEL_X0 + (s - t0) * px_per_s + 3),
                y_of(m) + row_h - 1,
            )
            for s, e, m in pages[page]
        )
        ms = int(PAGE_SECONDS * 1000)
        events.append(f"Dialogue: 0,{ts},Shape,,0,0,0,,{{\\an7\\pos(0,0)\\1c&H201408&\\1a&H70&\\p1}}{panel}")
        events.append(f"Dialogue: 1,{ts},Shape,,0,0,0,,{{\\an7\\pos(0,0)\\1c&HFFFFFF&\\1a&HB0&\\p1}}{staff}")
        events.append(f"Dialogue: 2,{ts},Shape,,0,0,0,,{{\\an7\\pos(0,0)\\1c&H{BAR_COLOR}&\\p1}}{bars}")
        events.append(
            f"Dialogue: 3,{ts},Shape,,0,0,0,,{{\\an7\\pos(0,0)\\1c&H{PASSED_COLOR}&"
            f"\\clip({PANEL_X0},{PANEL_Y0 - 10},{PANEL_X0},{PANEL_Y1 + 10})"
            f"\\t(0,{ms},\\clip({PANEL_X0},{PANEL_Y0 - 10},{PANEL_X1},{PANEL_Y1 + 10}))\\p1}}{bars}"
        )
        cursor = _rect(-1.5, PANEL_Y0 - 10, 1.5, PANEL_Y1 + 10)
        events.append(
            f"Dialogue: 4,{ts},Shape,,0,0,0,,{{\\an7\\move({PANEL_X0},0,{PANEL_X1},0)\\1c&HFFFFFF&\\p1}}{cursor}"
        )

    ass_path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")
    logger.info("Melody guide written: %d notes on %d pages", len(notes), len(pages))
