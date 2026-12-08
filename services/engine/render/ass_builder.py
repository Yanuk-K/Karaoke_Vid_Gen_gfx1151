"""Karaoke subtitle builder in the style of Japanese karaoke machines.

What makes a telop read as "JOYSOUND-like" rather than as a subtitle:

* two fixed rows near the bottom, the upper one flush left and the lower one
  flush right, replaced alternately so the next line is always readable
  while the current one is being sung;
* unsung text is white with a dark outline; as it is sung a colour wipe
  sweeps through it and the outline flips to white;
* the wipe moves smoothly through each character at the pace it is sung,
  not word by word;
* furigana above every kanji, wiped together with its base;
* a row of count-in dots that run out exactly when the singing starts;
* a title card over the intro.

ASS has no "outline colour karaoke", so each line is drawn twice: once in the
unsung style, and once in the sung style behind an animated ``\\clip`` whose
right edge follows the lyric. That needs real glyph positions, which come
from ``text_metrics``.
"""
from __future__ import annotations

import logging
from pathlib import Path

from services.engine.alignment.lyric_aligner import (
    _display_units,
    detect_language,
    parse_parts,
)
from services.engine.render.text_metrics import font_family, prefix_widths, text_width

logger = logging.getLogger(__name__)

RES_X, RES_Y = 1280, 720
MAIN_SIZE = 62
RUBY_SIZE = 27
MARGIN_X = 92
ROW_Y = (478, 602)          # top of the text box for the upper / lower row
RUBY_DY = -15               # ruby box top relative to its row
CLIP_TOP, CLIP_BOTTOM = -34, 74
MAX_TEXT_WIDTH = RES_X - 2 * MARGIN_X

BLOCK_GAP_SECONDS = 6.0     # a silence this long ends a block and clears the screen
COUNT_IN_GAP_SECONDS = 3.0  # count-in dots are shown before a block when the wait is at least this long
COUNT_IN_DOTS = 4
COUNT_IN_STEP = 0.6
LEAD_SECONDS = 2.0
LINGER_SECONDS = 0.9
MIN_PREVIEW_SECONDS = 0.4

# fill colour of sung text, as ASS &HBBGGRR
WIPE_COLORS = {
    "blue": "FF5A1E",
    "red": "3C28FF",
    "pink": "B450FF",
    "green": "50AA00",
    "orange": "0096FF",
}


def _fmt_ts(seconds: float) -> str:
    cs = int(round(max(0.0, seconds) * 100))
    h, rem = divmod(cs, 360000)
    m, rem = divmod(rem, 6000)
    s, cs = divmod(rem, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _escape(text: str) -> str:
    return text.replace("\\", "＼").replace("{", "｛").replace("}", "｝").replace("\n", " ")


def _char_times(plain: str, line: dict, word_timing: bool) -> tuple[list[float], list[float]]:
    """Start/end time of each character of ``plain`` from the line's word list.

    Tolerant by design: timing JSON edited by hand may hold one word for the
    whole line, per-character words, or text that no longer matches exactly.
    """
    n = len(plain)
    sing_start = float(line.get("sing_start", 0.0))
    end = max(float(line.get("end", sing_start + 2.0)), sing_start + 0.05)
    starts: list[float | None] = [None] * n
    ends: list[float | None] = [None] * n

    words = sorted(line.get("words") or [], key=lambda w: float(w.get("start", 0.0))) if word_timing else []
    cursor = 0
    for word in words:
        text = str(word.get("text", "")).strip()
        if not text:
            continue
        pos = plain.find(text, cursor)
        if pos < 0:
            continue
        w0 = float(word.get("start", sing_start))
        w1 = max(float(word.get("end", w0)), w0)
        for k in range(len(text)):
            starts[pos + k] = w0 + (w1 - w0) * k / len(text)
            ends[pos + k] = w0 + (w1 - w0) * (k + 1) / len(text)
        cursor = pos + len(text)

    if all(s is None for s in starts):
        visible = [i for i, ch in enumerate(plain) if not ch.isspace()] or list(range(n))
        for k, i in enumerate(visible):
            starts[i] = sing_start + (end - sing_start) * k / len(visible)
            ends[i] = sing_start + (end - sing_start) * (k + 1) / len(visible)

    # fill characters no word covered (spaces, punctuation, mismatches)
    i = 0
    while i < n:
        if starts[i] is not None:
            i += 1
            continue
        j = i
        while j < n and starts[j] is None:
            j += 1
        left = ends[i - 1] if i > 0 else sing_start
        right = starts[j] if j < n else max(left, end)
        solid = [k for k in range(i, j) if not plain[k].isspace()]
        if solid and right > left:
            for m, k in enumerate(solid):
                starts[k] = left + (right - left) * m / len(solid)
                ends[k] = left + (right - left) * (m + 1) / len(solid)
        for k in range(i, j):
            if starts[k] is None:
                prev = ends[k - 1] if k > 0 and ends[k - 1] is not None else left
                starts[k] = ends[k] = prev
        i = j
    return [float(s) for s in starts], [float(e) for e in ends]


def _plan_rows(lines: list[dict]) -> list[dict]:
    """Assign each line a row and the time span it is on screen."""
    plan: list[dict] = []
    n = len(lines)
    block_start = 0
    prev_hide = 0.0
    while block_start < n:
        block_end = block_start + 1
        while (
            block_end < n
            and float(lines[block_end]["sing_start"]) - float(lines[block_end - 1]["end"]) < BLOCK_GAP_SECONDS
        ):
            block_end += 1

        first = lines[block_start]
        first_sing = float(first["sing_start"])
        wait = first_sing - (float(lines[block_start - 1]["end"]) if block_start else 0.0)
        count_in = wait >= COUNT_IN_GAP_SECONDS
        lead = COUNT_IN_DOTS * COUNT_IN_STEP + 0.8 if count_in else LEAD_SECONDS
        lead = max(lead, min(6.0, first_sing - float(first.get("display_start", first_sing))))
        block_show = max(prev_hide + 0.1, first_sing - lead, 0.0)
        block_show = min(block_show, max(0.0, first_sing - 0.1))

        shows: list[float] = []
        for i in range(block_start, block_end):
            k = i - block_start
            sing = float(lines[i]["sing_start"])
            if k < 2:
                show = block_show
            else:
                # replace the line two back once it is done and its neighbour has started
                show = max(float(lines[i - 2]["end"]) + 0.2, float(lines[i - 1]["sing_start"]) + 0.3)
                show = min(show, sing - MIN_PREVIEW_SECONDS)
                show = max(show, shows[k - 2] + 0.2)
            shows.append(show)

        block_hide = max(float(l["end"]) for l in lines[block_start:block_end]) + LINGER_SECONDS
        if block_end < n:
            block_hide = min(block_hide, float(lines[block_end]["sing_start"]) - 0.6)
        for i in range(block_start, block_end):
            k = i - block_start
            hide = shows[k + 2] - 0.04 if k + 2 < len(shows) else block_hide
            hide = max(hide, shows[k] + 0.2)
            plan.append(
                {
                    "row": k % 2,
                    "show": shows[k],
                    "hide": hide,
                    "count_in": count_in and k == 0,
                }
            )
        prev_hide = block_hide
        block_start = block_end
    return plan


def _clip(x0: float, y0: int, x1: float, y1: int) -> str:
    return f"\\clip({int(round(x0))},{y0},{int(round(x1))},{y1})"


def _line_events(line: dict, slot: dict, language: str, auto_furigana: bool, word_timing: bool) -> list[str]:
    text = str(line.get("text", "")).replace("\n", " ").strip()
    parts = parse_parts(text, language, auto_furigana)
    plain = "".join(base for base, _ in parts)
    if not plain.strip():
        return []
    units = _display_units(parts, language)
    family = font_family(language)

    offsets = prefix_widths(plain, MAIN_SIZE, family)
    width = offsets[-1]
    scale = min(1.0, MAX_TEXT_WIDTH / width) if width > 0 else 1.0
    row = slot["row"]
    x0 = MARGIN_X if row == 0 else RES_X - MARGIN_X - width * scale
    y = ROW_Y[row]
    clip_y0, clip_y1 = y + CLIP_TOP, y + CLIP_BOTTOM

    show, hide = slot["show"], slot["hide"]
    starts, ends = _char_times(plain, line, word_timing)

    def rel_ms(t: float) -> int:
        return int(round(max(0.0, t - show) * 1000))

    def x_at(char_index: int) -> float:
        return x0 + offsets[char_index] * scale

    scale_tag = f"\\fscx{scale * 100:.1f}" if scale < 0.999 else ""
    head = f"\\an7\\pos({x0:.1f},{y}){scale_tag}"
    ts = f"{_fmt_ts(show)},{_fmt_ts(hide)}"
    safe = _escape(plain)
    events = [f"Dialogue: 2,{ts},Base,,0,0,0,,{{{head}}}{safe}"]

    # sung layer: revealed by a clip whose right edge follows the lyric
    left_edge = x0 - 10
    wipe = [_clip(left_edge, clip_y0, left_edge, clip_y1)]
    last_c1 = max((u["c1"] for u in units), default=len(plain))
    for unit in units:
        t0 = starts[unit["c0"]]
        t1 = max(ends[unit["c1"] - 1], t0)
        a, b = rel_ms(t0), rel_ms(t1)
        if b <= a:
            b = a + 10
        right = x_at(unit["c1"]) + (10 if unit["c1"] == last_c1 else 0)
        # pin the edge at the unit's start so a pause before it does not creep
        wipe.append(f"\\t({max(a - 1, 0)},{a},{_clip(left_edge, clip_y0, x_at(unit['c0']), clip_y1)})")
        wipe.append(f"\\t({a},{b},{_clip(left_edge, clip_y0, right, clip_y1)})")
    events.append(f"Dialogue: 3,{ts},Sung,,0,0,0,,{{{head}{''.join(wipe)}}}{safe}")

    # furigana: one pair of events per ruby, centred over its base
    ruby_y = y + RUBY_DY
    for unit in units:
        ruby = unit.get("ruby")
        if not ruby:
            continue
        xa, xb = x_at(unit["c0"]), x_at(unit["c1"])
        ruby_w = text_width(ruby, RUBY_SIZE, family)
        ruby_scale = min(1.0, max(0.55, (xb - xa + 12) / ruby_w)) if ruby_w > 0 else 1.0
        rx = (xa + xb) / 2 - ruby_w * ruby_scale / 2
        r_tag = f"\\an7\\pos({rx:.1f},{ruby_y})" + (f"\\fscx{ruby_scale * 100:.1f}" if ruby_scale < 0.999 else "")
        r_safe = _escape(ruby)
        events.append(f"Dialogue: 2,{ts},Ruby,,0,0,0,,{{{r_tag}}}{r_safe}")
        t0 = starts[unit["c0"]]
        t1 = max(ends[unit["c1"] - 1], t0)
        a, b = rel_ms(t0), max(rel_ms(t1), rel_ms(t0) + 10)
        r_left, r_right = rx - 6, rx + ruby_w * ruby_scale + 6
        r_wipe = (
            _clip(r_left, clip_y0, r_left, clip_y1)
            + f"\\t({a},{b},{_clip(r_left, clip_y0, r_right, clip_y1)})"
        )
        events.append(f"Dialogue: 3,{ts},RubySung,,0,0,0,,{{{r_tag}{r_wipe}}}{r_safe}")

    if slot.get("count_in"):
        sing = float(line.get("sing_start", show))
        dot_y = y - 62
        for k in range(COUNT_IN_DOTS):
            off = sing - (COUNT_IN_DOTS - 1 - k) * COUNT_IN_STEP
            on = max(show, sing - COUNT_IN_DOTS * COUNT_IN_STEP - 0.6)
            if off - on < 0.1:
                continue
            events.append(
                f"Dialogue: 4,{_fmt_ts(on)},{_fmt_ts(off)},Dot,,0,0,0,,"
                f"{{\\an7\\pos({x0 + k * 38:.1f},{dot_y})\\fad(120,80)}}●"
            )
    return events


def _title_events(payload: dict, first_sing: float) -> list[str]:
    title = str(payload.get("title") or "").strip()
    artist = str(payload.get("artist") or "").strip()
    if not (title or artist) or first_sing < 2.5:
        return []
    start = 0.4
    end = min(max(first_sing - 0.8, start + 1.5), 8.0)
    ts = f"{_fmt_ts(start)},{_fmt_ts(end)}"
    events = []
    y = 268
    if title:
        family = font_family(detect_language(title))
        width = text_width(title, 72, family)
        scale = min(1.0, (RES_X - 160) / width) if width else 1.0
        tag = f"\\an5\\pos({RES_X // 2},{y})\\fad(500,500)" + (f"\\fscx{scale * 100:.0f}\\fscy{scale * 100:.0f}" if scale < 0.999 else "")
        events.append(f"Dialogue: 5,{ts},Title,,0,0,0,,{{{tag}}}{_escape(title)}")
        y += 92
    if artist:
        events.append(f"Dialogue: 5,{ts},Artist,,0,0,0,,{{\\an5\\pos({RES_X // 2},{y})\\fad(500,500)}}{_escape(artist)}")
        y += 62
    credits = []
    if payload.get("lyricist"):
        credits.append(f"作詞　{payload['lyricist']}")
    if payload.get("composer"):
        credits.append(f"作曲　{payload['composer']}")
    if credits:
        events.append(
            f"Dialogue: 5,{ts},Credit,,0,0,0,,{{\\an5\\pos({RES_X // 2},{y})\\fad(500,500)}}{_escape('　　'.join(credits))}"
        )
    return events


def _header(language: str, wipe_color: str) -> str:
    family = font_family(language)
    sung = WIPE_COLORS.get(wipe_color, WIPE_COLORS["blue"])
    fmt = (
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding"
    )

    def style(name, size, fill, outline, border, shadow, back="96000000"):
        return (
            f"Style: {name},{family},{size},&H00{fill},&H00{fill},&H00{outline},&H{back},"
            f"-1,0,0,0,100,100,0,0,1,{border},{shadow},7,0,0,0,1"
        )

    styles = [
        style("Base", MAIN_SIZE, "FFFFFF", "000000", 4, 2),
        style("Sung", MAIN_SIZE, sung, "FFFFFF", 4, 0),
        style("Ruby", RUBY_SIZE, "FFFFFF", "000000", 2.5, 1),
        style("RubySung", RUBY_SIZE, sung, "FFFFFF", 2.5, 0),
        style("Dot", 30, sung, "FFFFFF", 2.5, 1),
        style("Title", 72, "FFFFFF", sung, 5, 2),
        style("Artist", 40, "FFFFFF", "000000", 3, 1),
        style("Credit", 28, "FFFFFF", "000000", 2.5, 1),
    ]
    return (
        "[Script Info]\n"
        "Title: Karaoke\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {RES_X}\n"
        f"PlayResY: {RES_Y}\n"
        "WrapStyle: 2\n"
        "ScaledBorderAndShadow: yes\n"
        "Kerning: no\n"
        "YCbCr Matrix: TV.709\n"
        "\n[V4+ Styles]\n"
        f"{fmt}\n" + "\n".join(styles) + "\n"
        "\n[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )


def write_ass(lyrics_payload: dict, ass_path: Path) -> None:
    word_timing = bool(lyrics_payload.get("enable_word_timing", True))
    auto_furigana = bool(lyrics_payload.get("auto_furigana", True))
    wipe_color = str(lyrics_payload.get("wipe_color") or "blue").lower()

    lines = [l for l in lyrics_payload.get("lines", []) if str(l.get("text", "")).strip()]
    lines = sorted(lines, key=lambda l: float(l.get("sing_start", 0.0)))

    language = lyrics_payload.get("language")
    if language not in {"ja", "ko", "zh", "yue", "en"}:
        language = detect_language(" ".join(str(l.get("text", "")) for l in lines))

    events: list[str] = []
    if lines:
        events.extend(_title_events(lyrics_payload, float(lines[0].get("sing_start", 0.0))))
        for line, slot in zip(lines, _plan_rows(lines)):
            events.extend(_line_events(line, slot, language, auto_furigana, word_timing))

    ass_path.write_text(_header(language, wipe_color) + "\n".join(events) + "\n", encoding="utf-8")
    logger.info(
        "ASS written: %d lines, %d events, language=%s, word_timing=%s, wipe=%s",
        len(lines), len(events), language, word_timing, wipe_color,
    )
