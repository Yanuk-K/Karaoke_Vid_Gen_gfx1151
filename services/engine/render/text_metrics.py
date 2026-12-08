"""Text width measurement that matches what libass will draw.

The wipe is an animated clip rectangle, so the renderer has to know where
every character starts and ends on screen. libass sizes a font so that
ascender + descender equals the ASS font size, and with ``Kerning: no`` it
advances glyph by glyph, which Pillow reproduces from the same font file.
"""
from __future__ import annotations

import logging
import subprocess
import unicodedata
from functools import lru_cache

logger = logging.getLogger(__name__)

_MEASURE_PX = 200

FONT_FAMILIES = {
    "ja": "Noto Sans CJK JP",
    "ko": "Noto Sans CJK KR",
    "zh": "Noto Sans CJK SC",
    "yue": "Noto Sans CJK TC",
    "en": "Noto Sans CJK JP",
}


def font_family(language: str) -> str:
    return FONT_FAMILIES.get(language, "Noto Sans CJK JP")


@lru_cache(maxsize=16)
def _load(family: str, bold: bool):
    """(ImageFont, line_height_ratio) or None when the font cannot be loaded."""
    try:
        from PIL import ImageFont

        pattern = f"{family}:bold" if bold else family
        out = subprocess.run(
            ["fc-match", "-f", "%{file}|%{index}", pattern],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
        path, _, index = out.partition("|")
        font = ImageFont.truetype(path, _MEASURE_PX, index=int(index or 0))
        ascent, descent = font.getmetrics()
        return font, (ascent + descent) / _MEASURE_PX
    except Exception as exc:  # fontconfig or Pillow missing
        logger.warning("Font metrics unavailable for %s (%s); using estimates", family, exc)
        return None


def _estimate(text: str) -> float:
    """Width in em units when no font is available."""
    width = 0.0
    for ch in text:
        if unicodedata.east_asian_width(ch) in ("W", "F"):
            width += 1.0
        elif ch.isspace():
            width += 0.25
        else:
            width += 0.58
    return width


def text_width(text: str, font_size: float, family: str, bold: bool = True) -> float:
    """Advance width in pixels of ``text`` at ASS font size ``font_size``."""
    if not text:
        return 0.0
    loaded = _load(family, bold)
    if loaded is None:
        return _estimate(text) * font_size / 1.448
    font, ratio = loaded
    return font.getlength(text) / _MEASURE_PX * (font_size / ratio)


def prefix_widths(text: str, font_size: float, family: str, bold: bool = True) -> list[float]:
    """x offset of every character boundary: len(text) + 1 values, starting at 0."""
    offsets = [0.0]
    total = 0.0
    for ch in text:
        total += text_width(ch, font_size, family, bold)
        offsets.append(total)
    return offsets
