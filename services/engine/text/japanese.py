"""Japanese helpers: readings, per-kanji furigana and mora weights.

Japanese karaoke telops put ruby over every kanji and wipe at mora pace, so
the renderer needs to know how each kanji run is read and how long each
character should take relative to its neighbours.
"""
from __future__ import annotations

import re
from functools import lru_cache

_KANJI_RE = re.compile(r"[㐀-䶿一-鿿豈-﫿々〆ヶ]")
_KANA_RE = re.compile(r"[぀-ゟ゠-ヿ]")
_SMALL_KANA = set("ぁぃぅぇぉゃゅょゎァィゥェォャュョヮ")


def is_kanji(ch: str) -> bool:
    return bool(_KANJI_RE.match(ch))


def is_kana(ch: str) -> bool:
    return bool(_KANA_RE.match(ch))


def has_kanji(text: str) -> bool:
    return bool(_KANJI_RE.search(text))


def is_japanese(text: str) -> bool:
    """Kana present. Han-only text is ambiguous and is not claimed here."""
    return bool(_KANA_RE.search(text))


def kata_to_hira(text: str) -> str:
    return "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in text)


def mora_count(kana: str) -> int:
    """Number of morae in a kana string (small kana fuse with the previous one)."""
    count = sum(1 for c in kana if (is_kana(c) or c == "ー") and c not in _SMALL_KANA)
    return max(count, 1) if kana else 0


@lru_cache(maxsize=1)
def _tagger():
    try:
        import fugashi

        return fugashi.Tagger()
    except Exception:
        return None


def tokenize_with_readings(text: str) -> list[tuple[str, str | None]]:
    """[(surface, hiragana reading or None)] covering ``text`` exactly (whitespace kept)."""
    tagger = _tagger()
    if tagger is None or not text:
        return [(text, None)] if text else []
    out: list[tuple[str, str | None]] = []
    cursor = 0
    for word in tagger(text):
        surface = word.surface
        idx = text.find(surface, cursor)
        if idx < 0:
            continue
        if idx > cursor:
            out.append((text[cursor:idx], None))
        kana = getattr(word.feature, "kana", None)
        out.append((surface, kata_to_hira(kana) if kana and kana != "*" else None))
        cursor = idx + len(surface)
    if cursor < len(text):
        out.append((text[cursor:], None))
    return out


def split_furigana(surface: str, reading: str | None) -> list[tuple[str, str | None]]:
    """Split a token into (base, ruby) parts so ruby sits only over kanji runs.

    ``焼きつける`` / ``やきつける`` -> [("焼", "や"), ("きつける", None)]
    """
    if not reading or not has_kanji(surface):
        return [(surface, None)]

    runs: list[tuple[str, bool]] = []  # (text, is_kanji_run)
    for ch in surface:
        kanji = is_kanji(ch)
        if runs and runs[-1][1] == kanji:
            runs[-1] = (runs[-1][0] + ch, kanji)
        else:
            runs.append((ch, kanji))

    pattern = "".join("(.+?)" if kanji else re.escape(kata_to_hira(text)) for text, kanji in runs)
    match = re.fullmatch(pattern, reading)
    if not match:
        return [(surface, reading)]

    parts: list[tuple[str, str | None]] = []
    group = 1
    for text, kanji in runs:
        if kanji:
            parts.append((text, match.group(group)))
            group += 1
        else:
            parts.append((text, None))
    return parts


def annotate(text: str) -> list[tuple[str, str | None]]:
    """(base, ruby) parts for a plain Japanese string; ruby only on kanji runs."""
    parts: list[tuple[str, str | None]] = []
    for surface, reading in tokenize_with_readings(text):
        parts.extend(split_furigana(surface, reading))
    return parts


def to_reading(text: str) -> str:
    """Hiragana reading of the whole string, for script-independent matching."""
    out = []
    for surface, reading in tokenize_with_readings(text):
        out.append(reading if reading else kata_to_hira(surface))
    return "".join(out)


def char_weights(base: str, ruby: str | None) -> list[float]:
    """Relative singing time of each character in ``base``."""
    if ruby and has_kanji(base):
        total = float(mora_count(ruby))
        return [total / len(base)] * len(base)
    weights = []
    for ch in base:
        if ch in _SMALL_KANA:
            weights.append(0.35)
        elif is_kana(ch) or ch == "ー" or is_kanji(ch):
            weights.append(1.0)
        elif ch.isalnum():
            weights.append(0.5)
        else:
            weights.append(0.0)
    return weights
