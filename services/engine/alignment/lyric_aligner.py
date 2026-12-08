"""Lyric-to-audio alignment built on ASR anchors plus forced alignment.

Two entry points:

* ``transcript_segments``: turn chunked ASR text into phrase-level segments
  with token timestamps (used when no lyrics were supplied).
* ``align_official_lines``: place user-supplied lyric lines on the audio.
  ASR words give a rough position for every line (matched on readings, so
  kanji/kana spelling differences do not matter); the official text is then
  force-aligned inside tight audio windows, which is where the precision
  comes from.

Both produce per-token times; ``build_line`` converts those into the
per-character / per-word units the renderer wipes through.
"""
from __future__ import annotations

import logging
import re
from bisect import bisect_right
from dataclasses import dataclass, field

import numpy as np

from services.engine.alignment.forced_aligner import ForcedAligner, TimedToken
from services.engine.alignment.vocal_activity import ASR_SAMPLE_RATE, Region
from services.engine.text import japanese as ja

from services.engine.alignment.llm_matcher import add_llm_anchors

logger = logging.getLogger(__name__)

FURIGANA_RE = re.compile(r"\{([^|{}]+)\|([^{}]+)\}")
_PHRASE_SPLIT_RE = re.compile(r"[、。，,．.!?！？…~〜「」『』()（）\[\]\n]+")
_HANGUL_RE = re.compile(r"[가-힯]")
_HAN_RE = re.compile(r"[㐀-䶿一-鿿]")
_LATIN_WORD_RE = re.compile(r"[A-Za-z0-9'’]+")

DEBUG: dict | None = None

PASS1_SPANS = (8.0, 14.0, 22.0)
PASS2_MAX_SHIFT = 1.0

MAX_LINE_CHARS = {"ja": 18, "zh": 18, "yue": 18, "ko": 24, "en": 38}


# ---------------------------------------------------------------------------
# text helpers
# ---------------------------------------------------------------------------

def detect_language(text: str) -> str:
    if ja.is_japanese(text):
        return "ja"
    if _HANGUL_RE.search(text):
        return "ko"
    if _HAN_RE.search(text):
        return "zh"
    return "en"


def is_scriptio_continua(language: str) -> bool:
    return language in {"ja", "zh", "yue"}


def strip_markup(text: str) -> str:
    return FURIGANA_RE.sub(lambda m: m.group(1), text)


def visible_len(text: str) -> int:
    return len(strip_markup(text).strip())


def parse_parts(text: str, language: str, auto_furigana: bool) -> list[tuple[str, str | None]]:
    """Split a lyric line into (base, ruby) parts. Explicit {base|ruby} wins."""
    parts: list[tuple[str, str | None]] = []

    def plain(segment: str) -> None:
        if not segment:
            return
        if auto_furigana and language == "ja" and ja.has_kanji(segment):
            parts.extend(ja.annotate(segment))
        else:
            parts.append((segment, None))

    idx = 0
    for match in FURIGANA_RE.finditer(text):
        plain(text[idx : match.start()])
        parts.append((match.group(1), match.group(2).strip() or None))
        idx = match.end()
    plain(text[idx:])
    return parts


def add_furigana_markup(text: str) -> str:
    """Rewrite a Japanese line so every kanji run carries {base|ruby} markup."""
    out = []
    for base, ruby in parse_parts(text, "ja", auto_furigana=True):
        out.append(f"{{{base}|{ruby}}}" if ruby else base)
    return "".join(out)


def split_for_display(text: str, language: str) -> list[str]:
    """Break an over-long lyric line at the most natural point near its middle."""
    text = text.strip()
    limit = MAX_LINE_CHARS.get(language, 38)
    if not text or visible_len(text) <= limit:
        return [text] if text else []

    # candidate break offsets (index into ``text`` where the right half starts)
    protected = [(m.start(), m.end()) for m in FURIGANA_RE.finditer(text)]

    def inside_markup(i: int) -> bool:
        return any(s < i < e for s, e in protected)

    candidates: list[tuple[int, float]] = []  # (offset, penalty)
    for i in range(1, len(text)):
        if inside_markup(i):
            continue
        prev, cur = text[i - 1], text[i]
        if prev.isspace() or prev in "、。，,!?！？":
            candidates.append((i, 0.0))
        elif is_scriptio_continua(language) and not cur.isspace():
            # avoid orphaning small kana / prolonged marks / breaking latin words
            if cur in "ぁぃぅぇぉゃゅょっァィゥェォャュョッー、。" or (prev.isascii() and cur.isascii()):
                continue
            kana_to_kanji = ja.is_kana(prev) and ja.is_kanji(cur)
            candidates.append((i, 2.0 if kana_to_kanji else 6.0))
    if not candidates:
        return [text]

    total = visible_len(text)

    def cost(c: tuple[int, float]) -> float:
        left = visible_len(text[: c[0]])
        return abs(left - total / 2) + c[1]

    cut = min(candidates, key=cost)[0]
    left, right = text[:cut].strip(), text[cut:].strip()
    if not left or not right:
        return [text]
    return split_for_display(left, language) + split_for_display(right, language)


def _match_units(text: str, language: str) -> str:
    """Normalise text to a script-independent string for fuzzy matching."""
    text = strip_markup(text)
    if language == "ja":
        text = ja.to_reading(text)
    return "".join(ch for ch in text.lower() if ch.isalnum())


# ---------------------------------------------------------------------------
# token post-processing
# ---------------------------------------------------------------------------

def _region_end_after(regions: list[Region], starts: list[float], t: float) -> float | None:
    i = bisect_right(starts, t) - 1
    if i >= 0 and regions[i].start <= t <= regions[i].end:
        return regions[i].end
    return None


def polish_tokens(
    tokens: list[TimedToken],
    regions: list[Region],
    hard_end: float,
    join_gap: float = 0.35,
) -> list[TimedToken]:
    """Make raw aligner stamps wipe-friendly.

    Tokens inside a phrase become contiguous (the wipe should not stall on a
    consonant), collapsed tokens get a minimum length, and the last token is
    stretched over the held note using the vocal activity of the stem.
    """
    if not tokens:
        return tokens
    out = [TimedToken(t.text, float(t.start), float(max(t.end, t.start))) for t in tokens]
    for i in range(1, len(out)):
        if out[i].start < out[i - 1].start:
            out[i].start = out[i - 1].start
        out[i].end = max(out[i].end, out[i].start)
    for i in range(len(out) - 1):
        nxt = out[i + 1].start
        if nxt - out[i].end < join_gap or out[i].end > nxt:
            out[i].end = nxt
    # collapsed runs: spread tokens that share one instant over the time to the next distinct stamp
    i = 0
    while i < len(out):
        j = i
        while j + 1 < len(out) and out[j + 1].start - out[i].start < 0.02:
            j += 1
        if j > i:
            span_end = out[j].end if out[j].end - out[i].start > 0.04 * (j - i + 1) else out[i].start + 0.12 * (j - i + 1)
            step = (span_end - out[i].start) / (j - i + 1)
            base = out[i].start
            for k in range(i, j + 1):
                out[k].start = base + step * (k - i)
                out[k].end = base + step * (k - i + 1)
        i = j + 1

    last = out[-1]
    starts = [r.start for r in regions]
    held = _region_end_after(regions, starts, min(last.end, max(last.start, last.end - 0.02)))
    target = last.end
    if held is not None and held > last.end:
        target = min(held, last.end + 4.0)
    target = max(target, last.start + 0.25)
    last.end = max(last.start + 0.05, min(target, hard_end))
    return out


# ---------------------------------------------------------------------------
# line construction
# ---------------------------------------------------------------------------

@dataclass
class AlignedLine:
    text: str
    start: float
    end: float
    words: list[dict] = field(default_factory=list)
    confidence: float = 1.0


def _display_units(parts: list[tuple[str, str | None]], language: str) -> list[dict]:
    """Units the wipe advances through: ruby groups, CJK characters, or words."""
    units: list[dict] = []
    offset = 0
    for base, ruby in parts:
        if ruby:
            units.append({"text": base, "ruby": ruby, "c0": offset, "c1": offset + len(base)})
            offset += len(base)
            continue
        if is_scriptio_continua(language):
            i = 0
            while i < len(base):
                ch = base[i]
                m = _LATIN_WORD_RE.match(base, i)
                if m:
                    units.append({"text": m.group(0), "ruby": None, "c0": offset + i, "c1": offset + m.end()})
                    i = m.end()
                    continue
                if ch.isspace():
                    i += 1
                    continue
                attach = not ch.isalnum() or ch in "ぁぃぅぇぉゃゅょゎァィゥェォャュョヮー"
                if attach and units and units[-1]["c1"] == offset + i and not units[-1]["ruby"]:
                    units[-1]["text"] += ch
                    units[-1]["c1"] += 1
                else:
                    units.append({"text": ch, "ruby": None, "c0": offset + i, "c1": offset + i + 1})
                i += 1
        else:
            for m in re.finditer(r"\S+", base):
                units.append({"text": m.group(0), "ruby": None, "c0": offset + m.start(), "c1": offset + m.end()})
        offset += len(base)
    return units


def _char_times(
    plain: str,
    tokens: list[TimedToken],
    language: str,
    is_kept,
) -> tuple[np.ndarray, np.ndarray]:
    """Start/end time of every character of ``plain`` from aligner tokens."""
    n = len(plain)
    starts = np.zeros(n)
    ends = np.zeros(n)
    kept = [i for i, ch in enumerate(plain) if is_kept(ch)]
    if not kept or not tokens:
        t0 = tokens[0].start if tokens else 0.0
        t1 = tokens[-1].end if tokens else 0.0
        starts[:] = np.linspace(t0, t1, n, endpoint=False) if n else []
        ends[:] = np.linspace(t0, t1, n + 1)[1:] if n else []
        return starts, ends

    tok_lens = [max(1, len(t.text)) for t in tokens]
    scale = len(kept) / float(sum(tok_lens))
    bounds = np.rint(np.cumsum([0] + tok_lens) * scale).astype(int)
    bounds[-1] = len(kept)

    for k, tok in enumerate(tokens):
        idxs = kept[bounds[k] : bounds[k + 1]]
        if not idxs:
            continue
        if language == "ja":
            weights = [2.0 if ja.is_kanji(plain[i]) else (0.35 if plain[i] in "ぁぃぅぇぉゃゅょァィゥェォャュョ" else 1.0) for i in idxs]
        else:
            weights = [1.0] * len(idxs)
        cum = np.cumsum([0.0] + weights) / sum(weights)
        for j, i in enumerate(idxs):
            starts[i] = tok.start + (tok.end - tok.start) * cum[j]
            ends[i] = tok.start + (tok.end - tok.start) * cum[j + 1]

    # characters the aligner dropped (punctuation, spaces) or rounding left untouched
    assigned = np.zeros(n, dtype=bool)
    for k in range(len(tokens)):
        assigned[kept[bounds[k] : bounds[k + 1]]] = True
    prev_end = tokens[0].start
    for i in range(n):
        if assigned[i]:
            prev_end = ends[i]
        else:
            starts[i] = ends[i] = prev_end
    return starts, ends


def build_line(
    text: str,
    tokens: list[TimedToken],
    language: str,
    aligner: ForcedAligner,
    auto_furigana: bool = True,
    confidence: float = 1.0,
) -> AlignedLine:
    """Combine lyric text and its timed tokens into a line with wipe units."""
    parts = parse_parts(text, language, auto_furigana)
    plain = "".join(base for base, _ in parts)
    units = _display_units(parts, language)
    starts, ends = _char_times(plain, tokens, language, aligner.is_kept_char)

    line_start = tokens[0].start if tokens else 0.0
    line_end = tokens[-1].end if tokens else line_start

    words: list[dict] = []
    for unit in units:
        idxs = [i for i in range(unit["c0"], unit["c1"]) if aligner.is_kept_char(plain[i])]
        if idxs:
            w_start, w_end = float(starts[idxs[0]]), float(ends[idxs[-1]])
        elif words:
            words[-1]["text"] += unit["text"]
            continue
        else:
            w_start = w_end = line_start
        words.append({"text": unit["text"], "ruby": unit["ruby"], "start": w_start, "end": w_end})

    # enforce contiguity inside the line and a sane minimum per unit
    for i, w in enumerate(words):
        if i and w["start"] < words[i - 1]["start"]:
            w["start"] = words[i - 1]["start"]
        w["end"] = max(w["end"], w["start"])
    for w in words:
        w["start"] = round(w["start"], 3)
        w["end"] = round(w["end"], 3)

    display_text = text
    if auto_furigana and language == "ja":
        display_text = "".join(f"{{{b}|{r}}}" if r else b for b, r in parts)
    return AlignedLine(
        text=display_text,
        start=round(line_start, 3),
        end=round(max(line_end, line_start + 0.05), 3),
        words=words,
        confidence=confidence,
    )


# ---------------------------------------------------------------------------
# ASR text -> segments (no lyrics supplied)
# ---------------------------------------------------------------------------

def _split_phrases(text: str, language: str) -> list[str]:
    phrases = [p.strip() for p in _PHRASE_SPLIT_RE.split(text)]
    out: list[str] = []
    for phrase in phrases:
        if not phrase:
            continue
        if is_scriptio_continua(language):
            # ASR sometimes separates sung phrases with spaces between CJK runs
            pieces = re.split(r"(?<=[^\x00-\x7f])\s+(?=[^\x00-\x7f])", phrase)
            out.extend(p.strip() for p in pieces if p.strip())
        else:
            out.append(phrase)
    return out


def _slice_phrase(phrase: str, groups: list[list[TimedToken]], language: str) -> list[str]:
    """Cut ``phrase`` into one piece per token group, keeping its own spacing.

    Aligner tokens are morphemes for Korean, so joining them with spaces
    would write "전기 가" for "전기가"; slicing the original text does not.
    """
    if len(groups) == 1:
        return [phrase]
    cuts: list[int] = []
    cursor = 0
    for group in groups:
        pos = phrase.find(group[0].text, cursor)
        if pos < 0:
            joiner = "" if is_scriptio_continua(language) else " "
            return [joiner.join(t.text for t in g) for g in groups]
        cuts.append(pos)
        for tok in group:
            found = phrase.find(tok.text, cursor)
            if found >= 0:
                cursor = found + len(tok.text)
    cuts[0] = 0
    cuts.append(len(phrase))
    return [phrase[a:b].strip() for a, b in zip(cuts, cuts[1:])]


def transcript_segments(
    audio_16k: np.ndarray,
    chunks: list[dict],
    language: str,
    aligner: ForcedAligner,
    regions: list[Region],
) -> list[dict]:
    """Force-align each ASR chunk's text inside its own window.

    ``chunks``: [{"start", "end", "text"}]. Returns phrase segments
    [{"text", "start", "end", "words": [{"word", "start", "end"}]}].
    """
    windows: list[tuple[np.ndarray, list[str]]] = []
    meta: list[tuple[dict, list[tuple[str, int]]]] = []
    for chunk in chunks:
        phrases = _split_phrases(chunk.get("text", ""), language)
        tokens: list[str] = []
        spans: list[tuple[str, int]] = []
        for phrase in phrases:
            toks = aligner.tokenize(phrase, language)
            if toks:
                spans.append((phrase, len(toks)))
                tokens.extend(toks)
        s = int(chunk["start"] * ASR_SAMPLE_RATE)
        e = int(chunk["end"] * ASR_SAMPLE_RATE)
        windows.append((audio_16k[s:e], tokens))
        meta.append((chunk, spans))

    aligned = aligner.align_tokens(windows)
    limit = MAX_LINE_CHARS.get(language, 38)
    segments: list[dict] = []
    for (chunk, spans), timed in zip(meta, aligned):
        if not timed:
            continue
        offset = float(chunk["start"])
        cursor = 0
        for phrase, count in spans:
            toks = [TimedToken(t.text, t.start + offset, t.end + offset) for t in timed[cursor : cursor + count]]
            cursor += count
            if not toks:
                continue
            # split a phrase where the singer actually pauses, or when it is too long to show
            groups: list[list[TimedToken]] = [[toks[0]]]
            for prev, tok in zip(toks, toks[1:]):
                length = sum(len(t.text) for t in groups[-1])
                if tok.start - prev.end > 0.8 or length + len(tok.text) > limit:
                    groups.append([tok])
                else:
                    groups[-1].append(tok)
            pieces = _slice_phrase(phrase, groups, language)
            for group, seg_text in zip(groups, pieces):
                segments.append(
                    {
                        "text": seg_text,
                        "start": round(group[0].start, 3),
                        "end": round(group[-1].end, 3),
                        "words": [
                            {"word": t.text, "start": round(t.start, 3), "end": round(t.end, 3)} for t in group
                        ],
                    }
                )
    segments.sort(key=lambda s: s["start"])
    for i, seg in enumerate(segments):
        seg["id"] = f"seg_{i + 1}"
        seg["confidence"] = 1.0
    return segments


def lines_from_segments(
    segments: list[dict],
    language: str,
    aligner: ForcedAligner,
    regions: list[Region],
    duration: float,
    auto_furigana: bool = True,
) -> list[AlignedLine]:
    lines: list[AlignedLine] = []
    usable = [s for s in segments if s.get("words") and s.get("start") is not None]
    for i, seg in enumerate(usable):
        next_start = float(usable[i + 1]["start"]) if i + 1 < len(usable) else duration
        tokens = [TimedToken(w["word"], float(w["start"]), float(w["end"])) for w in seg["words"]]
        tokens = polish_tokens(tokens, regions, hard_end=max(tokens[-1].start + 0.1, next_start - 0.05))
        lines.append(build_line(seg["text"], tokens, language, aligner, auto_furigana))
    return lines


# ---------------------------------------------------------------------------
# official lyrics -> aligned lines
# ---------------------------------------------------------------------------

def _asr_units(asr_words: list[dict], language: str) -> tuple[str, np.ndarray]:
    chars: list[str] = []
    times: list[float] = []
    for word in asr_words:
        try:
            start, end = float(word["start"]), float(word["end"])
        except (KeyError, TypeError, ValueError):
            continue
        norm = _match_units(str(word.get("word", "")), language)
        for i, ch in enumerate(norm):
            chars.append(ch)
            times.append(start + (end - start) * (i + 0.5) / len(norm))
    return "".join(chars), np.asarray(times)


def _global_align(a: str, b: str, match: int = 2, mismatch: int = -1, gap: int = -1) -> list[tuple[int, int]]:
    """Needleman-Wunsch alignment; returns (i, j) index pairs of equal characters.

    A true global alignment matters for songs: verses and choruses repeat, and
    a greedy longest-block matcher will happily pair verse 1 of the lyric
    sheet with verse 2 of the audio.
    """
    n, m = len(a), len(b)
    if not n or not m:
        return []
    av = np.frombuffer(a.encode("utf-32-le"), dtype=np.uint32)
    bv = np.frombuffer(b.encode("utf-32-le"), dtype=np.uint32)
    H = np.zeros((n + 1, m + 1), dtype=np.int32)
    cols = np.arange(m + 1, dtype=np.int32)
    H[0] = cols * gap
    for i in range(1, n + 1):
        prev = H[i - 1]
        diag = prev[:-1] + np.where(bv == av[i - 1], match, mismatch)
        best = np.maximum(diag, prev[1:] + gap)
        row = np.empty(m + 1, dtype=np.int32)
        row[0] = i * gap
        row[1:] = best
        # horizontal gaps: row[j] = max_k<=j (row[k] + gap * (j - k))
        H[i] = np.maximum.accumulate(row - gap * cols) + gap * cols

    pairs: list[tuple[int, int]] = []
    i, j = n, m
    while i > 0 and j > 0:
        score = H[i, j]
        same = av[i - 1] == bv[j - 1]
        if score == H[i - 1, j - 1] + (match if same else mismatch):
            if same:
                pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif score == H[i - 1, j] + gap:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return pairs


def anchor_lines(
    lines: list[str],
    asr_words: list[dict],
    language: str,
) -> list[tuple[float | None, float | None, float]]:
    """Rough (start, end, confidence) per official line from aligning it to ASR words."""
    asr_seq, asr_times = _asr_units(asr_words, language)
    norms = [_match_units(line, language) for line in lines]
    off_seq = "".join(norms)
    owner = np.repeat(np.arange(len(lines)), [len(n) for n in norms]) if off_seq else np.array([], dtype=int)

    hits: list[list[float]] = [[] for _ in lines]
    for i, j in _global_align(off_seq, asr_seq):
        hits[int(owner[i])].append(float(asr_times[j]))

    anchors: list[tuple[float | None, float | None, float]] = []
    for norm, times in zip(norms, hits):
        n = max(len(norm), 1)
        if not times:
            anchors.append((None, None, 0.0))
            continue
        # keep the densest cluster; a lone hit seconds away is a coincidence
        clusters: list[list[float]] = [[times[0]]]
        for t in times[1:]:
            if t - clusters[-1][-1] > 2.5:
                clusters.append([t])
            else:
                clusters[-1].append(t)
        cluster = max(clusters, key=len)
        conf = len(cluster) / n
        if conf >= 0.5 and len(cluster) >= 2:
            anchors.append((cluster[0], cluster[-1], conf))
        else:
            anchors.append((None, None, conf))
    return anchors


def _fill_estimates(
    anchors: list[tuple[float | None, float | None, float]],
    weights: list[int],
    regions: list[Region],
    duration: float,
) -> list[tuple[float, float]]:
    """Give every line a time estimate; unanchored lines share the gap between anchors."""
    n = len(anchors)
    est: list[tuple[float, float] | None] = [
        (a[0], max(a[1], a[0] + 0.2)) if a[0] is not None else None for a in anchors
    ]
    first_voice = regions[0].start if regions else 0.0
    last_voice = regions[-1].end if regions else duration
    i = 0
    while i < n:
        if est[i] is not None:
            i += 1
            continue
        j = i
        while j < n and est[j] is None:
            j += 1
        left = est[i - 1][1] if i > 0 else first_voice
        right = est[j][0] if j < n else last_voice
        if right <= left:
            right = left + 0.5 * (j - i)
        total = float(sum(max(1, weights[k]) for k in range(i, j)))
        cursor = left
        for k in range(i, j):
            span = (right - left) * max(1, weights[k]) / total
            est[k] = (cursor, cursor + span)
            cursor += span
        i = j
    return [e for e in est]  # type: ignore[misc]


def _group_windows(
    est: list[tuple[float, float]],
    anchored: list[bool],
    duration: float,
    max_span: float,
    break_gap: float,
    pad: float,
) -> list[tuple[int, int, float, float]]:
    """Consecutive-line groups with the audio window each is aligned in."""
    groups: list[tuple[int, int]] = []
    start = 0
    for i in range(1, len(est)):
        gap = est[i][0] - est[i - 1][1]
        span = est[i][1] - est[start][0]
        # Only cut in front of an anchored line: an interpolated estimate is
        # not trustworthy enough to be a window edge, an anchor is.
        if anchored[i] and (span > max_span or (gap > break_gap and anchored[i - 1])):
            groups.append((start, i))
            start = i
    groups.append((start, len(est)))

    windows = []
    for gi, (a, b) in enumerate(groups):
        lo_limit = est[groups[gi - 1][1] - 1][1] if gi else 0.0
        hi_limit = est[groups[gi + 1][0]][0] if gi + 1 < len(groups) else duration
        lo_pad = pad if anchored[a] else 8.0
        hi_pad = pad if anchored[b - 1] else 8.0
        w_start = max(0.0, min(est[a][0], max(lo_limit - 0.3, est[a][0] - lo_pad)))
        w_end = min(duration, max(est[b - 1][1], min(hi_limit + 0.3, est[b - 1][1] + hi_pad)))
        windows.append((a, b, w_start, w_end))
    return windows


def _run_windows(
    audio_16k: np.ndarray,
    line_tokens: list[list[str]],
    windows: list[tuple[int, int, float, float]],
    aligner: ForcedAligner,
) -> list[list[TimedToken] | None]:
    payload = []
    for a, b, w_start, w_end in windows:
        tokens = [tok for k in range(a, b) for tok in line_tokens[k]]
        payload.append((audio_16k[int(w_start * ASR_SAMPLE_RATE) : int(w_end * ASR_SAMPLE_RATE)], tokens))
    aligned = aligner.align_tokens(payload)

    per_line: list[list[TimedToken] | None] = [None] * len(line_tokens)
    for (a, b, w_start, _), timed in zip(windows, aligned):
        if not timed:
            continue
        cursor = 0
        for k in range(a, b):
            count = len(line_tokens[k])
            per_line[k] = [TimedToken(t.text, t.start + w_start, t.end + w_start) for t in timed[cursor : cursor + count]]
            cursor += count
    return per_line


def align_official_lines(
    audio_16k: np.ndarray,
    lines: list[str],
    asr_words: list[dict],
    language: str,
    aligner: ForcedAligner,
    regions: list[Region],
    auto_furigana: bool = True,
) -> list[AlignedLine]:
    duration = len(audio_16k) / ASR_SAMPLE_RATE
    plain = [strip_markup(line) for line in lines]
    line_tokens = [aligner.tokenize(p, language) for p in plain]
    weights = [sum(len(t) for t in toks) for toks in line_tokens]

    anchors = anchor_lines(lines, asr_words, language)
    logger.info("Lyric anchoring: %d/%d lines matched to ASR", sum(a[0] is not None for a in anchors), len(lines))
    anchors = add_llm_anchors(plain, asr_words, anchors, weights)
    anchored = [a[0] is not None for a in anchors]
    est = _fill_estimates(anchors, weights, regions, duration)

    # pass 1: windows pinned to the ASR anchors. The aligner is sensitive to
    # how a window happens to be cut (a shouted chorus the ASR missed can drag
    # a whole window), so run three window sizes and keep, per line, the
    # placement the majority agrees on.
    candidates: list[list[list[TimedToken] | None]] = []
    windows: list[tuple[int, int, float, float]] = []
    for span in PASS1_SPANS:
        windows = _group_windows(est, anchored, duration, max_span=span, break_gap=2.5, pad=1.2)
        candidates.append(_run_windows(audio_16k, line_tokens, windows, aligner))

    per_line: list[list[TimedToken] | None] = []
    for k in range(len(lines)):
        options = [c[k] for c in candidates if c[k]]
        if not options:
            per_line.append(None)
            continue
        options.sort(key=lambda toks: toks[0].start)
        per_line.append(options[len(options) // 2])

    if DEBUG is not None:
        DEBUG.update(
            anchors=[(round(a[0], 2), round(a[1], 2)) if a[0] is not None else None for a in anchors],
            p1=[round(t[0].start, 2) if t else None for t in per_line],
            w1=[(a, b, round(s, 1), round(e, 1)) for a, b, s, e in windows],
        )

    # pass 2: re-align in tight windows cut at the pauses pass 1 found. A
    # tight window is more precise, but it can only refine: a result that
    # moves a line far from the pass-1 consensus is rejected.
    refined_est = []
    for k, toks in enumerate(per_line):
        if toks:
            refined_est.append((toks[0].start, max(toks[-1].end, toks[0].start + 0.1)))
        else:
            refined_est.append(est[k])
    for k in range(1, len(refined_est)):
        if refined_est[k][0] < refined_est[k - 1][0]:
            refined_est[k] = (refined_est[k - 1][0], max(refined_est[k][1], refined_est[k - 1][0] + 0.1))
    windows2 = _group_windows(refined_est, [True] * len(lines), duration, max_span=12.0, break_gap=0.8, pad=0.6)
    per_line2 = _run_windows(audio_16k, line_tokens, windows2, aligner)
    if DEBUG is not None:
        DEBUG.update(w2=[(a, b, round(s, 1), round(e, 1)) for a, b, s, e in windows2])
    for k in range(len(lines)):
        if per_line2[k] and (per_line[k] is None or abs(per_line2[k][0].start - per_line[k][0].start) <= PASS2_MAX_SHIFT):
            per_line[k] = per_line2[k]

    result: list[AlignedLine] = []
    for k, text in enumerate(lines):
        toks = per_line[k]
        if not toks:
            toks = [TimedToken(plain[k], est[k][0], est[k][1])] if line_tokens[k] else [TimedToken(plain[k] or text, est[k][0], est[k][1])]
        nxt = None
        for m in range(k + 1, len(lines)):
            if per_line[m]:
                nxt = per_line[m][0].start
                break
        hard_end = max(toks[-1].start + 0.1, (nxt if nxt is not None else duration) - 0.05)
        toks = polish_tokens(toks, regions, hard_end=hard_end)
        result.append(build_line(text, toks, language, aligner, auto_furigana, confidence=anchors[k][2]))
    return result
