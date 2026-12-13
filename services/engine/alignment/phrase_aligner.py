"""Phrase-level re-flow and repeat expansion for supplied lyrics.

The forced aligner places a lyric line precisely *inside a window*, but the
window comes from the ASR anchors. When a song repeats a chorus more often
than the lyric sheet does, or when a line is anchored to an intro blip, the
anchors can skip a sung phrase. The lines are then shifted onto the wrong
occurrence, even though each line's timing inside its window is fine.

This module fixes the assignment, not the alignment:

1. Split the vocal into sung phrases (ASR chunks when the backend provides
   them, otherwise the segments intersected with vocal-activity regions).
2. Take the contiguous line blocks the base alignment produced and re-flow
   them, in order, onto the sung phrases in order. This uses the fact that the
   sheet and the performance are both monotonic, so it cannot skip a phrase
   that the base alignment happened to miss.
3. Any sung phrase left over is a section the sheet omitted (a repeated
   chorus, usually). Pick the earlier block it repeats - by text similarity,
   with an optional LLM tie-break among the closest candidates - and align
   that block's words into the leftover phrase, emitting duplicate lines.

Everything is measured by ``scripts/bench_alignment.py``.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from difflib import SequenceMatcher

import numpy as np

from services.engine.alignment import lyric_aligner as la
from services.engine.alignment.forced_aligner import ForcedAligner, TimedToken
from services.engine.alignment.vocal_activity import ASR_SAMPLE_RATE, Region

logger = logging.getLogger(__name__)

MIN_PHRASE_SECONDS = 2.0
MIN_PHRASE_CHARS = 4
MIN_REPEAT_SIM = 0.35
MAX_LLM_CANDIDATES = 4
WINDOW_PAD = 0.12


@dataclass(frozen=True)
class Phrase:
    start: float
    end: float
    text: str

    @property
    def duration(self) -> float:
        return self.end - self.start


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def norm_text(text: str, language: str) -> str:
    """Script-independent string for comparing sung text to sheet text."""
    return la._match_units(text, language)


def text_similarity(a: str, b: str, language: str) -> float:
    na, nb = norm_text(a, language), norm_text(b, language)
    if not na or not nb:
        return 0.0
    return SequenceMatcher(None, na, nb).ratio()


# ---------------------------------------------------------------------------
# phrase construction
# ---------------------------------------------------------------------------

def _phrases_from_segments(segments: list[dict], regions: list[Region]) -> list[Phrase]:
    """One phrase per segment, trimmed to the vocal-activity regions it covers.

    Whisper-style segments often span an intro with a short vocal blip and a
    long gap before the real phrase starts; taking the longest region group
    inside the segment keeps the phrase on the singing, not the blip.
    """
    out: list[Phrase] = []
    for seg in segments:
        try:
            start, end = float(seg["start"]), float(seg["end"])
        except (KeyError, TypeError, ValueError):
            continue
        text = str(seg.get("text", "")).strip()
        if not text or end <= start:
            continue

        hits = [r for r in regions if _overlap(r.start, r.end, start, end) >= 0.15]
        if hits:
            groups: list[list[Region]] = [[hits[0]]]
            for r in hits[1:]:
                if r.start - groups[-1][-1].end < 1.0:
                    groups[-1].append(r)
                else:
                    groups.append([r])
            best = max(groups, key=lambda g: sum(r.duration for r in g))
            lo, hi = min(r.start for r in best), max(r.end for r in best)
            if hi - lo >= 0.4:
                out.append(Phrase(max(start, lo - 0.1), min(end, hi + 0.1), text))
                continue
        out.append(Phrase(start, end, text))
    return out


def build_phrases(transcript: dict, regions: list[Region], language: str) -> list[Phrase]:
    """Sung phrases with their recognised text, in sung order."""
    chunks = transcript.get("chunks") or []
    if chunks:
        out: list[Phrase] = []
        for chunk in chunks:
            try:
                start, end = float(chunk["start"]), float(chunk["end"])
            except (KeyError, TypeError, ValueError):
                continue
            if end > start:
                out.append(Phrase(start, end, str(chunk.get("text", "")).strip()))
        if out:
            return out

    segments = transcript.get("segments") or []
    if segments and regions:
        return _phrases_from_segments(segments, regions)

    # No text per window: group vocal regions so a caller can still align blocks
    # by order, but they carry no recognised words.
    grouped: list[Phrase] = []
    for region in regions:
        if not grouped or region.start - grouped[-1].end > 1.0:
            grouped.append(Phrase(region.start, region.end, ""))
        else:
            prev = grouped[-1]
            grouped[-1] = Phrase(prev.start, region.end, "")
    return grouped


def _sung_targets(phrases: list[Phrase], language: str) -> list[int]:
    return [
        i
        for i, phrase in enumerate(phrases)
        if phrase.duration >= MIN_PHRASE_SECONDS
        and len(norm_text(phrase.text, language)) >= MIN_PHRASE_CHARS
    ]


# ---------------------------------------------------------------------------
# assignment
# ---------------------------------------------------------------------------

def _assign_lines(aligned, phrases: list[Phrase]) -> list[list[int]]:
    """Contiguous base lines per phrase; every line is assigned somewhere."""
    assign: list[list[int]] = [[] for _ in phrases]
    centers = [(p.start + p.end) / 2 for p in phrases]
    for i, line in enumerate(aligned):
        overlaps = [_overlap(line.start, line.end, p.start, p.end) for p in phrases]
        best = int(np.argmax(overlaps))
        if overlaps[best] > 0.15:
            assign[best].append(i)
            continue
        mid = (line.start + line.end) / 2
        assign[int(np.argmin([abs(c - mid) for c in centers]))].append(i)
    return assign


# ---------------------------------------------------------------------------
# repeat choice
# ---------------------------------------------------------------------------

def choose_repeat_source(
    phrase: Phrase,
    block_texts: list[tuple[str, list[int]]],
    language: str,
    use_llm: bool = True,
) -> tuple[list[int], float] | None:
    """Earlier block that a leftover phrase repeats, or None.

    Text similarity narrows it to the closest candidates; when an LLM endpoint
    is configured it picks among those (a multiple-choice question, which is
    far more reliable than a free-form mapping), and its choice is accepted
    only if it is one of the candidates and is a plausible repeat.
    """
    scored = sorted(
        ((text_similarity(phrase.text, block, language), i) for i, (block, _) in enumerate(block_texts)),
        reverse=True,
    )
    if not scored:
        return None
    best_sim = scored[0][0]
    top = scored[:MAX_LLM_CANDIDATES]

    try:
        from services.engine.alignment.llm_matcher import choose_repeat_block, llm_settings

        settings = llm_settings() if use_llm else None
        if settings and len(top) > 1:
            pick = choose_repeat_block(phrase.text, [block_texts[i][0] for _, i in top], settings)
            if pick is not None and 0 <= pick < len(top):
                sim, idx = top[pick]
                if sim >= min(MIN_REPEAT_SIM, best_sim) and sim >= 0.2:
                    logger.info(
                        "LLM repeat: phrase [%.1f-%.1f] -> lines %s (sim %.2f)",
                        phrase.start, phrase.end, block_texts[idx][1], sim,
                    )
                    return block_texts[idx][1], max(sim, 0.5)
    except Exception as exc:  # noqa: BLE001 - the LLM is an optional advisor
        logger.warning("LLM repeat choice skipped (%s: %s)", type(exc).__name__, exc)

    if best_sim < MIN_REPEAT_SIM:
        return None
    return block_texts[scored[0][1]][1], best_sim


# ---------------------------------------------------------------------------
# alignment
# ---------------------------------------------------------------------------

def _align_block(
    audio_16k: np.ndarray,
    phrase: Phrase,
    line_idxs: list[int],
    lines: list[str],
    aligner: ForcedAligner,
    language: str,
) -> list[tuple[int, list[TimedToken]]] | None:
    """Force-align a block of lines inside one phrase window."""
    tokens: list[str] = []
    counts: list[int] = []
    for k in line_idxs:
        piece = aligner.tokenize(la.strip_markup(lines[k]), language)
        tokens.extend(piece)
        counts.append(len(piece))
    if not tokens:
        return None

    duration = len(audio_16k) / ASR_SAMPLE_RATE
    lo = max(0.0, phrase.start - WINDOW_PAD)
    hi = min(duration, phrase.end + WINDOW_PAD)
    if hi - lo < 0.15:
        return None
    window = audio_16k[int(lo * ASR_SAMPLE_RATE) : int(hi * ASR_SAMPLE_RATE)]
    timed = aligner.align_tokens([(window, tokens)])[0]
    if len(timed) < len(tokens):
        return None

    out: list[tuple[int, list[TimedToken]]] = []
    cursor = 0
    for k, count in zip(line_idxs, counts):
        part = [TimedToken(t.text, t.start + lo, t.end + lo) for t in timed[cursor : cursor + count]]
        cursor += count
        out.append((k, part))
    return out


def _chars_per_second(lines: list[str], phrases: list[Phrase], language: str) -> float:
    total_chars = sum(len(norm_text(line, language)) for line in lines)
    total_seconds = sum(max(0.1, phrase.duration) for phrase in phrases)
    return total_chars / total_seconds if total_seconds else 1.0


def _validate_mapping(
    mapping,
    lines: list[str],
    phrases: list[Phrase],
    language: str,
) -> list[list[int]] | None:
    """Accept an LLM phrase->lines map only if it is a sane, complete mapping.

    Every supplied line must appear once in order (repeats of earlier blocks
    are allowed and are how omitted choruses are restored), every index must
    be in range, and no phrase may be given far more text than it can hold.
    """
    if not isinstance(mapping, list) or len(mapping) != len(phrases):
        return None
    count = len(lines)
    cps = _chars_per_second(lines, phrases, language)
    seen: set[int] = set()
    first_order: list[int] = []
    clean: list[list[int]] = []

    for phrase, idxs in zip(phrases, mapping):
        if not isinstance(idxs, list):
            return None
        values: list[int] = []
        for value in idxs:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return None
            index = int(value)
            if index != value or not 0 <= index < count:
                return None
            values.append(index)
        if values != sorted(values):
            return None
        new = [index for index in values if index not in seen]
        first_order.extend(new)
        seen.update(new)
        chars = sum(len(norm_text(lines[index], language)) for index in values)
        if chars and chars / max(cps, 1e-6) > phrase.duration * 2.5 + 1.5:
            return None
        clean.append(values)

    if first_order != list(range(count)):
        return None
    return clean


def _fit_mapping(
    mapping,
    lines: list[str],
    phrases: list[Phrase],
    language: str,
) -> tuple[list[list[int]] | None, bool]:
    """Reconcile a mapping whose entry count differs from the phrase count.

    Some models return one entry per *sung* phrase and drop the short ad-lib
    chunks. If the answer already covers every supplied line, pad the tail with
    empty entries and let the caller restore any trailing repeats by text
    similarity. Returns ``(mapping, padded)``.
    """
    if not isinstance(mapping, list):
        return None, False
    if len(mapping) == len(phrases):
        return mapping, False

    if len(mapping) > len(phrases):
        extra = len(mapping) - len(phrases)
        if all(not entry for entry in mapping[-extra:]):
            return mapping[:-extra], False
        return None, False

    count = len(lines)
    seen = {
        int(value)
        for entry in mapping
        if isinstance(entry, list)
        for value in entry
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    }
    missing_entries = len(phrases) - len(mapping)
    if set(range(count)) <= seen and missing_entries <= max(2, len(phrases) // 4):
        return list(mapping) + [[] for _ in range(missing_entries)], True
    return None, False


def _repair_mapping(
    mapping,
    lines: list[str],
    phrases: list[Phrase],
    language: str,
) -> list[list[int]] | None:
    """Re-insert lines a mostly-correct LLM map left out.

    A model that maps 30 of 31 phrases correctly should not be thrown away for
    one skipped line. Each missing line is placed by its neighbours: into an
    empty phrase between them when there is one, otherwise next to the closer
    neighbour.
    """
    if not isinstance(mapping, list) or len(mapping) != len(phrases):
        return None
    count = len(lines)
    repaired = [list(idxs) for idxs in mapping]
    seen = {int(v) for idxs in repaired for v in idxs if isinstance(v, (int, float))}
    missing = [k for k in range(count) if k not in seen]

    for k in missing:
        prev_j = max((j for j, idxs in enumerate(repaired) if k - 1 in idxs), default=-1)
        next_j = min((j for j, idxs in enumerate(repaired) if k + 1 in idxs), default=len(repaired))
        if prev_j < 0 and next_j >= len(repaired):
            target = 0
        elif next_j - prev_j >= 2:
            between = [j for j in range(prev_j + 1, next_j) if not repaired[j]]
            target = between[0] if between else min(next_j, len(repaired) - 1)
        elif prev_j == next_j and prev_j >= 0:
            target = prev_j
        else:
            target = next_j if next_j < len(repaired) else max(prev_j, 0)
        repaired[target].append(k)
        repaired[target].sort()
    return repaired


def _llm_assignment(
    lines: list[str],
    phrases: list[Phrase],
    language: str,
) -> tuple[list[list[int]] | None, bool]:
    try:
        from services.engine.alignment.llm_matcher import llm_settings, propose_phrase_mapping

        settings = llm_settings()
        if not settings:
            return None, False
        payload = [{"start": p.start, "text": p.text} for p in phrases]
        mapping = propose_phrase_mapping(lines, payload, settings)
        mapping, padded = _fit_mapping(mapping, lines, phrases, language)
        if mapping is None:
            return None, False
        mapping = _repair_mapping(mapping, lines, phrases, language)
        return _validate_mapping(mapping, lines, phrases, language), padded
    except Exception as exc:  # noqa: BLE001 - optional advisor
        logger.warning("LLM phrase mapping skipped (%s: %s)", type(exc).__name__, exc)
        return None, False


def _base_line_fits(line, phrase: Phrase) -> bool:
    """True when the base timing already places the line inside this phrase."""
    return phrase.start - 0.6 <= line.start <= phrase.end + 0.2


def _apply_mapping(
    audio_16k: np.ndarray,
    lines: list[str],
    aligned: list,
    phrases: list[Phrase],
    mapping: list[list[int]],
    aligner: ForcedAligner,
    language: str,
    auto_furigana: bool,
    expand_trailing: bool = False,
) -> tuple[list, dict] | None:
    out: list = []
    failures = 0
    assigned = 0
    seen: set[int] = set()
    for phrase, idxs in zip(phrases, mapping):
        if not idxs:
            continue
        timed = _align_block(audio_16k, phrase, idxs, lines, aligner, language)
        if timed is None:
            failures += 1
            continue
        for k, part in timed:
            first_occurrence = k not in seen
            seen.add(k)
            # Keep the base timing when it already sits in the phrase the LLM
            # assigned: it is usually better than re-aligning a whole block.
            if first_occurrence and aligned is not None and k < len(aligned) and _base_line_fits(aligned[k], phrase):
                out.append(aligned[k])
                assigned += 1
                continue
            if part:
                out.append(la.build_line(lines[k], part, language, aligner, auto_furigana, confidence=0.8))
                assigned += 1

    # A truncated map (the model omitted trailing ad-lib chunks) leaves the
    # repeats after the last assigned phrase empty. Restore those by text
    # similarity only; the closed-question LLM picker is not reliable enough
    # to use when the full map was not returned.
    if expand_trailing and assigned >= len(lines):
        blocks = [("".join(lines[k] for k in idxs), idxs) for idxs in mapping if idxs]
        last = max((j for j, idxs in enumerate(mapping) if idxs), default=-1)
        for j in range(last + 1, len(phrases)):
            phrase = phrases[j]
            if phrase.duration < MIN_PHRASE_SECONDS or len(norm_text(phrase.text, language)) < MIN_PHRASE_CHARS:
                continue
            choice = choose_repeat_source(phrase, blocks, language, use_llm=False)
            if choice is None:
                continue
            idxs, confidence = choice
            timed = _align_block(audio_16k, phrase, idxs, lines, aligner, language)
            if timed is None:
                continue
            for k, part in timed:
                if part:
                    out.append(
                        la.build_line(lines[k], part, language, aligner, auto_furigana, confidence=confidence)
                    )
                    assigned += 1

    # A failed window loses the lines it held; fall back rather than emit a
    # partial lyric sheet.
    if not out or assigned < len(lines) or failures > max(2, int(0.2 * len(phrases))):
        return None
    out.sort(key=lambda line: line.start)
    return out, {
        "assignment": "llm",
        "reflowed": len(phrases) - failures,
        "expanded": assigned - len(lines),
        "expanded_lines": assigned - len(lines),
    }


def _base_with_expansion(
    audio_16k: np.ndarray,
    lines: list[str],
    aligned: list,
    phrases: list[Phrase],
    aligner: ForcedAligner,
    language: str,
    auto_furigana: bool,
    report: dict,
) -> tuple[list, dict]:
    """Keep the base line timing and fill only empty sung phrases.

    The base alignment is usually accurate for the lines it placed; the failure
    mode is a phrase with no line at all (a chorus the sheet omits, or an
    occurrence the anchor step skipped). Adding text-matched blocks to those
    empty phrases cannot move the good lines, unlike re-flowing every block.
    """
    assign = _assign_lines(aligned, phrases)
    blocks = [("".join(lines[k] for k in idxs), idxs) for idxs in assign if idxs]
    occupied = {j for j, idxs in enumerate(assign) if idxs}
    out = list(aligned)
    added = 0
    for j, phrase in enumerate(phrases):
        if j in occupied:
            continue
        if phrase.duration < MIN_PHRASE_SECONDS or len(norm_text(phrase.text, language)) < MIN_PHRASE_CHARS:
            continue
        choice = choose_repeat_source(phrase, blocks, language, use_llm=False)
        if choice is None:
            continue
        idxs, confidence = choice
        if confidence < 0.5:
            continue
        timed = _align_block(audio_16k, phrase, idxs, lines, aligner, language)
        if timed is None:
            continue
        for k, part in timed:
            if part:
                out.append(la.build_line(lines[k], part, language, aligner, auto_furigana, confidence=confidence))
                added += 1
    out.sort(key=lambda line: line.start)
    report.update({"assignment": "base+repeat", "expanded": added, "expanded_lines": added})
    return out, report


def reflow_and_expand(
    audio_16k: np.ndarray,
    lines: list[str],
    aligned: list,
    phrases: list[Phrase],
    aligner: ForcedAligner,
    language: str,
    auto_furigana: bool = True,
) -> tuple[list, dict]:
    """Re-flow the base line blocks onto sung phrases and expand omitted repeats.

    Returns the new line list and a small report for logging/tests.
    """
    report: dict = {"blocks": 0, "reflowed": 0, "expanded": 0, "expanded_lines": 0}
    if not phrases or not aligned or len(lines) != len(aligned):
        return aligned, report

    assign = _assign_lines(aligned, phrases)
    targets = _sung_targets(phrases, language)
    target_set = set(targets)

    # Blocks are contiguous base lines per *sung* phrase. A block that landed on
    # a short ad-lib phrase (an intro "oh", a spoken line) is merged into the
    # next sung block instead of being re-flowed on its own.
    blocks: list[list[int]] = []
    pending: list[int] = []
    for j in range(len(phrases)):
        idxs = assign[j]
        if j not in target_set:
            pending.extend(idxs)
            continue
        if idxs or pending:
            blocks.append(pending + idxs)
            pending = []
    if pending:
        if blocks:
            blocks[-1].extend(pending)
        else:
            blocks.append(pending)

    deterministic_phrase: dict[int, int] = {}
    for idxs, phrase_idx in zip(blocks, targets):
        for k in idxs:
            deterministic_phrase[k] = phrase_idx

    # When a capable LLM is configured it proposes the full phrase->lines map.
    # It is the only step that can see a repeated chorus as a repeat of an
    # earlier block. Trust it when it restores repeats or the map was padded
    # from a truncated answer; on a complete sheet require it to agree with the
    # deterministic placement. If it is configured but yields no usable map,
    # keep the base alignment rather than letting the heuristic over-expand.
    try:
        from services.engine.alignment.llm_matcher import llm_settings

        llm_configured = llm_settings() is not None
    except Exception:  # noqa: BLE001
        llm_configured = False

    mapping, padded = _llm_assignment(lines, phrases, language)
    if mapping is None and llm_configured:
        logger.info("No usable LLM phrase map; keeping the base alignment and filling empty phrases")
    if mapping is not None:
        total = sum(len(idxs) for idxs in mapping)
        has_extras = total > len(lines)
        agree = 1.0
        if not has_extras:
            llm_first: dict[int, int] = {}
            for j, idxs in enumerate(mapping):
                for k in idxs:
                    llm_first.setdefault(k, j)
            compared = [k for k in range(len(lines)) if k in deterministic_phrase and k in llm_first]
            if compared:
                agree = sum(1 for k in compared if llm_first[k] == deterministic_phrase[k]) / len(compared)
        report["llm_repeats"] = total - len(lines)
        report["agreement"] = round(agree, 3)
        report["padded"] = padded
        if has_extras or padded or agree >= 0.90:
            applied = _apply_mapping(
                audio_16k, lines, aligned, phrases, mapping, aligner, language, auto_furigana,
                expand_trailing=padded,
            )
            if applied is not None:
                out, llm_report = applied
                report.update(llm_report)
                logger.info(
                    "LLM phrase map accepted: %d phrases, %d extra repeated lines (agreement %.0f%%)",
                    llm_report["reflowed"], llm_report["expanded"], agree * 100,
                )
                return out, report
            if llm_configured:
                logger.info("LLM phrase map failed alignment; keeping the base alignment and filling empty phrases")
            else:
                logger.info("LLM phrase map failed alignment; using base alignment plus repeat fill")
        else:
            logger.info(
                "LLM phrase map ignored (complete sheet, %.0f%% agreement with deterministic placement)",
                agree * 100,
            )

    report["blocks"] = len(blocks)
    report["phrases"] = len(targets)
    return _base_with_expansion(audio_16k, lines, aligned, phrases, aligner, language, auto_furigana, report)
