"""Optional LLM pass that matches misheard ASR phrases to official lyric lines.

Character-level matching cannot pair a line with what the recogniser heard
when the two share almost no characters (a shouted English-in-katakana hook
transcribed as different English words, for instance). A language model can:
it sees the lyric sheet and the timed ASR phrases, and says which phrase each
line was sung in. The answer is only used as a rough time hint for lines that
are still unanchored, and only where it is consistent with the anchors around
it; the forced aligner still does the actual timing.

Enabled when LYRICS_LLM_MODEL is set. Any OpenAI-compatible chat endpoint
works (LYRICS_LLM_BASE_URL / LYRICS_LLM_API_KEY, falling back to
OPENAI_BASE_URL / OPENAI_API_KEY).
"""
from __future__ import annotations

import json
import logging
import os
import re

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You match official song lyrics to a noisy speech-recognition transcript of the same song. "
    "The transcript is split into numbered phrases in the order they were sung; it contains "
    "mishearings, wrong words and wrong script, and may miss or invent phrases. "
    "For every official line, give the number of the transcript phrase in which that line is sung, "
    "or null if it is not in the transcript. Several lines may share one phrase. "
    "Lines are sung in order, so phrase numbers never decrease. Repeated lines (choruses) must be "
    "matched to their own occurrence, not to an earlier one. "
    'Answer with JSON only: {"matches": [[line_number, phrase_number_or_null], ...]}'
)


def llm_settings() -> dict | None:
    model = os.getenv("LYRICS_LLM_MODEL", "").strip()
    if not model:
        return None
    base_url = (os.getenv("LYRICS_LLM_BASE_URL") or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
    api_key = os.getenv("LYRICS_LLM_API_KEY") or os.getenv("OPENAI_API_KEY") or ""
    return {"model": model, "base_url": base_url, "api_key": api_key}


def group_phrases(asr_words: list[dict], max_gap: float = 0.4, max_len: float = 7.0) -> list[dict]:
    phrases: list[dict] = []
    for word in asr_words:
        try:
            start, end = float(word["start"]), float(word["end"])
        except (KeyError, TypeError, ValueError):
            continue
        text = str(word.get("word", ""))
        if not text.strip():
            continue
        last = phrases[-1] if phrases else None
        if last and start - last["end"] <= max_gap and end - last["start"] <= max_len:
            last["text"] += text
            last["end"] = max(last["end"], end)
        else:
            phrases.append({"text": text, "start": start, "end": end})
    return phrases


def _parse_matches(content: str, n_lines: int, n_phrases: int) -> dict[int, int]:
    match = re.search(r"\{.*\}", content, re.S)
    if not match:
        raise ValueError("no JSON object in reply")
    pairs = json.loads(match.group(0)).get("matches", [])
    result: dict[int, int] = {}
    for pair in pairs:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            continue
        line, phrase = pair
        if isinstance(line, int) and isinstance(phrase, int) and 0 <= line < n_lines and 0 <= phrase < n_phrases:
            result[line] = phrase
    return result


def request_matches(lines: list[str], phrases: list[dict], settings: dict) -> dict[int, int]:
    """{line index: phrase index} as proposed by the model (unvalidated order)."""
    import httpx

    user = (
        "Official lines:\n"
        + "\n".join(f"{i}: {text}" for i, text in enumerate(lines))
        + "\n\nTranscript phrases:\n"
        + "\n".join(f"{i}: [{p['start']:.1f}s] {p['text'].strip()}" for i, p in enumerate(phrases))
    )
    headers = {"Content-Type": "application/json"}
    if settings["api_key"]:
        headers["Authorization"] = f"Bearer {settings['api_key']}"
    response = httpx.post(
        f"{settings['base_url']}/chat/completions",
        headers=headers,
        json={
            "model": settings["model"],
            "temperature": 0,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user},
            ],
        },
        timeout=float(os.getenv("LYRICS_LLM_TIMEOUT", "90")),
    )
    response.raise_for_status()
    content = response.json()["choices"][0]["message"]["content"]
    return _parse_matches(content, len(lines), len(phrases))


def add_llm_anchors(
    lines: list[str],
    asr_words: list[dict],
    anchors: list[tuple[float | None, float | None, float]],
    weights: list[int],
) -> list[tuple[float | None, float | None, float]]:
    """Fill unanchored entries of ``anchors`` from the LLM's line-to-phrase map."""
    settings = llm_settings()
    if settings is None or all(a[0] is not None for a in anchors):
        return anchors
    phrases = group_phrases(asr_words)
    if not phrases:
        return anchors
    try:
        mapping = request_matches(lines, phrases, settings)
    except Exception as exc:
        logger.warning("LLM lyric matching skipped (%s: %s)", type(exc).__name__, exc)
        return anchors

    # lines that share a phrase split its time span by their length
    by_phrase: dict[int, list[int]] = {}
    for line, phrase in mapping.items():
        by_phrase.setdefault(phrase, []).append(line)
    proposed: dict[int, tuple[float, float]] = {}
    for phrase, members in by_phrase.items():
        members.sort()
        span = phrases[phrase]
        total = sum(max(weights[m], 1) for m in members)
        t = span["start"]
        for m in members:
            share = (span["end"] - span["start"]) * max(weights[m], 1) / total
            proposed[m] = (t, t + share)
            t += share

    result = list(anchors)
    added = 0
    for k in range(len(lines)):
        if result[k][0] is not None or k not in proposed:
            continue
        start, end = proposed[k]
        prev_end = next((result[j][1] for j in range(k - 1, -1, -1) if result[j][0] is not None), None)
        next_start = next((result[j][0] for j in range(k + 1, len(lines)) if result[j][0] is not None), None)
        if prev_end is not None and start < prev_end - 1.5:
            continue
        if next_start is not None and end > next_start + 1.5:
            continue
        result[k] = (start, max(end, start + 0.1), 0.5)
        added += 1
    logger.info("LLM lyric matching (%s): %d extra lines anchored", settings["model"], added)
    return result
