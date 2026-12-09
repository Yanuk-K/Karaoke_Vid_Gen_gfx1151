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
    """Endpoint settings for lyric matching, or None when none is configured.

    ``LYRICS_LLM_MODEL`` is the dedicated switch, but falling back to
    ``OPENAI_MODEL`` means an existing OpenAI configuration gets the lyric
    helpers for free.
    """
    model = (os.getenv("LYRICS_LLM_MODEL") or os.getenv("OPENAI_MODEL") or "").strip()
    if not model:
        return None
    base_url = (os.getenv("LYRICS_LLM_BASE_URL") or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
    api_key = os.getenv("LYRICS_LLM_API_KEY") or os.getenv("OPENAI_API_KEY") or ""
    return {"model": model, "base_url": base_url, "api_key": api_key}


# A configured model can be unavailable to the key (a proxy often exposes only
# one model). Discover the served model once instead of failing every call.
_resolved_models: dict[str, str] = {}


def _list_models(settings: dict) -> list[str]:
    import httpx

    headers = {}
    if settings["api_key"]:
        headers["Authorization"] = f"Bearer {settings['api_key']}"
    response = httpx.get(f"{settings['base_url']}/models", headers=headers, timeout=10.0)
    response.raise_for_status()
    return [str(item.get("id")) for item in response.json().get("data", []) if item.get("id")]


def _post(settings: dict, messages: list[dict], timeout: float) -> str:
    import httpx

    headers = {"Content-Type": "application/json"}
    if settings["api_key"]:
        headers["Authorization"] = f"Bearer {settings['api_key']}"

    model = _resolved_models.get(settings["base_url"], settings["model"])

    def call(name: str):
        return httpx.post(
            f"{settings['base_url']}/chat/completions",
            headers=headers,
            json={"model": name, "temperature": 0, "messages": messages},
            timeout=timeout,
        )

    response = call(model)
    if response.status_code in (403, 404) and "model" in response.text.lower():
        try:
            available = _list_models(settings)
        except Exception:
            available = []
        if available and available[0] != model:
            logger.warning("Lyric LLM model %s unavailable; using %s", model, available[0])
            _resolved_models[settings["base_url"]] = available[0]
            response = call(available[0])
    response.raise_for_status()
    return str(response.json()["choices"][0]["message"]["content"])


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
    user = (
        "Official lines:\n"
        + "\n".join(f"{i}: {text}" for i, text in enumerate(lines))
        + "\n\nTranscript phrases:\n"
        + "\n".join(f"{i}: [{p['start']:.1f}s] {p['text'].strip()}" for i, p in enumerate(phrases))
    )
    content = _post(
        settings,
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ],
        float(os.getenv("LYRICS_LLM_TIMEOUT", "90")),
    )
    return _parse_matches(content, len(lines), len(phrases))


def choose_repeat_block(
    phrase_text: str,
    candidates: list[str],
    settings: dict,
) -> int | None:
    """Pick which earlier lyric block a sung phrase repeats (multiple choice).

    A short closed question is much more reliable on small models than asking
    for a free-form mapping, and the caller has already narrowed the options
    to the textually closest blocks.
    """
    if not candidates:
        return None
    letters = "ABCDEFGH"
    options = "\n".join(f"{letters[i]}: {text}" for i, text in enumerate(candidates[: len(letters)]))
    user = (
        "A sung phrase from a song repeats one of these earlier lyric blocks. "
        "Choose the block that has the same words, allowing for mishearings in the transcript. "
        "If none of them is a repeat, choose null.\n\n"
        f"{options}\n\n"
        f"Sung phrase: {phrase_text}\n\n"
        'Answer JSON only: {"choice": "<letter>"} or {"choice": null}'
    )
    content = _post(settings, [{"role": "user", "content": user}], float(os.getenv("LYRICS_LLM_REPEAT_TIMEOUT", "25")))
    match = re.search(r'"choice"\s*:\s*"?([A-Ha-h])"?', content)
    if not match:
        return None
    return letters.index(match.group(1).upper())


def propose_phrase_mapping(
    lines: list[str],
    phrases: list[dict],
    settings: dict,
) -> list[list[int]] | None:
    """Ask for one entry per sung phrase: the official line numbers sung there.

    Unlike a line-by-line mapping this lets the model repeat an earlier block
    for a chorus the sheet lists only once, which is exactly the missing-part
    case. The caller validates the answer before using it.
    """
    count = len(phrases)
    system = (
        f"You align official song lyrics to an ASR transcript of the same song. "
        f"There are exactly {count} transcript phrases, in sung order. "
        "Return exactly one entry per phrase, in order. Each entry lists the official line numbers sung in that phrase. "
        "A phrase may contain several consecutive lines. An ad-lib or instrumental phrase gets []. "
        "CRITICAL: the lyric sheet may omit repeated parts such as a chorus sung again. "
        "If a phrase repeats words that were sung earlier, REPEAT those earlier line numbers instead of skipping them. "
        "CRITICAL: do not put a long run of line numbers into one phrase; each phrase is at most about 10 seconds, "
        "so it holds at most a few lines. "
        'Answer JSON only: {"phrases": [[line_numbers...], ...]} with exactly ' + str(count) + " entries."
    )
    user = (
        "Official lyric lines:\n"
        + "\n".join(f"{i}: {line}" for i, line in enumerate(lines))
        + "\n\nTranscript phrases:\n"
        + "\n".join(f"{i}: [{p['start']:.1f}s] {str(p['text']).strip()}" for i, p in enumerate(phrases))
    )
    content = _post(
        settings,
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        float(os.getenv("LYRICS_LLM_MAP_TIMEOUT", "240")),
    )
    match = re.search(r"\{.*\}", content, re.S)
    if not match:
        return None
    data = json.loads(match.group(0))
    mapping = data.get("phrases")
    if not isinstance(mapping, list):
        return None
    return mapping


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
