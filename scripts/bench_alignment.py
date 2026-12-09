#!/usr/bin/env python
"""Measure lyric-alignment accuracy against hand-timed ground truth.

    PYTHONPATH=services/api:. .venv/bin/python scripts/bench_alignment.py PROJECT_DIR

The project must contain ``project.json``, ``stems/vocals.wav``,
``transcript/raw_transcript.json`` and the supplied ``input/lyrics.txt``.
Ground truth defaults to ``transcript/edited_lyrics.json`` (lines the user
timed in the editor).

By default the alignment stage is re-run on the project's existing
transcript; pass ``--no-rerun`` to score an existing ``aligned_lyrics.json``
instead, and ``--pred PATH`` to score an arbitrary output file.

Reports line-start error (the timing the viewer sees) and, when both files
carry word timings, word-start error. Lines are paired monotonically by text
similarity, so split/merged lines still match.
"""
from __future__ import annotations

import argparse
import json
import logging
import statistics
import sys
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "services" / "api"), str(ROOT)]

FURIGANA_RE = __import__("re").compile(r"\{([^|{}]+)\|([^{}]+)\}")


def norm(text: str) -> str:
    text = FURIGANA_RE.sub(lambda m: m.group(1), str(text))
    return "".join(ch for ch in text.lower() if ch.isalnum())


def similarity(a: str, b: str) -> float:
    na, nb = norm(a), norm(b)
    if not na or not nb:
        return 0.0
    return SequenceMatcher(None, na, nb).ratio()


def pair_lines(gt: list[dict], pred: list[dict], min_sim: float = 0.55) -> list[tuple[int, int, float]]:
    """Monotonic maximum-similarity pairing of ground-truth and predicted lines."""
    n, m = len(gt), len(pred)
    sim = [[similarity(g.get("text", ""), p.get("text", "")) for p in pred] for g in gt]
    NEG = -1e9
    # score[i][j] = best score pairing first i gt lines with first j pred lines
    score = [[NEG] * (m + 1) for _ in range(n + 1)]
    score[0][0] = 0.0
    for i in range(n + 1):
        for j in range(m + 1):
            cur = score[i][j]
            if cur == NEG:
                continue
            if i < n and j < m and sim[i][j] >= min_sim:
                v = cur + sim[i][j]
                if v > score[i + 1][j + 1]:
                    score[i + 1][j + 1] = v
            if i < n and cur > score[i + 1][j]:
                score[i + 1][j] = cur
            if j < m and cur > score[i][j + 1]:
                score[i][j + 1] = cur
    # backtrack
    pairs: list[tuple[int, int, float]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and sim[i - 1][j - 1] >= min_sim and abs(score[i][j] - (score[i - 1][j - 1] + sim[i - 1][j - 1])) < 1e-9:
            pairs.append((i - 1, j - 1, sim[i - 1][j - 1]))
            i -= 1
            j -= 1
        elif i > 0 and abs(score[i][j] - score[i - 1][j]) < 1e-9:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return pairs


def start_of(item: dict) -> float:
    for key in ("sing_start", "start"):
        if item.get(key) is not None:
            return float(item[key])
    return 0.0


def words_of(item: dict) -> list[dict]:
    out = []
    for w in item.get("words") or []:
        if w.get("start") is not None:
            out.append({"text": w.get("text") or w.get("base") or "", "start": float(w["start"])})
    return out


def summarize(errors: list[float]) -> dict:
    if not errors:
        return {"n": 0}
    absd = sorted(abs(e) for e in errors)
    def pct(p: float) -> float:
        return absd[min(len(absd) - 1, int(round(p * (len(absd) - 1))))]
    return {
        "n": len(errors),
        "median_abs": statistics.median(absd),
        "mean_signed": sum(errors) / len(errors),
        "p90_abs": pct(0.90),
        "max_abs": absd[-1],
        "within_0.2": sum(1 for e in absd if e <= 0.2) / len(absd),
        "within_0.5": sum(1 for e in absd if e <= 0.5) / len(absd),
        "within_1.0": sum(1 for e in absd if e <= 1.0) / len(absd),
    }


def fmt(s: dict) -> str:
    if not s.get("n"):
        return "no pairs"
    return (
        f"n={s['n']:3d}  median={s['median_abs']:.3f}s  mean={s['mean_signed']:+.3f}s  "
        f"P90={s['p90_abs']:.3f}s  max={s['max_abs']:.3f}s  "
        f"<=0.2s {s['within_0.2']*100:5.1f}%  <=0.5s {s['within_0.5']*100:5.1f}%  "
        f"<=1.0s {s['within_1.0']*100:5.1f}%"
    )


def load_lines(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return data.get("lines", data if isinstance(data, list) else [])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("project", type=Path)
    ap.add_argument("--gt", type=Path, help="ground-truth timing json (default: transcript/edited_lyrics.json)")
    ap.add_argument("--pred", type=Path, help="score this output instead of re-running")
    ap.add_argument("--no-rerun", action="store_true", help="score transcript/aligned_lyrics.json as-is")
    ap.add_argument("--save", type=Path, help="write the re-run alignment here")
    ap.add_argument("--words", action="store_true", help="also report word-start error")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    project_dir = args.project.resolve()
    project = json.loads((project_dir / "project.json").read_text(encoding="utf-8"))
    gt_path = args.gt or project_dir / "transcript" / "edited_lyrics.json"
    gt = load_lines(gt_path)

    if args.pred:
        pred = load_lines(args.pred)
        source = str(args.pred)
    elif args.no_rerun:
        pred_path = project_dir / "transcript" / "aligned_lyrics.json"
        pred = load_lines(pred_path)
        source = str(pred_path)
    else:
        from services.engine.stages.align_lyrics import _aligned_lines

        transcript = json.loads((project_dir / "transcript" / "raw_transcript.json").read_text(encoding="utf-8"))
        vocals = Path(project["artifacts"]["vocals"])
        lead = float(project.get("config", {}).get("next_line_lead_time", 0.9))
        pred = _aligned_lines(project, project_dir, transcript, vocals, lead)
        source = "fresh _aligned_lines run"
        if args.save:
            args.save.write_text(json.dumps({"lines": pred}, ensure_ascii=False, indent=2), encoding="utf-8")

    pairs = pair_lines(gt, pred)
    line_errors = [start_of(pred[j]) - start_of(gt[i]) for i, j, _ in pairs]
    line_summary = summarize(line_errors)

    word_errors: list[float] = []
    if args.words:
        for i, j, _ in pairs:
            gw = words_of(gt[i])
            pw = words_of(pred[j])
            if not gw or not pw:
                continue
            wpairs = pair_lines(gw, pw, min_sim=0.5)
            for gi, pi, _ in wpairs:
                word_errors.append(pw[pi]["start"] - gw[gi]["start"])
    word_summary = summarize(word_errors) if args.words else {"n": 0}

    print(f"project: {project_dir.name}")
    print(f"ground truth: {gt_path}  ({len(gt)} lines)")
    print(f"prediction:   {source}  ({len(pred)} lines)")
    print(f"matched:      {len(pairs)}/{len(gt)} ground-truth lines")
    print(f"LINE START    {fmt(line_summary)}")
    if args.words:
        print(f"WORD START    {fmt(word_summary)}")

    print("\nworst lines (|error|):")
    ranked = sorted(zip(line_errors, pairs), key=lambda x: -abs(x[0]))[:12]
    for err, (gi, pi, sim) in ranked:
        g, p = gt[gi], pred[pi]
        print(
            f"  gt={start_of(g):8.2f}  pred={start_of(p):8.2f}  err={err:+7.2f}s  "
            f"sim={sim:.2f}  {str(g.get('text',''))[:28]!r}"
        )

    if args.save:
        print(f"\nsaved: {args.save}")


if __name__ == "__main__":
    main()
