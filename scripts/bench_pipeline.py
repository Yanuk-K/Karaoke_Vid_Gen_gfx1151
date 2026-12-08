#!/usr/bin/env python
"""Run the whole pipeline on one audio file and print per-stage timings.

    PYTHONPATH=services/api:. python scripts/bench_pipeline.py song.mp3 \
        [--lyrics lyrics.txt] [--language ja] [--backend gufo] [--out DIR] [--title T] [--artist A]

The project is created in a scratch directory (``--out``, default a temp
dir), so nothing under data/projects is touched.
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "services" / "api"), str(ROOT)]

from app.services.project_store import STAGE_NAMES, ProjectStore, now_iso  # noqa: E402
from services.engine.pipeline import PipelineRunner  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--lyrics", type=Path)
    parser.add_argument("--language", default=None)
    parser.add_argument("--backend", default="gufo")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--title", default="")
    parser.add_argument("--artist", default="")
    parser.add_argument("--background", type=Path)
    parser.add_argument("--runs", type=int, default=1, help="repeat to see warm (model cached) timings")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    base = args.out or Path(tempfile.mkdtemp(prefix="karaoke_bench_"))
    store = ProjectStore(projects_dir=base)

    for run in range(args.runs):
        project_id = f"bench_{run + 1}"
        project_dir = base / project_id
        if project_dir.exists():
            shutil.rmtree(project_dir)
        for sub in ("input", "stems", "transcript", "melody", "render"):
            (project_dir / sub).mkdir(parents=True)
        src = project_dir / "input" / f"song{args.audio.suffix}"
        shutil.copy2(args.audio, src)
        if args.lyrics:
            shutil.copy2(args.lyrics, project_dir / "input" / "lyrics.txt")
        config = {"countdown_offset": 2.0, "next_line_lead_time": 0.9, "title": args.title, "artist": args.artist}
        if args.language:
            config["language"] = args.language
        artifacts = {"project_dir": str(project_dir)}
        if args.background:
            bg = project_dir / "input" / f"background{args.background.suffix}"
            shutil.copy2(args.background, bg)
            artifacts["background"] = str(bg)
        now = now_iso()
        payload = {
            "project_id": project_id,
            "status": "queued",
            "current_stage": None,
            "progress": 0,
            "created_at": now,
            "updated_at": now,
            "input_audio": str(src),
            "lyrics_provided": bool(args.lyrics),
            "transcription_backend": args.backend,
            "artifacts": artifacts,
            "stages": {name: {"status": "pending", "message": ""} for name in STAGE_NAMES},
            "errors": [],
            "config": config,
        }
        (project_dir / "project.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

        started = time.perf_counter()
        PipelineRunner(store).run(project_id)
        total = time.perf_counter() - started

        project = store.get_project(project_id)
        print(f"\nrun {run + 1}: status={project['status']}  project={project_dir}")
        from datetime import datetime

        for name in STAGE_NAMES:
            stage = project["stages"][name]
            t0, t1 = stage.get("started_at"), stage.get("finished_at")
            dur = (datetime.fromisoformat(t1) - datetime.fromisoformat(t0)).total_seconds() if t0 and t1 else float("nan")
            print(f"  {name:<16} {stage['status']:<8} {dur:7.1f}s  {stage.get('message', '')[:80]}")
        print(f"  {'total (wall)':<16} {'':<8} {total:7.1f}s")


if __name__ == "__main__":
    main()
