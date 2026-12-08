from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path

from app.services.project_store import ProjectStore
from services.engine.stages.utils import run_cmd

logger = logging.getLogger(__name__)


def _has_video(path: Path) -> bool:
    """True when the file has a real video stream (not embedded cover art)."""
    try:
        proc = subprocess.run(
            [
                "ffprobe", "-v", "error", "-select_streams", "v",
                "-show_entries", "stream=codec_type,nb_frames,avg_frame_rate:stream_disposition=attached_pic",
                "-of", "json", str(path),
            ],
            check=True, capture_output=True, text=True,
        )
        for stream in json.loads(proc.stdout or "{}").get("streams", []):
            if stream.get("disposition", {}).get("attached_pic"):
                continue
            if stream.get("avg_frame_rate", "0/0") not in ("0/0", ""):
                return True
    except Exception as exc:
        logger.warning("ffprobe failed on %s: %s", path, exc)
    return False


def run_normalize_audio(
    project_id: str,
    store: ProjectStore,
    progress_cb=None,
) -> None:
    project = store.get_project(project_id)
    project_dir = Path(project["artifacts"]["project_dir"])
    src = Path(project["input_audio"])
    dst = project_dir / "input" / "normalized.wav"

    if progress_cb:
        progress_cb(project_id, "normalize_audio", 20, "Reading audio file...")

    logger.info("Normalizing audio: %s", src)
    run_cmd(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(src),
            "-vn",
            "-map",
            "0:a:0",
            "-ar",
            "44100",
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            str(dst),
        ]
    )

    if progress_cb:
        progress_cb(project_id, "normalize_audio", 80, "Normalization complete...")

    logger.info("Normalized audio written: %s", dst)
    project = store.get_project(project_id)
    project["artifacts"]["normalized_audio"] = str(dst)
    if _has_video(src):
        # a music video was uploaded: keep it as the karaoke backdrop
        project["artifacts"]["source_video"] = str(src)
        logger.info("Input has a video stream; using it as the background")
    store.update_project(project_id, project)

    if progress_cb:
        progress_cb(project_id, "normalize_audio", 100, "Done")
