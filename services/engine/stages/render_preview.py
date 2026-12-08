from __future__ import annotations

import logging
import os
import shutil
import subprocess
import threading
from pathlib import Path

from app.services.project_store import ProjectStore
from services.engine.render.ass_builder import RES_X, RES_Y, write_ass
from services.engine.render.melody_ass_builder import write_melody_ass
from services.engine.render.melody_synth import synthesize_melody_wav
from services.engine.stages.utils import ffprobe_duration_seconds, read_json

logger = logging.getLogger(__name__)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
FPS = 30


def _escape_filter_path(path: Path) -> str:
    return str(path).replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")


def _melody_ranges(lyrics: dict, duration: float) -> list[dict]:
    ranges = list(lyrics.get("melody_exclusion_ranges", []))
    if not lyrics.get("auto_mute_melody_gaps", True):
        return ranges
    lines = sorted(lyrics.get("lines", []), key=lambda l: l.get("sing_start", 0))
    if not lines:
        return ranges
    if lines[0].get("sing_start", 0) > 0.5:
        ranges.append({"id": "auto_gap_start", "start": 0, "end": lines[0]["sing_start"] - 0.1})
    for i in range(len(lines) - 1):
        curr_end = lines[i].get("end", 0)
        next_start = lines[i + 1].get("sing_start", 0)
        if next_start - curr_end > 0.5:
            ranges.append({"id": f"auto_gap_{i}", "start": curr_end + 0.1, "end": next_start - 0.1})
    last_end = lines[-1].get("end", 0)
    if duration - last_end > 0.5:
        ranges.append({"id": "auto_gap_end", "start": last_end + 0.1, "end": duration + 10})
    return ranges


def run_render_preview(
    project_id: str,
    store: ProjectStore,
    progress_cb=None,
) -> None:
    project = store.get_project(project_id)
    project_dir = Path(project["artifacts"]["project_dir"])
    config = project.get("config", {})

    def progress(percent: float, message: str) -> None:
        if progress_cb:
            progress_cb(project_id, "render_preview", percent, message)

    instrumental = Path(project["artifacts"].get("instrumental") or "/nonexistent")
    normalized = Path(project["artifacts"].get("normalized_audio") or "/nonexistent")
    if instrumental.exists() and instrumental != normalized:
        audio, audio_type = instrumental, "instrumental"
    elif normalized.exists():
        audio, audio_type = normalized, "normalized"
    else:
        raise FileNotFoundError("No audio found - neither instrumental nor normalized audio exists")

    duration = max(ffprobe_duration_seconds(audio), 1.0)
    logger.info("Render input: audio=%s, duration=%.1fs", audio_type, duration)

    lyrics_path = project_dir / "transcript" / "edited_lyrics.json"
    if not lyrics_path.exists():
        raise FileNotFoundError("Timing data not found - run alignment first")
    lyrics = read_json(lyrics_path)

    progress(10, "Building subtitle overlay...")
    melody_ranges = _melody_ranges(lyrics, duration)

    ass_path = project_dir / "render" / "preview.ass"
    write_ass(
        {
            **lyrics,
            "title": config.get("title", ""),
            "artist": config.get("artist", ""),
            "lyricist": config.get("lyricist", ""),
            "composer": config.get("composer", ""),
            "language": config.get("language"),
            "wipe_color": config.get("wipe_color") or os.getenv("KARAOKE_WIPE_COLOR", "blue"),
            "auto_furigana": config.get("auto_furigana", True),
            "enable_word_timing": config.get("enable_word_timing", True),
        },
        ass_path,
    )

    f0_path = project_dir / "melody" / "f0.json"
    f0_data = read_json(f0_path) if f0_path.exists() and f0_path.stat().st_size > 10 else None

    enable_visualizer = config.get("enable_melody_visualizer", False)
    if lyrics.get("enable_melody_visualizer") is not None:
        enable_visualizer = lyrics["enable_melody_visualizer"]

    melody_ass_path = project_dir / "render" / "melody.ass"
    if f0_data and enable_visualizer:
        write_melody_ass(f0_data, melody_ass_path, exclusion_ranges=melody_ranges)
    elif melody_ass_path.exists():
        melody_ass_path.unlink()

    melody_wav = project_dir / "render" / "melody_synth.wav"
    has_melody = False
    if f0_data:
        synthesize_melody_wav(
            f0_data, melody_wav, gain_db=lyrics.get("melody_gain_db", -14.0), exclusion_ranges=melody_ranges
        )
        has_melody = melody_wav.exists()

    progress(30, f"Rendering video ({audio_type})...")

    preview = project_dir / "render" / "preview.mp4"
    final = project_dir / "render" / "final.mp4"

    # Background: an explicit upload wins, then the video the song came from,
    # then a plain dark backdrop.
    bg_path = Path(project["artifacts"].get("background") or "/nonexistent")
    source_video = Path(project["artifacts"].get("source_video") or "/nonexistent")
    fit = (
        f"scale={RES_X}:{RES_Y}:force_original_aspect_ratio=decrease,"
        f"pad={RES_X}:{RES_Y}:(ow-iw)/2:(oh-ih)/2,fps={FPS},setsar=1"
    )
    if bg_path.exists() and bg_path.suffix.lower() in IMAGE_SUFFIXES:
        bg_input = ["-loop", "1", "-framerate", str(FPS), "-i", str(bg_path)]
    elif bg_path.exists():
        bg_input = ["-stream_loop", "-1", "-i", str(bg_path)]
    elif source_video.exists():
        bg_input = ["-i", str(source_video)]
        fit += f",tpad=stop_mode=clone:stop_duration={duration:.3f}"
    else:
        bg_input = [
            "-f", "lavfi", "-i",
            f"gradients=s={RES_X}x{RES_Y}:r={FPS}:d={duration:.3f}:c0=0x0A1030:c1=0x1C3F7A:"
            f"x0=0:y0=0:x1=0:y1={RES_Y}:nb_colors=2:speed=0.00001",
        ]
        fit = "format=yuv420p"

    video_chain = f"[0:v]{fit}"
    if melody_ass_path.exists():
        video_chain += f",ass='{_escape_filter_path(melody_ass_path)}'"
    video_chain += f",ass='{_escape_filter_path(ass_path)}'[v]"

    inputs = [*bg_input, "-i", str(audio)]
    if has_melody:
        inputs += ["-i", str(melody_wav)]
        filter_complex = video_chain + ";[1:a][2:a]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[a]"
        audio_map = "[a]"
    else:
        filter_complex = video_chain
        audio_map = "1:a"

    ffmpeg_args = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostats", "-y",
        *inputs,
        "-filter_complex", filter_complex,
        "-map", "[v]", "-map", audio_map,
        "-t", f"{duration:.3f}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
        "-g", str(FPS * 2),
        "-c:a", "aac", "-b:a", "192k",
        "-movflags", "+faststart",
        "-progress", "pipe:1",
        str(preview),
    ]
    logger.info("Starting video render: %s (audio=%s)", preview.name, audio_type)

    proc = subprocess.Popen(ffmpeg_args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    stderr_chunks: list[str] = []
    drain = threading.Thread(target=lambda: stderr_chunks.append(proc.stderr.read()), daemon=True)
    drain.start()
    last_reported = -10.0
    for raw in proc.stdout:
        if raw.startswith("out_time_us="):
            try:
                done = int(raw.split("=", 1)[1]) / 1e6
            except ValueError:
                continue
            pct = 30 + 65 * min(1.0, done / duration)
            if pct - last_reported >= 5:
                last_reported = pct
                progress(pct, f"Rendering... {done:.0f}/{duration:.0f}s")
    code = proc.wait()
    drain.join(timeout=5)
    if code != 0:
        raise RuntimeError(f"ffmpeg failed ({code}): {''.join(stderr_chunks)[-1500:]}")

    if final.exists():
        final.unlink()
    try:
        os.link(preview, final)
    except OSError:
        shutil.copyfile(preview, final)

    progress(100, "Video rendered")

    project = store.get_project(project_id)
    project["artifacts"]["preview_video"] = str(preview)
    project["artifacts"]["final_video"] = str(final)
    store.update_project(project_id, project)
