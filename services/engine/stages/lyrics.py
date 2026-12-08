from __future__ import annotations

import json
import logging
from pathlib import Path

from app.services.project_store import ProjectStore
from app.core.config import QWEN_ASR_FORCED_ALIGNER_PATH, QWEN_ASR_MODEL_PATH
from services.engine.asr.openai_whisper_backend import OpenAIWhisperBackend
from services.engine.asr.qwen_asr_backend import QwenASRBackend
from services.engine.asr.whisper_cpp_backend import WhisperCppBackend
from services.engine.stages.utils import write_json

logger = logging.getLogger(__name__)


def run_acquire_lyrics(
    project_id: str,
    store: ProjectStore,
    progress_cb=None,
) -> None:
    project = store.get_project(project_id)
    project_dir = Path(project["artifacts"]["project_dir"])
    lyrics_txt = project_dir / "input" / "lyrics.txt"
    out_path = project_dir / "transcript" / "raw_transcript.json"

    # Get transcription backend preference
    transcription_backend = project.get("transcription_backend", "openai")
    if transcription_backend not in ["openai", "whisper_cpp", "qwen_asr", "gufo"]:
        transcription_backend = "openai"

    vocals = Path(project["artifacts"].get("vocals", ""))
    if not vocals.exists():
        raise FileNotFoundError(
            f"Vocals stem not found for transcription: {vocals}. "
            "Run separation first."
        )

    official_lyrics_lines: list[str] = []
    if lyrics_txt.exists() and lyrics_txt.read_text(encoding="utf-8").strip():
        text = lyrics_txt.read_text(encoding="utf-8").strip()
        official_lyrics_lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if not official_lyrics_lines:
            official_lyrics_lines = [text]

    if official_lyrics_lines and progress_cb:
        progress_cb(project_id, "acquire_lyrics", 10, "Official lyrics detected, transcribing for timing...")

    if transcription_backend == "openai":
        try:
            if progress_cb:
                progress_cb(project_id, "acquire_lyrics", 20, "Running OpenAI Whisper transcription...")

            backend = OpenAIWhisperBackend()
            
            # Use official lyrics as initial prompt to guide recognition
            prompt = None
            if official_lyrics_lines:
                # Use only the first 200 chars for style/spelling context
                # without biasing the entire transcription too much.
                full_text = " ".join(official_lyrics_lines)
                prompt = full_text[:200]

            payload = backend.transcribe(vocals, prompt=prompt)

            if official_lyrics_lines:
                payload["official_lyrics_lines"] = official_lyrics_lines

            if progress_cb:
                progress_cb(project_id, "acquire_lyrics", 80, "Transcription complete...")

            write_json(out_path, payload)
            logger.info(f"OpenAI Whisper transcription successful: {len(payload.get('segments', []))} segments")

        except Exception as e:
            logger.error(f"OpenAI Whisper failed: {e}")
            payload = {
                "source": "transcription_failed",
                "backend": "openai",
                "error": str(e),
                "segments": [],
            }
            if official_lyrics_lines:
                payload["official_lyrics_lines"] = official_lyrics_lines
            write_json(out_path, payload)
            raise RuntimeError(f"OpenAI Whisper transcription failed: {e}") from e
    elif transcription_backend == "whisper_cpp":
        # Use whisper.cpp
        try:
            if progress_cb:
                progress_cb(project_id, "acquire_lyrics", 20, "Running whisper.cpp transcription...")

            backend = WhisperCppBackend()
            payload = backend.transcribe(vocals, out_path)

            if official_lyrics_lines:
                payload["official_lyrics_lines"] = official_lyrics_lines

            if progress_cb:
                progress_cb(project_id, "acquire_lyrics", 80, "Transcription complete...")

            if not payload.get("segments") and not payload.get("text"):
                raise RuntimeError(
                    "whisper.cpp returned empty transcription. "
                    "Check model/configuration or provide lyrics manually."
                )

            write_json(out_path, payload)

        except Exception as e:
            logger.error(f"whisper.cpp failed: {e}")
            payload = {
                "source": "transcription_failed",
                "backend": "whisper_cpp",
                "error": str(e),
                "segments": [],
            }
            if official_lyrics_lines:
                payload["official_lyrics_lines"] = official_lyrics_lines
            write_json(out_path, payload)
            raise RuntimeError(f"whisper.cpp transcription failed: {e}") from e
    else:
        try:
            payload = _transcribe_chunked(
                project_id,
                project,
                vocals,
                official_lyrics_lines,
                transcription_backend,
                progress_cb,
            )
            if official_lyrics_lines:
                payload["official_lyrics_lines"] = official_lyrics_lines
            if not payload.get("segments") and not official_lyrics_lines:
                raise RuntimeError(
                    "ASR returned an empty transcription. Provide lyrics manually or check the vocal stem."
                )
            write_json(out_path, payload)
        except Exception as e:
            logger.error("%s transcription failed: %s", transcription_backend, e, exc_info=True)
            payload = {
                "source": "transcription_failed",
                "backend": transcription_backend,
                "error": str(e),
                "segments": [],
            }
            if official_lyrics_lines:
                payload["official_lyrics_lines"] = official_lyrics_lines
            write_json(out_path, payload)
            raise RuntimeError(f"{transcription_backend} transcription failed: {e}") from e

    if progress_cb:
        progress_cb(project_id, "acquire_lyrics", 100, "Lyrics acquired")

    project = store.get_project(project_id)
    project["artifacts"]["raw_transcript"] = str(out_path)
    store.update_project(project_id, project)


def _transcribe_chunked(
    project_id: str,
    project: dict,
    vocals: Path,
    official_lyrics_lines: list[str],
    backend_name: str,
    progress_cb,
) -> dict:
    """Qwen3-ASR on pause-delimited chunks, then forced alignment per chunk.

    A song transcribed in one piece loses repeated choruses and drifts; short
    chunks cut where the singer actually pauses do not. Each chunk's text is
    force-aligned inside its own window, so every token gets a timestamp that
    cannot stray outside the phrase it was heard in.
    """
    from services.engine.alignment.forced_aligner import ForcedAligner
    from services.engine.alignment.lyric_aligner import detect_language, strip_markup, transcript_segments
    from services.engine.alignment.vocal_activity import (
        ASR_SAMPLE_RATE,
        detect_regions,
        group_into_chunks,
        load_mono_16k,
    )
    from services.engine.asr.gufo_backend import GufoASRBackend, gufo_available

    def progress(percent: float, message: str) -> None:
        if progress_cb:
            progress_cb(project_id, "acquire_lyrics", percent, message)

    language = project.get("config", {}).get("language") or "auto"
    audio = load_mono_16k(vocals)
    regions = detect_regions(audio)
    chunks = group_into_chunks(regions, audio)
    logger.info("Vocal activity: %d phrases in %d ASR chunks", len(regions), len(chunks))

    # No lyric prompt on purpose: given the lyric sheet as context, Qwen3-ASR
    # recites it for every chunk instead of transcribing what it hears, which
    # destroys the anchors the aligner depends on.
    prompt = None

    pieces = [audio[int(c.start * ASR_SAMPLE_RATE) : int(c.end * ASR_SAMPLE_RATE)] for c in chunks]
    texts: list[str] = []
    used = backend_name
    if backend_name == "gufo" or (backend_name == "qwen_asr" and gufo_available()):
        try:
            with GufoASRBackend() as asr:
                used = "gufo"
                for i, piece in enumerate(pieces):
                    texts.append(asr.transcribe(piece, language=language, prompt=prompt))
                    progress(20 + 55 * (i + 1) / max(len(pieces), 1), f"Transcribing {i + 1}/{len(pieces)}")
        except Exception as exc:
            if backend_name == "gufo" and not QWEN_ASR_MODEL_PATH:
                raise
            logger.warning("Gufo ASR unavailable (%s); falling back to in-process Qwen3-ASR", exc)
            texts = []
    if len(texts) != len(pieces):
        used = "qwen_asr"
        progress(25, "Running Qwen3-ASR...")
        texts = QwenASRBackend(model_path=QWEN_ASR_MODEL_PATH or None).transcribe_chunks(
            pieces, language=language, prompt=prompt
        )

    full_text = " ".join(t for t in texts if t)
    if language == "auto":
        language = detect_language(full_text or " ".join(official_lyrics_lines))

    progress(80, "Aligning transcript...")
    aligner = ForcedAligner(QWEN_ASR_FORCED_ALIGNER_PATH or None)
    chunk_payload = [
        {"start": c.start, "end": c.end, "text": t} for c, t in zip(chunks, texts)
    ]
    segments = transcript_segments(audio, chunk_payload, language, aligner, regions)
    logger.info("%s transcription: %d chunks -> %d segments (%s)", used, len(chunks), len(segments), language)

    return {
        "source": used,
        "backend": used,
        "language": language,
        "text": full_text,
        "segments": segments,
        "chunks": chunk_payload,
    }
