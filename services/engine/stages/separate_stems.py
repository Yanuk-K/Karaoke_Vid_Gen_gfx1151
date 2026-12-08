from __future__ import annotations

import logging
from pathlib import Path

from app.services.project_store import ProjectStore
from services.engine.separation.uvr_bsroformer_adapter import separate_with_bsroformer

logger = logging.getLogger(__name__)


def run_separate_stems(
    project_id: str,
    store: ProjectStore,
    progress_cb=None,
) -> None:
    project = store.get_project(project_id)
    project_dir = Path(project["artifacts"]["project_dir"])
    normalized = Path(project["artifacts"]["normalized_audio"])

    vocals = project_dir / "stems" / "vocals.wav"
    inst = project_dir / "stems" / "instrumental.wav"

    def progress(percent: float, message: str) -> None:
        if progress_cb:
            progress_cb(project_id, "separate_stems", percent, message)

    logger.info("Starting separation for %s", normalized)
    kind = separate_with_bsroformer(normalized, vocals, inst, progress=progress)
    logger.info("Separation complete (model=%s)", kind)

    if not vocals.exists():
        raise FileNotFoundError(f"Vocals file not created: {vocals}")
    if not inst.exists():
        raise FileNotFoundError(f"Instrumental file not created: {inst}")

    progress(100, "Stems separated")

    project = store.get_project(project_id)
    project["artifacts"]["vocals"] = str(vocals)
    project["artifacts"]["instrumental"] = str(inst)
    project["artifacts"]["separation_model"] = kind
    store.update_project(project_id, project)
