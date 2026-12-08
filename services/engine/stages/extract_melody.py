from __future__ import annotations

import logging
from pathlib import Path

from app.services.project_store import ProjectStore
from services.engine.pitch.f0_extractor import extract_f0, f0_to_notes
from services.engine.pitch.midi_writer import write_simple_midi
from services.engine.stages.utils import ffprobe_duration_seconds, write_json

logger = logging.getLogger(__name__)


def run_extract_melody(
    project_id: str,
    store: ProjectStore,
    progress_cb=None,
) -> None:
    project = store.get_project(project_id)
    project_dir = Path(project["artifacts"]["project_dir"])
    vocals = Path(project["artifacts"]["vocals"])

    f0_path = project_dir / "melody" / "f0.json"
    midi_path = project_dir / "melody" / "melody.mid"

    # Skip if already exists and not explicitly forced (checking if f0 and midi are present)
    if f0_path.exists() and midi_path.exists():
        logger.info(f"Melody artifacts already exist for {project_id}, skipping extraction.")
        if progress_cb:
            progress_cb(project_id, "extract_melody", 100, "Melody already extracted (cached)")
        project["artifacts"]["f0_json"] = str(f0_path)
        project["artifacts"]["midi"] = str(midi_path)
        store.update_project(project_id, project)
        return

    if progress_cb:
        progress_cb(project_id, "extract_melody", 10, "Loading vocals stem...")

    # Extract F0 from vocals stem
    if progress_cb:
        progress_cb(project_id, "extract_melody", 20, "Running pitch detection...")

    f0_data = extract_f0(str(vocals))
    logger.info("F0 extraction complete: %d frames", len(f0_data.get("values", [])))

    if progress_cb:
        progress_cb(project_id, "extract_melody", 85, "Converting F0 to notes...")

    # Convert F0 to MIDI notes
    notes = f0_to_notes(f0_data, min_note_duration=0.05)
    logger.info("F0 -> MIDI conversion: %d notes", len(notes))

    if progress_cb:
        progress_cb(project_id, "extract_melody", 90, f"Writing MIDI ({len(notes)} notes)...")

    # Write MIDI file
    midi_path = project_dir / "melody" / "melody.mid"
    if notes:
        write_simple_midi(notes, midi_path)
    else:
        # Fallback: silence MIDI if no notes detected
        write_simple_midi([], midi_path)

    # Save F0 data
    f0_path = project_dir / "melody" / "f0.json"
    write_json(f0_path, f0_data)

    if progress_cb:
        progress_cb(project_id, "extract_melody", 100, "Melody extraction complete")

    project = store.get_project(project_id)
    project["artifacts"]["f0_json"] = str(f0_path)
    project["artifacts"]["midi"] = str(midi_path)
    store.update_project(project_id, project)
