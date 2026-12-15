"""Session transcription: one pass that finds who spoke when and what they said."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np

from .. import models, paths
from ..audio import SAMPLE_RATE, load_audio
from ..exceptions import StageExecutionError
from ..session import SessionManifest
from ..utils import package_version, write_json
from . import artifacts
from .engines import Diarizer, Recognizer, SherpaDiarizer, SherpaRecognizer
from .segmenting import SourceFile, locate, merge_turns, speaker_labels, split_at_file_boundaries, split_turn


DEFAULT_THRESHOLD = 0.7  # used only when the speaker count is unknown; 0.5 split people in testing
DEFAULT_MAX_SEGMENT_SEC = 60.0
TURN_MERGE_GAP_SEC = 1.0

Progress = Callable[[float, float], None]
Stage = Callable[[str], None]


def default_threads() -> int:
    return max(1, (os.cpu_count() or 4) - 1)


@dataclass
class TranscribeOptions:
    speakers: Optional[int] = None
    names: Sequence[str] = ()
    threshold: float = DEFAULT_THRESHOLD
    threads: int = field(default_factory=default_threads)
    max_segment_sec: float = DEFAULT_MAX_SEGMENT_SEC
    force: bool = False


@dataclass
class TranscribeResult:
    json_path: Path
    md_path: Path
    run_path: Path
    transcript: dict[str, Any]
    audio_sec: float
    elapsed_sec: float


def build_segments(
    audio: np.ndarray,
    sources: Sequence[SourceFile],
    diarizer: Diarizer,
    recognizer: Recognizer,
    *,
    names: Sequence[str] = (),
    max_segment_sec: float = DEFAULT_MAX_SEGMENT_SEC,
    progress: Optional[Progress] = None,
    on_transcribing: Optional[Callable[[], None]] = None,
) -> tuple[list[tuple[str, str]], list[dict[str, Any]]]:
    """Diarize, then transcribe each speaker turn in short pieces. Returns (labels, segments)."""
    turns = split_at_file_boundaries(merge_turns(diarizer.diarize(audio), TURN_MERGE_GAP_SEC), sources)
    if on_transcribing:
        on_transcribing()
    label_map = speaker_labels(turns, names)
    total = sum(turn.end - turn.start for turn in turns) or 1.0
    done = 0.0
    segments: list[dict[str, Any]] = []
    for turn_index, turn in enumerate(turns, start=1):
        label, name = label_map[turn.speaker]
        for start, end in split_turn(turn, audio, SAMPLE_RATE, max_len=max_segment_sec):
            text = recognizer.transcribe(audio[int(start * SAMPLE_RATE):int(end * SAMPLE_RATE)])
            done += end - start
            if progress:
                progress(done, total)
            if not text:
                continue
            source_index, source_start = locate(start, sources)
            segments.append(
                {
                    "id": f"S{len(segments) + 1:04d}",
                    "turn": turn_index,
                    "speaker_label": label,
                    "speaker": name,
                    "start": round(start, 2),
                    "end": round(end, 2),
                    "source_audio": sources[source_index].path,
                    "source_start": round(source_start, 2),
                    "source_end": round(source_start + (end - start), 2),
                    "text": text,
                }
            )
    labels = [label_map[speaker] for speaker in label_map]
    return labels, segments


def load_session_audio(manifest: SessionManifest) -> tuple[np.ndarray, list[SourceFile]]:
    """Decode every audio file and lay them end to end on one session timeline."""
    pieces: list[np.ndarray] = []
    sources: list[SourceFile] = []
    offset = 0.0
    for relative, path in zip(manifest.audio_files, manifest.audio_paths()):
        samples = load_audio(path)
        duration = len(samples) / SAMPLE_RATE
        sources.append(SourceFile(path=relative, offset=round(offset, 3), duration=round(duration, 3)))
        pieces.append(samples)
        offset += duration
    return np.concatenate(pieces), sources


def model_info() -> dict[str, Any]:
    return {
        "engine": "sherpa-onnx",
        "engine_version": package_version("sherpa-onnx"),
        "segmentation": models.SEGMENTATION.filename,
        "embedding": models.EMBEDDING.filename,
        "asr": models.ASR.filename,
    }


def transcribe_session(
    manifest: SessionManifest,
    options: TranscribeOptions,
    *,
    models_dir: Optional[Path] = None,
    diarizer: Optional[Diarizer] = None,
    recognizer: Optional[Recognizer] = None,
    progress: Optional[Progress] = None,
    on_stage: Optional[Stage] = None,
) -> TranscribeResult:
    json_path = paths.transcript_json_path(manifest.session_id)
    md_path = paths.transcript_md_path(manifest.session_id)
    if json_path.exists() and not options.force:
        raise StageExecutionError(
            f"A transcript already exists at {paths.display_path(json_path)}. "
            "Rerun with --force to replace it (speaker renames would be lost)."
        )

    speakers = options.speakers or manifest.expected_speakers()
    names = list(options.names) or list(manifest.speaker_names)
    models_dir = models_dir or paths.models_root()
    if diarizer is None or recognizer is None:
        models.require_models(models_dir)

    started = datetime.now(timezone.utc)
    clock = time.monotonic()
    stage = on_stage or (lambda _name: None)
    stage("Reading audio")
    audio, sources = load_session_audio(manifest)
    stage("Loading models")
    diarizer = diarizer or SherpaDiarizer(
        models_dir, num_speakers=speakers, threshold=options.threshold, threads=options.threads
    )
    recognizer = recognizer or SherpaRecognizer(models_dir, threads=options.threads)
    stage("Finding who speaks when")
    labels, segments = build_segments(
        audio, sources, diarizer, recognizer,
        names=names, max_segment_sec=options.max_segment_sec, progress=progress,
        on_transcribing=lambda: stage("Transcribing"),
    )
    settings = {
        "speakers": speakers,
        "speaker_count_source": "given" if speakers else "estimated",
        "threshold": None if speakers else options.threshold,
        "max_segment_sec": options.max_segment_sec,
        "turn_merge_gap_sec": TURN_MERGE_GAP_SEC,
    }
    transcript = artifacts.build_transcript(
        session_id=manifest.session_id,
        title=manifest.title,
        interview_date=manifest.interview_date,
        duration_sec=len(audio) / SAMPLE_RATE,
        source_audio=[
            {"path": s.path, "offset_sec": s.offset, "duration_sec": s.duration} for s in sources
        ],
        labels=labels,
        segments=segments,
        models=model_info(),
        settings=settings,
    )
    write_json(json_path, transcript)
    md_path.write_text(artifacts.render_markdown(transcript), encoding="utf-8")
    elapsed = time.monotonic() - clock

    run_path = paths.runs_dir(manifest.session_id) / f"transcribe.{started.strftime('%Y%m%dT%H%M%SZ')}.json"
    write_json(
        run_path,
        {
            "step": "transcribe",
            "started_at": started.isoformat(),
            "elapsed_sec": round(elapsed, 1),
            "audio_sec": round(len(audio) / SAMPLE_RATE, 1),
            "threads": options.threads,
            "outputs": [paths.display_path(json_path), paths.display_path(md_path)],
            "settings": settings,
            "models": transcript["models"],
            "segments": len(segments),
            "speakers_found": len(labels),
        },
    )
    return TranscribeResult(json_path, md_path, run_path, transcript, len(audio) / SAMPLE_RATE, elapsed)
