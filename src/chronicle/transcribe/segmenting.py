"""Pure helpers that turn speaker turns into short, citable transcript segments.

Nothing here loads a model, so all of it is unit-tested without the 530 MB download.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

import numpy as np


@dataclass(frozen=True)
class Turn:
    """A stretch of session time where one (anonymous) speaker talks."""

    speaker: int
    start: float
    end: float


@dataclass(frozen=True)
class SourceFile:
    """One audio file placed on the session timeline."""

    path: str
    offset: float  # seconds from session start
    duration: float

    @property
    def end(self) -> float:
        return self.offset + self.duration


def merge_turns(raw: Iterable[tuple[float, float, int]], max_gap: float = 1.0) -> list[Turn]:
    """Join back-to-back pieces from the same speaker separated by less than ``max_gap`` seconds."""
    turns: list[Turn] = []
    for start, end, speaker in sorted(raw, key=lambda item: (item[0], item[1])):
        if end <= start:
            continue
        if turns and turns[-1].speaker == speaker and start - turns[-1].end < max_gap:
            last = turns[-1]
            turns[-1] = Turn(speaker, last.start, max(last.end, end))
        else:
            turns.append(Turn(speaker, start, end))
    return turns


def split_at_file_boundaries(turns: Sequence[Turn], sources: Sequence[SourceFile]) -> list[Turn]:
    """Make sure no turn spans two audio files, so every segment cites exactly one file."""
    boundaries = [source.end for source in sources[:-1]]
    result: list[Turn] = []
    for turn in turns:
        start = turn.start
        for boundary in boundaries:
            if start < boundary < turn.end:
                result.append(Turn(turn.speaker, start, boundary))
                start = boundary
        result.append(Turn(turn.speaker, start, turn.end))
    return result


def speaker_labels(turns: Sequence[Turn], names: Sequence[str] = ()) -> dict[int, tuple[str, str]]:
    """Number speakers by who talks first; give each a stable label and a display name.

    Returns ``{raw_speaker_id: (label, name)}`` where label is ``Speaker 1``..``Speaker N``
    and name is the matching entry of ``names`` (or the label when no name is given).
    """
    order: list[int] = []
    for turn in turns:
        if turn.speaker not in order:
            order.append(turn.speaker)
    clean = [name.strip() for name in names if name and name.strip()]
    labels: dict[int, tuple[str, str]] = {}
    for index, speaker in enumerate(order):
        label = f"Speaker {index + 1}"
        labels[speaker] = (label, clean[index] if index < len(clean) else label)
    return labels


def quietest_point(
    audio: np.ndarray, sample_rate: int, window_start: float, window_end: float, frame: float = 0.05
) -> float:
    """Time (seconds) of the lowest-energy ``frame`` inside the window: a good place to cut."""
    first = max(0, int(window_start * sample_rate))
    last = min(len(audio), int(window_end * sample_rate))
    step = max(1, int(frame * sample_rate))
    if last - first < step:
        return window_end
    usable = (last - first) // step * step
    frames = audio[first:first + usable].reshape(-1, step)
    energy = np.mean(frames.astype(np.float64) ** 2, axis=1)
    best = int(np.argmin(energy))
    return (first + best * step + step / 2) / sample_rate


def split_turn(
    turn: Turn,
    audio: Optional[np.ndarray],
    sample_rate: int,
    max_len: float = 60.0,
    search: float = 15.0,
) -> list[tuple[float, float]]:
    """Cut a long turn into pieces of at most ``max_len`` seconds, preferring quiet moments.

    Short pieces keep each citation precise. With no audio the cuts fall exactly every ``max_len``.
    """
    pieces: list[tuple[float, float]] = []
    start = turn.start
    while turn.end - start > max_len:
        target = start + max_len
        cut = target
        if audio is not None:
            cut = quietest_point(audio, sample_rate, max(start + max_len / 2, target - search), target)
        pieces.append((start, cut))
        start = cut
    if turn.end - start > 0.05:
        pieces.append((start, turn.end))
    return pieces


def locate(time: float, sources: Sequence[SourceFile]) -> tuple[int, float]:
    """Map a session time to (index of source file, seconds into that file)."""
    for index, source in enumerate(sources):
        if time < source.end or index == len(sources) - 1:
            return index, max(0.0, time - source.offset)
    raise ValueError("no source files")  # pragma: no cover
