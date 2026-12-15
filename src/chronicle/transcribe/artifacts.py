"""The transcript file contract: ``transcript.json`` (source of truth) and ``transcript.md`` (for reading).

Every segment has a stable id (``S0001``...) so later steps, such as topic summaries,
can cite a passage as ``<session_id>#S0042`` and link back to the exact words and time.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Mapping

from ..utils import hms


SCHEMA_VERSION = 1
KIND = "chronicle.transcript"
CITATION_FORMAT = "<session_id>#<segment id>"


def citation(session_id: str, segment_id: str) -> str:
    return f"{session_id}#{segment_id}"


def speaker_summary(segments: list[dict[str, Any]], labels: list[tuple[str, str]]) -> list[dict[str, Any]]:
    """One entry per speaker in first-appearance order with segment count and talk time."""
    summary: "OrderedDict[str, dict[str, Any]]" = OrderedDict(
        (label, {"label": label, "name": name, "segments": 0, "talk_sec": 0.0}) for label, name in labels
    )
    for segment in segments:
        entry = summary[segment["speaker_label"]]
        entry["segments"] += 1
        entry["talk_sec"] = round(entry["talk_sec"] + segment["end"] - segment["start"], 2)
    return list(summary.values())


def build_transcript(
    *,
    session_id: str,
    title: str,
    interview_date: str | None,
    duration_sec: float,
    source_audio: list[dict[str, Any]],
    labels: list[tuple[str, str]],
    segments: list[dict[str, Any]],
    models: Mapping[str, Any],
    settings: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": KIND,
        "session_id": session_id,
        "title": title,
        "interview_date": interview_date,
        "duration_sec": round(duration_sec, 2),
        "citation_format": CITATION_FORMAT,
        "source_audio": source_audio,
        "speakers": speaker_summary(segments, labels),
        "segments": segments,
        "models": dict(models),
        "settings": dict(settings),
    }


def render_markdown(transcript: Mapping[str, Any]) -> str:
    session_id = transcript["session_id"]
    lines = [f"# {transcript['title']}", ""]
    facts = []
    if transcript.get("interview_date"):
        facts.append(f"Recorded {transcript['interview_date']}")
    facts.append(f"Length {hms(transcript['duration_sec'])}")
    who = ", ".join(
        speaker["name"] if speaker["name"] == speaker["label"] else f"{speaker['name']} ({speaker['label']})"
        for speaker in transcript["speakers"]
    )
    if who:
        facts.append(f"Speakers: {who}")
    lines += [" · ".join(facts), ""]
    lines += [
        f"Session `{session_id}`. Each passage ends with its id; cite it as `{session_id}#S0001`.",
        "",
        "---",
        "",
    ]
    for segment in transcript["segments"]:
        lines.append(f"**{segment['speaker']}** [{hms(segment['start'])}] `{segment['id']}`  ")
        lines.append(segment["text"])
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def relabel(transcript: dict[str, Any], mapping: Mapping[str, str]) -> list[str]:
    """Rename speakers in place. Keys may be a label (``Speaker 2``) or a current name.

    Returns a description of each change. Raises ``KeyError`` for a key that matches nobody.
    """
    by_key: dict[str, dict[str, Any]] = {}
    for speaker in transcript["speakers"]:
        by_key[speaker["label"].casefold()] = speaker
        by_key.setdefault(speaker["name"].casefold(), speaker)
    changes: list[str] = []
    new_names: dict[str, str] = {}
    for key, new_name in mapping.items():
        speaker = by_key.get(key.strip().casefold())
        if speaker is None:
            raise KeyError(key)
        new_name = new_name.strip()
        if not new_name:
            raise ValueError(f"New name for {key!r} is empty.")
        new_names[speaker["label"]] = new_name
    for speaker in transcript["speakers"]:
        if speaker["label"] in new_names and speaker["name"] != new_names[speaker["label"]]:
            changes.append(f"{speaker['label']}: {speaker['name']} -> {new_names[speaker['label']]}")
            speaker["name"] = new_names[speaker["label"]]
    names = {speaker["label"]: speaker["name"] for speaker in transcript["speakers"]}
    for segment in transcript["segments"]:
        segment["speaker"] = names[segment["speaker_label"]]
    return changes


def reassign(transcript: dict[str, Any], segment_id: str, label: str) -> None:
    """Move one passage to another speaker (by label) and refresh the speaker totals.

    Raises ``KeyError`` when the passage or the speaker label does not exist.
    """
    speakers = {speaker["label"]: speaker for speaker in transcript["speakers"]}
    if label not in speakers:
        raise KeyError(label)
    segment = next((s for s in transcript["segments"] if s["id"] == segment_id), None)
    if segment is None:
        raise KeyError(segment_id)
    segment["speaker_label"] = label
    segment["speaker"] = speakers[label]["name"]
    transcript["speakers"] = speaker_summary(
        transcript["segments"], [(s["label"], s["name"]) for s in transcript["speakers"]]
    )


def add_speaker(transcript: dict[str, Any], name: str = "") -> str:
    """Add a new, empty speaker (for a voice the diarizer merged into someone else). Returns its label."""
    taken = {speaker["label"] for speaker in transcript["speakers"]}
    number = len(taken) + 1
    while f"Speaker {number}" in taken:
        number += 1
    label = f"Speaker {number}"
    transcript["speakers"].append(
        {"label": label, "name": name.strip() or label, "segments": 0, "talk_sec": 0.0}
    )
    return label
