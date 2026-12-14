import json

import pytest

from chronicle.exceptions import ModelsMissingError, StageExecutionError
from chronicle.session import require_valid_session
from chronicle.transcribe import TranscribeOptions, transcribe_session
from chronicle.transcribe.artifacts import citation, relabel, render_markdown

from conftest import write_session


class FakeDiarizer:
    """Two people alternating; one long answer that must be split."""

    def __init__(self, pieces):
        self.pieces = pieces

    def diarize(self, audio):
        return list(self.pieces)


class FakeRecognizer:
    def __init__(self):
        self.calls = []

    def transcribe(self, samples):
        self.calls.append(len(samples))
        return "" if len(samples) < 1600 else f"words {len(self.calls)}"  # < 0.1 s counts as silence


PIECES = [(0.5, 3.0, 7), (3.2, 4.0, 7), (4.5, 80.0, 2), (80.0, 80.05, 7), (81.0, 84.0, 7)]


def run(home, pieces=PIECES, body_extra="", audio=None, options=None):
    write_session(
        home, "s1",
        "session_id: s1\ntitle: Grandma's stories\ninterview_date: 2026-12-20\n"
        "audio_files: [audio/part1.wav, audio/part2.wav]\nparticipants: [Grandma, Wyatt]\n" + body_extra,
        audio or {"audio/part1.wav": 50, "audio/part2.wav": 40},
    )
    manifest = require_valid_session("s1")
    return transcribe_session(
        manifest, options or TranscribeOptions(names=["Wyatt", "Grandma"]),
        diarizer=FakeDiarizer(pieces), recognizer=FakeRecognizer(),
    )


def test_transcript_contract(home):
    result = run(home)
    data = json.loads(result.json_path.read_text())
    assert result.json_path == home / "outputs" / "s1" / "transcript" / "transcript.json"
    assert data["schema_version"] == 1
    assert data["session_id"] == "s1"
    assert data["duration_sec"] == pytest.approx(90.0, abs=0.05)
    assert [s["path"] for s in data["source_audio"]] == ["audio/part1.wav", "audio/part2.wav"]
    assert data["source_audio"][1]["offset_sec"] == pytest.approx(50.0, abs=0.01)
    assert data["settings"]["speakers"] == 2 and data["settings"]["speaker_count_source"] == "given"

    ids = [s["id"] for s in data["segments"]]
    assert ids == [f"S{i:04d}" for i in range(1, len(ids) + 1)]
    for segment in data["segments"]:
        assert segment["end"] - segment["start"] <= 60.0 + 1e-6
        assert set(segment) == {"id", "turn", "speaker_label", "speaker", "start", "end",
                                "source_audio", "source_start", "source_end", "text"}
    first = data["segments"][0]
    assert (first["speaker_label"], first["speaker"]) == ("Speaker 1", "Wyatt")  # raw id 7 spoke first
    assert first["start"] == 0.5 and first["end"] == 4.0  # 0.2 s gap merged

    # the long answer crosses into part 2 at 50 s, so it is split there and cites the right file
    grandma = [s for s in data["segments"] if s["speaker"] == "Grandma"]
    assert grandma[0]["source_audio"] == "audio/part1.wav" and grandma[0]["end"] == 50.0
    assert grandma[1]["source_audio"] == "audio/part2.wav" and grandma[1]["source_start"] == 0.0

    speakers = {s["label"]: s for s in data["speakers"]}
    assert speakers["Speaker 2"]["name"] == "Grandma"
    assert speakers["Speaker 2"]["talk_sec"] == pytest.approx(75.5, abs=0.01)


def test_markdown_and_citations(home):
    result = run(home)
    md = result.md_path.read_text()
    assert md.startswith("# Grandma's stories\n")
    assert "Recorded 2026-12-20" in md and "Wyatt (Speaker 1)" in md
    assert "**Wyatt** [00:00:00] `S0001`" in md
    assert citation("s1", "S0001") == "s1#S0001"
    assert (home / "outputs" / "s1" / "runs").glob("transcribe.*.json")


def test_empty_text_is_dropped_without_gaps_in_ids(home):
    pieces = [(0.0, 2.0, 0), (2.0, 2.05, 1), (3.0, 5.0, 1)]
    data = run(home, pieces=pieces).transcript
    assert [s["id"] for s in data["segments"]] == ["S0001", "S0002"]


def test_existing_transcript_needs_force(home):
    run(home)
    with pytest.raises(StageExecutionError, match="--force"):
        run(home)
    run(home, options=TranscribeOptions(force=True))


def test_names_fall_back_to_session_yaml(home):
    data = run(home, body_extra="speaker_names: [Grandma]\n", options=TranscribeOptions()).transcript
    assert [s["name"] for s in data["speakers"]] == ["Grandma", "Speaker 2"]


def test_missing_models_error_before_any_work(home):
    write_session(home, "s1", "session_id: s1\ntitle: t\naudio_files: [a.wav]\n", {"a.wav": 1})
    with pytest.raises(ModelsMissingError, match="chronicle init"):
        transcribe_session(require_valid_session("s1"), TranscribeOptions())


def test_relabel_by_label_or_name(home):
    transcript = run(home).transcript
    changes = relabel(transcript, {"speaker 1": "Wyatt E.", "Grandma": "Grandma Jo"})
    assert changes == ["Speaker 1: Wyatt -> Wyatt E.", "Speaker 2: Grandma -> Grandma Jo"]
    assert {s["speaker"] for s in transcript["segments"]} == {"Wyatt E.", "Grandma Jo"}
    assert "**Grandma Jo**" in render_markdown(transcript)
    with pytest.raises(KeyError):
        relabel(transcript, {"Speaker 9": "Nobody"})
