import json

from typer.testing import CliRunner

from chronicle.cli import app

from conftest import write_wav


runner = CliRunner()


def test_new_validate_and_transcribe_without_models(home, tmp_path_factory):
    audio = write_wav(tmp_path_factory.mktemp("rec") / "grandma.wav", 2)
    result = runner.invoke(app, ["new", "grandma-1", "--audio", str(audio), "--participants", "Grandma,Wyatt",
                                 "--date", "2026-12-20"])
    assert result.exit_code == 0, result.output
    assert (home / "inputs" / "sessions" / "grandma-1" / "audio" / "grandma.wav").exists()
    assert audio.exists()  # copied, not moved

    result = runner.invoke(app, ["validate", "grandma-1", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["manifest"]["participants"] == ["Grandma", "Wyatt"]

    result = runner.invoke(app, ["transcribe", "grandma-1"])
    assert result.exit_code == 1
    assert "chronicle init" in result.output

    result = runner.invoke(app, ["new", "grandma-1", "--audio", str(audio)])
    assert result.exit_code == 1 and "already exists" in result.output


def test_validate_reports_errors(home):
    result = runner.invoke(app, ["validate", "nope"])
    assert result.exit_code == 1
    assert "not found" in result.output


def test_speakers_lists_and_renames(home):
    folder = home / "outputs" / "s1" / "transcript"
    folder.mkdir(parents=True)
    transcript = {
        "session_id": "s1", "title": "T", "interview_date": None, "duration_sec": 10,
        "speakers": [{"label": "Speaker 1", "name": "Speaker 1", "segments": 1, "talk_sec": 4},
                     {"label": "Speaker 2", "name": "Speaker 2", "segments": 1, "talk_sec": 5}],
        "segments": [
            {"id": "S0001", "speaker_label": "Speaker 1", "speaker": "Speaker 1", "start": 0, "end": 4, "text": "Hi Grandma"},
            {"id": "S0002", "speaker_label": "Speaker 2", "speaker": "Speaker 2", "start": 4, "end": 9, "text": "Hello dear"},
        ],
    }
    (folder / "transcript.json").write_text(json.dumps(transcript))

    result = runner.invoke(app, ["speakers", "s1"])
    assert result.exit_code == 0 and "Hello dear" in result.output

    result = runner.invoke(app, ["speakers", "s1", "--rename", "Speaker 1=Wyatt", "--rename", "Speaker 2=Grandma"])
    assert result.exit_code == 0, result.output
    saved = json.loads((folder / "transcript.json").read_text())
    assert [s["speaker"] for s in saved["segments"]] == ["Wyatt", "Grandma"]
    assert "**Grandma** [00:00:04] `S0002`" in (folder / "transcript.md").read_text()

    result = runner.invoke(app, ["speakers", "s1", "--rename", "Speaker 7=X"])
    assert result.exit_code == 1


def test_speakers_without_transcript(home):
    result = runner.invoke(app, ["speakers", "missing"])
    assert result.exit_code == 1 and "chronicle transcribe missing" in result.output
