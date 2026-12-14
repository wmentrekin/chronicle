from chronicle.session import require_valid_session, validate_session, write_new_session
from chronicle.exceptions import SessionValidationError

import pytest

from conftest import write_session


MINIMAL = "session_id: s1\ntitle: Grandma\naudio_files: [audio/a.wav]\n"


def test_minimal_manifest_is_valid_but_warns_about_unknown_speaker_count(home):
    write_session(home, "s1", MINIMAL, {"audio/a.wav": 1})
    report = validate_session("s1")
    assert report.ok, report.errors
    assert report.manifest.expected_speakers() is None
    assert any("guess how many people" in w for w in report.warnings)


def test_missing_audio_and_required_fields_are_errors(home):
    write_session(home, "s2", "session_id: s2\naudio_files: [audio/missing.m4a]\n")
    report = validate_session("s2")
    assert not report.ok
    assert any("title" in e for e in report.errors)
    assert any("Audio file not found" in e for e in report.errors)
    with pytest.raises(SessionValidationError):
        require_valid_session("s2")


def test_icloud_placeholder_gets_a_clear_message(home):
    folder = write_session(home, "s3", MINIMAL.replace("s1", "s3")).parent
    (folder / "audio").mkdir()
    (folder / "audio" / ".a.wav.icloud").write_text("")
    report = validate_session("s3")
    assert any("iCloud" in e for e in report.errors)


def test_speaker_count_comes_from_speakers_then_participants(home):
    body = MINIMAL + "participants: [Grandma, Wyatt]\n"
    write_session(home, "s1", body, {"audio/a.wav": 1})
    assert validate_session("s1").manifest.expected_speakers() == 2
    write_session(home, "s1", body + "speakers: 3\n")
    report = validate_session("s1")
    assert report.manifest.expected_speakers() == 3
    assert any("using `speakers`" in w for w in report.warnings)


def test_old_fields_are_ignored_with_a_warning(home):
    write_session(home, "s1", MINIMAL + "stage1_model_preference: parakeet\n", {"audio/a.wav": 1})
    report = validate_session("s1")
    assert report.ok
    assert any("stage1_model_preference" in w for w in report.warnings)


def test_bad_values_are_errors(home):
    write_session(home, "s1", MINIMAL + "speakers: 0\ninterview_date: last week\nspeaker_names: [A, B]\n",
                  {"audio/a.wav": 1})
    errors = validate_session("s1").errors
    assert any("speakers" in e for e in errors)
    assert any("interview_date" in e for e in errors)


def test_names_not_in_participants_file_only_warn(home):
    (home / "inputs" / "global").mkdir(parents=True)
    (home / "inputs" / "global" / "participants.yaml").write_text(
        "participants:\n  - canonical_name: Grandma\n", encoding="utf-8"
    )
    write_session(home, "s1", MINIMAL + "participants: [Grandma, Wyatt]\n", {"audio/a.wav": 1})
    report = validate_session("s1")
    assert report.ok
    assert any("`Wyatt` is not in" in w for w in report.warnings)


def test_non_english_language_warns(home):
    write_session(home, "s1", MINIMAL + "language: es\nspeakers: 2\n", {"audio/a.wav": 1})
    assert any("English" in w for w in validate_session("s1").warnings)


def test_write_new_session_round_trips(home):
    write_new_session("new-one", "New one", ["audio/x.wav"], participants=["A", "B"], interview_date="2026-12-20")
    report = validate_session("new-one")
    assert report.manifest.participants == ["A", "B"]
    assert report.manifest.interview_date == "2026-12-20"
    assert any("Audio file not found" in e for e in report.errors)
