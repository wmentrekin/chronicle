"""End-to-end check with the real models. Skipped unless both are available:

    CHRONICLE_MODELS_DIR=/path/to/models CHRONICLE_TEST_AUDIO=/path/to/two_people.wav pytest -m models
"""

import os
import shutil
from pathlib import Path

import pytest

from chronicle import models
from chronicle.session import require_valid_session
from chronicle.transcribe import TranscribeOptions, transcribe_session

from conftest import write_session


MODELS_DIR = Path(os.environ.get("CHRONICLE_MODELS_DIR", "models"))
AUDIO = os.environ.get("CHRONICLE_TEST_AUDIO")

pytestmark = [
    pytest.mark.models,
    pytest.mark.skipif(bool(models.missing_models(MODELS_DIR)) or not AUDIO,
                       reason="needs CHRONICLE_MODELS_DIR with models and CHRONICLE_TEST_AUDIO"),
]


def test_real_two_speaker_recording(home):
    folder = write_session(home, "real", "session_id: real\ntitle: Real\naudio_files: [clip.wav]\nspeakers: 2\n").parent
    shutil.copy(AUDIO, folder / "clip.wav")
    result = transcribe_session(require_valid_session("real"), TranscribeOptions(), models_dir=MODELS_DIR)
    data = result.transcript
    assert len(data["speakers"]) == 2
    assert data["segments"] and all(s["text"] for s in data["segments"])
