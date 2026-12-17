from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty Chronicle data folder (inputs/, outputs/, models/) for one test."""
    monkeypatch.setenv("CHRONICLE_HOME", str(tmp_path))
    monkeypatch.delenv("CHRONICLE_MODELS_DIR", raising=False)
    return tmp_path


def write_wav(path: Path, seconds: float, *, tone_hz: float = 220.0, sample_rate: int = 16_000) -> Path:
    """Write a 16-bit mono WAV holding a quiet tone, so ffmpeg has something real to decode."""
    t = np.arange(int(seconds * sample_rate)) / sample_rate
    samples = (0.2 * np.sin(2 * np.pi * tone_hz * t) * 32767).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(samples.tobytes())
    return path


def write_session(home: Path, session_id: str, body: str, audio: dict[str, float] | None = None) -> Path:
    folder = home / "inputs" / "sessions" / session_id
    folder.mkdir(parents=True, exist_ok=True)
    for name, seconds in (audio or {}).items():
        write_wav(folder / name, seconds)
    manifest = folder / "session.yaml"
    manifest.write_text(body, encoding="utf-8")
    return manifest
