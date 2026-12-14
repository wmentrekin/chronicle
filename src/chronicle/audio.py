"""Decode any audio or video file to 16 kHz mono samples with ffmpeg."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np

from .exceptions import StageExecutionError


SAMPLE_RATE = 16_000


def ffmpeg_executable() -> str:
    """Use ffmpeg from PATH, or the copy bundled with the imageio-ffmpeg package."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:  # pragma: no cover - depends on the machine
        raise StageExecutionError(
            "ffmpeg was not found. Install it (macOS: `brew install ffmpeg`, "
            "Windows: `winget install ffmpeg`) or reinstall Chronicle so imageio-ffmpeg is present."
        ) from exc


def load_audio(path: Path) -> np.ndarray:
    """Return float32 samples in [-1, 1] at 16 kHz, mono."""
    command = [
        ffmpeg_executable(), "-nostdin", "-loglevel", "error", "-i", str(path),
        "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "-",
    ]
    result = subprocess.run(command, capture_output=True, check=False)
    if result.returncode != 0:
        message = result.stderr.decode("utf-8", errors="replace").strip().splitlines()
        raise StageExecutionError(f"ffmpeg could not read {path.name}: {message[-1] if message else 'unknown error'}")
    samples = np.frombuffer(result.stdout, dtype=np.float32).copy()
    if samples.size == 0:
        raise StageExecutionError(f"{path.name} has no audio.")
    return samples
