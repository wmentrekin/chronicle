"""Where Chronicle keeps its working folders.

By default everything lives in the repository checkout:

    inputs/   your recordings and session.yaml files (private, gitignored)
    outputs/  transcripts Chronicle writes (private, gitignored)
    models/   downloaded speech models (gitignored)

Set ``CHRONICLE_HOME`` to keep those three folders somewhere else, and
``CHRONICLE_MODELS_DIR`` to point at a models folder you already have.
Paths are resolved on every call so tests and scripts can change them.
"""

from __future__ import annotations

import os
from pathlib import Path


def find_repo_root() -> Path:
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "pyproject.toml").exists() and (parent / "AGENTS.md").exists():
            return parent
    return Path.cwd()


REPO_ROOT = find_repo_root()


def data_root() -> Path:
    override = os.environ.get("CHRONICLE_HOME")
    return Path(override).expanduser().resolve() if override else REPO_ROOT


def inputs_root() -> Path:
    return data_root() / "inputs"


def outputs_root() -> Path:
    return data_root() / "outputs"


def models_root() -> Path:
    override = os.environ.get("CHRONICLE_MODELS_DIR")
    return Path(override).expanduser().resolve() if override else data_root() / "models"


def participants_file() -> Path:
    return inputs_root() / "global" / "participants.yaml"


def input_session_dir(session_id: str) -> Path:
    return inputs_root() / "sessions" / session_id


def session_manifest_path(session_id: str) -> Path:
    return input_session_dir(session_id) / "session.yaml"


def output_session_dir(session_id: str) -> Path:
    return outputs_root() / session_id


def transcript_dir(session_id: str) -> Path:
    return output_session_dir(session_id) / "transcript"


def transcript_json_path(session_id: str) -> Path:
    return transcript_dir(session_id) / "transcript.json"


def transcript_md_path(session_id: str) -> Path:
    return transcript_dir(session_id) / "transcript.md"


def runs_dir(session_id: str) -> Path:
    return output_session_dir(session_id) / "runs"


def display_path(path: Path) -> str:
    """Show a path relative to the data root when possible, for readable messages."""
    try:
        return path.resolve().relative_to(data_root()).as_posix()
    except ValueError:
        return path.resolve().as_posix()
