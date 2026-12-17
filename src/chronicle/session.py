"""Session manifest (``session.yaml``) parsing and validation.

A session is one interview: one or more audio files recorded together, plus a
little metadata. Only ``session_id``, ``title`` and ``audio_files`` are
required. Everything else is optional and helps label speakers now or write
topic summaries later.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Optional

from . import paths
from .exceptions import SessionValidationError
from .utils import load_yaml


SESSION_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
KNOWN_FIELDS = {
    "session_id",
    "title",
    "interview_date",
    "audio_files",
    "participants",
    "speakers",
    "speaker_names",
    "primary_interviewees",
    "people_likely_discussed",
    "context_doc",
    "language",
    "notes",
    "tags",
}


@dataclass
class SessionManifest:
    session_id: str
    title: str
    audio_files: list[str]
    interview_date: Optional[str] = None
    participants: list[str] = field(default_factory=list)
    speakers: Optional[int] = None
    speaker_names: list[str] = field(default_factory=list)
    primary_interviewees: list[str] = field(default_factory=list)
    people_likely_discussed: list[str] = field(default_factory=list)
    context_doc: Optional[str] = None
    language: str = "en"
    notes: Optional[str] = None
    tags: list[str] = field(default_factory=list)
    manifest_path: Optional[str] = None

    @property
    def root(self) -> Path:
        if self.manifest_path:
            return Path(self.manifest_path).resolve().parent
        return paths.input_session_dir(self.session_id).resolve()

    def resolve(self, relative: str) -> Path:
        candidate = Path(relative).expanduser()
        return candidate if candidate.is_absolute() else self.root / candidate

    def audio_paths(self) -> list[Path]:
        return [self.resolve(item) for item in self.audio_files]

    def expected_speakers(self) -> Optional[int]:
        """How many people talk: ``speakers`` if set, else the number of participants."""
        if self.speakers:
            return self.speakers
        if self.participants:
            return len(self.participants)
        return None


@dataclass
class ValidationReport:
    manifest_path: str
    manifest: Optional[SessionManifest] = None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def as_dict(self) -> dict[str, Any]:
        return {
            "manifest_path": self.manifest_path,
            "ok": self.ok,
            "manifest": asdict(self.manifest) if self.manifest else None,
            "errors": self.errors,
            "warnings": self.warnings,
        }


def _string_list(value: Any, name: str, report: ValidationReport, *, required: bool = False) -> list[str]:
    if value is None:
        if required:
            report.errors.append(f"`{name}` is required and must list at least one item.")
        return []
    if not isinstance(value, list) or any(not isinstance(item, str) or not item.strip() for item in value):
        report.errors.append(f"`{name}` must be a list of text values.")
        return []
    items = [item.strip() for item in value]
    if required and not items:
        report.errors.append(f"`{name}` must list at least one item.")
    return items


def _optional_text(value: Any, name: str, report: ValidationReport) -> Optional[str]:
    if value is None:
        return None
    if not isinstance(value, str):
        report.errors.append(f"`{name}` must be text.")
        return None
    return value.strip() or None


def _iso_date(value: Any, report: ValidationReport) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, str):
        try:
            return date.fromisoformat(value.strip()).isoformat()
        except ValueError:
            pass
    report.errors.append("`interview_date` must look like YYYY-MM-DD.")
    return None


def parse_manifest(manifest_path: Path, report: ValidationReport) -> Optional[SessionManifest]:
    if not manifest_path.exists():
        report.errors.append(f"Session manifest not found: {paths.display_path(manifest_path)}")
        return None
    payload = load_yaml(manifest_path)
    if not isinstance(payload, dict):
        report.errors.append("session.yaml must be a YAML mapping of field: value.")
        return None

    session_id = _optional_text(payload.get("session_id"), "session_id", report) or ""
    if not session_id:
        report.errors.append("`session_id` is required.")
    elif not SESSION_ID_PATTERN.match(session_id):
        report.errors.append("`session_id` may only use letters, numbers, `.`, `_` and `-`.")

    title = _optional_text(payload.get("title"), "title", report) or ""
    if not title:
        report.errors.append("`title` is required.")

    speakers = payload.get("speakers")
    if speakers is not None and (not isinstance(speakers, int) or isinstance(speakers, bool) or speakers < 1):
        report.errors.append("`speakers` must be a whole number of 1 or more.")
        speakers = None

    language = payload.get("language", "en")
    if not isinstance(language, str):
        report.errors.append("`language` must be text such as `en`.")
        language = "en"

    manifest = SessionManifest(
        session_id=session_id,
        title=title,
        audio_files=_string_list(payload.get("audio_files"), "audio_files", report, required=True),
        interview_date=_iso_date(payload.get("interview_date"), report),
        participants=_string_list(payload.get("participants"), "participants", report),
        speakers=speakers,
        speaker_names=_string_list(payload.get("speaker_names"), "speaker_names", report),
        primary_interviewees=_string_list(payload.get("primary_interviewees"), "primary_interviewees", report),
        people_likely_discussed=_string_list(
            payload.get("people_likely_discussed"), "people_likely_discussed", report
        ),
        context_doc=_optional_text(payload.get("context_doc"), "context_doc", report),
        language=language.strip() or "en",
        notes=_optional_text(payload.get("notes"), "notes", report),
        tags=_string_list(payload.get("tags"), "tags", report),
        manifest_path=manifest_path.as_posix(),
    )

    ignored = sorted(set(payload) - KNOWN_FIELDS)
    if ignored:
        report.warnings.append("Ignoring fields Chronicle no longer uses: " + ", ".join(ignored))
    if session_id and manifest_path.parent.name != session_id:
        report.warnings.append("Folder name differs from `session_id`; using `session_id` for outputs.")
    return manifest


def _check_files(manifest: SessionManifest, report: ValidationReport) -> None:
    for audio_path in manifest.audio_paths():
        if audio_path.exists():
            continue
        placeholder = audio_path.with_name(f".{audio_path.name}.icloud")
        if placeholder.exists():
            report.errors.append(
                f"Audio file is still in iCloud and not downloaded: {paths.display_path(audio_path)}"
            )
        else:
            report.errors.append(f"Audio file not found: {paths.display_path(audio_path)}")
    if manifest.context_doc and not manifest.resolve(manifest.context_doc).exists():
        report.warnings.append(f"Context document not found: {manifest.context_doc}")


def _check_people(manifest: SessionManifest, participants_file: Path, report: ValidationReport) -> None:
    speakers = manifest.expected_speakers()
    if manifest.speaker_names and speakers and len(manifest.speaker_names) > speakers:
        report.errors.append("`speaker_names` lists more names than the number of speakers.")
    if manifest.speakers and manifest.participants and manifest.speakers != len(manifest.participants):
        report.warnings.append(
            f"`speakers` is {manifest.speakers} but {len(manifest.participants)} participants are listed; "
            "using `speakers`."
        )
    if speakers is None:
        report.warnings.append(
            "No `speakers` or `participants` given, so Chronicle will guess how many people talk. "
            "Giving the count is noticeably more accurate."
        )
    if manifest.language.lower() not in {"en", "en-us", "en-gb", "english"}:
        report.warnings.append(
            f"Language is `{manifest.language}`, but the current speech model only understands English."
        )
    if not participants_file.exists():
        return
    payload = load_yaml(participants_file)
    known = {
        entry.get("canonical_name", "").strip()
        for entry in (payload.get("participants") or [])
        if isinstance(entry, dict) and isinstance(entry.get("canonical_name"), str)
    }
    named = manifest.participants + manifest.primary_interviewees + manifest.people_likely_discussed
    for name in dict.fromkeys(named):
        if name not in known:
            report.warnings.append(f"`{name}` is not in {paths.display_path(participants_file)}.")


def validate_manifest(manifest_path: Path, participants_file: Optional[Path] = None) -> ValidationReport:
    report = ValidationReport(manifest_path=paths.display_path(manifest_path))
    manifest = parse_manifest(manifest_path, report)
    if manifest is None:
        return report
    report.manifest = manifest
    _check_files(manifest, report)
    _check_people(manifest, participants_file or paths.participants_file(), report)
    return report


def validate_session(session_id: str, participants_file: Optional[Path] = None) -> ValidationReport:
    return validate_manifest(paths.session_manifest_path(session_id), participants_file)


def require_valid_session(session_id: str, participants_file: Optional[Path] = None) -> SessionManifest:
    report = validate_session(session_id, participants_file)
    if not report.ok or report.manifest is None:
        details = "\n".join(f"- {item}" for item in report.errors)
        raise SessionValidationError(f"Session `{session_id}` is not ready:\n{details}")
    return report.manifest


def write_new_session(
    session_id: str,
    title: str,
    audio_files: list[str],
    *,
    participants: Optional[list[str]] = None,
    interview_date: Optional[str] = None,
    speakers: Optional[int] = None,
) -> Path:
    """Write a starter session.yaml. Returns its path."""
    import yaml

    payload: dict[str, Any] = {
        "session_id": session_id,
        "title": title,
        "interview_date": interview_date,
        "audio_files": audio_files,
        "participants": participants or [],
        "language": "en",
    }
    if speakers:
        payload["speakers"] = speakers
    manifest_path = paths.session_manifest_path(session_id)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return manifest_path
