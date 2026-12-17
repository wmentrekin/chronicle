"""The ``chronicle`` command line."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.progress import BarColumn, Progress, TextColumn, TimeElapsedColumn
from rich.table import Table

from . import __version__, models, paths
from .exceptions import ChronicleError
from .session import SESSION_ID_PATTERN, ValidationReport, require_valid_session, validate_session, write_new_session
from .transcribe import TranscribeOptions, transcribe_session
from .transcribe.artifacts import relabel, render_markdown
from .transcribe.pipeline import DEFAULT_MAX_SEGMENT_SEC, DEFAULT_THRESHOLD, default_threads
from .utils import hms, read_json, write_json


app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Chronicle: private, local transcripts of family interviews with speaker labels.",
)
console = Console()


def _split_names(value: Optional[str]) -> list[str]:
    return [item.strip() for item in (value or "").split(",") if item.strip()]


def _fail(exc: Exception) -> None:
    console.print(Panel(str(exc), title="Chronicle", style="red"))
    raise typer.Exit(code=1)


def _render_report(report: ValidationReport) -> None:
    status = "[green]ready[/green]" if report.ok else "[red]not ready[/red]"
    console.print(f"Session manifest {report.manifest_path}: {status}")
    if report.manifest:
        manifest = report.manifest
        speakers = manifest.expected_speakers()
        console.print(
            f"  {len(manifest.audio_files)} audio file(s); speakers: "
            f"{speakers if speakers else 'not given (will estimate)'}"
        )
    for item in report.warnings:
        console.print(f"  [yellow]warning[/yellow] {item}")
    for item in report.errors:
        console.print(f"  [red]error[/red] {item}")


@app.command()
def version() -> None:
    """Print the Chronicle version."""
    console.print(__version__)


@app.command()
def init(
    models_dir: Optional[Path] = typer.Option(None, help="Where to keep models (default: models/)."),
    force: bool = typer.Option(False, "--force", help="Download again even if the models are present."),
) -> None:
    """Download the three free speech models (about 530 MB, no account needed)."""
    target = models_dir or paths.models_root()
    todo = models.ALL_MODELS if force else models.missing_models(target)
    if not todo:
        console.print(f"Models are already in {target}.")
        return
    with Progress(TextColumn("{task.description}"), BarColumn(), TextColumn("{task.percentage:>3.0f}%"),
                  console=console) as bar:
        tasks: dict[str, int] = {}

        def report(spec: models.ModelSpec, done: int, total: Optional[int]) -> None:
            if spec.key not in tasks:
                tasks[spec.key] = bar.add_task(spec.description, total=total or spec.size_mb * 1_000_000)
            bar.update(tasks[spec.key], completed=done)

        try:
            models.fetch_models(target, force=force, progress=report)
        except (ChronicleError, OSError) as exc:
            _fail(exc)
    console.print(f"Models ready in {target}.")


@app.command()
def new(
    session_id: str = typer.Argument(..., help="Short folder-safe name, e.g. grandma-2026-12-20."),
    audio: list[Path] = typer.Option(..., "--audio", exists=True, dir_okay=False, help="Recording(s); repeat for several parts."),
    participants: Optional[str] = typer.Option(None, help='Everyone who talks, e.g. "Grandma,Wyatt".'),
    title: Optional[str] = typer.Option(None, help="Readable title (default: the session id)."),
    date: Optional[str] = typer.Option(None, help="Interview date, YYYY-MM-DD."),
    move: bool = typer.Option(False, "--move", help="Move the audio into the session instead of copying it."),
) -> None:
    """Create inputs/sessions/<session_id>/ with the audio and a starter session.yaml."""
    if not SESSION_ID_PATTERN.match(session_id):
        _fail(ChronicleError("Session ids may only use letters, numbers, `.`, `_` and `-`."))
    manifest_path = paths.session_manifest_path(session_id)
    if manifest_path.exists():
        _fail(ChronicleError(f"{paths.display_path(manifest_path)} already exists."))
    audio_dir = manifest_path.parent / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    relative: list[str] = []
    for source in audio:
        destination = audio_dir / source.name
        (shutil.move if move else shutil.copy2)(str(source), str(destination))
        relative.append(f"audio/{source.name}")
    write_new_session(
        session_id, title or session_id, relative, participants=_split_names(participants), interview_date=date
    )
    console.print(f"Created {paths.display_path(manifest_path)}. Next: chronicle transcribe {session_id}")


@app.command()
def validate(
    session_id: str = typer.Argument(..., help="Folder name under inputs/sessions/."),
    as_json: bool = typer.Option(False, "--json", help="Print the report as JSON."),
) -> None:
    """Check a session's session.yaml and audio before transcribing."""
    report = validate_session(session_id)
    if as_json:
        console.print_json(json.dumps(report.as_dict()))
    else:
        _render_report(report)
    if not report.ok:
        raise typer.Exit(code=1)


@app.command()
def transcribe(
    session_id: str = typer.Argument(..., help="Folder name under inputs/sessions/."),
    speakers: Optional[int] = typer.Option(None, min=1, help="How many people talk (overrides session.yaml). Best results when given."),
    names: Optional[str] = typer.Option(None, help='Names in the order people first speak, e.g. "Grandma,Wyatt".'),
    threshold: float = typer.Option(DEFAULT_THRESHOLD, help="Voice-grouping threshold, used only when the speaker count is unknown."),
    threads: int = typer.Option(default_threads(), min=1, help="CPU threads to use."),
    max_segment_seconds: float = typer.Option(DEFAULT_MAX_SEGMENT_SEC, min=5, help="Longest passage before it is split."),
    force: bool = typer.Option(False, "--force", help="Replace an existing transcript."),
    models_dir: Optional[Path] = typer.Option(None, help="Where the models are (default: models/)."),
) -> None:
    """Transcribe a session locally with speaker labels."""
    try:
        manifest = require_valid_session(session_id)
        options = TranscribeOptions(
            speakers=speakers, names=_split_names(names), threshold=threshold, threads=threads,
            max_segment_sec=max_segment_seconds, force=force,
        )
        with Progress(TextColumn("Transcribing"), BarColumn(), TextColumn("{task.percentage:>3.0f}%"),
                      TimeElapsedColumn(), console=console, transient=True) as bar:
            task = bar.add_task("transcribe", total=1.0)
            result = transcribe_session(
                manifest, options, models_dir=models_dir,
                progress=lambda done, total: bar.update(task, completed=done / total),
            )
    except ChronicleError as exc:
        _fail(exc)
    transcript = result.transcript
    console.print(
        f"Done: {hms(result.audio_sec)} of audio in {hms(result.elapsed_sec)}, "
        f"{len(transcript['speakers'])} speakers, {len(transcript['segments'])} passages."
    )
    console.print(f"  {paths.display_path(result.md_path)}\n  {paths.display_path(result.json_path)}")
    if not options.names and not manifest.speaker_names:
        console.print(f"Name the speakers with: chronicle speakers {session_id}")


@app.command()
def speakers(
    session_id: str = typer.Argument(..., help="Folder name under inputs/sessions/."),
    rename: list[str] = typer.Option([], "--rename", help='"Speaker 1=Grandma"; repeat for each person.'),
) -> None:
    """Show who talks in a transcript, or rename speakers without transcribing again."""
    json_path = paths.transcript_json_path(session_id)
    if not json_path.exists():
        _fail(ChronicleError(f"No transcript yet. Run: chronicle transcribe {session_id}"))
    transcript = read_json(json_path)
    if rename:
        mapping: dict[str, str] = {}
        for item in rename:
            if "=" not in item:
                _fail(ChronicleError(f'Use "Speaker 1=Name", got {item!r}.'))
            key, value = item.split("=", 1)
            mapping[key] = value
        try:
            changes = relabel(transcript, mapping)
        except (KeyError, ValueError) as exc:
            _fail(ChronicleError(f"Unknown speaker or empty name: {exc}"))
        write_json(json_path, transcript)
        paths.transcript_md_path(session_id).write_text(render_markdown(transcript), encoding="utf-8")
        console.print("\n".join(changes) if changes else "No changes.")
        return
    table = Table(title=f"Speakers in {session_id}")
    for column in ("Label", "Name", "Talk time", "Passages", "First words"):
        table.add_column(column)
    for speaker in transcript["speakers"]:
        first = next((s for s in transcript["segments"] if s["speaker_label"] == speaker["label"]), None)
        preview = (first["text"][:60] + ("…" if len(first["text"]) > 60 else "")) if first else ""
        table.add_row(speaker["label"], speaker["name"], hms(speaker["talk_sec"]), str(speaker["segments"]), preview)
    console.print(table)
    console.print('Rename with: chronicle speakers ' + session_id + ' --rename "Speaker 1=Grandma"')


@app.command()
def ui(
    port: int = typer.Option(8765, help="Port for the local page. Another free port is used if this one is busy."),
    no_browser: bool = typer.Option(False, "--no-browser", help="Print the link instead of opening the browser."),
) -> None:
    """Open the Chronicle app in your browser. It runs only on this computer."""
    from .ui import run_ui

    run_ui(port=port, open_browser=not no_browser, announce=lambda text: console.print(text, soft_wrap=True))


def main() -> None:
    app()
