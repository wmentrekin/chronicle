"""Local HTTP server behind the Chronicle app.

Security model: the server listens on 127.0.0.1 only, rejects requests whose Host header is not
localhost (so other websites cannot reach it by DNS tricks), and requires a random token that is
created at launch and passed in the page address. The token travels as a custom header on API
calls, which browsers will not send from another site.
"""

from __future__ import annotations

import json
import mimetypes
import re
import secrets
import socket
import webbrowser
from datetime import date
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from typing import Any, Optional
from urllib.parse import parse_qs, urlparse

from .. import models, paths
from ..exceptions import ChronicleError
from ..session import SESSION_ID_PATTERN, validate_session, write_new_session
from ..transcribe.artifacts import add_speaker, reassign, relabel, render_markdown
from ..utils import read_json, write_json
from .jobs import JobManager


AUDIO_EXTENSIONS = {
    ".m4a", ".mp3", ".wav", ".aac", ".flac", ".ogg", ".opus", ".wma", ".aiff", ".aif",
    ".caf", ".amr", ".mp4", ".mov", ".m4v", ".webm", ".3gp",
}
mimetypes.add_type("audio/wav", ".wav")
mimetypes.add_type("audio/mp4", ".m4a")
mimetypes.add_type("audio/x-caf", ".caf")
mimetypes.add_type("audio/flac", ".flac")
LOCAL_HOSTS = {"127.0.0.1", "localhost"}
DEFAULT_PORT = 8765


class ApiError(Exception):
    def __init__(self, status: HTTPStatus, message: str) -> None:
        super().__init__(message)
        self.status = status


# -- helpers that do the real work (kept separate from HTTP so they are easy to test) --

def slugify(text: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "-", text).strip("-").lower()
    return slug[:60].strip("-") or "interview"


def unique_session_id(base: str) -> str:
    candidate, number = slugify(base), 2
    while paths.session_manifest_path(candidate).exists():
        candidate = f"{slugify(base)}-{number}"
        number += 1
    return candidate


def browse(path_text: Optional[str]) -> dict[str, Any]:
    folder = Path(path_text).expanduser() if path_text else Path.home()
    if folder.is_file():
        folder = folder.parent
    if not folder.is_dir():
        raise ApiError(HTTPStatus.NOT_FOUND, f"Folder not found: {folder}")
    folder = folder.resolve()
    entries = []
    try:
        children = sorted(folder.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
    except PermissionError as exc:
        raise ApiError(HTTPStatus.FORBIDDEN, f"Chronicle is not allowed to open {folder}.") from exc
    for child in children:
        if child.name.startswith("."):
            continue
        try:
            if child.is_dir():
                entries.append({"name": child.name, "path": str(child), "kind": "folder"})
            elif child.suffix.lower() in AUDIO_EXTENSIONS:
                entries.append({"name": child.name, "path": str(child), "kind": "audio",
                                "size_mb": round(child.stat().st_size / 1e6, 1)})
        except OSError:
            continue
    parent = str(folder.parent) if folder.parent != folder else None
    return {"path": str(folder), "parent": parent, "home": str(Path.home()), "entries": entries}


def session_summary(session_id: str, jobs: JobManager) -> dict[str, Any]:
    report = validate_session(session_id)
    manifest = report.manifest
    transcript_path = paths.transcript_json_path(session_id)
    job = jobs.latest_for(session_id)
    if job and job.state in ("queued", "running"):
        status = "working"
    elif job and job.state == "error":
        status = "error"
    elif transcript_path.exists():
        status = "done"
    else:
        status = "new"
    summary: dict[str, Any] = {
        "id": session_id,
        "title": manifest.title if manifest else session_id,
        "interview_date": manifest.interview_date if manifest else None,
        "audio_files": manifest.audio_files if manifest else [],
        "speakers": manifest.expected_speakers() if manifest else None,
        "status": status,
        "job": job.public() if job else None,
        "errors": report.errors,
        "warnings": report.warnings,
        "transcript_md": str(paths.transcript_md_path(session_id)) if transcript_path.exists() else None,
    }
    if transcript_path.exists():
        transcript = read_json(transcript_path)
        summary["duration_sec"] = transcript.get("duration_sec")
        summary["speaker_names"] = [s["name"] for s in transcript.get("speakers", [])]
    return summary


def list_sessions(jobs: JobManager) -> list[dict[str, Any]]:
    root = paths.inputs_root() / "sessions"
    if not root.is_dir():
        return []
    ids = [p.name for p in root.iterdir() if (p / "session.yaml").exists()]
    summaries = [session_summary(session_id, jobs) for session_id in ids]
    return sorted(summaries, key=lambda s: (s["interview_date"] or "", s["id"]), reverse=True)


def create_sessions(body: dict[str, Any]) -> list[str]:
    files = [Path(item).expanduser() for item in body.get("files") or []]
    if not files:
        raise ApiError(HTTPStatus.BAD_REQUEST, "Pick at least one recording.")
    for file in files:
        if not file.is_file():
            raise ApiError(HTTPStatus.BAD_REQUEST, f"Recording not found: {file}")
    speakers = body.get("speakers")
    if speakers is not None and (not isinstance(speakers, int) or isinstance(speakers, bool) or speakers < 1):
        raise ApiError(HTTPStatus.BAD_REQUEST, "Number of people must be 1 or more.")
    interview_date = (body.get("date") or "").strip() or None
    if interview_date:
        try:
            date.fromisoformat(interview_date)
        except ValueError as exc:
            raise ApiError(HTTPStatus.BAD_REQUEST, "Date must look like 2026-12-20.") from exc
    title = (body.get("title") or "").strip()
    groups = [files] if body.get("one_conversation") or len(files) == 1 else [[file] for file in files]
    created = []
    for group in groups:
        group_title = title if (title and len(groups) == 1) else (
            f"{title} ({group[0].stem})" if title else group[0].stem)
        session_id = unique_session_id(group_title)
        if not SESSION_ID_PATTERN.match(session_id):
            session_id = unique_session_id("interview")
        write_new_session(session_id, group_title, [str(file.resolve()) for file in group],
                          interview_date=interview_date, speakers=speakers)
        created.append(session_id)
    return created


def load_transcript(session_id: str) -> dict[str, Any]:
    path = paths.transcript_json_path(session_id)
    if not path.exists():
        raise ApiError(HTTPStatus.NOT_FOUND, "This interview has no transcript yet.")
    return read_json(path)


def save_transcript(session_id: str, transcript: dict[str, Any]) -> None:
    write_json(paths.transcript_json_path(session_id), transcript)
    paths.transcript_md_path(session_id).write_text(render_markdown(transcript), encoding="utf-8")


# -- HTTP --------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    server: "ChronicleServer"
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # keep transcript paths out of the console
        return

    # routing
    def do_GET(self) -> None:
        self._dispatch("GET")

    def do_POST(self) -> None:
        self._dispatch("POST")

    def _dispatch(self, method: str) -> None:
        try:
            self._check_host()
            url = urlparse(self.path)
            query = parse_qs(url.query)
            if method == "GET" and url.path in ("/", "/index.html"):
                return self._send_static("index.html", "text/html; charset=utf-8")
            if method == "GET" and url.path.startswith("/media/"):
                self._check_token(query.get("token", [None])[0])
                return self._send_media(url.path)
            if not url.path.startswith("/api/"):
                raise ApiError(HTTPStatus.NOT_FOUND, "Not found.")
            self._check_token(self.headers.get("X-Chronicle-Token"))
            body = self._read_json() if method == "POST" else {}
            self._send_json(self._api(method, url.path, query, body))
        except ApiError as exc:
            self._send_json({"error": str(exc)}, exc.status)
        except ChronicleError as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _api(self, method: str, path: str, query: dict, body: dict) -> Any:
        jobs = self.server.jobs
        parts = [part for part in path.split("/") if part][1:]  # drop "api"
        if method == "GET" and parts == ["status"]:
            missing = models.missing_models(paths.models_root())
            job = jobs.models_job()
            return {"models_ready": not missing, "models_dir": str(paths.models_root()),
                    "download_mb": sum(spec.size_mb for spec in missing),
                    "models_job": job.public() if job else None,
                    "data_dir": str(paths.data_root())}
        if method == "POST" and parts == ["models", "download"]:
            return jobs.download_models().public()
        if method == "GET" and parts == ["browse"]:
            return browse(query.get("path", [None])[0])
        if method == "GET" and parts == ["sessions"]:
            return list_sessions(jobs)
        if method == "POST" and parts == ["sessions"]:
            created = create_sessions(body)
            if body.get("transcribe", True) and not models.missing_models(paths.models_root()):
                for session_id in created:
                    jobs.transcribe(session_id)
            return {"created": created}
        if len(parts) >= 2 and parts[0] == "sessions":
            session_id = parts[1]
            if not SESSION_ID_PATTERN.match(session_id) or not paths.session_manifest_path(session_id).exists():
                raise ApiError(HTTPStatus.NOT_FOUND, "Interview not found.")
            rest = parts[2:]
            if method == "GET" and rest == []:
                summary = session_summary(session_id, jobs)
                if summary["status"] == "done":
                    summary["transcript"] = load_transcript(session_id)
                return summary
            if method == "POST" and rest == ["transcribe"]:
                if models.missing_models(paths.models_root()):
                    raise ApiError(HTTPStatus.CONFLICT, "Download the speech models first.")
                return jobs.transcribe(session_id, body.get("speakers")).public()
            if method == "POST" and rest == ["speakers"]:
                transcript = load_transcript(session_id)
                names = {label: name for label, name in (body.get("names") or {}).items() if str(name).strip()}
                try:
                    relabel(transcript, names)
                except (KeyError, ValueError) as exc:
                    raise ApiError(HTTPStatus.BAD_REQUEST, f"Unknown speaker: {exc}") from exc
                if body.get("add"):
                    add_speaker(transcript, str(body["add"]))
                save_transcript(session_id, transcript)
                return transcript
            if method == "POST" and len(rest) == 3 and rest[0] == "segments" and rest[2] == "speaker":
                transcript = load_transcript(session_id)
                try:
                    reassign(transcript, rest[1], str(body.get("label", "")))
                except KeyError as exc:
                    raise ApiError(HTTPStatus.BAD_REQUEST, f"Unknown passage or speaker: {exc}") from exc
                save_transcript(session_id, transcript)
                return transcript
        raise ApiError(HTTPStatus.NOT_FOUND, "Not found.")

    # checks
    def _check_host(self) -> None:
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]")
        if host not in LOCAL_HOSTS:
            raise ApiError(HTTPStatus.FORBIDDEN, "Chronicle only answers on this computer.")

    def _check_token(self, token: Optional[str]) -> None:
        if not token or not secrets.compare_digest(token, self.server.token):
            raise ApiError(HTTPStatus.FORBIDDEN, "Open Chronicle from the link it printed when it started.")

    # I/O
    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        if length > 1_000_000:
            raise ApiError(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "Request too large.")
        raw = self.rfile.read(length) if length else b"{}"
        try:
            data = json.loads(raw or b"{}")
        except json.JSONDecodeError as exc:
            raise ApiError(HTTPStatus.BAD_REQUEST, "Bad request.") from exc
        if not isinstance(data, dict):
            raise ApiError(HTTPStatus.BAD_REQUEST, "Bad request.")
        return data

    def _send_json(self, payload: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _send_static(self, name: str, content_type: str) -> None:
        data = resources.files("chronicle.ui").joinpath("static", name).read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; "
                         "media-src 'self'; connect-src 'self'")
        self.end_headers()
        self.wfile.write(data)

    def _send_media(self, path: str) -> None:
        match = re.fullmatch(r"/media/([^/]+)/(\d+)", path)
        if not match or not SESSION_ID_PATTERN.match(match.group(1)):
            raise ApiError(HTTPStatus.NOT_FOUND, "Not found.")
        report = validate_session(match.group(1))
        if report.manifest is None:
            raise ApiError(HTTPStatus.NOT_FOUND, "Not found.")
        audio_paths = report.manifest.audio_paths()
        index = int(match.group(2))
        if index >= len(audio_paths) or not audio_paths[index].is_file():
            raise ApiError(HTTPStatus.NOT_FOUND, "Recording not found.")
        file = audio_paths[index]
        size = file.stat().st_size
        start, end = 0, size - 1
        range_header = self.headers.get("Range")
        status = HTTPStatus.OK
        if range_header:
            found = re.fullmatch(r"bytes=(\d*)-(\d*)", range_header.strip())
            if found and (found.group(1) or found.group(2)):
                if found.group(1):
                    start = int(found.group(1))
                    end = min(int(found.group(2)), size - 1) if found.group(2) else size - 1
                else:
                    start = max(0, size - int(found.group(2)))
                if start > end or start >= size:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                status = HTTPStatus.PARTIAL_CONTENT
        length = end - start + 1
        self.send_response(status)
        self.send_header("Content-Type", mimetypes.guess_type(file.name)[0] or "application/octet-stream")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        if status == HTTPStatus.PARTIAL_CONTENT:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        with file.open("rb") as handle:
            handle.seek(start)
            remaining = length
            while remaining > 0:
                chunk = handle.read(min(1 << 16, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)


class ChronicleServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, port: int, jobs: Optional[JobManager] = None, token: Optional[str] = None) -> None:
        super().__init__(("127.0.0.1", port), Handler)
        self.token = token or secrets.token_urlsafe(24)
        self.jobs = jobs or JobManager()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}/?token={self.token}"


def _free_port(preferred: int) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        try:
            probe.bind(("127.0.0.1", preferred))
            return preferred
        except OSError:
            probe.bind(("127.0.0.1", 0))
            return probe.getsockname()[1]


def run_ui(port: int = DEFAULT_PORT, open_browser: bool = True, announce=print) -> None:
    server = ChronicleServer(_free_port(port))
    announce(f"Chronicle is open at {server.url}")
    announce("Keep this window open while you use Chronicle. Press Ctrl+C to quit.")
    if open_browser:
        webbrowser.open(server.url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        announce("Chronicle closed.")
    finally:
        server.server_close()
