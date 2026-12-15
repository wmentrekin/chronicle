"""The local app's server: security checks, file picking, creating interviews, naming speakers, audio."""

import http.client
import json
import threading
import time

import pytest
import yaml

from chronicle import models, paths
from chronicle.transcribe import transcribe_session
from chronicle.transcribe.artifacts import add_speaker, reassign
from chronicle.ui.jobs import JobManager
from chronicle.ui.server import ChronicleServer, browse, slugify

from conftest import write_wav
from test_pipeline import FakeDiarizer, FakeRecognizer

PIECES = [(0.5, 3.0, 4), (3.5, 6.0, 9), (6.5, 9.5, 4)]


def fake_transcribe(manifest, options, progress=None, on_stage=None):
    return transcribe_session(manifest, options, diarizer=FakeDiarizer(PIECES), recognizer=FakeRecognizer(),
                              progress=progress, on_stage=on_stage)


def install_fake_models():
    for spec in models.ALL_MODELS:
        for rel in spec.files:
            target = paths.models_root() / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"x")


class Client:
    def __init__(self, server):
        self.port = server.server_address[1]
        self.token = server.token

    def request(self, method, path, body=None, token=True, headers=None, host=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        all_headers = {"Host": host or f"127.0.0.1:{self.port}"}
        if token:
            all_headers["X-Chronicle-Token"] = self.token
        if body is not None:
            all_headers["Content-Type"] = "application/json"
        all_headers.update(headers or {})
        conn.request(method, path, body=json.dumps(body) if body is not None else None, headers=all_headers)
        response = conn.getresponse()
        data = response.read()
        conn.close()
        return response, data

    def json(self, method, path, body=None, expect=200):
        response, data = self.request(method, path, body)
        assert response.status == expect, data
        return json.loads(data)

    def wait_done(self, session_id, timeout=30):
        deadline = time.time() + timeout
        while time.time() < deadline:
            detail = self.json("GET", f"/api/sessions/{session_id}")
            if detail["status"] in ("done", "error"):
                return detail
            time.sleep(0.1)
        raise AssertionError("transcription did not finish")


@pytest.fixture
def client(home):
    server = ChronicleServer(0, jobs=JobManager(transcribe=fake_transcribe))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield Client(server)
    server.shutdown()
    server.server_close()


@pytest.fixture
def recordings(tmp_path):
    folder = tmp_path / "Recordings" / "Grandma"
    write_wav(folder / "Grandma Rose part 1.wav", 12)
    write_wav(folder / "Grandma Rose part 2.wav", 12)
    (folder / "notes.txt").write_text("not audio")
    (folder / "Old tapes").mkdir()
    return folder


def test_page_loads_without_token_but_api_needs_it(client):
    response, data = client.request("GET", "/", token=False)
    assert response.status == 200 and b"<title>Chronicle</title>" in data
    response, _ = client.request("GET", "/api/status", token=False)
    assert response.status == 403
    response, _ = client.request("GET", "/api/status", headers={"X-Chronicle-Token": "wrong"})
    assert response.status == 403


def test_other_hosts_are_refused(client):
    response, _ = client.request("GET", "/api/status", host="evil.example:80")
    assert response.status == 403
    response, _ = client.request("GET", "/", host="evil.example")
    assert response.status == 403


def test_status_reports_missing_models(client):
    status = client.json("GET", "/api/status")
    assert status["models_ready"] is False and status["download_mb"] > 100


def test_browse_lists_folders_and_audio_only(client, recordings):
    listing = client.json("GET", "/api/browse?path=" + str(recordings).replace(" ", "%20"))
    names = [(e["name"], e["kind"]) for e in listing["entries"]]
    assert names == [("Old tapes", "folder"), ("Grandma Rose part 1.wav", "audio"), ("Grandma Rose part 2.wav", "audio")]
    assert listing["parent"] == str(recordings.parent)
    assert browse(str(recordings / "Grandma Rose part 1.wav"))["path"] == str(recordings)


def test_one_conversation_end_to_end(client, recordings, home):
    install_fake_models()
    files = sorted(str(p) for p in recordings.glob("*.wav"))
    created = client.json("POST", "/api/sessions", {"files": files, "title": "Grandma Rose", "date": "2026-12-20",
                                                    "speakers": 2, "one_conversation": True})["created"]
    assert created == ["grandma-rose"]
    manifest = yaml.safe_load((home / "inputs" / "sessions" / "grandma-rose" / "session.yaml").read_text())
    assert manifest["speakers"] == 2 and manifest["audio_files"] == files  # recordings stay where they are
    assert not list((home / "inputs" / "sessions" / "grandma-rose").glob("*.wav"))

    detail = client.wait_done("grandma-rose")
    assert detail["status"] == "done", detail
    transcript = detail["transcript"]
    assert [s["label"] for s in transcript["speakers"]] == ["Speaker 1", "Speaker 2"]

    # name the voices
    named = client.json("POST", "/api/sessions/grandma-rose/speakers", {"names": {"Speaker 1": "Grandma Rose", "Speaker 2": ""}})
    assert [s["name"] for s in named["speakers"]] == ["Grandma Rose", "Speaker 2"]
    assert "**Grandma Rose**" in paths.transcript_md_path("grandma-rose").read_text()

    # add a speaker and move a passage to them
    added = client.json("POST", "/api/sessions/grandma-rose/speakers", {"names": {}, "add": "Aunt May"})
    assert added["speakers"][-1] == {"label": "Speaker 3", "name": "Aunt May", "segments": 0, "talk_sec": 0.0}
    moved = client.json("POST", "/api/sessions/grandma-rose/segments/S0001/speaker", {"label": "Speaker 3"})
    assert moved["segments"][0]["speaker"] == "Aunt May"
    assert next(s for s in moved["speakers"] if s["label"] == "Speaker 3")["segments"] == 1

    listing = client.json("GET", "/api/sessions")
    assert listing[0]["id"] == "grandma-rose" and listing[0]["status"] == "done"
    assert "Aunt May" in listing[0]["speaker_names"]


def test_each_file_becomes_its_own_interview(client, recordings):
    files = sorted(str(p) for p in recordings.glob("*.wav"))
    created = client.json("POST", "/api/sessions", {"files": files, "speakers": None})["created"]
    assert created == ["grandma-rose-part-1", "grandma-rose-part-2"]
    # models are missing, so nothing was queued
    assert all(s["status"] == "new" for s in client.json("GET", "/api/sessions"))
    response, data = client.request("POST", "/api/sessions/grandma-rose-part-1/transcribe", {})
    assert response.status == 409 and b"models" in data
    again = client.json("POST", "/api/sessions", {"files": files[:1]})["created"]
    assert again == ["grandma-rose-part-1-2"]


def test_bad_requests(client, recordings):
    response, data = client.request("POST", "/api/sessions", {"files": []})
    assert response.status == 400
    response, _ = client.request("POST", "/api/sessions", {"files": [str(recordings / "missing.wav")]})
    assert response.status == 400
    response, _ = client.request("POST", "/api/sessions", {"files": [str(next(recordings.glob("*.wav")))], "date": "soon"})
    assert response.status == 400
    response, _ = client.request("GET", "/api/sessions/..%2Fetc")
    assert response.status == 404


def test_media_supports_ranges(client, recordings):
    file = sorted(recordings.glob("*.wav"))[0]
    client.json("POST", "/api/sessions", {"files": [str(file)], "title": "Clip"})
    size = file.stat().st_size
    response, data = client.request("GET", f"/media/clip/0?token={client.token}", token=False)
    assert response.status == 200 and len(data) == size and response.getheader("Content-Type") == "audio/wav"
    response, data = client.request("GET", f"/media/clip/0?token={client.token}", token=False, headers={"Range": "bytes=10-19"})
    assert response.status == 206 and data == file.read_bytes()[10:20]
    assert response.getheader("Content-Range") == f"bytes 10-19/{size}"
    response, _ = client.request("GET", "/media/clip/0", token=False)
    assert response.status == 403
    response, _ = client.request("GET", f"/media/clip/5?token={client.token}", token=False)
    assert response.status == 404


def test_slugify():
    assert slugify("Grandma Rose — part 1!") == "grandma-rose-part-1"
    assert slugify("???") == "interview"


def test_reassign_and_add_speaker_helpers():
    transcript = {
        "speakers": [{"label": "Speaker 1", "name": "Ann", "segments": 2, "talk_sec": 3.0}],
        "segments": [
            {"id": "S0001", "speaker_label": "Speaker 1", "speaker": "Ann", "start": 0.0, "end": 1.0},
            {"id": "S0002", "speaker_label": "Speaker 1", "speaker": "Ann", "start": 1.0, "end": 3.0},
        ],
    }
    label = add_speaker(transcript, "Bo")
    assert label == "Speaker 2"
    reassign(transcript, "S0002", "Speaker 2")
    assert transcript["segments"][1]["speaker"] == "Bo"
    assert [(s["segments"], s["talk_sec"]) for s in transcript["speakers"]] == [(1, 1.0), (1, 2.0)]
    with pytest.raises(KeyError):
        reassign(transcript, "S0009", "Speaker 1")
    with pytest.raises(KeyError):
        reassign(transcript, "S0001", "Speaker 7")
