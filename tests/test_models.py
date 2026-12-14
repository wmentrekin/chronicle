import io
import tarfile

import pytest

from chronicle import models
from chronicle.exceptions import ModelsMissingError, StageExecutionError


def fake_downloader(spec, target, progress):
    """Write a tiny stand-in for each model with the files Chronicle expects."""
    if spec.is_archive:
        with tarfile.open(target, "w:bz2") as tar:
            for name in spec.files:
                data = b"fake"
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
    else:
        target.write_bytes(b"fake")


def test_fetch_installs_everything_then_is_a_no_op(tmp_path):
    assert len(models.missing_models(tmp_path)) == 3
    with pytest.raises(ModelsMissingError):
        models.require_models(tmp_path)
    installed = models.fetch_models(tmp_path, downloader=fake_downloader)
    assert [spec.key for spec in installed] == ["segmentation", "embedding", "asr"]
    assert models.missing_models(tmp_path) == []
    assert not list(tmp_path.glob("*.tar.bz2"))
    models.require_models(tmp_path)
    assert models.fetch_models(tmp_path, downloader=fake_downloader) == []


def test_archive_with_path_traversal_is_refused(tmp_path):
    def evil(spec, target, progress):
        with tarfile.open(target, "w:bz2") as tar:
            info = tarfile.TarInfo("../escape.txt")
            info.size = 1
            tar.addfile(info, io.BytesIO(b"x"))

    with pytest.raises(StageExecutionError, match="Refusing"):
        models.fetch_models(tmp_path / "m", downloader=evil)
    assert not (tmp_path / "escape.txt").exists()


def test_checksum_mismatch_installs_nothing(tmp_path, monkeypatch):
    class FakeResponse(io.BytesIO):
        headers = {"Content-Length": "4"}

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(models.urllib.request, "urlopen", lambda *a, **k: FakeResponse(b"nope"))
    target = tmp_path / models.EMBEDDING.filename
    with pytest.raises(StageExecutionError, match="checksum"):
        models._download(models.EMBEDDING, target, None)
    assert not target.exists()
    assert not list(tmp_path.iterdir())


def test_model_urls_are_pinned_to_sherpa_onnx_releases():
    for spec in models.ALL_MODELS:
        assert spec.url.startswith("https://github.com/k2-fsa/sherpa-onnx/releases/download/")
        assert len(spec.sha256) == 64
