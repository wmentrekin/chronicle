"""The three free speech models Chronicle uses, and how to download them.

All come from the sherpa-onnx GitHub releases: no account, token or login.
Downloads are checked against pinned SHA-256 hashes before they are used.

- pyannote segmentation 3.0: finds where each voice is speaking (MIT)
- NVIDIA TitaNet small: tells voices apart (CC-BY-4.0)
- NVIDIA Parakeet TDT 0.6B v2, int8: English speech to text (CC-BY-4.0)
"""

from __future__ import annotations

import hashlib
import shutil
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from .exceptions import ModelsMissingError, StageExecutionError


RELEASES = "https://github.com/k2-fsa/sherpa-onnx/releases/download"


@dataclass(frozen=True)
class ModelSpec:
    key: str
    description: str
    url: str
    sha256: str
    size_mb: int
    license: str
    files: tuple[str, ...]  # paths relative to the models folder that must exist after setup

    @property
    def filename(self) -> str:
        return self.url.rsplit("/", 1)[-1]

    @property
    def is_archive(self) -> bool:
        return self.filename.endswith(".tar.bz2")


SEGMENTATION = ModelSpec(
    key="segmentation",
    description="pyannote segmentation 3.0 (where each voice speaks)",
    url=f"{RELEASES}/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2",
    sha256="24615ee884c897d9d2ba09bb4d30da6bb1b15e685065962db5b02e76e4996488",
    size_mb=7,
    license="MIT",
    files=("sherpa-onnx-pyannote-segmentation-3-0/model.onnx",),
)
EMBEDDING = ModelSpec(
    key="embedding",
    description="NVIDIA TitaNet small (tells voices apart)",
    url=f"{RELEASES}/speaker-recongition-models/nemo_en_titanet_small.onnx",
    sha256="ad4a1802485d8b34c722d2a9d04249662f2ece5d28a7a039063ca22f515a789e",
    size_mb=40,
    license="CC-BY-4.0",
    files=("nemo_en_titanet_small.onnx",),
)
ASR = ModelSpec(
    key="asr",
    description="NVIDIA Parakeet TDT 0.6B v2, int8 (English speech to text)",
    url=f"{RELEASES}/asr-models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8.tar.bz2",
    sha256="6fc4426b54aa549a0019b8a75b8dea59164e71790a37ac56a045ad57f915f714",
    size_mb=482,
    license="CC-BY-4.0",
    files=tuple(
        f"sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/{name}"
        for name in ("encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt")
    ),
)
ALL_MODELS: tuple[ModelSpec, ...] = (SEGMENTATION, EMBEDDING, ASR)


def missing_models(models_dir: Path) -> list[ModelSpec]:
    return [spec for spec in ALL_MODELS if not all((models_dir / name).exists() for name in spec.files)]


def require_models(models_dir: Path) -> None:
    missing = missing_models(models_dir)
    if missing:
        names = ", ".join(spec.key for spec in missing)
        raise ModelsMissingError(
            f"Speech models missing in {models_dir} ({names}). Run `chronicle init` to download them (about 530 MB)."
        )


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_extract(archive: Path, destination: Path) -> None:
    destination = destination.resolve()
    with tarfile.open(archive, "r:bz2") as tar:
        for member in tar.getmembers():
            target = (destination / member.name).resolve()
            if not (member.isfile() or member.isdir()) or not target.is_relative_to(destination):
                raise StageExecutionError(f"Refusing unexpected entry {member.name!r} in {archive.name}.")
        if hasattr(tarfile, "data_filter"):  # Python 3.12+ and recent 3.10/3.11 patch releases
            tar.extractall(destination, filter="data")
        else:  # members were checked above
            tar.extractall(destination)


ProgressCallback = Callable[[ModelSpec, int, Optional[int]], None]


def _download(spec: ModelSpec, target: Path, progress: Optional[ProgressCallback]) -> None:
    partial = target.with_name(target.name + ".part")
    request = urllib.request.Request(spec.url, headers={"User-Agent": "chronicle-model-setup"})
    with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as handle:
        total = int(response.headers.get("Content-Length") or 0) or None
        done = 0
        while chunk := response.read(1 << 20):
            handle.write(chunk)
            done += len(chunk)
            if progress:
                progress(spec, done, total)
    actual = sha256_of(partial)
    if actual != spec.sha256:
        partial.unlink(missing_ok=True)
        raise StageExecutionError(
            f"Download of {spec.filename} did not match its expected checksum; nothing was installed. Try again."
        )
    partial.replace(target)


def fetch_models(
    models_dir: Path,
    *,
    force: bool = False,
    progress: Optional[ProgressCallback] = None,
    downloader: Callable[[ModelSpec, Path, Optional[ProgressCallback]], None] = _download,
) -> list[ModelSpec]:
    """Download whatever is missing. Returns the models that were installed this time."""
    models_dir.mkdir(parents=True, exist_ok=True)
    todo = list(ALL_MODELS) if force else missing_models(models_dir)
    for spec in todo:
        target = models_dir / spec.filename
        downloader(spec, target, progress)
        if spec.is_archive:
            folder = models_dir / spec.files[0].split("/", 1)[0]
            if folder.exists():
                shutil.rmtree(folder)
            _safe_extract(target, models_dir)
            target.unlink()
        if not all((models_dir / name).exists() for name in spec.files):
            raise StageExecutionError(f"{spec.filename} did not contain the expected model files.")
    return todo
