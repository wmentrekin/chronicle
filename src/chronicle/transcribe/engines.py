"""sherpa-onnx wrappers for speaker diarization and Parakeet speech recognition.

The pipeline only needs two small interfaces (``Diarizer`` and ``Recognizer``), so tests
can swap in fakes and the models never have to be present for unit tests.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Protocol

import numpy as np

from .. import models
from ..audio import SAMPLE_RATE


class Diarizer(Protocol):
    def diarize(self, audio: np.ndarray) -> list[tuple[float, float, int]]:
        """Return (start, end, anonymous speaker id) pieces in seconds."""


class Recognizer(Protocol):
    def transcribe(self, samples: np.ndarray) -> str:
        """Return the text spoken in ``samples`` (16 kHz mono float32)."""


class SherpaDiarizer:
    def __init__(
        self,
        models_dir: Path,
        *,
        num_speakers: Optional[int],
        threshold: float = 0.7,
        threads: int = 2,
    ) -> None:
        import sherpa_onnx as so

        config = so.OfflineSpeakerDiarizationConfig(
            segmentation=so.OfflineSpeakerSegmentationModelConfig(
                pyannote=so.OfflineSpeakerSegmentationPyannoteModelConfig(
                    model=str(models_dir / models.SEGMENTATION.files[0])
                ),
                num_threads=threads,
            ),
            embedding=so.SpeakerEmbeddingExtractorConfig(
                model=str(models_dir / models.EMBEDDING.files[0]), num_threads=threads
            ),
            clustering=so.FastClusteringConfig(num_clusters=num_speakers or -1, threshold=threshold),
            min_duration_on=0.3,
            min_duration_off=0.5,
        )
        if not config.validate():
            models.require_models(models_dir)
            raise RuntimeError("sherpa-onnx rejected the diarization settings.")
        self._engine = so.OfflineSpeakerDiarization(config)

    def diarize(self, audio: np.ndarray) -> list[tuple[float, float, int]]:
        result = self._engine.process(audio).sort_by_start_time()
        return [(float(s.start), float(s.end), int(s.speaker)) for s in result]


class SherpaRecognizer:
    def __init__(self, models_dir: Path, *, threads: int = 2) -> None:
        import sherpa_onnx as so

        encoder, decoder, joiner, tokens = (str(models_dir / name) for name in models.ASR.files)
        self._engine = so.OfflineRecognizer.from_transducer(
            encoder, decoder, joiner, tokens, num_threads=threads, model_type="nemo_transducer"
        )

    def transcribe(self, samples: np.ndarray) -> str:
        stream = self._engine.create_stream()
        stream.accept_waveform(SAMPLE_RATE, samples)
        self._engine.decode_stream(stream)
        return stream.result.text.strip()
