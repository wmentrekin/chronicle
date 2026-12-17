# Architecture

Chronicle turns family interview recordings into transcripts with the right person on each
line, and (in a later phase) topic summaries that cite back to exact passages.

## Principles

- **Local and private.** Everything runs on the user's computer. No accounts, tokens or cloud
  services; the only network use is the one-time model download from GitHub.
- **Files are the contract.** Steps talk to each other only through files on disk
  (`inputs/` -> `outputs/`). Nothing is passed in memory between commands.
- **Deterministic.** Same audio, settings and model versions give the same transcript.
- **Citable.** Every transcript passage has a stable id and time range in its source file.

## Phases

1. **Transcription with speaker labels** (this release): `chronicle transcribe`.
2. **Topic summaries with citations** (next): read `transcript.json`, group passages by topic,
   cite them as `<session_id>#S0042`.

## Transcription pipeline

```text
audio files ──ffmpeg──> 16 kHz mono, laid end to end on one session timeline
   │
   ├─ pyannote segmentation 3.0 ─┐
   ├─ TitaNet small embeddings ──┴─> who spoke when (sherpa-onnx speaker diarization,
   │                                  clustered to the known speaker count)
   ├─ merge same-speaker pieces < 1 s apart; split turns at file boundaries
   ├─ split turns longer than 60 s at the quietest moment
   └─ NVIDIA Parakeet TDT 0.6B v2 (int8) on each piece ─> text
                                                        │
                    outputs/<session_id>/transcript/transcript.json + transcript.md
```

All three models run through [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) on the CPU.
See `docs/tool-choice.md` for how this setup was chosen.

## Code layout

```text
src/chronicle/
  cli.py                  Typer commands: init, new, validate, transcribe, speakers, ui
  paths.py                inputs/, outputs/, models/ locations (CHRONICLE_HOME, CHRONICLE_MODELS_DIR)
  session.py              session.yaml parsing and validation
  audio.py                ffmpeg decoding (system ffmpeg or the bundled imageio-ffmpeg)
  models.py               model list, pinned checksums, download and safe extraction
  ui/
    server.py             local web app: stdlib HTTP server on 127.0.0.1 with a launch token
    jobs.py               one background worker for transcriptions and the model download
    static/index.html     the page (plain HTML, CSS and JavaScript, no build step)
  transcribe/
    segmenting.py         pure turn merging, labelling, splitting and file mapping (no models)
    engines.py            sherpa-onnx diarizer and recognizer behind two small interfaces
    pipeline.py           one session end to end; writes the artifacts
    artifacts.py          transcript.json shape, Markdown rendering, speaker renaming
tests/                    run without models; tests/test_with_models.py runs only when models exist
```
