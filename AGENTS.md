# AGENTS.md

## Shared Workflow Framework

This repo imports a shared agent workflow at `.agents/` (git subtree). Read `.agents/AGENTS.md`
before starting substantial work; invoke it with `/work`.

---

## Purpose

**Chronicle** turns recorded family interviews into private, local transcripts with correct
speaker labels, and (next phase) topic summaries that cite back to exact transcript passages.

The system is:

* CLI-driven (`chronicle`)
* file-system based (not database-first)
* privacy-sensitive: everything runs locally; the only network use is the one-time model
  download from the sherpa-onnx GitHub releases

Agents must preserve these properties.

---

## Phases

1. **Transcription with speaker labels** (implemented): `chronicle transcribe`, using
   sherpa-onnx speaker diarization (pyannote segmentation 3.0 + TitaNet small) and NVIDIA
   Parakeet TDT 0.6B v2 int8, all on CPU. See `docs/tool-choice.md` for why.
2. **Topic summaries with citations** (not started): reads `transcript.json` only, cites
   passages as `<session_id>#<segment id>`.

---

## Filesystem Contract

```
inputs/                       source of truth, written by the user, never modified by Chronicle
  global/participants.yaml    optional
  sessions/<session_id>/
    session.yaml
    audio/
    context.md                optional
outputs/<session_id>/         derived, rebuildable
  transcript/transcript.json  machine source of truth (schema_version 1)
  transcript/transcript.md    human view
  runs/                       one JSON record per run
models/                       downloaded models
```

`inputs/`, `outputs/` and `models/` are gitignored. `CHRONICLE_HOME` relocates all three;
`CHRONICLE_MODELS_DIR` relocates models only. Field definitions live in `docs/artifacts.md`.

---

## Key Rules

1. **Phase isolation.** A phase reads only `inputs/` and earlier phases' output files, writes
   only its own folder under `outputs/<session_id>/`, and never edits earlier outputs (the one
   exception is `chronicle speakers --rename`, which only changes display names).
2. **Deterministic outputs.** No wall-clock times or randomness inside `transcript.json`; run
   details go in `runs/`.
3. **Stable citations.** Segment ids (`S0001`...) are gap-free and time-ordered. Do not change
   the id format or the meaning of `start`/`end`/`source_*` without bumping `schema_version`.
4. **Local-first.** No new network calls, hosted APIs or telemetry without explicit approval.
   Model downloads must stay pinned by SHA-256.
5. **Tests without models.** Logic that does not need a model belongs in pure modules
   (`transcribe/segmenting.py`, `artifacts.py`) and is unit-tested. Model-backed checks go in
   `tests/test_with_models.py`, which skips when models are absent.

---

## CLI

```bash
chronicle init
chronicle new <session_id> --audio FILE [--participants "A,B"]
chronicle validate <session_id>
chronicle transcribe <session_id> [--speakers N] [--names "A,B"]
chronicle speakers <session_id> [--rename "Speaker 1=Name"]
```

Keep the CLI stable; document any change in `docs/cli.md`.

---

## Dependencies

Defined in `pyproject.toml`, locked in `uv.lock`. Python 3.10 to 3.13. Base install is
sherpa-onnx, numpy, PyYAML, rich, typer and imageio-ffmpeg (bundled ffmpeg for Windows/macOS).
No PyTorch. Keep the base install light and cross-platform (macOS, Windows, Linux).

---

## Testing

```bash
uv run pytest                     # no models needed
CHRONICLE_MODELS_DIR=models CHRONICLE_TEST_AUDIO=clip.wav uv run pytest -m models
```

Prefer the cheapest check first: unit tests, then CLI runs on a short clip. Avoid reprocessing
long audio unless the change needs it.

---

## Data and Privacy

This repo handles personal family history.

* Never commit anything under `inputs/`, `outputs/` or `models/`, or any real interview audio.
* Do not log transcript text or send it anywhere.
* Use `examples/` only for public-safe scaffolding and public-domain or permissively licensed samples.

---

## Docs

Update when changing file formats, CLI commands, model choices or setup:
`README.md`, `docs/setup.md`, `docs/cli.md`, `docs/artifacts.md`, `docs/architecture.md`.

---

## Escalate Instead of Guessing

* changes to the transcript schema or citation format
* model changes that affect accuracy, speed, licence or download size
* anything with privacy implications

---

## Definition of Done

* CLI command works and outputs land in the right place
* file contracts preserved (or `schema_version` bumped and docs updated)
* `uv run pytest` passes
* docs updated
