# Chronicle

Chronicle turns recorded family interviews into transcripts with the right person on every
line. It runs entirely on your own computer: free, offline after setup, no account or API key,
and your recordings never leave the machine.

Each passage gets a stable id and timestamp (`grandma-2026-12-20#S0042`), so the next phase,
topic summaries, can cite back to the exact words.

```markdown
**Grandma** [00:12:04] `S0142`
We moved to Memphis the summer I turned nine.
```

## Quick start

1. Install [uv](https://docs.astral.sh/uv/) once and download this repository (steps for each
   system are in [docs/setup.md](docs/setup.md)).
2. Double-click **`Chronicle.command`** on a Mac or **`Chronicle.bat`** on Windows. (Or run
   `uv run chronicle ui`.) Chronicle opens in your browser.
3. The first time, press **Download models** (about 530 MB, once).
4. Press **New interview**, browse to a recording or a folder of recordings, say how many people
   are talking, and press **Transcribe**.
5. When it finishes, press ▶ next to each voice to hear it and type who it is. Click any time in
   the transcript to listen from there, or move a passage to someone else.

The page runs only on your computer. Recordings are read where they are, not copied or uploaded.

### From the command line

```bash
./bin/bootstrap                                    # install + download models (about 530 MB)

uv run chronicle new grandma-2026-12-20 --audio ~/Downloads/grandma.m4a --participants "Grandma,Wyatt"
uv run chronicle transcribe grandma-2026-12-20
uv run chronicle speakers grandma-2026-12-20 --rename "Speaker 1=Wyatt" --rename "Speaker 2=Grandma"
```

The transcript lands in `outputs/grandma-2026-12-20/transcript/` as `transcript.md` (to read)
and `transcript.json` (for later steps). A one-hour interview takes about 8 minutes on a 4-core
laptop CPU. See [examples/sample-output/](examples/sample-output/) for a real result.

## How it works

[sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) runs three free models on the CPU:
pyannote segmentation and NVIDIA TitaNet work out who spoke when, and NVIDIA Parakeet
transcribes each turn. On a 41-minute, 8-person test recording it put 97% of words on the right
speaker when told how many people were talking. Details in [docs/tool-choice.md](docs/tool-choice.md).

## Docs

- [docs/setup.md](docs/setup.md): install on macOS, Windows or Linux, and recording tips
- [docs/app.md](docs/app.md): the browser app, and how it keeps your files private
- [docs/cli.md](docs/cli.md): every command and option
- [docs/artifacts.md](docs/artifacts.md): `session.yaml` and `transcript.json` fields
- [docs/architecture.md](docs/architecture.md): pipeline and code layout

## Privacy

`inputs/`, `outputs/` and `models/` are gitignored. Keep them elsewhere with `CHRONICLE_HOME`.
Only public-safe scaffolding lives in `examples/`.

## Development

```bash
uv sync
uv run pytest            # runs without the models
CHRONICLE_MODELS_DIR=models CHRONICLE_TEST_AUDIO=some_two_person_clip.wav uv run pytest -m models
```

## License

MIT for Chronicle's code. Models: pyannote segmentation 3.0 (MIT), NVIDIA TitaNet small and
Parakeet TDT 0.6B v2 (CC-BY-4.0).
