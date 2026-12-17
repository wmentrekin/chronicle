# CLI

Every command works on one session (one interview) under `inputs/sessions/<session_id>/`.
Run them with `uv run chronicle ...` from the repository, or plain `chronicle ...` inside the
activated environment.

| Command | What it does |
|---|---|
| `chronicle init` | Download the three speech models into `models/` (once, about 530 MB). Checks each download against a pinned SHA-256. `--force` downloads again. |
| `chronicle new <session_id> --audio FILE [--audio FILE2] [--participants "A,B"] [--title T] [--date YYYY-MM-DD] [--move]` | Create the session folder, copy (or `--move`) the audio into it and write a starter `session.yaml`. |
| `chronicle validate <session_id> [--json]` | Check `session.yaml` and that the audio files exist. Errors stop transcription; warnings do not. |
| `chronicle transcribe <session_id>` | Find who spoke when and transcribe each turn. Writes `outputs/<session_id>/transcript/transcript.json` and `.md`, plus a run record in `outputs/<session_id>/runs/`. |
| `chronicle speakers <session_id>` | List the speakers found, with talk time and their first words, to tell who is who. |
| `chronicle speakers <session_id> --rename "Speaker 1=Grandma" [--rename ...]` | Rename speakers in the transcript without transcribing again. A current name also works as the key. |
| `chronicle ui [--port 8765] [--no-browser]` | Open the browser app (see [app.md](app.md)). It runs only on this computer. |
| `chronicle version` | Print the version. |

## `transcribe` options

| Option | Default | Meaning |
|---|---|---|
| `--speakers N` | from `session.yaml` | How many people talk. Overrides `speakers:` and the number of `participants:`. |
| `--names "A,B"` | from `speaker_names:` | Names in the order people first speak. Renaming afterwards with `chronicle speakers` is usually easier. |
| `--threshold X` | 0.7 | How readily voices are grouped, used only when the speaker count is unknown. Higher means fewer speakers. The engine's own default (0.5) split each person in two during testing. |
| `--threads N` | CPU cores minus one | CPU threads. |
| `--max-segment-seconds S` | 60 | Longer turns are split at the quietest moment in the last 15 seconds, so each citation stays short. |
| `--force` | off | Replace an existing transcript. Renames made with `chronicle speakers` are lost. |
| `--models-dir PATH` | `models/` | Where the models are. |

## Environment variables

- `CHRONICLE_HOME`: folder holding `inputs/`, `outputs/` and `models/` (default: the repository).
- `CHRONICLE_MODELS_DIR`: models folder, if different.
