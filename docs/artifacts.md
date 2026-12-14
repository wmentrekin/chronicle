# File contracts

`inputs/` is the source of truth you write. `outputs/` is derived and can always be rebuilt.
JSON files are what later steps read; Markdown files are for people.

## `inputs/sessions/<session_id>/session.yaml`

| Field | Required | Meaning |
|---|---|---|
| `session_id` | yes | Folder-safe id (letters, numbers, `.`, `_`, `-`). Used in output paths and citations. |
| `title` | yes | Readable title. |
| `audio_files` | yes | One or more paths, relative to the session folder. Several files are treated as one continuous conversation. |
| `interview_date` | no | `YYYY-MM-DD`. |
| `participants` | no | Everyone who talks. Its length is the expected speaker count. |
| `speakers` | no | Expected speaker count, if you would rather not list names. Wins over `participants`. |
| `speaker_names` | no | Names in the order people first speak, applied at transcription time. |
| `primary_interviewees`, `people_likely_discussed`, `context_doc`, `notes`, `tags` | no | Kept for the topic-summary step. |
| `language` | no | Default `en`. The current model is English-only; anything else gets a warning. |

Fields from the old pipeline (such as `stage1_model_preference`) are ignored with a warning.
`inputs/global/participants.yaml` is optional; when present, names not listed there get a warning.

## `outputs/<session_id>/transcript/transcript.json`

```json
{
  "schema_version": 1,
  "kind": "chronicle.transcript",
  "session_id": "grandma-2026-12-20",
  "title": "Grandma on growing up in Memphis",
  "interview_date": "2026-12-20",
  "duration_sec": 3605.2,
  "citation_format": "<session_id>#<segment id>",
  "source_audio": [{"path": "audio/part1.m4a", "offset_sec": 0.0, "duration_sec": 3605.2}],
  "speakers": [{"label": "Speaker 1", "name": "Wyatt", "segments": 120, "talk_sec": 640.5}],
  "segments": [
    {
      "id": "S0001",
      "turn": 1,
      "speaker_label": "Speaker 1",
      "speaker": "Wyatt",
      "start": 6.73,
      "end": 7.61,
      "source_audio": "audio/part1.m4a",
      "source_start": 6.73,
      "source_end": 7.61,
      "text": "Hello?"
    }
  ],
  "models": {"engine": "sherpa-onnx", "engine_version": "2.0.4", "segmentation": "...", "embedding": "...", "asr": "..."},
  "settings": {"speakers": 2, "speaker_count_source": "given", "threshold": null, "max_segment_sec": 60.0, "turn_merge_gap_sec": 1.0}
}
```

Field notes:

- `id` is `S` plus four digits, numbered in time order with no gaps. Cite a passage as
  `<session_id>#<id>`, for example `grandma-2026-12-20#S0042`. Ids are stable unless you
  rerun `transcribe --force`.
- `start` and `end` are seconds on the session timeline (all audio files laid end to end).
  `source_audio`, `source_start` and `source_end` point into the original file, so a citation
  can be played back. A segment never spans two files.
- `turn` groups segments that came from one uninterrupted turn; long turns are split into
  pieces of at most `max_segment_sec`.
- `speaker_label` (`Speaker 1`...) is the anonymous voice, numbered by who talks first. It never
  changes. `speaker` is the display name, which `chronicle speakers --rename` updates.
- `speakers[].talk_sec` is the summed length of that speaker's segments.
- The file holds no timestamps of when it was made, so the same audio, settings and model
  versions give the same file. Run details go in `outputs/<session_id>/runs/transcribe.<UTC time>.json`.

## `outputs/<session_id>/transcript/transcript.md`

A readable view of the same data. Each passage shows the speaker, its start time and its id:

```markdown
**Grandma** [00:12:04] `S0142`
We moved to Memphis the summer I turned nine.
```

## Known limitations

- When two people talk over each other, both turns are transcribed, so a few words can appear
  in two neighbouring passages.
- Speaker numbering is by first voice heard, so check `chronicle speakers` before trusting names
  given with `--names` or `speaker_names`.
