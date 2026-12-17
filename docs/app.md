# The Chronicle app

`chronicle ui` (or double-clicking `Chronicle.command` / `Chronicle.bat`) starts a small web
server on your own computer and opens it in your browser. It does the same work as the command
line, with buttons.

## Screens

**Models.** Until the speech models are downloaded, a banner offers to download them (about
530 MB, once, checked against pinned checksums). Nothing else is ever downloaded.

**New interview.**

- Browse your folders (Up, Home, or paste a path) and tick recordings. "Select all recordings
  here" ticks every audio file in the folder.
- Several files become one interview each, unless you tick "These files are parts of one
  conversation", which makes one interview from them in name order.
- Title and date are optional. "People talking" defaults to 2; pick "Not sure" to let Chronicle
  guess, which is less accurate.
- Recordings stay where they are. Chronicle writes a `session.yaml` that points at them, under
  `inputs/sessions/<id>/`, and starts transcribing. One interview runs at a time; the rest wait.

**Interview.** Shows progress while it works ("Reading audio", "Loading models", "Finding who
speaks when", "Transcribing"). When done:

- **Who is speaking?** One row per voice with talk time and its longest passage. ▶ plays up to
  15 seconds of that passage. Type names and press **Save names**. **Add a speaker** helps when
  two people were merged into one voice.
- **Transcript.** Click a time to hear that passage. Change the name beside a passage to move it
  to another speaker; the totals update.
- Every change is saved straight to `transcript.json` and `transcript.md`. **Transcribe again**
  starts over and replaces names and moved passages.

## Privacy and safety

- The server listens on `127.0.0.1` only, so other computers on your network cannot reach it.
- Each launch makes a random token that is part of the link it opens. API calls without it are
  refused, and requests whose `Host` is not `127.0.0.1` or `localhost` are refused, so other
  websites open in your browser cannot use it.
- The page loads nothing from the internet (no fonts, scripts or analytics).
- If the link is lost, quit and start Chronicle again to get a new one.

Interviews made in the app use absolute paths to the recordings. If you move or rename a
recording afterwards, edit `audio_files:` in that interview's `session.yaml`.
