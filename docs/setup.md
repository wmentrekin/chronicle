# Setting up Chronicle

Chronicle runs entirely on your own computer. It needs no account, API key or GPU,
and your recordings never leave the machine. Setup takes about five minutes plus a
530 MB one-time model download.

You need:

- [uv](https://docs.astral.sh/uv/), which installs the right Python for you
- git (or download the repository as a zip from GitHub)
- about 2 GB of free disk space and 4 GB of RAM

ffmpeg (used to read m4a, mp3, wav, mp4 and other formats) comes bundled with Chronicle.
If you already have ffmpeg installed, Chronicle uses yours.

## macOS

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh     # install uv (once)
git clone https://github.com/wmentrekin/chronicle.git
cd chronicle
./bin/bootstrap                                      # installs Chronicle and downloads the models
uv run chronicle --help
```

Works on Apple Silicon and Intel Macs (macOS 11 or newer).

## Windows

Open PowerShell:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"   # install uv (once)
git clone https://github.com/wmentrekin/chronicle.git
cd chronicle
uv sync
uv run chronicle init
uv run chronicle --help
```

If `chronicle` fails to start with a message about a missing DLL, install the
[Microsoft Visual C++ Redistributable](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist)
(x64) and try again.

## Linux

Same as macOS: install uv, clone, then `./bin/bootstrap`.

## Where things go

By default Chronicle keeps three private folders inside the repository, all ignored by git:

| Folder | What is in it |
|---|---|
| `inputs/` | your recordings and each interview's `session.yaml` |
| `outputs/` | transcripts Chronicle writes |
| `models/` | the downloaded speech models |

To keep them somewhere else (for example an encrypted or backed-up drive), set
`CHRONICLE_HOME` to that folder. To reuse a models folder you already have, set
`CHRONICLE_MODELS_DIR`.

## Your first interview

The easy way: double-click `Chronicle.command` (Mac) or `Chronicle.bat` (Windows) in the
repository folder. A terminal window opens, then Chronicle opens in your browser. Keep the
terminal window open while you use it; close it (or press Ctrl+C) to quit. See
[app.md](app.md) for a tour.

On a Mac, the first double-click may say the file is from an unidentified developer. Right-click
`Chronicle.command`, choose **Open**, then **Open** again; after that a double-click works.

The command-line way:

```bash
uv run chronicle new grandma-2026-12-20 --audio ~/Downloads/grandma.m4a --participants "Grandma,Wyatt" --date 2026-12-20
uv run chronicle transcribe grandma-2026-12-20
uv run chronicle speakers grandma-2026-12-20                      # see who is Speaker 1 and Speaker 2
uv run chronicle speakers grandma-2026-12-20 --rename "Speaker 1=Wyatt" --rename "Speaker 2=Grandma"
```

The transcript is in `outputs/grandma-2026-12-20/transcript/transcript.md`.
A one-hour interview takes roughly 8 minutes on a 4-core laptop CPU.

## Recording tips

- Any phone voice-memo app is fine. Put the phone between the people talking, in a quiet room.
- Tell Chronicle how many people talk (`--participants` or `speakers:`). On test recordings
  this was the biggest single accuracy gain.
- If one sitting is split across several files, list them all in one session so speaker labels
  stay consistent across the parts.
- The current speech model understands English only.
