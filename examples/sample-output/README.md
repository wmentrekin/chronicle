# Sample output

`transcript.json` and `transcript.md` were made by running Chronicle on a public 30-second,
two-person phone-call clip (the sample from the MIT-licensed pyannote-audio tutorials), then
naming the speakers:

```bash
chronicle new sample-call --audio sample.wav --participants "Diane,Sheila" --title "Sample: two people on a phone call"
chronicle transcribe sample-call
chronicle speakers sample-call --rename "Speaker 1=Diane" --rename "Speaker 2=Sheila"
```

It took 9 seconds on a 4-core cloud CPU. The audio itself is not in this repository.
See `docs/artifacts.md` for what every field means.
