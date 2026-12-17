# Why sherpa-onnx with Parakeet

Tested December 2026 on a 4-core cloud CPU with no GPU. Speaker error is the share of words
credited to the wrong person; word error ignores "um" and "uh" against a verbatim reference.

| Setup | Speakers known? | Speaker error | Word error | Time per hour of audio |
|---|---|---|---|---|
| sherpa-onnx + Parakeet, 41-min 8-person call | yes | 2.8% | 11.3% | about 8 min |
| Resemblyzer clustering + Parakeet, same call | yes | 39% | 12.6% | about 5 min |
| sherpa-onnx + Parakeet, 12-min Q&A | yes | 9.4% | 11.0% | about 8 min |
| sherpa-onnx + Parakeet, 12-min Q&A | no, threshold 0.7 | 9.1% | 11.0% | about 8 min |
| sherpa-onnx + Parakeet, 12-min Q&A | no, default 0.5 | 37.5% (each person split in two) | 10.3% | about 8 min |
| sherpa-onnx + Whisper small.en, 12-min Q&A | no | 38% | 12.0% | about 20 min |

Test audio: Earnings-21 call 4330115 (CC BY-SA 4.0, github.com/revdotcom/speech-datasets).

Conclusions that shaped the code:

- Giving the speaker count matters most, so `participants:`/`speakers:` feed it automatically.
- When the count is unknown, threshold 0.7 replaces the engine default of 0.5.
- Parakeet beat Whisper small.en on accuracy and was 4x faster on CPU.
- Everything installs from pip and GitHub with no Hugging Face token, unlike WhisperX or
  pyannote's PyTorch pipeline (not tested for that reason).

The previous pipeline (cloud GPU transcription, SpeechBrain diarization, Ollama speaker naming)
was removed in favour of this one; it remains in git history before this change.
