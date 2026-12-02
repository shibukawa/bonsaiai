---
title: interpreter
description: Interprets speech into another language, as speech, from the microphone or a recording.
sidebar:
  order: 1
---

Interprets speech into another language, as speech: from the microphone or from a recording. Japanese becomes English, any other language Japanese (or the language you ask for). Each sentence is spoken while the next one is already being transcribed and translated.

```
mic → vad → transcribe → heard → commands → translate → said → speech → out
```

`transcribe`, `translate` and `speech` are models on the NPU. The others are a few lines of Go: `vad` cuts the sound into utterances by loudness, `heard` and `said` print what passes, `commands` catches spoken commands.

## Models

| Model | Apple | AMD |
|---|---|---|
| Whisper large-v3-turbo (transcribe) | 1.6 GB | 1.5 GB |
| PLaMo 3 Translate 2B (translate) | 5.8 GB | 2.4 GB |
| LFM3-Audio 2B TTS (speech) | 4.0 GB | 2.8 GB |
| **Download** | **11.4 GB** | **6.6 GB** |

For a 16 GB machine; `interpreter models` prints this machine's. About 7.5 GB of memory running together. On an M3, a 5-second Japanese sentence became 4.9 s of English speech in 5.3 s.

## Run

```sh
cd samples
go run ./interpreter models prepare              # download, convert and compile first (about 11 GB)
go run ./interpreter run talk.wav                # a recording, Japanese to English, on the speaker
go run ./interpreter run --mic                   # the microphone, until Ctrl-C or "終わり"
go run ./interpreter say こんにちは               # one text, translated and spoken
go run ./interpreter run talk.wav -o english.wav # into a WAV file instead of the speaker
```

- `--to es` interprets into another language, `-l ja` fixes the language of the speech.
- `--speed 1.3` speaks 30 % faster (0.5 to 2), `--voice male`, `--no-commands`.
- `run --live` feeds a recording at a microphone's pace and shows each step's delay. `interpreter mics` lists the inputs (`--device 2`).
- Spoken commands: 「変換、スペイン語」 / "switch to Spanish" changes the language; 「終わり」 / "that's all" ends it.

## In the code

The models are uses picked by memory. Beside the other two, the app sets its own line-up for the translator: the 2B from 16 GB and the 8B from 32 GB:

```go
var (
	transcribe = speech.Transcribe("transcribe")
	translate  = text.Translate("translate").
			At(16, "plamo3translate:2b").
			At(32, "plamo3translate:8b")
	speak = speech.Speak("speech")
)
```

The pipeline is one line of `ai/flow`. `flow.Keep(4)` lets the speaker run up to 4 sentences behind:

```go
app := ai.NewApp("interpreter")
app.From(n.mic).To(vad).To(n.hear).To(heard).To(commands).To(n.trans).To(said).To(n.say, flow.Keep(4)).To(n.out)
```

`say` reuses the same models as a one-off call: `ai.NewCall(...).Then(translate).Then(speak)`. See [Library](/bonsaiai/library/).

## Notes

- On a Mac the terminal app needs microphone permission; macOS asks at the first `--mic`.
- The speaker is [oto](https://github.com/ebitengine/oto), the microphone [hwcamera](https://github.com/shibukawa/hwcamera), both without cgo.

[README](https://github.com/shibukawa/bonsaiai/blob/main/samples/interpreter/README.md) · [source](https://github.com/shibukawa/bonsaiai/tree/main/samples/interpreter)
