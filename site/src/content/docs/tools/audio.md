---
title: bonsaiai-audio
description: Transcription, speech, music and sound effects from text, and pitch and notes (MIDI), on the NPU.
sidebar:
  order: 5
---

:::note[Before the first run]
This command runs its models in **bonsaiaid**, a per-user service shared by every Bonsai AI Engine command, which the command starts when it needs it. Install the commands once: Homebrew on a Mac and on Linux, the installer (`.msi`) of the [releases](https://github.com/shibukawa/bonsaiai/releases/latest) on Windows, or Go.

```sh
brew install shibukawa/tap/bonsaiai                       # Mac, Linux
go install github.com/shibukawa/bonsaiai/cmd/...@latest   # or with Go
```

The other ways and the NPU's driver: [Install](/bonsaiai/install/).
:::

Speech and sound in both directions. Audio goes in and out as WAV, MP3, FLAC and Ogg (and Opus and AAC with the platform's codecs), chosen by the file's extension.

```sh
bonsaiai-audio transcribe talk.wav                    # Cohere Transcribe 2.0, 14 languages
bonsaiai-audio transcribe -m whisper --timestamps talk.wav   # Whisper: 99 languages, times, --translate
bonsaiai-audio tts --lang ja -o hello.wav "こんにちは"   # Supertonic 3 on 8 GB, LFM3-Audio-2B from 16 GB
bonsaiai-audio generate "disco funk"                  # music, played as it is made
bonsaiai-audio generate --notes melody.mid -o song.wav "jazz piano"
bonsaiai-audio generate -m sfx --duration 20s "Rain on a tin roof."   # sound effects
bonsaiai-audio pitch voice.wav                        # F0 every 16 ms, as CSV
bonsaiai-audio notes --midi song.mid song.wav         # notes of any instrument, as MIDI
```

## Useful flags

| Command | Flag | What it does |
|---|---|---|
| all | `-m NAME` | A model, a use or a family (`transcribe`, `whisper`, `speech`, `sfx`) |
| `transcribe` | `-l CODE`, `--translate`, `--timestamps` | The language; English text whatever the speech and times of each segment (Whisper) |
| `tts` | `--lang`, `--voice female\|male`, `-o FILE` | How it speaks and where it goes |
| `generate` | `-o FILE`, `--play`, `--duration 10s`, `--seed N` | Where, how long, repeatable |
| `generate` (music) | `--notes MIDI`, `--continue FILE`, `--drums auto\|on\|off` | Play a MIDI file's notes, go on from a clip |
| `generate -m sfx` | `--duration 1m`, `--steps N` | Up to 60 s on a Mac, a Snapdragon machine and AMD (30 s on Intel); 100 steps up to 30 s, 50 beyond; fewer are faster |
| `notes` | `--midi FILE.mid`, `--json` | Write MIDI with pitch bends, or JSON |

A music style mixes texts and recordings: `bonsaiai-audio generate "jazz@2" "bossa nova"` or `bonsaiai-audio generate song.wav`. Magenta RealTime's weights are CC-BY 4.0: credit "Magenta RealTime 2 by Google DeepMind" where the music is used.

## By NPU

- **Mac**: macOS 27 (Core AI) for all of them. Music runs about 1.4 times faster than real time on an M1; 30 s of sound effects take about 3 minutes at 100 steps on an M3.
- **AMD**: transcription, speech and sound effects on the NPU; music's decoder on the NPU and its language model on the CPU; pitch and notes on the CPU (ONNX Runtime if installed).
- **Snapdragon X**: all of them on the Hexagon NPU. On a Snapdragon X2 Plus Whisper reads 27.7 s of English in 0.83 s, music runs 2.7 times faster than real time, LFM3-Audio speaks 3 times and Supertonic 3 20 times faster; the first run of each compiles it (minutes; about an hour and a half for the sound effects).
- **Intel**: untested.

Everything else: [USAGE_AUDIO.md](https://github.com/shibukawa/bonsaiai/blob/main/USAGE_AUDIO.md)
