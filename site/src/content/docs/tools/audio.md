---
title: bonsaiai-audio
description: Transcription, speech, music and sound effects from text, and pitch and notes (MIDI), on the NPU.
sidebar:
  order: 4
---

Speech and sound in both directions. Audio goes in and out as WAV, MP3, FLAC and Ogg (and Opus and AAC with the platform's codecs), chosen by the file's extension.

```sh
bonsaiai-audio transcribe talk.wav                    # Whisper large-v3-turbo, 99 languages
bonsaiai-audio transcribe -l ja --timestamps talk.wav
bonsaiai-audio tts --lang ja -o hello.wav "こんにちは"   # LFM3-Audio-2B
bonsaiai-audio generate "disco funk"                  # music, played as it is made
bonsaiai-audio generate --notes melody.mid -o song.wav "jazz piano"
bonsaiai-audio generate -m sfx --duration 20s "Rain on a tin roof."   # sound effects
bonsaiai-audio pitch voice.wav                        # F0 every 16 ms, as CSV
bonsaiai-audio notes --midi song.mid song.wav         # notes of any instrument, as MIDI
```

## Useful flags

| Command | Flag | What it does |
|---|---|---|
| all | `-m NAME` | A model, a use or a family (`transcribe`, `speech`, `sfx`) |
| `transcribe` | `-l CODE`, `--translate`, `--timestamps` | The language, English text whatever the speech, times of each segment |
| `tts` | `--lang`, `--voice female\|male`, `-o FILE` | How it speaks and where it goes |
| `generate` | `-o FILE`, `--play`, `--duration 10s`, `--seed N` | Where, how long, repeatable |
| `generate` (music) | `--notes MIDI`, `--continue FILE`, `--drums auto\|on\|off` | Play a MIDI file's notes, go on from a clip |
| `generate -m sfx` | `--steps 100` | Fewer steps are faster (50: half the time) |
| `notes` | `--midi FILE.mid`, `--json` | Write MIDI with pitch bends, or JSON |

A music style mixes texts and recordings: `bonsaiai-audio generate "jazz@2" "bossa nova"` or `bonsaiai-audio generate song.wav`. Magenta RealTime's weights are CC-BY 4.0: credit "Magenta RealTime 2 by Google DeepMind" where the music is used.

## By NPU

- **Mac**: macOS 27 (Core AI) for all of them. Music runs about 1.4 times faster than real time on an M1; 10 s of sound effects take about 4 minutes at 100 steps.
- **AMD**: transcription, speech and sound effects on the NPU; music's decoder on the NPU and its language model on the CPU; pitch and notes on the CPU (ONNX Runtime if installed).
- **Intel**: untested.

Everything else: [USAGE_AUDIO.md](https://github.com/shibukawa/bonsaiai/blob/main/USAGE_AUDIO.md)
