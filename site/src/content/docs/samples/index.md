---
title: Samples
description: Small apps built on Bonsai AI Engine's ai package — a speech interpreter, a voice assistant, a picture with depth, layers for Photoshop.
sidebar:
  label: Overview
  order: 0
---

Small apps that join a few models with a little code of their own. They run on AMD's NPU (Ryzen AI, Linux) and on a Mac's Neural Engine (macOS 27).

| Sample | What it does | Models | Download (Apple / AMD) |
|---|---|---|---|
| [interpreter](/bonsaiai/samples/interpreter/) | Speech in, speech out in another language, from the microphone or a recording | Cohere Transcribe, PLaMo 3 Translate, LFM3-Audio | 8.1 GB / 8.9 GB |
| [voice-agent](/bonsaiai/samples/voice-agent/) | A Japanese voice assistant called by its name: time, timers, weather, news, Wikipedia | Cohere Transcribe, LFM3-1.7B with tools, Supertonic 3 | 6.0 GB / – |
| [parallax](/bonsaiai/samples/parallax/) | A picture that looks deep, turning with your head before the camera | Depth Anything 3, YuNet, FLUX.2 klein | 9.9 GB / 18.4 GB |
| [layers](/bonsaiai/samples/layers/) | Parts a picture into layers by depth, draws what each hid, writes a PSD | Depth Anything 3, FLUX.2 klein | 9.9 GB / 18.4 GB |

The sizes are for a 16 GB machine, from `models.yaml` (the conversions as they are downloaded). Models are downloaded once and shared by the samples and the commands: parallax and layers together download no more than one of them.

## Run one

```sh
cd samples
go run ./interpreter models            # the models, what they take, and the network
go run ./interpreter models prepare    # download, convert and compile first
go run ./interpreter run talk.wav -o out.wav
```

- The first run of a model takes minutes (on a Mac, up to an hour for FLUX.2 klein's edit programs). Later runs start in seconds.
- On a Mac, build once (`go build -o bin/ ./...`) and run the binaries: compiled programs are kept per program name, so `go run` compiles again.
- The camera and the microphone come from [hwcamera](https://github.com/shibukawa/hwcamera) (no cgo); parallax's window is [Ebitengine](https://ebitengine.org).

## How interpreter is joined

```
mic → vad → transcribe → heard → commands → translate → said → speech → out
```

`transcribe`, `translate` and `speech` are models on the NPU; the rest are a few lines of Go. The speaker runs behind the others, so the next sentence is already being translated while one is spoken.
