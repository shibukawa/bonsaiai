---
title: README
emoji: 🪴
colorFrom: green
colorTo: indigo
sdk: static
pinned: false
---

<p align="center">
  <img src="https://huggingface.co/spaces/bonsaiai/README/resolve/main/bonsai-hero.png" width="300" alt="A pine bonsai in a pot glazed like yohen tenmoku, its foliage pads green circuit boards covered with chips">
</p>

# Small AI on the NPU you already have

[Bonsai AI Engine](https://shibukawa.github.io/bonsaiai/) (`bonsaiai`) runs chat, image, audio and vision models on the NPU built into Apple Silicon, AMD Ryzen AI, Intel Core Ultra and Qualcomm Snapdragon X: little power, little memory, fast enough to use. It is written in Go without cgo, and the user's machine needs no Python.

This organization holds the models converted for those NPUs. A machine downloads only what its NPU runs, and converts nothing first.

> These repositories run only with [bonsaiai](https://github.com/shibukawa/bonsaiai). They are not transformers, llama.cpp or ONNX models, and their `config.json` is bonsaiai's list of what is there, not a transformers config.

- **Low power**: the NPU does the same work with about a quarter of the CPU's energy.
- **Small memory**: each use picks the model that fits the machine, from 8 GB laptops up. Large models run a piece at a time: FLUX.2 klein 4B (16 GB of weights) draws in 1.9 GB.
- **NPU or nothing**: a model that does not run on the NPU is an error before it runs. Nothing falls back to the CPU or the GPU behind your back.

## Try it

```sh
go install github.com/shibukawa/bonsaiai/cmd/...@latest   # the commands, into ~/go/bin
bonsaiai service install                                  # macOS and Linux
bonsaiai-chat "What is the capital of Japan?"             # the first run downloads the model for this machine's NPU
bonsaiai-chat -m translate "桜が満開です。"
bonsaiai-image generate "A red fox in a snowy forest at dawn"
bonsaiai-audio transcribe speech.wav
bonsaiai-server                                           # the OpenAI compatible API on 127.0.0.1:8080
```

You name a use (`-m chat`, `-m translate`) or a model (`-m gemma-4-E2B-it`), not a file: bonsaiai finds the repository here by itself. Set up the NPU's driver first: [Install](https://shibukawa.github.io/bonsaiai/install/).

## Where the models here run

| NPU | OS | From this organization |
|---|---|---|
| Apple Neural Engine (M1 and later) | macOS 27 (Core AI) | The Core AI export, compiled on the Mac the first time; for some chips, compiled ahead |
| AMD Ryzen AI (XDNA2: Strix Point and later) | Linux (checked), Windows (not checked yet) | The export for the NPU, the same files on both |
| Qualcomm Hexagon (Snapdragon X, X2) | Windows on Arm | Packages compiled ahead for some models (chat, translation, reading images and audio); the others compile on the machine the first time |
| Intel Core Ultra | Linux, Windows | Nothing yet: the machine converts the model's own checkpoint |

Each model's card says which NPUs it is ready for, the memory it takes and the size of its download.

## Models by use

| Use | Models |
|---|---|
| Chat, coding | [LFM3-1.7B](https://huggingface.co/bonsaiai/LFM3-1.7B) · [gemma-4-E2B-it](https://huggingface.co/bonsaiai/gemma-4-E2B-it) · [gpt-oss-20b](https://huggingface.co/bonsaiai/gpt-oss-20b) · [Qwen4-35B-A3B](https://huggingface.co/bonsaiai/Qwen4-35B-A3B) |
| Reading images and audio | [LFM3-VL-2B](https://huggingface.co/bonsaiai/LFM3-VL-2B) · [LFM3-Audio-2B](https://huggingface.co/bonsaiai/LFM3-Audio-2B) · [LFM3-Omni-2B](https://huggingface.co/bonsaiai/LFM3-Omni-2B) |
| Typed judgments | [d1-2B](https://huggingface.co/bonsaiai/d1-2B) · [d1-Omni-2B](https://huggingface.co/bonsaiai/d1-Omni-2B) |
| Translation | PLaMo 3 Translate [0.8b](https://huggingface.co/bonsaiai/plamo-3-translate-0.8b) · [2b](https://huggingface.co/bonsaiai/plamo-3-translate-2b) · [8b](https://huggingface.co/bonsaiai/plamo-3-translate-8b) |
| Embeddings | [plamo-embedding-1b](https://huggingface.co/bonsaiai/plamo-embedding-1b) · [bekko-static-embedding-v1](https://huggingface.co/bonsaiai/bekko-static-embedding-v1) |
| Image generation | [FLUX.2-klein-4B](https://huggingface.co/bonsaiai/FLUX.2-klein-4B) (editing too) · [flux-3-image-klein](https://huggingface.co/bonsaiai/flux-3-image-klein) · [Ming-Image-0.2-Design](https://huggingface.co/bonsaiai/Ming-Image-0.2-Design) · [Anima-Turbo](https://huggingface.co/bonsaiai/Anima-Turbo) · [Anima-Aesthetic](https://huggingface.co/bonsaiai/Anima-Aesthetic) |
| Depth | Depth Anything 3 [SMALL](https://huggingface.co/bonsaiai/DA3-SMALL) · [BASE](https://huggingface.co/bonsaiai/DA3-BASE) · [MONO-LARGE](https://huggingface.co/bonsaiai/DA3MONO-LARGE) · [METRIC-LARGE](https://huggingface.co/bonsaiai/DA3METRIC-LARGE); MoGe-2 [vits](https://huggingface.co/bonsaiai/moge-2-vits) · [vitb](https://huggingface.co/bonsaiai/moge-2-vitb) · [vitl](https://huggingface.co/bonsaiai/moge-2-vitl) |
| Faces, objects, poses | [YuNet](https://huggingface.co/bonsaiai/YuNet) · RTMDet [tiny](https://huggingface.co/bonsaiai/RTMDet-tiny) · [s](https://huggingface.co/bonsaiai/RTMDet-s) · [m](https://huggingface.co/bonsaiai/RTMDet-m) · [RTMO-s](https://huggingface.co/bonsaiai/RTMO-s) |
| Text (OCR), labels, cutouts | [PP-OCRv6-small](https://huggingface.co/bonsaiai/PP-OCRv6-small) · SigLIP 2 [base](https://huggingface.co/bonsaiai/siglip2-base-patch16-224) · [large](https://huggingface.co/bonsaiai/siglip2-large-patch16-256) · EfficientSAM [Ti](https://huggingface.co/bonsaiai/EfficientSAM-Ti) · [S](https://huggingface.co/bonsaiai/EfficientSAM-S) |
| Transcription | Cohere Transcribe 2.0 [nano](https://huggingface.co/bonsaiai/cohere-transcribe-2.0-nano) · [2B](https://huggingface.co/bonsaiai/cohere-transcribe-2.0) · [whisper-large-v3-turbo](https://huggingface.co/bonsaiai/whisper-large-v3-turbo) |
| Speech | [LFM3-Audio-2B-TTS](https://huggingface.co/bonsaiai/LFM3-Audio-2B-TTS) · [supertonic-3](https://huggingface.co/bonsaiai/supertonic-3) |
| Music, sound effects | [magenta-realtime-2-small](https://huggingface.co/bonsaiai/magenta-realtime-2-small) · MOSS-SoundEffect v2.0 [fp16](https://huggingface.co/bonsaiai/MOSS-SoundEffect-v2.0) · [lut8](https://huggingface.co/bonsaiai/MOSS-SoundEffect-v2.0-lut8) |
| Pitch, notes (MIDI) | [swift-f0](https://huggingface.co/bonsaiai/swift-f0) · [basic-pitch](https://huggingface.co/bonsaiai/basic-pitch) |

Which model a use picks for each amount of memory, and how fast it runs: [Models](https://shibukawa.github.io/bonsaiai/models/).

## How they are made

Each model is converted once from its own checkpoint, checked against the original, and published here. A repository holds what bonsaiai reads as it is, so little of it is of use to another runtime:

- **Weights in few bits**: 4, 6 or 8 bit lookup tables on Apple, q4, q8 and BFP16 banks on AMD, fp16 and int8 on Qualcomm.
- **Cut into parts**: a model is groups of a few blocks, each a program of its own with fixed shapes. A large model runs a part at a time and is never in memory whole.
- **Apple**: Core AI programs (`.aimodel`), which the Mac compiles for its Neural Engine the first time. The `coreai-<chip>` folders hold them compiled ahead.
- **AMD**: ELF binaries for the NPU, built with AMD's open IRON tools (mlir-aie), with the weights in banks beside them. Nothing is compiled on the machine: they load as they are.
- **Qualcomm**: QNN context binaries, as the Hexagon driver compiled them.
- **Tokenizers**: one binary file made to be mmapped, in place of `tokenizer.json`. Nothing is parsed at a start: Gemma 4's 32 MB `tokenizer.json` takes 480 ms and 194 MB to read, the binary 0.6 ms and almost no memory.
- **Embeddings**: their tables stay outside the programs, and the host looks up the rows of the tokens.

More: [From checkpoint to the NPU](https://shibukawa.github.io/bonsaiai/architecture/model-data/).

## Licenses

Bonsai AI Engine is [Apache-2.0](https://github.com/shibukawa/bonsaiai/blob/main/LICENSE). The files here are derived from each model's weights and go under that model's own license, which its card names with its terms. Some allow commercial use only under conditions: read the card before you ship.

## Links

- Documentation: [English](https://shibukawa.github.io/bonsaiai/) · [日本語](https://shibukawa.github.io/bonsaiai/ja/)
- Source, issues: [github.com/shibukawa/bonsaiai](https://github.com/shibukawa/bonsaiai)

<sub>The bonsai was drawn on the NPU with Bonsai AI Engine: Ming-Image-0.2-Design on an AMD Ryzen AI 9 365, 1024 × 1024, 1 min 53 s.</sub>
