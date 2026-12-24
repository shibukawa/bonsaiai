---
title: bonsaiai-chat
description: Chat, translation, reading pictures and audio, embedding search and typed decisions, on the NPU.
sidebar:
  order: 1
---

:::note[Before the first run]
This command runs its models in **bonsaiaid**, a per-user service shared by every Bonsai AI Engine command, which the command starts when it needs it. Install the commands once: Homebrew on a Mac and on Linux, the installer (`.msi`) of the [releases](https://github.com/shibukawa/bonsaiai/releases/latest) on Windows, or Go.

```sh
brew install shibukawa/tap/bonsaiai                       # Mac, Linux
go install github.com/shibukawa/bonsaiai/cmd/...@latest   # or with Go
```

The other ways and the NPU's driver: [Install](/bonsaiai/install/).
:::

Language models in the terminal: talk, translate, ask about a picture or a clip, or search texts by their embeddings. `-m` picks the model by use and the machine's memory (`chat`, `translate`, `vision`, `audio`, `embedding`). The coding agent is a command of its own: [bonsaiai-agent](/bonsaiai/tools/agent/).

## Chat

```sh
bonsaiai-chat                                   # a conversation in the terminal
bonsaiai-chat "What is the capital of Japan?"   # answer one prompt and exit
bonsaiai-chat -m translate "桜が満開です。"       # PLaMo 3 Translate
bonsaiai-chat -m vision --image cat.jpg "What is in it?"
bonsaiai-chat models                            # the models, and what each name picks here
```

In the terminal, commands start with `/`: `/model` switches models (with what each takes), `/reset` clears the conversation, `/retry` answers again, `/think on|off`, `/image FILE`, `/audio FILE.wav`, `/help`. The answer goes to standard output and everything else to standard error, so `bonsaiai-chat "..." > answer.txt` keeps the answer alone.

## Search and decisions

```sh
bonsaiai-chat search -m embedding    # type lines to keep; "? question" searches them
bonsaiai-chat search -m bekko-static-embedding-v1  # static embeddings on the CPU, 40 languages
bonsaiai-chat systemone              # typed decisions with a d1 model (llama.cpp's System One API)
```

## Useful flags

| Flag | What it does |
|---|---|
| `-m NAME` | A model, a use (`chat`, `translate`), a family (`gemma4`) or a tag (`chat:24g`, `plamo3translate:2b`) |
| `--system TEXT` | The system message |
| `--image FILE`, `--audio FILE.wav` | Send a picture or a clip with the prompt (a model that reads them) |
| `--to LANG`, `--from LANG`, `--form polite\|plain` | How a translation model translates |
| `--think`, `--no-think`, `--think-budget N` | Whether the model thinks first, and for how long |
| `--context N` | Tokens of the prompt and answer together (smaller saves memory) |
| `--memory GB` | Run the model as on a machine of that memory (`bonsaiai memory` keeps it) |
| `--idle 5m` | AMD: give the NPU's memory back after this long without a request |
| `--yes-download` | Download a model that is not here without asking |

## By NPU

- **Mac**: macOS 27 (Core AI). The first run converts and compiles the model (a few minutes for LFM3-1.7B). LFM3-1.7B and Gemma 4 E2B guess 7 tokens a call by default: LFM3-1.7B with Liquid AI's own block drafter (DFlash-style), Gemma 4 E2B with Google's own multi-token prediction assistant. On an M3, over Japanese, English and code, LFM3-1.7B 51 → 75–79 tokens/s and Gemma 4 E2B 35 → 54–56 (Japanese faster too, 42–47). Qwen4-35B-A3B checks a draft of its multi-token prediction layer a call: 9.8–10.7 tokens/s on a 16 GB M1.
- **AMD**: the first run exports the model with IRON (`BONSAIAI_IRON_ENV`) unless a model source has it. Chat models are 4 bit there; Qwen4-35B-A3B keeps 48 of each layer's 256 experts in memory on 16 GB and reads the others from the disk (5.8–6.0 tokens/s); from 48 GB it holds them all and runs on AMD FastFlowLM's overlays, 12.7 tokens/s with a prompt of 1572 tokens read in 7.4 s (Ryzen AI 9 365).
- **Intel**: the same commands, with the models as OpenVINO IR; little tested on the hardware.
- **Snapdragon X**: the chat, translation, picture and audio reading (LFM3-VL, LFM3-Audio, LFM3-Omni), embedding and decision models run on the Hexagon NPU, in int8 weights with 16 bit activations. A package compiled ahead for the HTP is taken from a source when there is one; else the first run converts, calibrates and compiles. LFM3-1.7B answers at about 46 tokens/s and Gemma 4 E2B at 31 on a Snapdragon X2 Plus (Gemma 4's images and audio are not on the HTP).

Everything else: [CHAT.md](https://github.com/shibukawa/bonsaiai/blob/main/CHAT.md)
