---
title: bonsaiai-chat
description: Chat, translation, a coding agent, an agent for editors and embedding search, on the NPU.
sidebar:
  order: 1
---

Language models in the terminal: talk, translate, let a small coding agent work in a folder, or search texts by their embeddings. `-m` picks the model by use and the machine's memory (`chat`, `translate`, `vision`, `embedding`).

## Chat

```sh
bonsaiai-chat                                   # a conversation in the terminal
bonsaiai-chat "What is the capital of Japan?"   # answer one prompt and exit
bonsaiai-chat -m translate "桜が満開です。"       # PLaMo 3 Translate
bonsaiai-chat -m vision --image cat.jpg "What is in it?"
bonsaiai-chat models                            # the models, and what each name picks here
```

In the terminal, commands start with `/`: `/model` switches models (with what each takes), `/reset` clears the conversation, `/retry` answers again, `/think on|off`, `/image FILE`, `/audio FILE.wav`, `/help`. The answer goes to standard output and everything else to standard error, so `bonsaiai-chat "..." > answer.txt` keeps the answer alone.

## Coding agent

```sh
bonsaiai-chat agent "fix the bug in the add function of main.go"
bonsaiai-chat agent -C ~/src/demo --allow "go *,ls*" "add a mul function"
```

Four tools (read, edit, write, bash) and a short system prompt, so a 1.7B model can drive it. It asks before each command or change; it writes only inside its folder (`-C`), and on Linux its commands are confined with Landlock. It keeps notes between conversations, per folder.

## In an editor (ACP)

`bonsaiai-chat acp` is the same agent for editors that speak the Agent Client Protocol. In Zed's `settings.json`:

```json
{ "agent_servers": { "bonsaiai": { "command": "bonsaiai-chat", "args": ["acp", "-m", "LFM3-1.7B"] } } }
```

`bonsaiai-chat opencode` starts the server and [OpenCode](https://opencode.ai) on it together.

## Search and decisions

```sh
bonsaiai-chat search -m embedding    # type lines to keep; "? question" searches them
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
| `-C DIR`, `-y`, `--allow PATTERNS` | Agent: its folder, run without asking, commands allowed without asking |

## By NPU

- **Mac**: macOS 27 (Core AI). The first run converts and compiles the model (a few minutes for LFM3-1.7B).
- **AMD**: the first run exports the model with IRON (`BONSAIAI_IRON_ENV`) unless a model source has it. Chat models are 4 bit there.
- **Intel**: the same commands, with the models as OpenVINO IR; little tested on the hardware.
- **Snapdragon**: experimental, chat models only.

Everything else: [CHAT.md](https://github.com/shibukawa/bonsaiai/blob/main/CHAT.md)
