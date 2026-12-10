---
title: bonsaiai-server
description: The OpenAI compatible API for the NPU's models — chat, responses, embeddings, transcription, speech and images.
sidebar:
  order: 3
---

:::note[Before the first run]
This command runs its models in **bonsaiaid**, a per-user service shared by every Bonsai AI Engine command. Install the commands and the service once:

```sh
go install github.com/shibukawa/bonsaiai/cmd/...@latest
bonsaiai service install      # macOS and Linux
```

Windows has no service yet: run `bonsaiaid serve` beside the command, or set `BONSAIAI_DAEMON=off` to run the models in the command's own process. The NPU's driver: [Install](/bonsaiai/install/).
:::

Serves the NPU's models with OpenAI's API, so programs written for it work as they are. It lists every chat, embedding, transcription, speech and picture model, and loads one when a request names it.

```sh
bonsaiai-server                                              # 127.0.0.1:8080
bonsaiai-server -m LFM3-1.7B,plamo-embedding-1b              # load these at the start
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"chat","messages":[{"role":"user","content":"What is the capital of Japan?"}]}'
```

## Endpoints

| Endpoint | |
|---|---|
| `GET /v1/models` | Every model, whether it is loaded or ready |
| `POST /v1/chat/completions` | Streaming, tools, reasoning, images and audio in messages |
| `POST /v1/responses` | The Responses API (Codex CLI, OpenAI Agents SDK) |
| `POST /v1/completions` | Continue a prompt as it is |
| `POST /v1/embeddings` | Plus `input_type` (`query`/`document`) and `truncate` |
| `POST /v1/audio/transcriptions`, `/translations` | Cohere Transcribe 2.0 or Whisper (translations: Whisper); WAV, MP3, FLAC, Ogg, and the browsers' and phones' formats |
| `POST /v1/audio/speech` | Speech as MP3, WAV, FLAC (Opus, AAC with the platform's codecs) |
| `POST /v1/images/generations`, `/edits` | FLUX.2 klein and the other picture models; edits from up to 4 pictures |

OpenAI's own model names (`whisper-1`, `tts-1`, `gpt-image-1`, …) go to the default model of their kind, so a client set up for OpenAI works unchanged.

## Useful flags

| Flag | Default | |
|---|---|---|
| `--listen ADDR` | `127.0.0.1:8080` | Another address needs `--api-key` (or `--no-api-key`) |
| `--api-key KEY,...` | none | Keys a request must carry (`Authorization: Bearer`, `x-api-key`) |
| `--cors ORIGINS` | none | Web pages allowed to call it from a browser |
| `-m NAME,...` | `LFM3-1.7B` | Models loaded at the start and kept |
| `--default NAME,...` | | The model of each kind a request without `model` goes to |
| `--unload-after 10m` | `10m` | Let a model loaded at a request go after this long unused |
| `--think`, `--think-budget N` | the model's | Thinking, when a request does not say |
| `--idle 5m` | `5m` | AMD: give the NPU's memory back while idle |

Requests run one at a time. A prompt that begins like an earlier one is not read again, also after a restart (`--prompt-cache`).

Everything else: [SERVER.md](https://github.com/shibukawa/bonsaiai/blob/main/SERVER.md)
