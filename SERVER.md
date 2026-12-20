# bonsaiai-server: the APIs of the cloud's services

[日本語](SERVER.ja.md)

`bonsaiai-server` serves the NPU's models with the APIs of the cloud's services, for the programs written for them. For now it is the OpenAI API: for the chat and embedding models of [CHAT.md](CHAT.md), the transcription and speech models of [USAGE_AUDIO.md](USAGE_AUDIO.md) and the picture models of [USAGE_IMAGE.md](USAGE_IMAGE.md). The models run in bonsaiaid, as bonsaiai-chat's do.

## 1. Run it

```bash
go run ./cmd/bonsaiai-server
```

```bash
go run ./cmd/bonsaiai-server --listen 127.0.0.1:8080 -m LFM3-1.7B,plamo-embedding-1b
```

| Endpoint | |
|---|---|
| `GET /v1/models` | the models (below): their names (`LFM3-1.7B`, `plamo-embedding-1b`), `kind` (`chat` or `embedding`), `capabilities` (the features, for a model of `bonsaiai-chat models`), `available`, `loaded`, `status` (`loaded`, `loaded at its first request`, or `not available: ` and why), `default`, and for a model loaded `context_length`, and `dimensions` of an embedding model |
| `POST /v1/chat/completions` | `image_url` (data URLs) and `input_audio` parts for the models that read them (another model: 400, naming those that do; another type of part: 400; of a conversation with more than 16, the latest 16, the older ones a note), `stream` (SSE), `tools` and `tool_calls`, `reasoning_content`, `max_tokens`, `temperature`, `top_p`, `top_k`, `repetition_penalty`, `seed`, `stop`, `stream_options.include_usage` |
| `POST /v1/responses` | the Responses API (Codex CLI, the OpenAI Agents SDK): `input` (a text, or items: messages with `input_text`, `input_image`, `input_audio` and `output_text`, `function_call`, `function_call_output`, `reasoning`), `instructions`, `tools` of type `function` (others such as `web_search` are left out, and logged), `tool_choice`, `stream` (the response's events), `max_output_tokens`, `reasoning.effort`, `text.format`, `previous_response_id` and `store`, and the fields above that say how tokens are drawn. The output is a `reasoning` item (its text as `reasoning_text`), a `message` and a `function_call` per call; `GET /v1/responses/{id}` returns a response kept |
| `POST /v1/completions` | the legacy completions: the model continues `prompt` as it is, without its chat format (its beginning of sequence alone goes before it) and without thinking. `max_tokens` (16 when left out, as OpenAI's; `-1` until the cache is full), `stream`, `echo`, `stop` and the sampling fields; `suffix`, `n` and `best_of` above 1 and `logprobs` are refused |
| `POST /v1/embeddings` | `input` (a string or a list), `encoding_format` (`float` or `base64`), `dimensions` (only the model's 2048), and besides OpenAI's: `input_type` (`query` or `document`, [CHAT.md](CHAT.md) section 4) and `truncate` |
| `POST /v1/audio/transcriptions` | the transcription models (Cohere Transcribe 2.0 by default, Whisper by name): a multipart form with `file` (WAV, MP3, FLAC and Ogg Vorbis, decoded in Go; Opus in WebM or Ogg and AAC in M4A or ADTS, the browsers' and phones' recordings, decoded with the platform's codecs: AudioToolbox on macOS, Media Foundation on Windows, libopus and libavcodec or libfdk-aac on Linux, 501 `codec_unavailable` on a machine without them; any rate and channels), `model`, `language`, `response_format` (`json`, `text`, `verbose_json` with the segments, `srt`, `vtt`), `timestamp_granularities[]` (`segment`; `word` is refused). `prompt` and `temperature` are not read |
| `POST /v1/audio/translations` | the same, the text in English whatever the speech's language (Whisper's translate task: name Whisper, `model: whisper`; Cohere Transcribe does not translate and refuses it). whisper-large-v3-turbo, the Whisper of the definitions, was fine-tuned on transcription alone and mostly writes the speech's own language: Japanese came back in Japanese on M3, as with `bonsaiai-audio transcribe --translate` |
| `POST /v1/chat/completions` with `modalities: ["text", "audio"]` | the answer spoken too, as in OpenAI's: `audio.voice` (as `/v1/audio/speech`'s), `audio.format` (`wav` by default, `mp3`, `flac`, `opus`, `aac`, `pcm16`; a stream's is `pcm16`), and besides OpenAI's `audio.model` (the speech model; the default of the kind when left out) and `audio.language` (else the answer's letters': Japanese, Korean, Chinese, else the model's English). The chat model writes the answer and the speech model says it, sentence by sentence once it is written, its Markdown left out. Without `stream`, `message.audio` is `{id, data (base64), expires_at, transcript}` and `content` null; with it, the answer comes as `audio.transcript` deltas, then each sentence's speech as an `audio.data` delta. An answer of tool calls alone is not spoken; a server without a speech model answers 404. `-m LFM3-Omni-2B,speech` serves both |
| `POST /v1/audio/speech` | `model`, `input`, `voice` (a female or a male voice: OpenAI's `echo`, `onyx`, `fable`, `ash`, `ballad` and `verse` are male), `response_format` (`mp3`, the default as in OpenAI's, mono at 64 kbit/s; `opus` in Ogg and `aac` in ADTS with the platform's codecs, 501 `codec_unavailable` without; `wav` and `flac` at the model's rate; `pcm`: 16 bit little endian mono at 24 kHz, as OpenAI's), `speed` (a model that paces its speech: Supertonic), and besides OpenAI's `language` and `seed` |
| `POST /v1/images/generations` | `model`, `prompt`, `n` (up to 10, drawn together where the model does), `size` (`WIDTHxHEIGHT`, drawn at the model's size nearest it in shape, or `auto`), `response_format` (`b64_json`, the default here, or `url`: kept here for an hour, the latest 32, at `/v1/images/files/NAME`), `output_format` (`png` or `jpeg`), `output_compression`, and besides OpenAI's `seed`, `steps`, `negative_prompt` and `guidance`. `quality`, `style` and `moderation` are not read; a transparent `background` is refused |
| `POST /v1/images/edits` | the same as a multipart form, with the pictures to edit or compose from in `image` (or `image[]`, up to 4: "image 1", "image 2" in the prompt), on a model that edits (FLUX.2 klein); `mask` is refused |

- `--think` (default: the model's definition) decides whether the model thinks; a request changes it with `reasoning_effort` (none, minimal and low turn it off, medium and high on) or `chat_template_kwargs.enable_thinking`
- `--think-budget` (default 1024) is the most tokens of thinking: past it, the thinking is closed with a sentence saying so and the model answers from what it has thought. A small model otherwise thinks for thousands of tokens (minutes at 64 ms a token), and an agent waits meanwhile; the log says `thinking cut` when it happened. `0` leaves the thinking unbounded
- Requests run one at a time. The beginning a prompt shares with an earlier one is not read again, and `usage.prompt_tokens_details.cached_tokens` says how much. When another conversation comes in between, up to two long conversations are kept aside and come back
- The prompts read are also kept on disk (`--prompt-cache`, `~/Library/Caches/bonsaiai/prompts` by default). After a restart, a prompt that begins like one of them comes back from disk at the last mark inside the shared beginning (a mark every 512 tokens and at the end of each prompt) and only the rest is read; the log says `N tokens from the prompt store`. Up to 4 sequences of 1024 tokens or more are kept per model and conversion, about 19 KiB per token for LFM3-1.7B (12 KiB of keys and values of the full attention layers per token, and 3.5 MB of rings, windows and logits per mark; 145 MB for the 7.9K tokens of OpenCode's first request), the least recently used going first. On an M3, that request reads in 14.6 seconds cold and comes back from the store in 0.2 seconds. `--prompt-cache off` turns it off
- Generation stops when the model starts going round in circles: one short pattern over and over, or the same lines (or runs of tokens) coming back a third time and more, which a small model asked what it does not know falls into ("- Gifu? Already." "- Mie? Already." ...). An answer that writes out its draft once more is not stopped. In the thinking, the thinking is closed as at `--think-budget` and the model answers; the log says `stopped repeating itself` or `thinking cut going round in circles`
- `seed` left out (or 0) draws a new one per request. The response (each chunk of a stream too) says which in `seed`, as does the log, so that a request with that `seed` gives the same answer again
- `--dump DIR` saves each request, its prompt and the generated text, for finding out what a client sends
- OpenAI's own model names (`whisper-1`, `gpt-4o-transcribe`, `tts-1`, `tts-1-hd`, `gpt-4o-mini-tts`, `dall-e-2`, `dall-e-3`, `gpt-image-1`) go to the default of their kind, so that a client set up for OpenAI works as it is
- The models of `-m` are loaded at the start and kept. The other chat, embedding, transcription, speech and picture models of the definitions are listed too (`--no-others`: not): those ready here (downloaded and prepared) are loaded at the first request that names one and let go after `--unload-after` (10 minutes) without a request; the others are listed with `"available": false` and why (`not downloaded (about 1.2 GB; bonsaiai models prepare NAME downloads and prepares it)`), and a request that names one answers 404 with the code `model_not_available`. Nothing is downloaded for a request: `bonsaiai models prepare NAME` does that. Two models loaded at once take the memory of both. AMD's NPU holds only a few models' programs at once (on aix1, Whisper and Supertonic left no room for Anima): when a model's programs find no room, the other models loaded that no request uses and that can be loaded again (all but the chat and embedding models of `-m`) are let go and the request runs once more; the log says `let NAME go: the NPU had no room for NAME`, and they are loaded again at their next request (Supertonic in 0.3 s)
- A request goes to the model its `model` names (ignoring case, or a use or a family that picks it) among the endpoint's kind; one that names none goes to the default of the kind, `--default NAME,...` (a model of each kind), else the first of the kind in `-m`, else the one the kind's use picks for the machine (`transcribe`, `speech`, `image`). When only one model of the kind is available, it answers whatever the name; with several, an unknown name answers 404. A model of the other kind (`plamo-embedding-1b` on `/v1/chat/completions`) is an error, and so is an endpoint with no model of its kind
- The Responses API keeps the latest 64 responses in memory (not with `"store": false`) for `previous_response_id`, which continues one's conversation; its `instructions` are not carried over, as in OpenAI's. A restart forgets them

```bash
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"lfm3","messages":[{"role":"user","content":"What is the capital of Japan?"}]}'
```

## 2. Options

| Option | Default | |
|---|---|---|
| `--listen ADDR` | `127.0.0.1:8080` | the address to serve at. One other than the machine's own (`127.0.0.1`, `localhost`, `::1`; `:8080` and `0.0.0.0` are every address) is refused without `--api-key`, or `--no-api-key` |
| `--api-key KEY,...` | none (`BONSAIAI_SERVER_API_KEY`) | API keys a request must carry one of: `Authorization: Bearer KEY`, as OpenAI's clients send their key (their `OPENAI_API_KEY`), or `x-api-key` / `api-key`; without one a request answers 401 (`invalid_api_key`). `/health`, a browser's CORS preflight and the pictures' URLs (random names) need none |
| `--api-key-file FILE` | none | more keys, one a line (`#` for a comment) |
| `--no-api-key` | | serve at another address without a key: anyone who reaches it runs the models |
| `--cors ORIGINS` | none | the origins of the web pages that may call the API from a browser (`http://localhost:3000`), or `*` |
| `-m`, `--model NAME,...` | `LFM3-1.7B` | the models loaded at the start and kept, of any kind above: names of the definitions (`bonsaiai-chat models`, `bonsaiai-audio`, `bonsaiai-image`), uses or families (`transcribe`, `speech`, `image`), or repositories `OWNER/NAME`. Prepare them first (`bonsaiai models prepare NAME`): one that is not here is an error, except on a builder (a source with `?writeback=true`, [CHAT.md](CHAT.md)), which makes it ready (asked on a terminal; `--yes-download` does not ask). Empty (`-m ""`) for none |
| `--default NAME,...` | the first of each kind of `-m`, else the kind's use | the models a request that names none goes to: one of each kind |
| `--others`, `--no-others` | on | list the other models of the definitions of these kinds |
| `--unload-after DURATION` | `10m` | let a model loaded at a request go after this long without one (`0`: keep it) |
| `--think`, `--no-think` | the model's definition | whether a chat model thinks when a request does not say |
| `--think-budget TOKENS` | `1024` | the most tokens of thinking (`0`: no limit) |
| `--dump DIR` | none | save each chat request, its prompt and the generated text |
| `--backend NAME` | `BONSAIAI_BACKEND`, else the NPU found | `coreai`, `intel`, `levelzero`, `openvino` |
| `--prompt-cache DIR` | prompts in the cache | keep the prompts read on disk (`off`: not) |
| `--idle DURATION` | `5m` | AMD's NPU: give the NPU's memory back after this long without a request |
| `--models FILES` | none | more definition files (models.yaml's form) |

How a chat model is converted (`--context`, `--paged`, `--package`, ...) is bonsaiai-chat's: convert it there first (`bonsaiai-chat -m NAME --context ...`), or write a definition of your own in a `--models` file. `bonsaiai-chat serve`, which served this API before, is gone; `bonsaiai-agent opencode` still runs the server for OpenCode by itself.

