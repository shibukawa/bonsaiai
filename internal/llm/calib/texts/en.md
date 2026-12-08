# BonsaiAI

[日本語](README.ja.md)

Commands, written in Go without cgo, that run the NPU built into the CPU (a Go library is planned). The aim is to run small models on little power.

- In the default strict mode, a model that does not run on the NPU alone is an error before it runs. Nothing falls back to the CPU or the GPU silently
- The only dependencies are [purego](https://github.com/ebitengine/purego) and golang.org/x/sys. The user's machine needs no Python

| Platform | Backend | Status |
|---|---|---|
| macOS (Apple Silicon) | Core ML (and Core AI on macOS 27; bonsaiai-image and bonsaiai-audio run on Core AI alone) | Done. Checked on M1 and M3 |
| Linux / Windows (Intel Core Ultra) | Level Zero (OpenVINO IR) | Done. Only some models run on the hardware so far |
| Linux (AMD Ryzen AI) | amdxdna ioctl (exports from IRON / mlir-aie) | Done. Checked on a Ryzen AI 9 365 (Strix Point) |
| Windows (AMD Ryzen AI) | XRT (xrtshim) | Done. Untested on Windows |
| WSL2 | none | Not supported (the NPU is not visible) |

## Try it

```bash
go run ./cmd/bonsaiai-chat "What is the capital of Japan?"   # the first run downloads the model and converts it for the NPU
go run ./cmd/bonsaiai-chat models                             # the models, and which one this machine picks
go run ./cmd/bonsaiai-dev report -o report.md                 # check that bonsaiai runs this machine's NPU
```

Setup: [Apple](INSTALL_APPLE.md), [Intel](INSTALL_INTEL.md), [AMD](INSTALL_AMD.md).

## Commands

| Command | What it does | Guide |
|---|---|---|
| `bonsaiai-chat` | Chat, translation, a coding agent (`agent`, and `acp` for an editor), embedding search (`search`), typed judgments (`systemone`) | [CHAT.md](CHAT.md); AMD: [USAGE_LLM_AMD.md](USAGE_LLM_AMD.md) |
| `bonsaiai-server` | The OpenAI compatible API (chat completions, responses, completions, embeddings, audio transcriptions and speech, images), listing every model of those kinds and loading them when asked for | [SERVER.md](SERVER.md) |
| `bonsaiai-image` | Image generation (FLUX.2 klein, FLUX.3 klein, Anima) and editing (FLUX.2 klein), depth, faces, objects, poses, text (OCR), labels, cutouts | [USAGE_IMAGE.md](USAGE_IMAGE.md) |
| `bonsaiai-audio` | Music and sound effects, speech, transcription, pitch, notes | [USAGE_AUDIO.md](USAGE_AUDIO.md) |
| `bonsaiai` | The NPU's status and what uses it (`status`), a draft issue about a command that failed (`issue`), the cache of models: what it holds