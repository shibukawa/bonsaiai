# BonsaiAI

[日本語](README.ja.md)

Commands, written in Go without cgo, that run the NPU built into the CPU (a Go library is planned). The aim is to run small models on little power.

- In the default strict mode, a model that does not run on the NPU alone is an error before it runs. Nothing falls back to the CPU or the GPU silently
- The only dependencies are [purego](https://github.com/ebitengine/purego) and golang.org/x/sys. The user's machine needs no Python

| Platform | Backend | Status |
|---|---|---|
| macOS (Apple Silicon) | Core AI on macOS 27 (bonsaiai-chat, -image and -audio run on Core AI alone); Core ML for packages of your own | Done. Checked on M1, M2 and M3 |
| Linux / Windows (Intel Core Ultra) | Level Zero (OpenVINO IR) | Done. Only some models run on the hardware so far |
| Linux (AMD Ryzen AI) | amdxdna ioctl (exports from IRON / mlir-aie) | Done. Checked on a Ryzen AI 9 365 (Strix Point) |
| Windows (AMD Ryzen AI) | XRT (xrtshim) | Done. Untested on Windows |
| Windows on Arm (Qualcomm Snapdragon X) | llama.cpp's ggml-hexagon (GenieX's libraries, in the release) for most models; QNN (its front end built in; the NPU driver's runtime) for the rest | Done. Checked on a Snapdragon X2 Plus: chat, translation, image generation, speech, transcription, vision ([docs/design/qualcomm.md](docs/design/qualcomm.md)) |
| WSL2 | none | Not supported (the NPU is not visible) |

## Try it

```bash
go install github.com/shibukawa/bonsaiai/cmd/...@latest   # the commands, into ~/go/bin (or the releases' installers: Windows, .deb, .rpm)
brew install shibukawa/tap/bonsaiai                        # or on a Mac and Linux, the release's, with no Go
bonsaiai-chat "What is the capital of Japan?"     # the first run asks, then downloads the model for the NPU
bonsaiai-chat models                              # the models, and which one this machine picks
bonsaiai-dev report -o report.md                  # check that bonsaiai runs this machine's NPU
```

The commands run their models in bonsaiaid ([docs/design/bonsaiaid.md](docs/design/bonsaiaid.md)), which a command starts when none runs; `bonsaiai service install` starts it with the system, and `bonsaiai ui` opens its web page (the models, their downloads, what it holds: [docs/design/bonsaiaid-web.md](docs/design/bonsaiaid-web.md)). On Windows the [releases](https://github.com/shibukawa/bonsaiai/releases) have an installer (`.msi`, for the user, no administrator) and a zip; on Linux a `.deb` and an `.rpm` (into `/usr/bin`) and a tar.gz. Their Mac archive is not signed: after a browser download, `xattr -dr com.apple.quarantine` on the unpacked folder lets macOS run it (Homebrew needs nothing).

Setup: [Apple](INSTALL_APPLE.md), [Intel](INSTALL_INTEL.md), [AMD](INSTALL_AMD.md), [Qualcomm](docs/design/qualcomm.md).

## Commands

| Command | What it does | Guide |
|---|---|---|
| `bonsaiai-chat` | Chat, translation, embedding search (`search`), typed judgments (`systemone`) | [CHAT.md](CHAT.md); AMD: [USAGE_LLM_AMD.md](USAGE_LLM_AMD.md) |
| `bonsaiai-agent` | A coding agent in the terminal, for an editor (`acp`), and OpenCode on the models (`opencode`) | [CHAT.md](CHAT.md) (sections 6 to 8) |
| `bonsaiai-server` | The OpenAI compatible API (chat completions, responses, completions, embeddings, audio transcriptions and speech, images), listing every model of those kinds and loading them when asked for | [SERVER.md](SERVER.md) |
| `bonsaiai-image` | Image generation (FLUX.2 klein, FLUX.3 klein, Anima) and editing (FLUX.2 klein), depth, faces, objects, poses, text (OCR), labels, cutouts | [USAGE_IMAGE.md](USAGE_IMAGE.md) |
| `bonsaiai-audio` | Music and sound effects, speech, transcription, pitch, notes | [USAGE_AUDIO.md](USAGE_AUDIO.md) |
| `bonsaiai` | The NPU's status and what uses it (`status`), a draft issue about a command that failed (`issue`), the cache of models: what it holds, the disk's free space, removing what is not used (`cache`, `cache prune`, `cache clear`), the memory a model runs as (`memory`) | [docs/cache-sharing-design.md](docs/cache-sharing-design.md) 7.7, 7.8 |
| `bonsaiai-dev` | Checks, NPU measurements (`probe`), model conversion and comparison | [USAGE_DEV.md](USAGE_DEV.md), [PROBE.md](PROBE.md) |

`-m` takes a model's name (`-m gemma-4-E2B-it`), a family (`-m gemma4`) or a use (`-m translate`); a family or a use picks the model that fits the machine's memory. The models come from the embedded [models.yaml](models.yaml), and a file of your own adds or replaces them ([docs/model-table.md](docs/model-table.md)). To run a model beside other programs on a machine of more memory, `bonsaiai memory LFM3-1.7B 8` runs it the 8 GB way in every command.

When a command fails, `bonsaiai issue` writes a draft issue about it: the command, its error, the end of its log and this machine's NPU (`bonsaiai status`). The home folder, the user's and the machine's names, the sources' addresses and tokens are hidden, and a prompt given on the command line is replaced by its length. It opens GitHub's page of a new issue with the draft filled in; nothing is sent until you press the button there.

## As a library (planned)

The Go library API is planned and not settled yet. Its current shape is in [USAGE_LIBRARY.md](USAGE_LIBRARY.md).

## Documents

- [MODEL.md](MODEL.md): the recommended model for each use and amount of memory
- [MODEL_ARCHITECTURE.md](MODEL_ARCHITECTURE.md): the data types each NPU computes in, and how models are prepared
- [CLOUD_AI_COMPATIBILITY.md](CLOUD_AI_COMPATIBILITY.md): which features of cloud AI APIs BonsaiAI can take over
- [docs/design/README.md](docs/design/README.md): design notes and measurements (Japanese)

## Tests

```bash
CGO_ENABLED=0 go test ./...
```

## Contributing

Pull requests are taken from the collaborators only; bugs and requests are welcome as issues ([CONTRIBUTING.md](CONTRIBUTING.md)).

## License

[Apache-2.0](LICENSE). Model weights follow their own licenses. Qwen4-35B-A3B's prompts and decode
steps on AMD's NPU (from 48 GB) run AMD FastFlowLM's overlays, built from its MIT-licensed developer kit
([internal/llm/flmdec/overlay](internal/llm/flmdec/overlay)): Powered by
[FastFlowLM](https://github.com/ROCm/FastFlowLM).
