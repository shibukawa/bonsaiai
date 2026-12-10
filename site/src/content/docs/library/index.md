---
title: Library
description: The Go package ai — declare the models an app needs, prepare them for the NPU, and join them into a pipeline.
sidebar:
  label: Overview
  order: 0
---

:::caution[Not settled yet]
The Go API is version 0: names and arguments may still change.
:::

The package `github.com/shibukawa/bonsaiai/ai` is for apps that combine models. An app declares the models it uses, prepares them ahead of time (download, convert, compile for the NPU) and then runs them with no network and no conversion. It shares the cache with the commands: a model one prepared, the other uses.

```sh
go get github.com/shibukawa/bonsaiai
```

## Declare, prepare, run

```go
// Names are uses, families or models, as in bonsaiai-chat models
var (
	stt = speech.Transcribe("transcribe")
	tr  = text.Translate("translate").
		At(16, "plamo3translate:2b"). // the 2B on machines of 16 GB and up
		At(32, "plamo3translate:8b")  // the 8B from 32 GB
	tts = speech.Speak("speech")

	app = ai.NewApp("interpreter", stt, tr, tts)
)

// Prepare: the plan downloads nothing; Run does the work
plan, err := app.Plan(ctx)
fmt.Println(plan.DownloadBytes(), plan.MemoryGB(), plan.Licenses())
err = plan.Run(ctx, func(p ai.Progress) { fmt.Println(p.Use, p.Stage, p.Message) })

// Run: a model that is not prepared is ai.ErrNotPrepared
rt, err := app.Open(ctx)
defer rt.Close()
t, err := stt.Get(ctx, rt)
res, err := t.Transcribe(ctx, pcm16k, speech.TranscribeOptions{})
```

## The packages

| Package | What it has | Page |
|---|---|---|
| `ai/text` | Chat (tools, JSON answers, images), translation, embeddings, decisions | [Text](/bonsaiai/library/text/) |
| `ai/imagegen` | Pictures from a prompt, edits from reference pictures | [Image generation](/bonsaiai/library/images/) |
| `ai/speech` | Transcription, speech, a VAD, WAV | [Speech](/bonsaiai/library/speech/) |
| `ai/sound` | Music, sound effects, pitch, notes (MIDI) | [Music and sound](/bonsaiai/library/sound/) |
| `ai/vision` | Depth, faces and head position, objects, poses, OCR, labels, cutouts | [Vision](/bonsaiai/library/vision/) |
| `ai/flow` | Joining models: batches, streams, a network | [Flow](/bonsaiai/library/flow/) |
| `ai/agent`, `ai/server` | Agents with tools, a voice assistant; the OpenAI API, ACP | [Agents and servers](/bonsaiai/library/agents-and-servers/) |
| `ai/cli` | Ready-made `models` (list, download, prepare) and `status` commands for your app | below |

## Habits that save memory

- **The line-up by memory.** A use picks the largest model the machine runs alone. With several models, keep the main one large and the others small with `At(gb, name)` and `As(gb)`.
- **One at a time.** `use.Release(rt)` unloads a model; `app.InTurns(a, b)` tells the plan that two large models never run together, so it counts only the larger.
- **Prepare first.** Nothing downloads or compiles while the app runs: `APP models prepare` does it before, and the app fails at start, naming what is missing.

## Your app's command line

`ai/cli` gives an app the commands that prepare its models and show the NPU, with no command line library: `cli.Run(ctx, app, os.Args[1:])`, or `ai/cli/konghelper` for kong.

```sh
myapp models            # the models, what they take together, what this machine has
myapp models download   # download and convert (no NPU needed)
myapp models prepare    # and compile for the NPU
myapp status            # the NPU and what uses it
```

## Where the models run

On macOS and Linux the models run by default in `bonsaiaid`, a per-user service shared by every Bonsai AI Engine program on the machine: the app's code is the same, its calls go over a local socket, and the NPU's compiled programs are kept in one place. To run them in the app's own process, import the engine (`import _ "github.com/shibukawa/bonsaiai/ai/engine"`, about 26 MB more in a Mac's binary) and set `BONSAIAI_DAEMON=off`; an app without the import fails with `off` ([USAGE_LIBRARY.md](https://github.com/shibukawa/bonsaiai/blob/main/USAGE_LIBRARY.md)).

Lower down, the package `bonsaiai` opens the NPU itself and runs compiled programs (Core ML packages, OpenVINO IR, AMD kernels). Details: [USAGE_LIBRARY.md](https://github.com/shibukawa/bonsaiai/blob/main/USAGE_LIBRARY.md), [developer guide](https://github.com/shibukawa/bonsaiai/blob/main/docs/developer-guide.md).
