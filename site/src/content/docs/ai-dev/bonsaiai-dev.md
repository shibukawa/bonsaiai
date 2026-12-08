---
title: bonsaiai-dev
description: For developers — the installation report, NPU measurements, model conversion and checks against a reference.
sidebar:
  order: 1
---

Commands for checking that Bonsai AI Engine runs, measuring an NPU, and converting and checking models. Most users need only `report`.

## Check the machine

```sh
bonsaiai-dev report -o report.md     # every NPU, with the bundled test models
bonsaiai-dev info                    # the NPUs Bonsai AI Engine can use
```

`report` compiles small test models for each NPU found, compares them with fp32 references, times them and writes Markdown to paste into an issue. It exits with 2 when a check fails and 1 when no NPU is found.

## Measure the NPU

```sh
bonsaiai-dev probe                   # LLM-shaped models: speed per weight format, the size limit
bonsaiai-dev powerbench              # Mac: energy per call with powermetrics (asks for sudo once)
```

`probe` builds models in Go and needs nothing else, so it runs from `go run github.com/shibukawa/bonsaiai/cmd/bonsaiai-dev@latest probe` on a machine without a checkout. Results so far: [PROBE.md](https://github.com/shibukawa/bonsaiai/blob/main/PROBE.md).

## Convert and check models

```sh
bonsaiai-dev convert -config config.json -weights model.safetensors -o out.mlpackage -seq 32
python tools/ref/ref_logits.py build/lfm3 build/lfm3/ref --seq 32     # a reference from Transformers
bonsaiai-dev check -config build/lfm3/config.json -weights build/lfm3/model.safetensors -ref build/lfm3/ref
bonsaiai-dev formats                 # compare weight formats: agreement, perplexity, time
```

`convert` builds a known architecture's graph in Go from its `config.json` (LFM3, Gemma 4, gpt-oss, Qwen4-MoE, PLaMo 3, Cohere Transcribe, Whisper, …; `convert -archs` lists them) and writes a Core ML package, or OpenVINO IR with `-backend intel`. `check` runs it on the CPU layer by layer against the reference, so the first wrong layer stands out; no Mac is needed.

## Commands

| Command | What it does |
|---|---|
| `report` | Check every NPU and write a report for an issue |
| `info` | List the NPUs, and where a model's operations would run |
| `probe` | Measure the NPU with generated models |
| `powerbench` | Mac: the energy of Core ML models |
| `convert`, `check`, `generate`, `formats` | Convert a checkpoint, check it, write text with it, compare formats |
| `prebuild` | Mac: compile Core AI programs ahead of time |
| `mxfp4`, `lowbit`, `ngram` | Mixture-of-experts checkpoints (Qwen4-35B-A3B): experts in MXFP4, or 2 and 3 bit packs; the n-gram embedding table |
| `agentbench` | Measure the coding agent on Exercism's exercises with a model |
| `models inspect`, `models new`, `models verify`, `models check` | Add a model from Hugging Face by a definition alone ([Add a model](/bonsaiai/ai-dev/add-a-model/)); see the definitions merged ([Model definitions](/bonsaiai/ai-dev/definitions/)) |
| `models fetch`, `models package` | Bring or make models' conversions for an NPU, on any machine |
| `sources list`, `sources ls`, `sources import` | The shared places models are read from and written to |

Everything else: [USAGE_DEV.md](https://github.com/shibukawa/bonsaiai/blob/main/USAGE_DEV.md)
