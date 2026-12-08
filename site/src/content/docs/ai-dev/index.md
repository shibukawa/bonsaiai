---
title: For AI developers
description: Bringing a new model to Bonsai AI Engine's NPUs — porting its structure, converting and quantizing it, checking it against the reference, and putting it in the catalog.
sidebar:
  label: Overview
  order: 0
---

This part is for people who add models to Bonsai AI Engine or tune how they run: porting a structure, choosing the weight format for each NPU, measuring, and publishing the conversion. Users and app developers do not need it.

**A model of a structure Bonsai AI Engine already runs** (a fine-tune, a distillation, a new release) needs no code: [Add a model](/bonsaiai/ai-dev/add-a-model/) takes it from Hugging Face with a definition alone. The steps below are for a model that needs more.

## How a model gets in

| Step | What | Where to read |
|---|---|---|
| 1. On paper | Will it fit and be fast? Weight bytes, the memory each NPU has, the KV cache | [model-fit.md](https://github.com/shibukawa/bonsaiai/blob/main/docs/model-fit.md) |
| 2. Structure | Port the architecture to Go and check it against Hugging Face's, layer by layer, on the CPU | [MODEL_ARCHITECTURE.md](https://github.com/shibukawa/bonsaiai/blob/main/MODEL_ARCHITECTURE.md), [`bonsaiai-dev`](/bonsaiai/ai-dev/bonsaiai-dev/) `convert`, `check` |
| 3. Each NPU | Apple: Core AI programs written in Go. AMD: kernels built with IRON (`tools/amd`). Intel: OpenVINO IR written in Go. Qualcomm: the same programs lowered to QNN graphs in Go | [amd-npu-models.md](https://github.com/shibukawa/bonsaiai/blob/main/docs/amd-npu-models.md), [intel-npu-models.md](https://github.com/shibukawa/bonsaiai/blob/main/docs/intel-npu-models.md) |
| 4. Quantization | The format each NPU reads fastest, chosen by what the answers lose, not by weight error | [NPUs](/bonsaiai/npus/), `bonsaiai-dev formats` |
| 5. Measure | Memory (pinned and resident), speed, energy | `bonsaiai-dev probe`, `powerbench`, `BONSAIAI_ENERGY` |
| 6. Catalog | An entry in `models.yaml` (use, machine, memory, license), a recipe in `model-recipes.yaml`, the conversion put in the sources and pinned | [Model definitions](/bonsaiai/ai-dev/definitions/) |

The order matters: the [checklist for a new model](https://github.com/shibukawa/bonsaiai/blob/main/docs/design/new-model-checklist.md) lists what was found late with the models so far, in the order to check it.

## The rules

- **Power over speed.** Work stays on the NPU even when moving a piece to the CPU would be a little faster. The GPU is never used.
- **Read fewer bytes.** Reading weights is most of a token's energy: fewer bits, fewer programs, mixture of experts.
- **Measure against the reference.** Compare the conversion with the original model (`tools/ref` saves its activations), on the answers, not only on the weights.

## Where the notes are

- [docs/design/](https://github.com/shibukawa/bonsaiai/tree/main/docs/design): design notes and measurements by topic (Apple's Neural Engine, AMD, quantization, image models, MoE, memory and power).
- [docs/known-issues.md](https://github.com/shibukawa/bonsaiai/blob/main/docs/known-issues.md): the vendor issues worked around, and what to do when they are fixed (Japanese).
