---
title: How BonsaiAI works
description: The parts of BonsaiAI and how they fit — the commands and apps, bonsaiaid, the model cache, and a backend for each NPU.
sidebar:
  label: How it works
  order: 0
---

BonsaiAI is four layers. Each user's programs share the lower three.

| Layer | What it is |
|---|---|
| **Commands and apps** | `bonsaiai-chat`, `bonsaiai-image`, `bonsaiai-audio`, `bonsaiai-server`, and apps built on the Go package `ai`. They ask for a model by use (`chat`, `translate`, `image`) and draw what comes back. |
| **bonsaiaid** | One process per user that owns the NPU and the models: it downloads and prepares them, loads them once for every program, and passes the NPU from one call to the next. [More](/bonsaiai/architecture/bonsaiaid/) |
| **The model store** | One cache on the disk. Models come converted for this machine's NPU from BonsaiAI's repositories on Hugging Face, or from a cache in your network (S3, NFS, WebDAV). [More](/bonsaiai/architecture/model-data/) |
| **A backend for each NPU** | Apple's Neural Engine through Core AI, AMD's XDNA through the `amdxdna` driver, Intel's NPU through Level Zero, Qualcomm's Hexagon through QNN. Written in Go with no cgo; the vendor's libraries are loaded at run time. |

## What it holds to

- **The NPU only.** A model that would run partly on the CPU or the GPU is refused before it runs. The exceptions are explicit: tiny models AMD's NPU runs slower than the CPU, and the experts of the large mixture-of-experts models.
- **No Python on the user's machine.** Models come converted for each NPU from BonsaiAI's repositories on Hugging Face. BonsaiAI's own converters are in Go; only AMD's kernels need AMD's Python tools, when a model has no published conversion.
- **Picked by memory.** A use names what the program needs; the machine's memory picks the model ([Models](/bonsaiai/models/)).
- **Prepared ahead, run offline.** Downloading happens when a model is prepared; a prepared model runs without the network.
- **Memory first.** Large models run a part at a time, and what is not used is given back ([the front page](/bonsaiai/) shows a picture model in 1.9 GB).
