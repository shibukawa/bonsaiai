---
title: NPUs
description: What each NPU computes in, which weight formats Bonsai AI Engine uses on it, and what does not work well yet.
---

Every NPU is different: what it computes in, which compressed weights it reads at full speed, and where it falls short. Bonsai AI Engine converts each model into the form each one reads fastest.

| | Apple Neural Engine | AMD XDNA | Intel NPU | Qualcomm Hexagon |
|---|---|---|---|---|
| Computes in | fp16 | int8, int16, bf16; BFP16 on XDNA2 | fp16 (int8 for quantized models) | fp16; int8 weights on 16 bit activations |
| Weights Bonsai AI Engine uses | 4, 6, 8 bit lookup tables; int8 | 4, 6, 8 bit; MXFP4; BFP16 | int4, int8 | int8; fp16 |
| What Bonsai AI Engine hands it | Core AI programs, written in Go | Kernels built with AMD's IRON; AMD FastFlowLM's overlays for Qwen4-35B-A3B (from 48 GB) and FrogNano-4B | OpenVINO IR, written in Go | QNN graphs, lowered in Go; most language models moving to ggml-hexagon (llama.cpp's kernels) |
| Compiled | on the Mac, at first load | ahead, on the exporting machine | by the driver, at first load | by the driver at first load; chat models ahead |

## Apple (M1 and later)

**Weights.** Lookup tables (palettes) of 16, 64 or 256 values per 16 output rows: `lut4`, `lut6`, `lut8`. They run at a speed that follows their bytes. Linear `int8` with one scale a row runs too; int4 with scales per block (llama.cpp's Q4_0) does not, it goes to the CPU.

| Model | Format |
|---|---|
| LFM3-1.7B, Gemma 4 E2B | lut6 |
| LFM3-VL/Audio/Omni, PLaMo 3 Translate 0.8B and 2B, embeddings, Cohere Transcribe 2.0, Whisper | lut8 (4 bits spoil their answers or embeddings) |
| PLaMo 3 Translate 8B | lut4 |
| FLUX.2 / FLUX.3 klein | lut8 for the text encoder and the DiT, fp16 for the VAE |
| Experts of MoE models: gpt-oss-20b (MXFP4), Qwen4-35B-A3B (2 bits on 16 GB, 3 on 24 and 32 GB, MXFP4 from 48 GB) | on the CPU; the rest on the Neural Engine |

**Tips**
- The Neural Engine's memory belongs to its driver: Activity Monitor does not show it in the process. The commands print it after loading.
- Small work goes to the CPU anyway: under about 200 MFLOP a call, the Neural Engine's fixed cost per call is larger than the work.
- Above that, it is 2–3 times faster than the CPU at a quarter of its energy (M3).

**Not good yet**
- **The first run compiles on the Mac, and it is long.** FLUX.2 klein takes about 40 minutes the first time, FLUX.3 klein about 50; an M1 takes longer. Bonsai AI Engine has a way to ship programs compiled ahead (prebuilt), but it is paused for now: Apple's offline compiler crashes for some chips (M1 Pro/Max/Ultra, M2 Pro/Ultra, M3 Pro/Max/Ultra) and fails for M6, and some prebuilt programs are slower or do not finish on the device. Once Apple fixes these, the first run will wait for nothing but the download.
- macOS compiles one program at a time for the whole machine, and its finishing service waits 10 s or more between programs: many small programs add up.
- With less than about 25 GB free on the disk, macOS deletes the compiled programs, and the next start compiles again.
- Chat, image and audio need macOS 27 (Core AI). There is no iOS build.
- On an M1, an edit's 1024 × 1024 reference picture is read at 512 × 512 (the M1's compiler gets that program wrong).

The issues reported to Apple and their workarounds: [docs/known-issues.md](https://github.com/shibukawa/bonsaiai/blob/main/docs/known-issues.md) (Japanese).

## AMD Ryzen AI (XDNA)

**Weights.** Chat models are `q4` by default: the MLP and output matrices in 4 bits, the attention in 8. gpt-oss-20b keeps its MXFP4 experts as they are; Qwen4-35B-A3B's experts are 2 bits on 16 GB, 3 on 24 GB and 4 from 48 GB. Anima's DiT is 8 bit; FLUX.3 klein's DiT is BFP16.

**Tips**
- Buffers are pinned and cannot be swapped out. The chat commands and the server give them back after `--idle` (5 minutes) without a request; the next one loads again in 1–2 s.
- MoE models keep only some experts on the NPU (`--expert-places`) and read the others from the disk when chosen: gpt-oss-20b in 6.4 GiB instead of 12.0 (its keys and values on the host, so a context of 65536 there, 131072 from 24 GB); Qwen4-35B-A3B keeps 48 of each layer's 256 on 16 GB.
- Qwen4-35B-A3B from 48 GB and FrogNano-4B run on AMD FastFlowLM's overlays (Powered by [FastFlowLM](https://github.com/ROCm/FastFlowLM)), which keep the array as it is between steps: Qwen4-35B-A3B 6.4 → 12.7 tokens/s and a prompt of 1442 tokens 17.9 → 6.6 s; FrogNano-4B 21.5–31.8 tokens/s (62 on a code edit with drafts), a prompt of 1560 tokens in 1.4 s (Ryzen AI 9 365).
- Switching between operations is costly on this NPU, so tiny models are faster on the CPU: face detection, small object detection, OCR, pitch and notes run there. ONNX Runtime, if installed (`BONSAIAI_ONNXRUNTIME`), makes them faster.

**Not good yet**
- Models come converted from Bonsai AI Engine's repositories on Hugging Face. A model with no published conversion is converted on the machine, which needs AMD's IRON (Python, mlir-aie) once; share the result with a cache in your network (`BONSAIAI_MODEL_SOURCE`).
- Checked on Strix Point (XDNA2) only. Windows is written but untested.

:::caution[XDNA1 (Phoenix, Hawk Point) is untested: please try it and tell us]
XDNA1 runs programs of another kind on its NPU (no full ELF: an xclbin per operator on 4 columns). LFM3-1.7B alone is built ahead for XDNA1 and published, and on an XDNA1 machine the commands see the NPU and download that one. The same kind of export answers correctly on XDNA2, but none has run on an XDNA1 machine yet. The other models still have parts made for 8 columns and cannot be made for XDNA1 yet. How to try it and report: [Install](/bonsaiai/install/#amd-ryzen-ai-linux).
:::
- Linux's in-tree driver has no NPU power sensor: energy is read for the whole package.

## Intel Core Ultra

**Weights.** `int4` (symmetric, one scale a row or per 128 inputs) and `int8`. Embedding models stay in int8: 4 bits spoil their sentence embeddings.

**Tips**
- The driver compiles the IR when a model is loaded; the result is kept in the cache, so later starts are quick.

**Not good yet**
- The only real machine so far is a Core Ultra 5 135U (Meteor Lake) on Windows 11: `bonsaiai-dev report`, chat (LFM3-1.7B), the agent and translation (PLaMo 3 Translate 0.8B). Linux on real hardware, the other generations (Lunar Lake, Arrow Lake, Panther Lake and more) and the other models (image generation too) are checked only against a simulated driver and OpenVINO's CPU. Reports are welcome ([Install](/bonsaiai/install/#intel-core-ultra-linux-windows)).

## Qualcomm Snapdragon X (Windows on Arm)

How the Hexagon NPU works and why the two paths (QNN and ggml-hexagon): [Snapdragon and Hexagon](/bonsaiai/architecture/qualcomm/).

**Weights.** The HTP takes int8 and int4 weights with one scale a row (not scales by block). Chat, translation, speech's text model and the image generators' text encoders and DiTs are int8 weights on 16 bit activations, their ranges calibrated at the conversion; Cohere Transcribe is int8 weights alone; the vision models, the audio encoders, the VAEs, music, pitch, notes and sound effects are fp16. int4 is too coarse for small models.

**Tips**
- The chat models come as packages compiled ahead for each HTP (`qnn-v81`, `qnn-v73`): with one in a source, no compile on the machine. Other models compile at their first load, and the compiled contexts are kept.
- Fast for chat: on a Snapdragon X2 Plus LFM3-1.7B answers at about 46 tokens/s, Gemma 4 E2B at 31 and PLaMo 3 Translate 0.8B at 57–66, ahead of an M1; FrogNano-4B at 22–26 on code.
- The HTP shares no weights between graphs: each image size set, each edit set and the sound effects' 60-second window is a program of its own, so the exports are larger than on a Mac.

**Not good yet**
- Windows on Arm only (Linux would need Qualcomm's whole runtime).
- Checked on a Snapdragon X2 Plus (V81) only.

:::caution[The first Snapdragon X (V73) is untested: please try it and tell us]
Packages compiled ahead for the first Snapdragon X (X Elite, X Plus, Hexagon V73) are built and published too, but none has run on a V73 machine, and whether its driver reads them is not known (if it does not, the machine compiles the models itself, which takes a while). How to try it and report: [Install](/bonsaiai/install/#snapdragon-x-windows-on-arm).
:::
- Image generation compiles for long on the first run (FLUX.2 klein about 45 minutes, its edits about 2.5 hours more; Ming-Image about an hour, its edits about 11 hours) and is slower than on AMD (FLUX.2 klein 45 s at 1024 × 1024 against 29 s).
- Gemma 4's images and audio do not run on the HTP; conversations past 32K tokens are not done yet.

## Everywhere

- **WSL2 sees no NPU.** Run on Windows itself or on native Linux.
- **The first run of a model downloads it**: its conversion for this NPU from Bonsai AI Engine's repositories on Hugging Face (12.5 GB for FLUX.2 klein on AMD). A cache in your network makes it once for all your machines.
- **The Go library API is not settled** ([Library](/bonsaiai/library/)).
