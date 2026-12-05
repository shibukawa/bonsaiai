---
title: NPUs
description: What each NPU computes in, which weight formats Bonsai AI Engine uses on it, and what does not work well yet.
---

Every NPU is different: what it computes in, which compressed weights it reads at full speed, and where it falls short. Bonsai AI Engine converts each model into the form each one reads fastest.

| | Apple Neural Engine | AMD XDNA | Intel NPU | Qualcomm Hexagon |
|---|---|---|---|---|
| Computes in | fp16 | int8, int16, bf16; BFP16 on XDNA2 | fp16 (int8 for quantized models) | fp16 |
| Weights Bonsai AI Engine uses | 4, 6, 8 bit lookup tables; int8 | 4, 6, 8 bit; MXFP4; BFP16 | int4, int8 | fp16; int8, int4 |
| What Bonsai AI Engine hands it | Core AI programs, written in Go | Kernels built with AMD's IRON | OpenVINO IR, written in Go | QNN graphs |
| Compiled | on the Mac, at first load | ahead, on the exporting machine | by the driver, at first load | by the driver, at first load |

## Apple (M1 and later)

**Weights.** Lookup tables (palettes) of 16, 64 or 256 values per 16 output rows: `lut4`, `lut6`, `lut8`. They run at a speed that follows their bytes. Linear `int8` with one scale a row runs too; int4 with scales per block (llama.cpp's Q4_0) does not, it goes to the CPU.

| Model | Format |
|---|---|
| LFM3-1.7B, Gemma 4, Qwen3.5-2B | lut6 |
| LFM3-VL/Audio/Omni, PLaMo 3 Translate 0.8B and 2B, Qwen3, embeddings | lut8 (4 bits spoil their answers or embeddings) |
| PLaMo 3 Translate 8B | lut4 |
| FLUX.2 / FLUX.3 klein | lut8 for the text encoder and the DiT, fp16 for the VAE |
| Experts of MoE models (gpt-oss-20b, Qwen3.6-35B-A3B) | MXFP4 on the CPU; the rest on the Neural Engine |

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

**Weights.** Chat models are `q4` by default: the MLP and output matrices in 4 bits, the attention in 8. Qwen3.5 0.8B and 2B use `q6` (4 bits break long English text). gpt-oss-20b keeps its MXFP4 experts as they are. Anima's DiT is 8 bit; FLUX.3 klein's DiT is BFP16.

**Tips**
- Buffers are pinned and cannot be swapped out. The chat commands and the server give them back after `--idle` (5 minutes) without a request; the next one loads again in 1–2 s.
- MoE models keep only some experts on the NPU (`--expert-places`) and read the others from the disk when chosen: gpt-oss-20b in 6.9 GiB instead of 12.2.
- Switching between operations is costly on this NPU, so tiny models are faster on the CPU: face detection, small object detection, OCR, pitch and notes run there. ONNX Runtime, if installed (`BONSAIAI_ONNXRUNTIME`), makes them faster.

**Not good yet**
- Models come converted from Bonsai AI Engine's repositories on Hugging Face. A model with no published conversion is converted on the machine, which needs AMD's IRON (Python, mlir-aie) once; share the result with a cache in your network (`BONSAIAI_MODEL_SOURCE`).
- Checked on Strix Point (XDNA2) only. Phoenix and Hawk Point (XDNA1) and Windows are written but untested.
- Some chat models have a context of 4096 on AMD (Qwen3, Qwen3.6-35B-A3B).
- Linux's in-tree driver has no NPU power sensor: energy is read for the whole package.

## Intel Core Ultra

**Weights.** `int4` (symmetric, one scale a row or per 128 inputs) and `int8`. Embedding models stay in int8: 4 bits spoil their sentence embeddings.

**Tips**
- The driver compiles the IR when a model is loaded; the result is kept in the cache, so later starts are quick.

**Not good yet**
- Tested mostly against a simulated driver and OpenVINO's CPU. Only some models have run on the hardware; image generation is untested. Reports are welcome ([Install](/bonsaiai/install/#intel-core-ultra-linux-windows)).

## Qualcomm Snapdragon X (Windows on Arm)

**Weights.** fp16 programs; int8 and int4 with one scale a row. int4 is too coarse for small models (Qwen3-0.6B).

**Tips**
- The compiled context is kept, so a start takes 12 s instead of a minute.

**Not good yet**
- In progress: chat runs so far, on Windows on Arm only (Linux would need Qualcomm's whole runtime).

## Everywhere

- **WSL2 sees no NPU.** Run on Windows itself or on native Linux.
- **The first run of a model downloads it**: its conversion for this NPU from Bonsai AI Engine's repositories on Hugging Face (12.5 GB for FLUX.2 klein on AMD). A cache in your network makes it once for all your machines.
- **The Go library API is not settled** ([Library](/bonsaiai/library/)).
