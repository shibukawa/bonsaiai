---
title: Snapdragon and the Hexagon NPU
description: How the Hexagon NPU of Snapdragon X is built, where it differs from other NPUs, and the two paths Bonsai AI Engine runs models on (QNN and ggml-hexagon).
sidebar:
  label: Snapdragon and Hexagon
  order: 3
---

The NPU of Snapdragon X is Hexagon. Bonsai AI Engine runs models on it along two paths: Qualcomm's QNN (a graph runtime the driver installs) and llama.cpp's ggml-hexagon (kernels that run on Hexagon itself). This page explains what kind of computer Hexagon is, how that shapes speed and accuracy, and how the two paths differ.

For what to keep in mind when using it, [NPUs and limits](/bonsaiai/npus/#qualcomm-snapdragon-x-windows-on-arm) is enough.

## Hexagon is a second processor beside the CPU

A Snapdragon X SoC has Oryon CPUs, an Adreno GPU and a Hexagon NPU on the same memory. Hexagon is not a device the CPU streams commands into, as a GPU is, but a processor of its own running its own OS (QuRT).

| Part | What it does |
|---|---|
| Scalar cores | Run VLIW instructions on several hardware threads: loops, address arithmetic, setting up kernels |
| HVX | 1024-bit vector unit: element-wise operations, softmax, unpacking quantized data |
| HMX | Matrix unit: most matrix products and convolutions |
| VTCM | Fast working memory inside the NPU (8 MB on the X2 Plus's V81). HMX and HVX read tiles placed here, moved in from DRAM by DMA |
| DRAM | Shared with the CPU. Weights and the KV cache live here and are moved to VTCM every time |

QNN calls Hexagon's compute part the **HTP** (Hexagon Tensor Processor) and names its generations V73 (the first Snapdragon X: X Elite, X Plus) and V81 (Snapdragon X2). Instructions and VTCM differ by generation, so compiled programs are needed per generation.

### How the CPU calls it: FastRPC and signing

A Windows process cannot call Hexagon code directly. **FastRPC** (the driver's `libcdsprpc.dll`) creates a **protection domain (PD)** on Hexagon for each caller, loads the DSP-side library into it and sends function calls to the NPU.

- **Windows loads only Microsoft-signed DSP code.** Code Integrity checks it through FastRPC. Shipping DSP kernels of your own needs Hardware Dev Center attestation signing (with an EV certificate). Linux has no such restriction.
- **A PD has a size limit.** On the X2 Plus a PD holds about 2.8 GB; when it fills, a further PD is created. Shared memory is mapped into the PD of the graph using it, and a token step that crosses PDs costs about 3 ms each time. For large models, what goes into which PD matters for speed.
- **Every call has a fixed cost.** Waiting for the completion notification adds about 1.5 ms per call (2.26 ms for a small attention program). Bonsai AI Engine polls for completion on one CPU core for up to 4 ms, which brings that to 0.35 ms.

## What is fast and slow on Hexagon

What Bonsai AI Engine measured on a Snapdragon X2 Plus. Much of it differs from other NPUs.

### A token is bound by reading the weights

Generating one token is almost entirely the time to move all the weights from DRAM to VTCM: 87 to 95 GB/s for fp16 weights. So fewer weight bytes means faster tokens, but not every way of saving bytes pays.

| Weights and activations | Speed (fp16 = 1) | Why |
|---|---|---|
| fp16 weights, fp16 activations | 1 | Bound by reading |
| int8 weights, fp16 activations | 1 or less | Half the bytes, but unpacking to fp16 is the limit; slower than fp16 at the default compile |
| **int8 weights, 16-bit integer activations (A16W8)** | **about 2** | Stays integer into HMX: half the bytes at the reading speed |

On the QNN path most chat models run as A16W8. Since the activations become integers, each linear layer's input and output ranges are calibrated on the CPU at conversion. Activations with a wide range (6388 in Qwen3-0.6B) break as integers, so such a model stays fp16.

### Weight quantization with one scale per row only (QNN path)

The quantized weights QNN's HTP accepts are int8 and int4 with one scale per row (per output). Formats with a scale per block, such as llama.cpp's Q4_0 (a scale per 32 values), are listed in the HTP op documentation, but the driver returns `NOT_SUPPORTED`. int4 per row is too coarse for small models (KL 1.99 on LFM3-1.7B), so int8 is what is used.

ggml-hexagon differs here: its own HVX/HMX kernels read Q4_0 and Q8_0 blocks (a scale per 32 values) directly, so each model can mix 4 and 8 bits layer by layer (FrogNano-4B in Q4_0, LFM3-1.7B in Q8_0 with only the MLP's up and gate in Q4_0, Gemma 4 E2B in Q8_0).

### Shapes and pass counts matter

- **Graphs are compiled, with fixed shapes.** Each number of rows per call (1, 4, 8, 128 …) is a separate program.
- **Graphs cannot share weights.** The program reading prompts and the one generating token by token each hold the same weights. So does each picture-size program of an image model.
- **What does not fit VTCM does not compile.** PLaMo 3 Translate 8B's 4096 × 4096 linear layers need 9 MiB at 16 rows a call on the integer path, more than the 8 MB VTCM.
- **Reductions across rows are expensive.** `ReduceMax` or `LogSoftmax` over a long row of keys takes more than 20 ms. Attention is rebuilt to need a single `Softmax`.
- **Each element-wise pass costs.** Element-wise operations over many rows run several to more than ten times faster as 4-D (1, a, b, C) than as (1, R, C), because they fuse into the preceding linear layer.

### Numerical pitfalls

- The HTP's `exp` is off by 5 % above e^7 and returns NaN or Inf, not 0, for inputs below about -1e4. Masked attention scores land there, so Bonsai AI Engine lowers exp as exp(max(x, -64)), and SiLU as x · Sigmoid(x).
- RMSNorm drifts on values below fp16's normal range (around 6e-6); QNN's `RmsNorm` is used instead.
- gpt-oss-20b's residual reaches 41540, and 1/x falls below fp16's range into NaN.
- ggml-hexagon's matrix products of up to 4 rows (HVX, every generation step) quantize activations to Q8_0 with an fp16 scale. When a block's maximum is below about 8e-3 the scale falls below fp16's normal range and becomes 0, wiping the activations. On LFM3-1.7B this took the step-by-step KL from 0.002 to 0.25. The DSP kernels are signed and cannot be changed, so the graph multiplies those inputs by 64 and adjusts the following norm's ε (the same computation).
- ggml-hexagon's prompt matrix products (HMX) quantize both weights and activations to 8 bits (W8A8) by default. On gpt-oss-20b reading a prompt at once takes KL from 0.027 to 0.184. FP16 HMX comes closer but slows prefill, and the setting applies to the whole process.

### Mixture of experts is hard

QNN's standard HTP cannot read weights of experts chosen per token at the speed of weights held in the graph (2.5 to 6 times slower when passed at run time). The fast public Hexagon MoE implementations all move expert tiles to VTCM with DSP code of their own. On the QNN path Bonsai AI Engine runs the experts on the CPU in MXFP4 and the other parts (attention, router) on the HTP.

ggml-hexagon has that DSP code (`mul_mat_id`). All 12.1 GB of gpt-oss-20b, MXFP4 experts included, fits on the NPU and answers at 28.7 tokens/s.

## Two paths: QNN and ggml-hexagon

```
QNN path                                    ggml-hexagon path
────────                                    ─────────────────
Bonsai AI Engine (Go)                       Bonsai AI Engine (Go)
 └ lowers Core ML MIL to a QNN graph         └ builds ggml graphs in Go
   (qnnlower)                                   └ ggml + ggml-hexagon host DLLs (purego)
    └ QnnHtp.dll (purego, inside the binary)       └ libcdsprpc.dll (FastRPC, driver)
       └ HtpUsrDrv.dll (HNRD, driver)                 └ DSP libraries libggml-htp-v73…v85.so
          └ libcdsprpc.dll (FastRPC)                     (GenieX's Microsoft-signed files)
             └ signed DSP code inside the driver
```

### QNN: the graph runtime the driver installs

The NPU driver installs the **Hexagon NPU Runtime Driver (HNRD)**. Bonsai AI Engine embeds QNN's C API entry point `QnnHtp.dll` in its binary, which hands work to HNRD. The user installs nothing but the driver.

- A program is a graph of QNN ops (`FullyConnected`, `Softmax`, `RmsNorm` …). Bonsai AI Engine lowers Core ML's MIL (the same program as on Apple) to a QNN graph.
- HNRD refuses custom ops (op packages), so no kernels can be written. Only Qualcomm's ops can be combined, and the graph's shape is tuned to the fast and slow cases above.
- A compiled graph is a **context binary**. Bonsai AI Engine runs the x86-64 QAIRT (2.41) under Prism emulation and ships packages compiled ahead of time for V73 and V81 (`qnn-v73`, `qnn-v81`).
- A driver reads context binaries only up to some version (HNRD 2.41: blob 3.3.3). When it cannot, the machine converts and compiles itself (about 1 minute for LFM3-1.7B; tens of minutes to hours for image models).

### ggml-hexagon: kernels running on Hexagon itself

llama.cpp has a Hexagon backend (ggml-hexagon) with hand-written kernels using HVX and HMX directly. Qualcomm's GenieX ships its DSP side signed by Microsoft. Bonsai AI Engine uses those signed files unchanged and builds the graphs itself, in Go.

- **No signing problem.** The DSP files are GenieX's as they are; the host DLLs are built from the llama.cpp commit GenieX pins. The messages between the two are llama.cpp internals, so both are pinned to the same commit.
- **One GGUF for every generation.** There is a DSP library per generation (V73 to V85), chosen at run time. The model is a single Q4_0 GGUF with no per-generation compile (2.62 GB for FrogNano-4B; the QNN packages are 5 to 11 GB per generation).
- **The graph is Bonsai AI Engine's.** It builds the model from ggml ops rather than llama.cpp's high-level API, so prompt saving, draft verification and rewinding Gated DeltaNet state stay in Bonsai AI Engine's own chat loop.
- **Block quantization and fast prefill.** It reads Q4_0 directly and feeds prompt rows to HMX in large blocks.

### Side by side (Snapdragon X2 Plus)

FrogNano-4B in detail:

| | QNN (`qnn-v81`, int8 A16W8, MTP drafts) | ggml-hexagon (Q4_0, no drafts) |
|---|---|---|
| Generation | 24.9–25.6 tokens/s | **33.8–33.9 tokens/s** |
| Prompt of 2460 tokens | 7.3 s | **1.3 s** |
| NPU rail energy (per generated token) | 58–60 mJ | 109–110 mJ |
| Whole-machine energy (per generated token) | 712–716 mJ | 777–786 mJ |
| Prompt energy (whole machine, per token) | 48–49 mJ | **8.5 mJ** |
| Memory (system commit) | 9.2–15.3 GB | **5.7 GB** |
| Package | per generation (5.1–10.7 GB) | one (2.62 GB) |
| agentbench (22 Go problems) | 20 in 38.4 min | 19 in 30.4 min |

ggml-hexagon generates 30 % faster, reads prompts more than 5 times faster and uses less than half the memory. QNN spends slightly less energy per generated token (the int8 integer path pays off), but ggml-hexagon spends a sixth of the energy on prompts. What QNN still lacks is mostly prefill (combining ops cannot keep HMX busy) and the weights held twice by its two programs.

Other language models (bonsaiai-chat, the two runtimes alternated twice):

| Model | Generation ggml-hexagon / QNN | Prompt ggml-hexagon / QNN | Memory ggml-hexagon / QNN |
|---|---|---|---|
| LFM3-1.7B | 57.6–59.3 / 36.1–36.2 tokens/s | 2375 tokens in 0.8 / 3.1 s | 3.3 / 7.9 GB |
| Gemma 4 E2B | 35.3–35.8 / 33.3–33.4 | 2630 tokens in 1.1–1.2 / 2.6 s | 4.6 / 8.5 GB |
| PLaMo 3 Translate 0.8B | 105–109 / 88–89 | about 1660 tokens in 0.3 / 2.6 s | 2.0 / 3.2 GB |
| PLaMo 3 Translate 2B | 33.4–33.8 / 27.3–28.3 | 0.8 / 4.9 s | 4.8 / 8.4 GB |
| PLaMo 3 Translate 8B | 12.4–12.6 / 5.7–5.9 | 1.2 / 39 s | 10.5 / 11.3 GB |

Models in 8 bits (Q8_0) read slightly more bytes than QNN's int8, so QNN can spend less energy per token (Gemma 4 E2B, PLaMo 3 Translate 2B).

## Which runs today

- Each model's recipe chooses, after comparing speed and quality against QNN. ggml-hexagon is chosen today by FrogNano-4B, LFM3-1.7B, Gemma 4 E2B, PLaMo 3 Translate (0.8B, 2B, 8B), d1-2B's text model, gpt-oss-20b, Whisper large-v3-turbo, SigLIP 2 and PLaMo-Embedding-1B.
- Image generation and editing, audio, the small vision models and Qwen4-35B-A3B stay on QNN (some on the CPU). Image and audio encoders move once their missing ops are covered.
- Where ggml-hexagon cannot run, QNN is used. Bundling ggml-hexagon's native files (host DLLs and DSP libraries) into the release binary is still in progress, so until then the models above also run on QNN in releases.

## Not verified yet

- Only the Snapdragon X2 Plus (V81) has been tested. Packages for the first Snapdragon X (V73) are shipped but have never run on one.
- Linux has not been tried. HNRD is Windows-only, so the QNN path needs the full QAIRT runtime there. The ggml-hexagon path needs no signing on Linux, so the same files should work as they are.

Detailed notes for developers (ops that pass and fail, per-op times, calibration, measuring power) are in the repository's [docs/design/qualcomm.md](https://github.com/shibukawa/bonsaiai/blob/main/docs/design/qualcomm.md) and [docs/design/qualcomm-hexagon.md](https://github.com/shibukawa/bonsaiai/blob/main/docs/design/qualcomm-hexagon.md).
