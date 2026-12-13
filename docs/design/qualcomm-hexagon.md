# Qualcomm: the Hexagon backend (GenieX / llama.cpp)

[日本語](qualcomm-hexagon.ja.md)

Plan for running some models on llama.cpp's ggml-hexagon backend with the Microsoft-signed DSP bundle from Qualcomm's GenieX, alongside QNN ([Qualcomm](qualcomm.md)). Written 2026-12-13. "Hexagon backend" below means this path.

## Goal and principles

- **Reach Qualcomm's own speed first.** Qualcomm's Qwen3.5-4B on GenieX gets 2122 tok/s prefill and 30.6 tok/s generation on the Snapdragon X2 Elite. BonsaiAI's FrogNano-4B on QNN gets 390 and 22–26. Quality checks (KL, agentbench) come after the speed is reached.
- **Nothing extra for users to install.** Everything ships in BonsaiAI, except `libcdsprpc.dll`, which is in the NPU driver.
- **QNN stays.** The runtime is chosen per model in model-recipes.yaml, the same as AMD's IRON vs FastFlowLM. QNN is the fallback whenever the Hexagon backend can't be used.
- **No switch without measurements.** Each model moves only after an A/B against QNN.

## Why a signed bundle

Windows loads DSP code only through a Microsoft-signed catalog (Code Integrity, checked through FastRPC). QNN needs none of this, because its DSP code is in the signed NPU driver and QNN contexts are data. Our own DSP kernels would need Hardware Dev Center attestation signing with an EV certificate. SignPath and Artifact Signing don't cover it. So BonsaiAI takes GenieX's signed files unchanged. Linux needs no signing (unsigned PD).

## Layers

```
BonsaiAI's engine (Go)
  └ model graph builder for ggml (new: ports of the existing per-architecture code)
      └ ggml + ggml-hexagon host DLLs (built by us from the llama.cpp commit GenieX pins, called via purego)
          └ libcdsprpc.dll (FastRPC, in the user's NPU driver)
              └ the 6 DSP files: libggml-htp-v73/75/79/81/85.so + libggml-htp.cat (unchanged from GenieX's signed bundle)
model: GGUF, one package for all NPU generations (BonsaiAI's own conversions, on the NAS/HF)
```

## Phases

### P0: feasibility

1. Extract the GenieX v0.13.0 SDK zip into a new, empty folder. Confirm the signed bundle loads without test-signing. Then confirm that a tampered `.so` is refused, which shows where the check happens.
2. Reproduce Qualcomm's number with a public Qwen3.5-4B GGUF and GenieX's own tools on this machine (v81).
3. Convert FrogNano-4B to GGUF Q4_0 ourselves and measure prefill and generation against QNN (6.4 s and 22–26 tok/s), plus memory. Also measure Q8_0.
4. Check which ops run on the DSP. As far as we know, the matrix kernels take Q4_0, Q8_0 and MXFP4 (plus F16/F32), and other types fall back to the CPU. FrogNano's delta-rule layers and the MTP head must not fall back to the CPU either, or the prefill gain is lost.
5. Licenses: GenieX (BSD-3), llama.cpp (MIT), the Hexagon SDK needed to build the host side (conditions for its generated stubs and headers), NOTICE contents.

**Go if:** the bundle loads without test-signing, and FrogNano is at least 2× faster at prefill or at least 20 % faster at generation than on QNN. Quality is measured later, before any model ships.

### P1: runtime integration

- Path ② (our own ggml graphs) keeps BonsaiAI's MTP drafting, prompt store and long-context handling. Path ① (llama.cpp's high-level API) ships sooner but replaces them. One middle path: FrogNano on ① first, then ②. To be decided after P0.
- Build the host DLLs (windows/arm64) in CI, pinned to the GenieX release's llama.cpp SHA.
- **Shipping the native files (decided 2026-12-13):** release binaries carry a zip appended after the image (the PE overlay or the ELF tail, never mapped into memory). It holds the host DLLs, the 6 DSP files unchanged, and possibly QnnHtp.dll in place of the bao translation. GitHub Actions appends it before Authenticode signing; the reader finds the zip's end from the PE certificate table, since the signature comes after it. At first use the files are extracted by SHA-256 to `%LOCALAPPDATA%\bonsaiai\native\<sha256>\` (temporary file, then rename), the DLLs are loaded with purego, and the folder becomes `ADSP_LIBRARY_PATH`.
- **Development:** go gettable is no longer a requirement: it mattered only before GitHub Actions built the releases. A script beside `go install` fetches the same files by SHA-256 (the 6 DSP files out of GenieX's SDK zip by HTTP Range, the way `internal/qnn/qairt` takes QAIRT), or a folder is named in an environment variable.
- Not for macOS: codesign refuses Mach-O files with data after them. Unsigned DLLs may be blocked by Smart App Control in enforce mode, so CI signs the host DLLs it builds.
- Go bindings (purego), NPU generation detection (choosing v73…v85), buffer management, CPU fallback for missing ops.

### P2: packaging

- `bonsaiai-dev models package MODEL/hexagon`: HF checkpoint → GGUF (a Go writer on `internal/gguf`, or llama.cpp's converter at the pinned version) → quantize to Q4_0 (or Q8_0), with an importance matrix from our calibration texts → NAS/HF.
- One package serves all NPU generations, with no QAIRT and no per-architecture compile.
- models.yaml: the runtime choice and the memory/download size for the Hexagon backend.

### P3: moving models in waves

Each wave: A/B against QNN (speed, memory, then quality), then switch the recipe.

| Wave | Models | Notes |
|---|---|---|
| 1 | FrogNano-4B, LFM3-1.7B, Gemma 4 E2B, PLaMo 3 Translate (0.8B / 2B / 8B), d1-2B | llama.cpp knows the architectures and the kernels cover their ops |
| 2 | gpt-oss-20b, PLaMo-Embedding-1B, SigLIP2, Whisper | check attention sinks (gpt-oss) and bidirectional attention (embedding) |
| 3 | encoders of LFM3-VL / Audio / Omni and d1-Omni, Cohere Transcribe, RTMDet/RTMO, PP-OCR, image DiTs, depth models | missing ops (transposed convolution, GroupNorm, SIN/COS, HARDSWISH) need decomposing or the CPU |
| none for now | Qwen4-35B-A3B (Qualcomm's own NPU numbers are no better), YuNet / swift-f0 / basic-pitch (too small to gain), bekko (CPU) | stay on QNN or the CPU |

### P4: operation

- Follow GenieX releases: update the SDK zip pin and the host DLLs to the same commit, then rerun the regression set (speed and quality of the models on the Hexagon backend).
- Never update to a release whose bundle isn't Microsoft-signed (GenieX marks those `-selfsigned`).
- Linux later: no signing is needed there, so the same bundle can be used freely.

## Risks

- **Version lock:** the host side has to match the signed DSP library's llama.cpp commit, and the message format between them is internal to llama.cpp.
- **We can't change the kernels** without our own Microsoft signing.
- **v73 (Snapdragon X) isn't checked:** there's no such machine here, and none of the current `qnn-v73` packages have been run either.
- **Building the host needs the Hexagon SDK:** its terms are checked in P0.
- **Benchmark noise on this machine:** restart, best-performance power mode, A/B interleaved.

## Results

### P0 (2026-12-13, Snapdragon X2 Plus, v81, GenieX v0.13.0 = llama.cpp 56354d9 / b13041)

- **Signing:** with test-signing off, the bundle's `libggml-htp.cat` (signer: Microsoft Windows Hardware Compatibility Publisher) let the driver's `libcdsprpc.dll` open a v81 session from `libggml-htp-v81.so`, from a plain user folder (no catalog install). The `.so` files carry no signature of their own. The host DLLs (`ggml*.dll`, `llama.dll`) are unsigned.
- **Speed** (`geniex-bench`, `--device npu`, burst, random prompt of 2048 tokens, 128 generated, 3 runs; prompts over `n_batch` = 2048 end silently in this bench):

| Model | Prefill | Decode |
|---|---|---|
| Qwen3.5-4B Q4_0 (unsloth) | 4753–4807 tok/s | 33.5–33.8 tok/s |
| FrogNano-4B Q4_0, converted at 56354d9 | 3627–3687 tok/s | 33.6–33.9 tok/s |
| FrogNano-4B Q4_0, converted without the merges (below) | **4793 tok/s** | **33.7 tok/s** |
| Qualcomm's figure (Qwen3.5-4B, X2 Elite) | 2122 tok/s | 30.6 tok/s |
| FrogNano-4B on QNN (2512 tokens) | about 390 tok/s | 22–26 tok/s |

- The whole graph is on HTP0 (`splits = 1`) for every file. FrogNano's MTP layer (`blk.32.nextn`) is in the file but not computed.
- **The converter's merges cost 24 % of prefill.** At 56354d9, `convert_hf_to_gguf.py` writes Qwen3.5's `attn_qkv` + `attn_gate` as one `attn_qkv_gate` and `ssm_beta` + `ssm_alpha` as one `ssm_beta_alpha` (`_SHARED_INPUT_MERGES` in `conversion/qwen.py`). The loader still takes the separate tensors, and they are faster on the HTP. Setting `_SHARED_INPUT_MERGES = ()` before `main()` gives the separate form. Tensor types (Q8_0 `ssm_alpha`/`ssm_beta`, Q5_K `ssm_out`, Q6_K `token_embd`) made no difference.
- Converting needs torch, which has no windows/arm64 wheel: an x64 Python (3.12) under emulation works.
- Go criterion met: prefill about 12× and decode about 1.4× QNN's. Quality is not measured yet.
