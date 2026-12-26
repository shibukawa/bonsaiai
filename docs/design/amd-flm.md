# Comparison with FastFlowLM (AMD's NPU)

[日本語](amd-flm.ja.md)

How AMD's official LLM runner FastFlowLM (FLM, [github.com/ROCm/FastFlowLM](https://github.com/ROCm/FastFlowLM)) gets its speed on the same XDNA 2 NPU, compared with BonsaiAI on the models both run. Read at FLM c8106a2 (2026-12-07) and BonsaiAI main (1e0572ef, 2026-12-09). FLM's NPU kernels, IRON designs and engines are public under MIT in `flm-dev-kit/` (`FLM_Xclbin/` for kernels and array designs, `FLM_DLL/detail/<model>_npu/` for host engines, `FLM_Q4NX_Converter/` for weight formats). BonsaiAI's own design is in [AMD](amd.md), [LLMs on AMD](amd-llm.md) and [MoE](moe.md).

Caveat: FLM's numbers are FLM's published ones, on other machines (Strix Halo Ryzen AI Max+ 395, Kraken Point Ryzen AI 7 350). BonsaiAI's are from a Ryzen AI 9 365 (Strix Point). The NPU is the same 8-column XDNA 2, but memory bandwidth differs by machine; FLM calls Strix Point and Kraken Point "comparable". None of the gaps below were measured on one machine.

## Speed

| Model | FLM decode (1k) | BonsaiAI decode | FLM prompt | BonsaiAI prompt | FLM machine |
|---|---|---|---|---|---|
| Inkling-2-Mini | 11.6 tok/s (25–30 with DFlash 2) | 5.5 tok/s (paused, PR #503) | 742–1080 tok/s | — | Strix Halo |
| LFM3-1.7B | 41 tok/s (24.4 ms) | 16.8–16.9 tok/s | 1092 (1k)–1543 (2k) tok/s | ~1730 tok/s (1010 tokens), 1092 at 12288 | Strix Halo |
| Gemma 4 E2B | 22.6 tok/s (44 ms) | 11.0 tok/s (91.2 ms) | 721 (1k)–1124 (8k) tok/s | needs a remeasure (below) | Kraken Point |
| gpt-oss-20b | 18.2 tok/s | 20.2 tok/s | 221 (1k)–477 (8k) tok/s | ~140 tok/s | Kraken Point |
| Qwen3.6-35B-A3B | 17.5 tok/s | 8.8–8.9 tok/s (all experts resident) | 102 (1k)–281 (32k) tok/s | ~83 tok/s | Kraken Point |
| Qwen3.5-4B (FrogNano-4B) | 18.8 tok/s | 20.5 tok/s (62 on a code edit with drafts) | about 1700 tok/s | 1654 tok/s (2048 tokens) | Strix Halo |
| Whisper large-v3-turbo | 20 ms/token, encoder 606 ms/window | ~12 ms/token, 542 ms/window | | | Strix Halo |

FLM's numbers are from `docs/docs/benchmarks/*_results.md`. BonsaiAI is faster on gpt-oss and Whisper. FLM is about 2× faster on LFM3, Gemma 4, Qwen3.6 and Inkling. Most of the gap is whether decode reconfigures the array (below).

## Where FLM's speed comes from

### 1. The array is never reconfigured (resident overlays)

FLM's decode uses one xclbin per model (`layer.xclbin` or `decode.xclbin`) whose array serves every layer. Each core keeps its role's program resident (GEMV, attention, norm, RoPE, GLU, convolution…) and loops; the layer's kind (sliding or global attention, convolution or attention, KV-shared) is chosen by RTP values. Nothing is reconfigured between layers or tokens.

- LFM3 (`FLM_Xclbin/LiquidAI/lfm3_npu_bin/iron/flowArch_aie.py`): 16 GEMV cores (columns 2–5), 8 attention cores (columns 0 and 7), RMS, RoPE, convolution and GLU glue cores. The GEMV cores pick their phase order from the `IS_ATTN` RTP (`kernel/proj.cc:320-348`). One run per layer
- Gemma 4 (`FLM_Xclbin/Gemma4/decoding/iron/layer_aie.py`): 16 GEMV cores (columns 0, 1, 6, 7), one attention column, 4 PLE cores (columns 4–5, read through shims 4 and 5), RMS / GLU / RoPE glue cores. Four instruction sequences (global, sliding, and their KV-shared forms)
- Qwen3.6 (`FLM_Xclbin/Qwen3_6/qwen3_6_moe_decoding/iron/layer_aie.py`): GDN and attention layers on the same array, GDN in column 4, attention in column 3. GDN's fp32 state (2 MiB a layer) lives in DRAM and is streamed in and out through shim 4 every token
- Values inside a layer pass core to core on streams, never through DRAM

BonsaiAI reconfigures the array for every operator (about 40 µs + 2.3 µs/KB): 226 times a token for LFM3, 507 for Gemma 4 E2B, 81 commands plus their reconfigurations for Qwen3.6. Subtracting the weight time (weights ÷ 50 GB/s) leaves about 35 ms (LFM3), 55 ms (Gemma 4) and 60 ms (Qwen3.6) of reconfiguration and command cost. Only gpt-oss has a resident array (`GptOssStep`), and that is the one model where BonsaiAI beats FLM. `Lfm3Step` (`tools/amd/iron_lfm3_layer.py`) is on main but its decode speed is not documented yet.

### 2. Fewer submissions, CPU work overlapped

The submission count differs between FLM's generations:

| Form | Submissions a token | Models |
|---|---|---|
| One run per layer + head | 25 (24 layers + head), synchronous | LFM3 |
| Layers in one `xrt::runlist` + head | 1 runlist + 1 head | Gemma 4 (35 layers), gpt-oss (24), Qwen3.6 (40, head in its own `lm_head.xclbin`) |
| One run a token | 1 (head in the same window) | Inkling 2 (`inkling2_fused.cpp`), Qwen4 (`Q4M_DECODE_PERSIST`) |

In every form the next token's instruction streams are built on the CPU while the current token's head runs on the NPU (`set_context_length`; Inkling 2's `run_token_pipe`). FLM's MiniCPM-V profile shows a 2.6 ms runlist rebuild hidden under the head (`FLM_Xclbin/MiniCPM_V/decoding/ANALYSIS.md`). Control code is written straight to ELF instead of through aiebu (`set_elf_writer`, `launch::txn::to_elf`, about 7× faster). Gemma 4 switches back to the layer context with an empty run after the head, while the CPU samples.

BonsaiAI's command boundary costs about 0.1 ms (also with `ERT_CMD_CHAIN`); FLM's launchlib measures about 17.5–20 µs a run inside a runlist. Whether the difference comes from `ERT_START_NPU_PREEMPT_ELF`, `load_pdi` and the scratchpad has not been checked.

### 3. Routing on the device (MoE)

In FLM's MoE a core picks the top-k experts and rewrites shim DMA descriptors (address, length) with control packets so the chosen experts' weights stream in, with no host round trip and no command boundary.

- gpt-oss: the router cores (CT(6,2)/(6,1)) take the top 4 and rebase BDs 12–15 of the shims of columns 2–5 (`FLM_Xclbin/GPTOSS/gpt_npu_bin/kernel/gptoss_moe_router_slave.cc`)
- Qwen3.6: the router core takes the top 8 in two rounds of 4 (`qwen3_6_moe_npu_sequence.cpp:564-594`)
- Inkling 2 and Qwen4: a hub core (`decode_layer/kernel/hub.cc`, `hub_ctrl.hpp`) reads each half expert with one BD (Inkling 2: 32 BDs a layer). Qwen4's hub also reads a command block the host writes in DDR and turns it into BDs (one run a token)
- Needed: packet routes from a core to the shims' TileControl, and the core's processor bus enabled by the host (a maskwrite of bit 0 of `0x32038`). Hardware and firmware features, not XRT's

BonsaiAI's gpt-oss and Inkling 2 write the routing into the next command's scratchpad words, which are read once a command, so each layer needs a command boundary ([performance](performance.md)). BonsaiAI knows device addresses (`BO_SHARE` vaddr), so it does not need FLM's "capture runs" that read them back under XRT.

### 4. Weights laid out in read order

FLM reorders weights once at load into the order the array reads them (`reorder_cpy`).

- Inkling 2 and Qwen4: Q4_K units of 4736 bytes in the order the cores use them, 1–2 BDs per channel per matrix. A header unit at the start of each task says what to do, so cores learn their next job without host instructions
- LFM3, Gemma 4, Qwen3.6: per round of 512 output rows, two BDs a column used alternately; pairs of 32-row bands are interleaved so one BD covers 64 rows × K contiguously

BonsaiAI's Inkling 2 resident array had 768 descriptors a layer, and its command time tracked the control code's instruction count.

### 5. Weight read bandwidth

FLM's MiniCPM-V measurement (Krackan, DDR5-5600, 89.6 GB/s peak): pure DMA reads give 13.7 GB/s on 1 channel, about 55 GB/s on 8, **78.7 GB/s on 16**. Arrays streaming weights on 8 channels stall at 44–50 GB/s; FLM estimates 16 channels would save 4–5 ms a token. The newer arrays (Inkling 2, Qwen4) connect 16 shim channels straight to 16 stream cores, without memtiles.

BonsaiAI's Strix Point measurement ([amd-xdna2-bench](../amd-xdna2-bench.md)) stays at 54–57 GB/s from 8 to 16 channels. FLM sets AxCache 0x0E (`aggressive_cache`, `npu_cmd.hpp`) on weight and KV shim BDs; launchlib defaults to AxCache 2 and the largest burst (512 B). BonsaiAI's `tools/` sets neither. It may be the machines (memory type and bandwidth), but why BonsaiAI's ceiling is 55 GB/s has not been established.

### 6. launchlib (switching inside one hardware context)

FLM's older form gives each xclbin its own hardware context, and a switch costs 2.2–2.7 ms (twice a token when the head is a separate xclbin). `aie2p-launchlib` builds "warm" instruction streams that reset only what the previous app used, and streams programs, locks and BDs to all columns in parallel as control packets. Measured on 32 cores: program-only switch 24.5 µs, full switch 77.5 µs, hardware-context switch 2196 µs. Shipped as `.switches` for Qwen3.5-4B, d3, r2t2 and Inkling 2.

One finding: the AIE2P shim DMA channel has no reset bit, so shim tasks left by one app hit the next (`aie2p-launchlib/launchlib/README.md`). This may explain BonsaiAI's unexplained hang that needs an empty ELF before each prompt chunk (`chunkBarrier`).

BonsaiAI already runs one full ELF in one hardware context and never pays these switches. Its per-operator reconfiguration (about 40 µs + 2.3 µs/KB) costs about what a launchlib warm switch does, so launchlib itself would not make BonsaiAI faster. What it does solve is why BonsaiAI's control-packet configuration attempt (`--load-pdi-to-ctrl-pkt`) lost (aiecc emitted about 123 small DMA tasks, each awaited; [amd](amd.md)): one packet stream per column, all columns in parallel, one Sync per column.

### 7. Weight formats and arithmetic

| Format | Contents | Bits/weight | Used by |
|---|---|---|---|
| Q4_0 (min plane kept) | bf16 scale + int4 per 32 | 5 | LFM3 (from LiquidAI's quantization-aware Q4_0 GGUF) |
| Q4_1 | bf16 scale and min + uint4 | 5 | Gemma 4, gpt-oss attention and head |
| Q4_K | uint8 s / m per 32, bf16 per 256 | 4.625 | Inkling 2, Qwen3.6, Qwen4 experts |
| Q8_0 | int8 + bf16 scale | 8.5 | Qwen3.6 and Inkling 2 heads, Qwen4 except experts |

Activations stay bf16 and are never quantized. Each group of 32 is reduced against x in fp32, then scaled, accumulating in fp32 across K. Per `quant.md`, the format decides accuracy; the datapath barely matters.

BonsaiAI keeps attention and convolution at q8 and MLPs and heads at q4nx. q4 attention was tried on Gemma 4 E2B and rejected (KL 0.229 vs 0.097 at q8). Inkling 2's I4 projections multiplied with x quantized to int8 and gave KL 0.11 (FLM's Q4_K: 0.018).

### 8. Prompts

- LFM3: prompts under 128 tokens run on the CPU (`lfm3_npu_detail.hpp:61`). BonsaiAI's 16 tokens take 386 ms, 60 % of it GEMM and dequantization over the full 1024-row chunk
- Gemma 4 `flash`: the prompt on one `fused_prefill.xclbin` (columns 1–6 Q4_1 dequant + matmul, column 0 global attention, column 7 sliding), in 128-row steps; the 20 KV-shared layers only for the last token (as BonsaiAI's `Gemma4Tail`)
- MoE: 4096-token chunks. With Qwen3.6's top 8 of 256 that gives each expert about 128 rows on average, which suits the matrix unit. BonsaiAI's Qwen3.6 uses 256-token chunks (about 8 rows an expert) and 16-lane vector MACs
- Qwen4: all of a layer's experts in one run (gate|up with GLU, then down), each expert's row count (16–128) passed at run time so nothing is padded, reading the decode weight buffers in place. 625–735 tok/s
- Speculative decoding: DFlash 2 (7 drafted tokens checked in one pass of an 8-row verify array) takes Inkling 2 code from 12.3 to 30.2 tok/s

## By model

### Inkling-2-Mini

FLM: one run a token (`FLM_DLL/detail/inkling2_npu/inkling2_fused.cpp`, `FLM_Xclbin/Inkling2/decode_layer/`). The array is 16 stream cores (rows 3–4, fed straight from shim channels), glue cores (rows 2 and 5) and a hub core (0,5). The head is Q8_0, run in the same window through a launchlib switch. About 2 GB of weights a token (Q4_K experts about 1.83 GB); at 11.6 tok/s that is about 24 GB/s, short of the bandwidth.

BonsaiAI's resident array (PR #503): 49 commands, 180 ms a token: experts about 64 ms (data near the ceiling at about 47 GB/s), head 8 ms, and about 100 ms of commands and control code. §1–§4 explain the gap, not bandwidth.

### LFM3-1.7B

FLM: a resident `layer.xclbin` (derived from its LFM2 array), 25 synchronous runs a token, no reconfiguration. All Q4_0 (5 bits): about 1.08 GB a token, about 44 GB/s at 24.4 ms, nearly bandwidth bound. On attention layers x goes back to the host, which computes the 16 gates (AVX-512). BonsaiAI reads about 1.23 GB (q8 attention and convolution, +14 %, about 3 ms at 50 GB/s) and spends about 35 ms on 226 reconfigurations.

### Gemma 4 E2B

FLM: a resident `layer.xclbin` submitted once as a 35-layer runlist, and the head in its own `lm_head.xclbin` (two context switches a token, hidden behind CPU work). All Q4_1, about 1.48 GB a token, about 34 GB/s at 44 ms (about 70 % of the bandwidth). The PLE table is Q8_0; the host writes each layer's 256 values and the array computes the projection and gate in bf16. BonsaiAI spends about 55 ms on 507 reconfigurations.

### gpt-oss-20b

FLM: a 24-layer runlist and the head, 25 runs. BonsaiAI's `GptOssStep` is also 25 commands, at 93 % of the DMA bound (2.53 GB at 55 GB/s). FLM pads MXFP4 into Q4_1-sized blocks (5 bits vs BonsaiAI's 4.3) and streams weights through only 4 shim columns (8 channels, through memtiles). BonsaiAI is about 10 % faster.

### Qwen3.6-35B-A3B

FLM: GDN and attention on the same resident array, a 41-run runlist and the head in its own xclbin (Q8_0, about 540 MB). Every matrix is Q4_K, about 2.1 GB a token, about 37 GB/s. Routing as §3. BonsaiAI reads about 2.3 GB (about 46 ms at 50 GB/s) but takes 112 ms; the 60 ms difference is two commands a layer and operator reconfiguration (most of the GDN operator's 1.06 ms is loading and stream setup).

### Qwen3.5-4B (FrogNano-4B)

BonsaiAI runs FLM's own Qwen3.5-4B path (2026-12-11, `internal/llm/flmdec` F35, the overlays embedded in `flmdec/overlay`, built by `tools/amd/flm/build.sh OUT qwen35` at c8106a2): every instruction sequence is generated in Go and checked word for word against FLM's generators (`tools/amd/flm/qwen35-gold.cpp`, `testdata/q35_gold.bin.gz`). The export holds the device images alone (q4_k chunks in the layer's read order, the q4_k head in 4-band order, the Gated DeltaNet's small weights), from the bf16 checkpoint with FLM's weighted q4_k fit.

- Decode: `qwen3_5_decoding`'s `layer.xclbin`, a run a layer (32), the RTP run, then the head as a guest of the layer's context through `qwen3_5_decode.switches` (no context change): 48.5 ms (20.5 tok/s in chat). FLM's published 18.8 tok/s is on Strix Halo
- Prompt: the acc16 matmul overlay (`dequant_mm_bfp16_acc16_512x1024`) with the convolution, Gated DeltaNet and attention as its guests (`prefill_switches_acc16`); the host does the norms, the gates and x's bfp16 packing (AVX-512). 2048 tokens 1.24 s (1654 tok/s); FLM about 1700 on Strix Halo. Left on the host (s): packing 0.10, alpha/beta 0.07 (under the NPU), the norms 0.06, the residual adds 0.05, the gated norm 0.04
- Drafts: `verify_switches`' 8-row Gated DeltaNet and attention layers and 8-row head on one context (49 runs, switches at each kind change), the device's own buffers bound; the attention writes the 8 rows' keys and values, and the Gated DeltaNet only reads its state: the host folds the kept rows into it from the arena the pass leaves (AVX-512, 2 ms) and zeroes the attention rows past them. A check costs 78 ms (layers 67, head 7, commit 3) against a 49 ms step. With the prompt lookup's drafts a code edit runs at 62 tok/s. Elsewhere FLM's DFlash2 drafter (`dflash2_layer`, the draft app of the same context; `f35draft*.go`) drafts 7 a block: about 37 runs and 21 ms a draft, English code generation 20.5 → 24.6 tok/s (FLM reports 27.6, code 32.9, on Strix Halo), short Japanese answers 20.4 → 17.8 despite the gate
- Accuracy: KL against HF fp32 0.07–0.17 by text, about half the quantization and half the bfp16 arithmetic of the kernels (IRON's q4 0.03–0.08)

### Gemma 4 E4B

BonsaiAI runs FLM's Gemma 4 path (2026-12-26, `internal/llm/flmdec` G4, the overlays embedded in `flmdec/overlay`, built by `tools/amd/flm/build.sh OUT gemma4` at c8106a2). Every sequence is generated in Go and checked word for word against FLM's host code (`tools/amd/flm/gemma4-*gold.cpp`, `testdata/g4*_gold.bin.gz`), the Q4_1 packing byte for byte (`cpu_q4_1.hpp`). The export holds the device images alone, from Google's quantization-aware release (its q4_0 grid fits Q4_1 with a least-squares fit: KL 0.05 against the release, where the plain release's in Q4_1 is 0.74, layer 17 the most sensitive).

- Decode: `Gemma4/decoding`'s `layer.xclbin`, a run a layer (42), then the head (`lm_head_npu_bin`, its own context): 72 ms a token, 61 on the NPU (13.9 tok/s in chat; IRON's export 7.0). The head's softcap RTP sits at 10240 in the E4B build, not the 49152 the dev kit's host test writes (E2B's): there the logits are all 0. The sliding attention attends to every row it is given: the host gives it the window's rows of a per-position cache (rewind-safe)
- Keys and values: a position's key row and value row side by side (`G4Layer.KVInter`); the full layers' by position, the sliding layers' in buffers of 8448 positions from `G4Layer.Base`, which the host compacts when a step or pass would pass their end (`slideTo`; going back before the kept window's rows starts the sequence over). 4.14 GB on the NPU with a context of 32768 (5.36 with the sliding layers' by position). FLM's halves (K by position, V from MAX_L DK) put the prompt attention's K-to-V hop in a 20-bit BD stride, which E4B overflows past 2048 positions of a full layer: a truncated descriptor hangs the NPU (once its firmware: a reboot). `npuseq.Seq.Err` now reports such fields
- Prompt: the 8-column Q4_1 GEMM (`dequant_mm_Q4_1_bfp16`, x packed as bfp16ebs8 by AVX-512, the decode images read in place; the MLP's up and gate rows as two calls, the gate's with the GEMM's GELU) and the standalone attentions (`attention_DH_512_prefill`, `_256_`: 7.7× and 4× the fused overlay's at 2048 positions); the per-layer inputs' matrices in Q4_1 on the same GEMM (bf16 for the decode steps); the fused prefill (`Gemma4/fused_prefill`) for passes of 256 rows or fewer. Its host code predates its IRON design (k and v moved to channels of their own, q through column 3 or 6): FLM's sequence hangs, G4AttnSeq drives the design as built. The host does the norms, RoPE, the residuals and the cache's rows. 1649 tokens in 2.4 s in chat, 4096 in 6.1 s, 16384 in 25.6 s; KL of the last logits against HF 0.003–0.1 (4096 tokens: decode's KL 0.07, top-1 91 %). Left: about 0.5 s a pass of host work, five hardware contexts in turn
- Drafts: Google's assistant (`google/gemma-4-E4B-it-qat-q4_0-unquantized-assistant`) runs on the host (`G4Assistant`, about 13 ms for 7 drafts) over the target's keys and values; greedy 150-token answers keep 1.6–1.7 tokens a check in prose and 3.3 in code. FLM's 8-row verify (`verify_decoding`, `lm_head_8`) is not ported

### Whisper large-v3-turbo

BonsaiAI is faster here. FLM's decoder makes 41 synchronous runs a token (10 a layer plus the head); LayerNorm, softmax, biases and GELU run on the CPU with a BO sync each time; the head is its own xclbin and `sync_to_device()`s its 41.5 MB of weights every token. The encoder switches contexts twice a layer among three xclbins (about 170 ms a window); a launchlib version was only trialled. Worth taking: q4 decoder and head weights (about 70 MB less a token, 2–3 ms expected) and the encoder attention tricks (score tiles kept in mmul layout from QK^T through P·V, a row max per 512 keys, q prescaled by 1/8).

## What BonsaiAI should adopt

In order of expected effect. Estimates come from FLM's numbers and BonsaiAI's cost model; none are measured.

| | What | Expected | Cost |
|---|---|---|---|
| 1 | **Measure `Lfm3Step` decode.** If it configures once a token | LFM3 59 → 26–30 ms | small (measuring) |
| 2 | **Check the read ceiling.** Vary shim BD AxCache (0x0E / 2) and burst in `dma_bw.py` and `gemvbench` | every model's decode, if 55 GB/s moves | small |
| 3 | **Resident decode arrays for Gemma 4 and Qwen3.6** (building on `GptOssStep`, `Lfm3Step` and the Inkling 2 array), layer kind by RTP or header | Gemma 4 91 → ~50 ms, Qwen3.6 112 → 50–55 ms | large |
| 4 | **Routing on the device.** A router or hub core rewrites shim BDs with control packets; removes the per-layer command boundary in gpt-oss, Qwen3.6 and Inkling 2, allowing one command a token | gpt-oss 25 → 1 submission; much of Inkling 2's ~100 ms | medium–large |
| 5 | **Weights in read order, 1–2 descriptors per matrix**, 16 channels straight to stream cores | shorter control code; bandwidth depends on 2 | medium |
| 6 | **Build the next token's control code and scratchpad while the head runs**; spin-wait on short runs | 1–3 ms a token | small |
| 7 | **Qwen3.6 prompts**: bigger chunks (4096), expert matmuls as dequantizing bf16 / bfp16 `mmul`, all of a layer's experts in one run as Qwen4 | 83 → hundreds of tok/s | medium–large |
| 8 | **Short prompts**: under 128 tokens on the CPU, or on a multi-row decode array | LFM3's 16-token 386 ms, much less | small–medium |
| 9 | **4-bit mixers** (Qwen3.6 GDN and attention: 0.6 GB a token less; gpt-oss attention: 0.35 GB less), after a KL check | 7–12 ms a token | small–medium |
| 10 | **Whisper**: q4 decoder and head; one encoder q/k/v GEMM; fold V's bias into o's | 2–3 ms a token, ~30 ms a window | small |

## Not adopted

- Heads in a separate xclbin, one hardware context per xclbin: BonsaiAI's single full ELF pays no switches
- launchlib switching itself: costs about what BonsaiAI's operator reconfiguration does. Only its way of streaming control packets (§6) is useful
- Padding gpt-oss MXFP4 to 5 bits; streaming weights through only 4 shim columns
- Whisper encoder elementwise work on the CPU, per-token weight BO syncs, a resident bf16 dequant cache (1.25 GB)
- q4 attention for Gemma 4 (KL doubles)

## Not established

- FLM has not been run on BonsaiAI's Strix Point. FLM's Inkling 2 needs 64 GB of RAM or more (the NPU can use about half)
- Whether BonsaiAI's 55 GB/s ceiling is the machine's bandwidth or DMA settings (AxCache, burst)
- Where the difference between BonsaiAI's command boundary (about 0.1 ms) and an FLM runlist run (about 20 µs) comes from
- Gemma 4 prompt numbers disagree within our docs (6.87 s for 4K vs about 2.2 s from 0.49–0.63 s per 1024-row chunk); remeasure before comparing with FLM's ~3.8 s at 4K
