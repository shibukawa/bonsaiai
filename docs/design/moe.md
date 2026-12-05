# Mixture of experts

[日本語](moe.ja.md)

How BonsaiAI runs mixture-of-experts (MoE) models: gpt-oss-20b, Qwen3.6-35B-A3B and LFM2-8B-A1B on Apple, gpt-oss-20b and Qwen3.6-35B-A3B on AMD's NPU, and LFM2-8B-A1B on Qualcomm's Hexagon NPU. It covers where the routing and the experts run, how the experts are kept in memory, the current numbers and what limits them.

## Models and where they run

| Model | Shape | Apple (Core AI) | AMD (IRON) | Intel |
|---|---|---|---|---|
| gpt-oss-20b (`gpt_oss`, 21B, 3.6B active) | 24 layers, sliding (128) and full attention in turn, sinks, YaRN; 32 experts, top 4, MXFP4 in the checkpoint | Parts on the Neural Engine, experts on the CPU in the checkpoint's MXFP4 (`llm.HostRouted`, `experts.Host`) | Experts kept as MXFP4 (`mx4`), routing on the NPU; 16 GB machines use 16 places and host routing | No |
| Qwen3.6-35B-A3B (`qwen3_5_moe`, arch `qwen35moe`, 35B, 3B active) | 40 layers = 30 Gated DeltaNet + 10 full attention, hidden 2048; 256 experts of 512, top 8, plus one shared expert (512) with a sigmoid gate; bf16 72 GB | Same form as gpt-oss: experts on the CPU in MXFP4 from a derived checkpoint | q4 experts; 32 / 128 / all places by memory | No |
| LFM2-8B-A1B (`lfm2_moe`, 8.3B, 1.5B active) | 32 experts, top 4 | Experts on the Neural Engine in a program without weights (`llm.Routed`); M2 and later | No | No |
| Ming-Image-0.2-Design's Ling (`bailing_moe_v2`, Ling-mini-2.0's shape), as the image model's text encoder | 20 layers (the first dense), hidden 2048; 256 experts of 512, top 8 from 4 of 8 groups (sigmoid + bias), plus a shared expert | Text encoder (`internal/imagegen/ming`): Qwen3.6's form, experts on the CPU in MXFP4 from a derived checkpoint, none wired | Text encoder: gathered prompt slots (PR #397) | No |
| gpt-oss-120b | 36 layers, 128 experts, top 4 | — | Checked only, not in models.yaml (see Not adopted) | — |
| Inkling 2 Mini (`inkling2_loop`, arch `inkling2loop`, 26.4B, 3.4B active) | 24 layers (20 with a window of 1024, 4 full), hidden 2304, layers 6–17 run three times (48 a token); 128 experts of 1152, top 8 (sigmoid + bias, ×8), no shared expert; the release's experts NVFP4 (layers 0–19) and MXFP8 (20–23) | Ported, not run on the device yet: parts on the Neural Engine, experts on the CPU in NVFP4 as released and Q8 from the MXFP8 (`llm.HostDerived`) | No | No |

- The Neural Engine and Intel's NPU cannot do the routing's `gather`. On Apple the host picks the experts between parts. No Intel form exists.
- models.yaml picks the export by machine memory (`variants`):

| Model | 16 GB | 24 GB | 48 GB |
|---|---|---|---|
| gpt-oss-20b, AMD | `--expert-places 16 --host-route` (8.3 GB) | all experts (14.6 GB) | all |
| gpt-oss-20b, Apple | budget of wired experts (6.4 GB) | all wired (12.2 GB) | all wired |
| Qwen3.6-35B-A3B, AMD | `--expert-places 32` (8.2 GB) | `--expert-places 128` (17.2 GB) | all experts (26.3 GB) |
| Qwen3.6-35B-A3B, Apple | none wired (2.7 GB + page cache) | same | same |

- A 32 GB AMD machine stays on 128 places: all experts (26 GB) leave too little room.
- bonsaiai-chat (`internal/chat`) turns off drafts and cache tiers for a MoE model (see Not adopted).

## Expert usage, the core, and prefetch (both vendors)

- **Counts.** `experts.Usage` records each layer's choices. bonsaiai-chat keeps a file a model and application key: `~/Library/Caches/bonsaiai/models/<model>/experts-usage/<key>.bin` on a Mac, `~/.cache/bonsaiai/models/<model>/experts-usage/<key>.bin` on Linux (`--experts-key`; `off` for measurements). `BONSAIAI_DEV=moe.usage=FILE` writes the same form. On AMD, `iron.Model.CountExperts` counts the prompt's host routing and reads the decode's routed words back from the next command's scratchpad (no measurable cost).
- **`tools/moeusage`**: `prompts.tsv` (110 prompts, 19 fields, about 25 languages), `collect.sh`, `analyze.py`, `place.py`. Results:

| | gpt-oss-20b (4 of 32) | Qwen3.6 Mac (8 of 256) | Qwen3.6 AMD | gpt-oss-120b (4 of 128) |
|---|---|---|---|---|
| Top half within a field | 74–90 % | 89–95 % | — | — |
| Top half, all fields mixed | 81 % | 81 % | top 64: 59 %, top 128: 83 % | top 64: 88 % |
| Half chosen from other fields: computer, math | 59 %, 63 % | 60 %, 63 % | 45 %, 48 % (top 64) | 69 %, 70 % (top 64) |
| Core (at least an even share in every field) | 141 experts (1.9 GB), 31–41 % of runs | 841 (1.4 GB), 21–28 % | 901, 24–31 % | 515, 29–40 % |
| Experts never run | none | none (8 under 10 runs) | a few (78 under 10) | 5 (39 under 10) |

- The AMD counts of gpt-oss-20b match the Mac's (140 vs 141 core experts, 131 shared), because the attention and the mx4 experts give the same routing. models.yaml's `experts_core` is one list for both vendors.
- On AMD, a layer's core larger than half its places is left out (`internal/llm/iron/pool.go`): with 32 places the core took most places and copies rose 34.4 → 36.7 %.
- **Next-layer guess.** The residual that entered layer l's experts, run through layer l+1's norm weight and router, guesses layer l+1's experts (Fate, MoE-CORE). Hit rate: gpt-oss-20b top 4 86–87 %, top 8 97–98 %. Qwen3.6 top 4 44–48 %, top 8 72–82 %, top 16 95 %. The lower rate is due to picking 8 of 256, not to how the experts split.

## Apple: experts on the CPU (gpt-oss-20b, Qwen3.6)

### Split

- `llm.PlanRouted` cuts the model at every MoE layer. The Neural Engine parts run the token mixer, the router's logits and (Qwen3.6) the shared expert. A part's y is "residual + shared expert"; the next part adds the host's expert output (`moe_o_N`).
- The host takes the top k (`experts.Routing{softmax, Norm}`: softmax over all, renormalized over the chosen) and runs the chosen experts with `experts.Host`. SwiGLU (`ActSiLU`) and no-bias experts are supported. The record carries the router and norm names (`MXFP4.Router`, `Norm`, `NormOffset`: +1 for zero-centered norms), so the prefetch works for any model.
- Formats: gpt-oss attention `lut8r` (lut8 with a scale per row), head `lut6r`, router fp16 (architecture Revision 4). Qwen3.6: router and shared-expert gate fp16, the rest lut8, head lut6r.
- The experts are mapped from the checkpoint (`safetensors.File.Map`, nothing copied). gpt-oss: 10.2 GB.

### MXFP4 kernels (`internal/mxfp4`, NEON)

- e2m1 by table lookup; the activation row quantized to int8 by blocks of 32; SDOT for one vector, SMMLA (`mm28NEON`, FEAT_I8MM, M2 and later) for 8 or more rows of one expert.
- Zero accumulators with `MOVI`, not `EOR v,v,v`: on the M3 EOR waits for the register's old value and the sums serialize. MOVI doubled the kernels (one vector row 65 → 32 µs).
- `mxfp4.Rows` (`mvNEON`): many rows a call. 45.6–47.3 GMAC/s on one core. It is bound by NEON instructions (about 20 a 2 blocks), not memory. Bit-identical to `Dot`.
- Encoding (`mxfp4.Encode`): the power-of-two scale per 32 values is the best (least squared error) of the OCP rule (max exponent − 2) and its neighbours; values round to the nearest e2m1 (ties to even). Relative error 0.113 on normal values.

### Generation: a token's experts

- `Host.runRow`: an expert is split into pieces (128 × 2048 weights) that any core takes. The core that ends an expert's gate/up runs its activation and opens its down. Workers are woken once a layer. The caller waits only for workers inside the work; late workers see the closed run and sleep again. Before this, an expert a core made a layer wait for efficiency cores or late wakers (the last 4 of 8 workers take 85 µs to 3 ms to wake, `TestWake`).
- The activation is `f32.GLU` (NEON on arm64: LD2 splits the gates and ups, Cephes' expf), not `math.Exp` in float64 a value: a gpt-oss expert's 2880 took 22 µs on an M2 while its down products waited. The biases are added into the products and the experts' outputs added with `f32.Axpy`. `runRow`'s arrays are kept for the next token (`Host.rowBufs`): 217 KB a layer had made the collector's clearing and returning 16 % of the experts' CPU. Synthetic gpt-oss-20b layer, M2, 1.5 ms between layers (`TestHostRunGap`): mean 1.51 → 1.39 ms, median 1.11 → 1.07, p99 6.7 → 5.9. Back to back (`BenchmarkHostRun`) about 2 %, within noise: the products read 425 MB of weights.
- `mem.Probe`: ask `mincore` for 2 pages of a range only (a range is read and used whole), and not again within a second (`hostLayer.fresh`). `mincore` on a mapped file is 0.25 µs a page and had been 47 % of the experts' CPU time.
- A layer of 8 experts, all in memory (`TestHostTokenTimeQwen36`): back to back 0.28 ms on 8 cores (0.64 on 1); after a 1.2 ms gap 0.79–0.90 ms. The gap slowdown comes from the calling thread sleeping (`BONSAIAI_TEST_QWEN36_SPIN` removes it), see Open.

### Memory: wiring (`experts.Host.wiring`, `experts.Placement`)

| Experts vs memory | Default |
|---|---|
| ≤ 1/2 | all wired (mlock). M4 32 GB: 1.8 → 0.9 ms a layer, 13.5 → 18.0 tok/s against unwired |
| > 1/2 and ≤ 3/4 (gpt-oss-20b on 16 GB) | a budget of 1/4 of memory (4.3 GB on 16 GiB), wired an expert at a time: core first, then the application's counts. Rebalanced every 30 s (first after 5 s); after `--idle` (5 min) all but the core are unwired |
| > 3/4 (Qwen3.6, 17.1 GB on 16 GiB) | none wired; the page cache keeps what fits (6–7 GB), the system counts it as free |

- Nothing overrides this: `BONSAIAI_MOE_WIRE` was removed on 2026-11-27 (`BONSAIAI_DEV=moe.prefault=wait` still has every page wired in before the first run, for measuring).
- Wiring Qwen3.6 only moves the page cache's share: none 10.6, 2 GB 9.1, 4.3 GB 8.6–8.8 tok/s, and even fully resident layers got slower (system 19 % free vs 51 %).
- **Budget that follows free memory** (`placer.effective`, `mem.PressureNow`, every 5 s). Budget = free memory + what this process wired − 25 % (35 % for 5 min after a system warning); core only at critical (level 4). Changes within 2 % of free memory are ignored. Counting own wiring as free gives a fixed point. Using free percent alone made it oscillate.
- **After a warning** with more than the core wired (`placer.warned`): ceiling one step (1/4 of the budget above the core) below what was wired, held 10 min, then rises a step at a time. A warning soon after a step up doubles the hold (max 80 min). Kept across starts in `experts-usage/ceiling` (`Placement.Ceiling`).
- ENOMEM while loading is retried in place.
- **Replacement policy**: decayed counts (halved, plus recent share). Alternatives in `place.py` all gave 72–74 % hit on average; kept as is.

### Reading experts not in memory

- A mapped file faulted by each core reads 16 KB at a time: 0.4–0.6 GB/s. The same SSD gives 2.6 GB/s for one 1 MiB `pread`, 4.7 GB/s for 4.
- `Host.readIn` / `readChosen` / `experts.reader` (`reader.need`): before a row's (or chunk's) experts run, ranges not in memory are read whole with `pread` (1 MiB pieces, several readers) into the page cache, then used through the mapping. Where `mem.Resident` is missing it falls back to `madvise(WILLNEED)` (0.5 GB/s). `BONSAIAI_DEV=moe.need=0` leaves it to faults.
- **Prefetch** (`experts.prefetcher`, on by default): the guess runs in its own goroutine during the Neural Engine part; guessed experts not wired get `madvise(WILLNEED)` and are read by the readers. Count `prefetchN` = experts a token picks, at least 4 (gpt-oss 4, Qwen3.6 8). For 10 s after a run had to read experts from disk, only the top 2 (`prefetcher.auto`, `reader.short`). `BONSAIAI_DEV=moe.prefetch=N` fixes it, `0` off.
- Cold-read benchmark (`tools/moeusage/read_bench.py`, page cache dropped): one gpt-oss-20b expert (13.2 MB) took 13.9 ms by mapping/page faults, 3.0 ms with O_DIRECT, or 2.6 ms with four 2 MiB reads; a Qwen3.6 expert (6.3 MB) took 6.9 vs 1.4 ms. A warm page-cache read took 0.04 ms. Mac direct reads have not been measured.
- M2 (`TestColdRead`, experts picked by `mincore` as not in memory, 13.3 MB each): faults 0.5–0.6 GB/s (20–27 ms an expert); `madvise(WILLNEED)` then touch 1.7–1.8 GB/s (7.1–8.1 ms); `pread` in 1 MB pieces on 4–8 threads 2.7–2.8 GB/s (4.7–4.8 ms). Even 4.8 ms is longer than the gap between Neural Engine parts (about 1.5 ms), so prefetch cannot hide every miss read from the SSD.

### Prompts

- **Wave** (`decode.Session.Steps`, `decode.Program.RunMany`, `chain.tier.runMany`): run every 128-token step through a part before the next part. Stages are cut at attention layers (`RunPart(i)`). A step at a time through all parts made every step read nearly all experts (Qwen3.6: 17 GB a step, 190.9 GB for 2602 tokens). A wave reads them once (14.6 GB).
  - Carried a step between stages: `decode.Program.Carry(i)` (Qwen3.6 2.6 MB a step). A wave holds up to 64 MB of carries (25 steps, 3200 tokens).
  - Marks (the prompt store's every 512 tokens) can be taken inside a wave. `ctx` is checked between steps and parts; an interrupted wave goes back to the mark before it.
  - Step masks written as fp16 bytes directly (`step.stepMasks`, 3 → 0.1 ms).
  - `TestPagedWave`: bit-identical to step-at-a-time on a synthetic model. Long prompts differ in rounding (the wave sizes the attention cache to its final chunk from the start).
- **Several steps' rows per call** (`chain.moe.runMany`, `hostRows` 512; `prefillHostRows` 2048 when Core AI prefill offload is active): an expert is read once a call. Per row per layer: 128 rows 0.139 ms, 512 0.089, 1024 0.085. `Host.Run` works in groups of 1024 (expert × row) so memory stays one step's (12 MB).
- **Neural Engine prefill offload on Core AI** (`experts.Host.EnablePrefillNPU`, off with `BONSAIAI_DEV=moe.prefill=0`): hot experts with at least 24 rows (`moe.prefill-min-rows`) run on the Neural Engine through one weightless 4D batched-matmul program (`G=8, M=64`, or `G=4, M=128` for large experts, compiled in 0.1–0.2 s), while colder experts run concurrently on the CPU. MXFP4 blocks unpack directly to fp16 in NEON registers (`mxfp4.DequantizeF16`, 40.3 GB/s on one M1 core) into alternating zero-copy input arrays (`AllocInput`), which are released as soon as 1-token decoding begins (zero extra RAM held during generation). Measured on M1 (one layer vs 8-core NEON, cosine 0.99994): `gpt-oss-20b` at 512 rows goes from 222.4 → **160.1 ms** wall (1.39×) and 1691.6 → **484–522 ms** CPU time (3.2–3.5× lower); `Qwen3.6` wave at 2048 rows goes from 275.2 → **222.4 ms** wall (1.24×) and 1940.5 → **618–706 ms** CPU time (2.8–3.1× lower); at 512 rows 65.6 → **61.7 ms** wall with 1.24× lower CPU time.
- LFM2-8B-A1B and earlier: `experts.BuildRows`, `chain.moe.runRows` run each chosen expert once over all rows of a call.

### Qwen3.6 on Apple

- **Derived checkpoint** (`bonsaiai-dev mxfp4`, `qwen35.DeriveMXFP4`): the bf16 experts (64 of 72 GB) neither fit 16 GB nor the disk. Each layer's `gate_up_proj` (256, 1024, 2048) and `down_proj` (256, 2048, 512) are written as gpt-oss-style MXFP4 (`*_blocks`, `*_scales`, gate and up rows interleaved, gate even). 17.1 GB of experts, 22.0 GB in all (vision tower and MTP dropped).
  - Read from Hugging Face with Range requests a layer at a time (`HTTPSource`, 4 streams): 45–70 s a layer, 39 min on an M3. Per-layer files, so it resumes. `bonsaiai_mxfp4` is added to config.json last.
  - bonsaiai-chat (`llm.HostDerived`) writes it to the cache's `derived/Qwen/Qwen3.6-35B-A3B` (`chat.DerivedDir`) without downloading the release. `bonsaiai-dev convert` refuses a checkpoint without MXFP4 experts and points to `bonsaiai-dev mxfp4`.
  - It is an entry of the sources (`chat.DerivedKind`, `converted/Qwen3.6-35B-A3B/any/Qwen3.6-35B-A3B/`, keyed by the release's commit and `derivedVersion`): a machine takes it from there in place of deriving it, and one that derived it puts it in the sources written back to (`bonsaiai-dev models package Qwen3.6-35B-A3B/coreai`; 2026-11-22). AMD does not use it: its experts run on the NPU from the IRON export.
  - A run reads only the experts, from their pack (`chat.ExpertsKind`, `experts/Qwen/Qwen3.6-35B-A3B/experts.safetensors`, 17 GB: the derived checkpoint's MXFP4 tensors, routers and norms byte for byte; its recipe keeps `derived`), as gpt-oss's. A Mac takes the pack, the Core AI export, the tables and the tokenizer from the sources (or Hugging Face: `bonsaiai-dev models hf plan` puts the pack and the tokenizer in the `apple` group) and reads neither the release nor the derived checkpoint (about 20 GB in all, not 72). The derived checkpoint is fetched or derived only to convert or to pack (`chat.prepareHostExperts`); `llm.localCheckpoint` takes the pack for the derived path an export names (2026-12-02).
- **Unsupported configs** are refused by `ParseMoE`: `mlp_only_layers`, `decoder_sparse_step` > 1, `norm_topk_prob` false, sizes not a multiple of 32.
- **Neural Engine inner-dim-1 matmul bug**: in the Gated DeltaNet output o = (QKᵀ ⊙ E) U + Γ Q S0, a chunk of one row gives `matmul (1×1)·(1×128)`, which the Neural Engine computes wrong (off by about 8 on values of 40–70). One-token decoding repeated tokens. A one-row chunk now uses a broadcast mul (`deltaRuleChunks`). The dense Qwen3.5 one-token program got the same change (Revision 2).
- **Conv window output** (Revision 2): the GDN conv window `win_conv_N_new` outputs only the 3 rows the host keeps (one-token program: a slice; 128-token program: a matmul with input `step_window` (1, 3, 131), built from the step's valid tokens by `PagedStepInputs`). Saves 64 MB. This form cannot keep part of a step (partial acceptance of drafts), so such a step runs again (`wholeWindow`). Dense Qwen3.5 is unchanged.
- Checks: `TestMoEAgainstFP64` (synthetic, float64 reference from modeling_qwen3_5_moe.py, relative error 2.5e-6; catches a missing shared gate sigmoid, a missing shared expert, pre-norm input), `TestMoEPagedSteps`, `TestDeriveMXFP4` (cosine ≥ 0.99995 vs dequantized MXFP4), `TestMoEStepWindow`. The real model's float32 reference `tools/ref/ref_qwen36_moe.py` (layer outputs max 48.5: fp16 does not overflow). KL is not measured.
- First start: conversion and Core AI compile about 10 min (51 parts, 2 programs); later loads 0.9 s.
- Context on 16 GB: 180224 (KV 22 KiB a token).

### gpt-oss-20b on Apple

- Parts: attention with sinks, YaRN, the router with its bias. The experts run between parts with the kernels above.
- Accuracy (Neural Engine, KL vs float32 transformers on 5 texts): attention lut8 (one table per 16 rows) 0.284, `lut8r` 0.069, fp16 0.033. Projection rows differ up to 6600× in magnitude, so 16-row tables starve small rows; `lut8r` divides each row by its max (fp16 ≤ 1) and multiplies back before the bias. Head `lut6r` against lut8: about +0.004 mean KL, 10.2 → 8.1 ms a step. `--format-for=self_attn=fp16` gives the best answers.

### Inkling 2 Mini on Apple (paused)

- Paused on 2026-12-06: neither Apple's Neural Engine nor AMD's NPU runs it fast enough. On a 16 GB M3, 2.8–4.8 tokens/s generating and about 14 a second reading prompts (gpt-oss-20b: 12–18 and about 110). A token's work is about four times gpt-oss's (48 layers a token with the loop, 8 of 128 experts each: 384 experts' products against 96), and on 16 GB the experts (13.8 GB in NVFP4) do not stay in memory: even all in memory (the 2 bit experts below) an M3 made 7.4–7.6 tokens/s. To take up again with chips of much more memory bandwidth (or machines of more memory: `tools/inkling2/bench.sh` times it without the weights).
- Fewer bits than NVFP4, for 16 GB (tried, not taken): uniform codes by blocks of 32 with an fp16 scale, rounded with the inputs' importance (unsloth's imatrix of Inkling-2-Mini): Q2 (2.5 bits, `mxfp4.Q2`, a NEON kernel) and Q3 (3.5 bits, `mxfp4.Q3`, Go), the host taking a form for the gate and up and another for the down (`resolveFormat`). Q2 everywhere: 7.6 GB, 7.4–7.6 tokens/s, KL 0.72 (argmax 19/33); its gate and up alone 0.61; Q2 in layers 0–5, 6–11, 12–17, 18–23 alone 0.13, 0.18, 0.37, 0.67. Q3 everywhere 10.7 GB, KL 0.23; in those groups alone 0.061, 0.060, 0.110, 0.168 (NVFP4 everywhere 0.035): Q3 in layers 0–11 would save 1.5 GB for about +0.05. Uniform codes lose more than they save; unsloth's UD-IQ2_XXS (lattice codebooks, experts about 7.4 GB) is not measured here. `lowbit_variant_test.go` writes such checkpoints.

- Port (`internal/llm/inkling2`, from transformers' modeling_inkling2_loop.py): the passes are layers of their own (Layers 48, `WeightLayer`), as Ouro's. Cut at every layer's router (`llm.Routed`): a part is a layer's end (post_mlp_convolution of the experts' output, added to the residual) and the next layer up to its router (attention residuals, the messages of passes 2 and 3, the attention and its convolution, the MLP's input and norm). What a layer takes besides its hidden state is passed between the parts by name: `blk_V` (the hidden state entering a layer that starts a block) and `loop_P` (pass P's output).
- With a cache every layer attends in the program, not split at its attention (the relative position bias and the per-token sinks are the program's): the sliding layers over a ring of their window, the full layers over `Cache` positions, and four convolution windows a layer (`win_k/v/a/m_V`). The cached keys' relative bias comes from a one-hot of their distances that the host gives (`rel_sliding`, `rel_full`: extent × keys), the step's own keys' by a relative shift (Transformer-XL's), and the full layers' query scale `log_scale` (1 within 8192 positions).
- fp16: the attention residuals' norm divides each state by its largest value before squaring it (states of the residual stream; the tests' random weights reach 900), with the epsilon scaled to match.
- Experts: a derived checkpoint (`DeriveHostExperts`, the release read over HTTP a layer at a time, about 19 GB): NVFP4 as released (values, an FP8 scale a 16, each expert's amax / denominator), MXFP8 made Q8 (int8 a 32 with an fp16 scale: 0.54 % weight error, cosine 0.99999 on layer 21's expert 0).
- Kernels (`mxfp4.RowsNV`, `RowsQ8`, NEON): 32 NVFP4 values are an MXFP4 block's 16 bytes; ADDP of two blocks' SDOT sums gives their halves' sums, which take the FP8 scales turned into fp16 by a shift (USHLL #7, FCVTL; the value is 256 times that). An expert's gate and up (2304 × 2304) on one M3 core: NVFP4 116 µs, MXFP4 113 µs, Q8 78 µs (the vector's scales paired once a call). A layer's 8 experts all in memory take 0.52 ms on an idle M3, no faster past 4 cores: the reading of the weights from memory bounds it.
- `experts.Host` takes the form per layer (`MXFP4.Format`), the soft capped SwiGLU (`ActSoftcap`) and the router's bias for the choice (`Routing.Bias` with `Host.RouterBias`: the chain's host path passed no bias before).
- The passes share their experts: layers of a record naming the same tensors share one mapping (`Host.canon`), counted once in the memory (15.8 GB, not 26) and in the usage and the wiring, under the first pass's layer; a pack holds each tensor once. On 16 GB none are wired, as Qwen3.6's.
- The next layer's experts are guessed and brought in as for the other models (prefetcher: this layer's experts' input over its norm weight, times the next one's, through the next router), the bias added to the sigmoid of the logits as the routing does (`MXFP4.RouterSigmoid`). On Inkling-2-Mini's reference (33 tokens, 47 layer pairs) the guess's top 8 held 75.7 % of the experts run (72.4 % with the bias on the logits), its top 16 92.1 %; 68.8 % where a pass restarts. Not yet measured on the device.
- Checks: `TestAgainstFP64` (synthetic, a float64 forward from modeling_inkling2_loop.py: logits 1.1e-5), `TestCachedSteps` (1 and 3 tokens a step, ring caches: 1.4e-5), `TestDeriveHostExperts`, `TestHostFormats`. Against transformers 5.26 itself on random weights (`TestWriteTinyRelease` → `tools/ref/ref_inkling2.py` → `TestReference`): every part fed the reference's inputs within 5e-4 (fp16 weights), 0.0013 with every operation rounded to fp16; the whole model with the experts in float64: logits 0.0023, argmax 12/12. With the host's experts (int8 vectors, about 1.2 % a layer) the tiny random model drifts (argmax 3/12); the real one does not (below).
- Inkling-2-Mini against transformers 5.26 (`TestReference`, the derived checkpoint, 33 tokens of a chat prompt, fp16 weights, M3 16 GB): tensors 0 missing, 0 mismatched, 0 unused besides the experts; every one of the 49 parts fed the reference's inputs within 2e-4 (0.0016 with every operation rounded to fp16); the host's experts on the reference's inputs 0.8–1.2 % a layer (cosine ≥ 0.99993). The whole model: experts in float64 argmax 33/33, KL 0.0012 (fp16 rounding: 33/33, 0.0019); the host's experts 32/33, KL 0.0088 (fp16 rounding: 31/33, 0.0146). The residual stream reaches 349 (the attention residuals' inputs), past fp16's squares: the max-abs norm above is needed. The reference took 175 s and 13.5 GB; deriving the checkpoint over HTTP 39 min.
- On the device (`TestReferenceOnNeuralEngine`, M3 16 GB, Core AI, fp16 weights, a cache of 256, a token a step; 49 parts, converted in 8 s): against the reference's 33 tokens KL 0.0067, argmax 31/33; greedy from there it thinks in English and answers 「東京です。」. 2.3 tokens/s over 128 tokens: the experts take 6.6 ms of a layer's row (317 ms of a token's 430), 1.48 ms with all of them in memory and 7.84 ms with some to read (59 % of the rows). A token's experts are 1.8 GB (8 of about 4.5 MB in each of 48 layers); 4.2 of the 15.8 GB stayed in memory, 10.8 % of what was chosen was not there (about 200 MB read a token). The guess's top 8 held 75.8 % of the experts run.
- The output layer's part leaves the logits' soft cap to the host (`HostSoftcap`): with its tanh over the 200058 logits Core AI put the whole part on the GPU (M3); without it every part is on the Neural Engine. lut8 parts (the recipe's): KL 0.0138, argmax 32/33, 2.7 tokens/s over 128 tokens, the experts 297 ms of a token's 370.
- bonsaiai-chat (`-m Inkling-2-Mini`, `develop`; chat format `chat.Inkling2`, its template's renders matched): a cache of 8192 (`UnpagedContext`: a prompt's call of 128 within the 16384 keys), programs of 1 and 128 tokens (the last row's logits alone). First run on an M3 16 GB, the experts' pages cold: the thinking, then 「東京です。」, 1.5 tokens/s; preparing 1 min 57 s (the pack of the experts, 15.8 GB, written once). The derived checkpoint's experts are named the same in both forms (`w13_values`, …), the host telling NVFP4 from Q8 by their type (`experts.FormatNVFP4OrQ8`), since a prepare reads the release's config.json, which does not say which layers were MXFP8. A model whose checkpoint its preparation derives is not downloaded ahead (`chat.FetchConvertInputs`: the release's 19.5 GB were).
- The cache's length costs: with 8192 (bonsaiai-chat's) a token took 439 ms against 377 with 256 (2.3 and 2.7 tokens/s, M3 16 GB, lut8, 128 tokens): the cached keys' relative bias was a one-hot of distances (extent × keys) that the host made every step (33.5 MB of float32 at 8192) and each attention layer read (about 218 MB a token over the 48 layers), and the larger caches leave less of the page cache to the experts (3.3 GB of them stayed against 4.5). Now a cache of whole blocks of the extent takes the distances in two blocks (`blockedDistances`: those under 1024 positions before the step are in the block of the slot before it and the one before that; `rel_full_a`/`_b`, one-hot 1024 × 1024, and `_c`/`_p`, which block): 2.9 tokens/s at 8192 (Revision 2), then 2.5–3.6 over later runs of the same programs (the page cache's state: 5.6–6.6 GB of the experts staying).
- Prompts: with s queries a call, the relative bias's shift (row t moved by t, read from the rows flattened) made dimensions of s × (e + s): 32768 for the step's own keys and 147456 for the cached ones at 128, past the 16384 the Neural Engine takes, so Core AI put 48 of the 49 parts of the program of 128 on the GPU (the program of 1 was all on the Neural Engine). `skew` now shifts the rows in groups whose flattening is under 16384 (Revision 3; `TestCachedSteps` with 5 tokens in groups of 3 and 2): every part of the program of 128 on the Neural Engine, a 33-token prompt in one call 8.7 s against 17.4. But the program reading prompts beside the one that generates costs the generating: on 16 GB the Neural Engine holds about 4.8 GB more (wired memory 9.5 GB against 4.6), the experts in memory fall to 1.6 GB (to 3.4 with a program of 32) and the tokens come at 1.3 a second (2.5) against 3.4 with the program of 1 alone, while a prompt is read little faster (33 tokens in 8.3 s with 128, 5.3 s with 32; the experts' reads bound both). So on 16 GB the program reading prompts is loaded on demand (`prefill: ondemand`, below), two held from 32 GB.
- On 16 GB the release's 8 bit experts in 4 bits (models.yaml's `experts_form: nvfp4`, `inkling2.DeriveHostExpertsForm`: from the MXFP8, each expert's factor, each 16's FP8 scale of the least squared error): 13.8 GB of experts, KL 0.0314 against 0.0145 (argmax 31/33). The form has a derived checkpoint, an experts' pack and exports of its own (`chat.formRepo`: Inkling-2-Mini+nvfp4; `llm.FormDerived`), 32 GB keeps Q8. bonsaiai-chat on the M3 16 GB, the checkpoint derived from Hugging Face in 15 min (16.98 GB): a prompt of 1143 tokens in 77.5–80.7 s, then 2.8–3.0 tokens/s (Q8: 2.1–2.6 in the same state of memory, 4.9 GB of the experts staying).
- On demand (`chat.PrefillOnDemand`, `decode.Session.AddOnDemand`): the program of 128 tokens a call in Core AI programs of its own (`llm.AIProgram.Apart`; as functions of the other's, closed, its memory stayed while the other's program was loaded: wired 8.2 GB after a prompt, 7.1 closed), loaded for a step of more tokens than the program of 1 takes (1.1 s from Core AI's cache, once compiled: 2 min at the first prepare) and closed after two steps of one token in a row (a prompt's last token alone does not close it): wired 7.75 GB after a prompt, 2.8 closed. bonsaiai-chat, M3 16 GB, a prompt of 1143 tokens: 124.8 s against 466.4 s a token a call (3.7 times), then 2.6 tokens/s against 2.1; the weights twice on the disk (1 GB more). A call reads most of the experts whatever its rows: one of 128 read about 21 GB (more than the 15.8 GB of them, the loop's three passes each reading layers 6 to 17 again, past the 4 GB the page cache kept), so the program on demand takes 256 tokens a call (`onDemandPrefillSeq`): 1143 tokens in 104–109 s against 125–145 with 128, the generating after at 2.3–2.6 tokens/s (its first compile 3 min). A call's NVFP4 experts by SMMLA as MXFP4's (`mxfp4.RunNV`, `mmNV28NEON`: a block's two halves into accumulators of their own, each times its FP8 scale): a layer of 256 rows 99 → 48–50 ms, of 128 45 → 29–34 (M3, all in memory), 1155 tokens 90–107 → 69–77 s a prompt (256 a call; KL of its last token 0.0000). 512 tokens a call read them in 73 and 92 s against 80 and 89 with 256, its first compile 6.6 min: not taken. Guessing the next layer's experts from a call's rows and reading them beside it (the prefetcher over all the rows) did not count: 133–145 s against 139–146, the disk already busy (tried, not taken).
- The parts of the loop's passes with the same weights (layers 6 to 16's three, 17's two) are functions of one Core AI program (`llm.ConvertAI`, `loopStart`, for models both `Looped` and `Routed`), their weights on the disk and the Neural Engine once, and the output layer is in lut6r (the recipe's version 3): the programs 1.0 GB against 1.8 (25 Core AI programs for 49 parts), KL 0.0145 against 0.0138; the speed within the runs' spread (2.8–3.0 tokens/s against 2.8–2.9 in turn).
- A row's reads beside its products (ec4944d3, `Host.startSingleRowReads`, `rowReady`): the chosen experts are asked about once and those not in memory read by their own readers while the cores run the ones that are, each expert's pieces taken as its ranges arrive; the prefetcher waits while a row's reads go on (`waitForeground`) and drops what it queued for a layer that has run, between its 1 MiB pieces too (`readInPrefetch`); the step's relative distances written into the programs' fp16 inputs in place (`llm.StepInputsWriter`), the logits' soft cap through `f32.Sigmoid`. About 20–25 % faster on the M3 16 GB (the commit's measurement); on 2026-12-05 2.5 tokens/s with 4 GB of the experts staying, where 2.2 had been. Running Inkling-2-Mini under -race found `hostLayer.seen` made lazily while readers asked it (made with the layer since); `TestHostColdReads` runs those reads beside the prefetcher on every test (the probe told nothing is in memory), and under -race it finds that race every time. The wiring's budget counts each expert at its own layer's size (`placer.size`): counted at the largest (Q8's 8.5 MB), a 24 GB machine's budget of 6 GB wired about 3.2 of the NVFP4 experts.
- Tried, not taken: the prefetcher dropping the reads of layers that have run before a reader takes them, alone (about 120 of a run dropped, 3.5 tokens/s with or without; with the waiting for a row's reads, above, it counts); the Q8 layers (20–23) in NVFP4 (4 bits a 16 with an FP8 scale and each expert's factor, rounded from the Q8): 13.8 GB of experts, 3.4–3.6 tokens/s against Q8's 2.5–2.8 in turn, but KL 0.0382 against 0.0138 and the greedy tokens part from the 10th; With each 16 values' FP8 scale searched (three below to one above the nearest, the least squared error) the weights are as far off (8.6 % in every tensor of the four layers: their values are as spread as a normal's, which 4 bits round no closer) and KL 0.0314 (lut6r head; 0.0145 with Q8); layers 22–23 alone 0.0202 (argmax 32/33), 20–21 alone 0.0293 (30/33): the first two of the four are the ones the release keeps in 8 bits for. Cold experts read past the page cache (`moe.nocache`, on by default) do not make the passes read again what an earlier pass read: off, the same 2.7–2.9 tokens/s and 24–25 GB read. Skipping the trailing experts of small weight (`moe.min-ratio`): R 0.1 skips 2 % of them for KL 0.091 (argmax 26/33), 0.2 10 % for 0.17, 0.3 23 % for 0.56: the sigmoid routing's weights are flat, every one counts. Fewer guessed experts brought in (`moe.prefetch`, by turns, twice, with 3–3.6 GB of the experts staying): 0, 2 and 8 all 2.0–2.2 tokens/s; 8 halves the experts not in memory when chosen (11 % against 24 % with none) but the reads take as long: the disk bounds the token, not when it reads.
- What bounds a token on 16 GB is how much of the experts the disk reads, not how: experts not in memory read alone (4 ranges, 1 MiB pieces, 8 readers) at 2.7–2.9 GB/s, the SSD's (an expert 1.7 ms; its pieces all at once no faster); in a run without the prefetcher the experts' reads go at 2.2–2.45 GB/s and take more than half of it (72 GB over 128 tokens with 4 GB of the experts in memory, 23 % not there when chosen); with it they go at 1.3–1.6 GB/s beside its reads, half as many in the foreground, the token as long. So the speed follows the memory left to the page cache: 6 GB of the experts staying 3.4 tokens/s, 4 GB 2.2 (a browser holding 5–6 GB beside it).
- Timing without the weights (`TestSyntheticSpeedOnNeuralEngine`, `tools/inkling2/bench.sh`): a derived checkpoint of the model's shapes with random values written on the machine (18 GB in 52 s on the M3), converted as the recipe converts (29 s), then a prompt and generated tokens, the programs of 1 and of 128 tokens a call in turn; nothing downloaded. The random router spreads its choices evenly (the guess's top 8 held 50 % against the model's 76 %), so where the experts do not all stay in memory it reads more than the model does.
- Not done (by the expected gain): prompts' experts a row at a time (`hostLayer.rows` for every vector of NVFP4 and Q8), the relative bias over the whole cache (a ring of the last 1024 keys would take a one-hot of 1024 × 1024; a slice from the position at run time is the GPU's on the Neural Engine).

### LFM2-8B-A1B on the Neural Engine

- A part ends at each MoE layer with fp16 router logits and the experts' input (`moe_x_N`, `moe_logits_N`). The host takes the top 4 and runs a program without weights on the chosen experts. Their int8 weights live in arrays of that program that hold every layer's experts (7.22 GiB, read once, shared by chains that `Share`).
- The experts' scales are picked by `gather_nd` with int16 indices: the M2 and M3 run it, the M1 does not (`not_on: [M1]`, `chat` refuses on an M1).
- `PlanRouted` with `Paged` also splits at attention (a part of no layers, `NoLayers`) for a 128000 context.
- Short of memory, macOS compresses the expert arrays and prompts take up to 3× as long. An app's `reserve_moe_memory` (`ai.LoadSettings`, bonsaiai-chat `--reserve-moe-memory=8GB` or `50%`) wires them up to that much; none by default, as the wired arrays stay so while the model is loaded, idle too. LFM2-8B-A1B on a 16 GB M2 (2026-11-27, 2352 tokens of prompt, 300 generated, 3 runs each in turn): none 17.0–17.1 s and 11.9–12.8 tok/s, 4GB 16.5–16.9 s and 12.8–13.4, all (7.23 GiB) 16.1–16.3 s and 12.9–13.6; with another process holding 6 GB, none 19.1–19.3 s and 5.9–6.3 tok/s, all 17.8–18.0 s and 11.6–11.7. Unwired, the Neural Engine wires 4–5 GB of the arrays while it runs them anyway (wired memory 6.7–7.1 GB against 10.1 GB at most).

### Ming-Image's Ling as a text encoder (Apple)

- Not a chat model: `internal/imagegen/ming` runs a prompt's rows once and gives hidden states 5, 12 and 20 (Ming's `selected_hidden_states_layers`, the last after the final norm). Not in the catalog and no recipe yet; the connector, the DiT and the VAE are not ported. `tools/coreai/minghidden` derives, converts and runs it.
- **Derived checkpoint** (`ming.DeriveMXFP4`, `minghidden derive`): Ming's `mllm/` (34 GB, an expert's three projections a tensor each in bf16) → 8.8 GB, the experts in Qwen3.6's derived form (gate and up interleaved, the gate the even rows), the rest as they are under Ling's own names (`model.model.` → `model.`). Left out: the vision tower, `linear_proj`, the audio router and the head (0.6 GB); the image router (`image_gate`) stays for the learned queries' rows (derive version 2). 4 min on an M1 from a local copy, peak 1.7 GB; it also reads from Hugging Face a layer at a time (`hf:`).
- **Programs** (`mil.TextPart`): one a MoE layer (19), its attention, the shared expert (lut8) and the router's logits (fp16) side by side in one output with the experts' input; the first holds dense layer 0. Each program has a function per prompt length (`r128`, `r512`, `r2048`, the weights once); a prompt runs at the shortest that holds it, pad rows after it (causal). The attention runs 512 queries a chunk, each over the keys up to its last row. Partial RoPE (64 of 128); `video_rope` is plain RoPE for text rows.
- **Host step** between programs: the group-limited routing (`mil.Ling.Choose`, BailingMoeV2Gate's), the experts with `experts.Host`, the residual add, and the final norm in float32. The experts are mapped and never wired (`experts.Placement.Unwired`): a prompt of 46 tokens already runs most of a layer's experts, and wiring 8 GB for a step run once a picture would keep it taken.
- The residual reaches 14900 (the first token): within fp16, so `TextScale` is 1.
- Accuracy against a float32 reference in numpy after Ming's `modeling_bailing_moe_v2.py` (`tools/ref/ref_ming_ling.py`), as PR #397's metric (Ming's `proj_directvlm` of the three hidden states, relative error of the rows centered on the reference's mean), prompts of 46 / 49 / 197 / 1407 tokens: Neural Engine 0.077 / 0.081 / 0.090 / 0.115; the same reference with the MXFP4 experts dequantized 0.078 / 0.080 / 0.088 / 0.110. So the error is the experts' 4 bits, the Neural Engine adds about nothing (against the MXFP4 reference: 0.032–0.041 up to 197 tokens, the CPU interpreter in float32 0.020–0.030, the rest being the host kernels' int8 activations and routing flips). At 1407 tokens (the `r2048` function) the Neural Engine adds more: 0.070 against the MXFP4 reference, the worst row's cosine 0.90 (0.94 for the MXFP4 reference alone); not looked into (open). AMD (q8 attention, q4nx experts): 0.078–0.113. The 1407-token prompt is one paragraph repeated.
- M1 16 GB (macOS 27.2), page cache warm: 46 / 197 / 1407 tokens 0.5 / 0.9 / 5.1 s (programs 0.27 / 0.32 / 0.97 s, the experts the rest; 3.4 / 5.3 / 13.3 s on AMD); process peak 0.5 GB, plus the experts in the page cache. First run: the device compiles the 19 programs (every function at once) in about 136 s. Cold reads of the experts (8.1 GB) not measured.

- **lut4 experts on the Neural Engine (probe, 2026-11-29, M1)**. Weight error of an expert's projection against bf16: MXFP4 0.112, lut4 by 16-row tables uniform 0.15–0.20, k-means from min/max 0.13–0.16 (`minghidden lut4`). Ming's condition with the experts lut4 k-means (`ref_ming_ling.py --lut4`): 0.098 / 0.098 / 0.102 / 0.135 against MXFP4's 0.078 / 0.080 / 0.088 / 0.110; the picture through the Neural Engine's DiT is the same (26 dB between the two, the reference 21.1 → 19.2 dB). A layer's 256 experts as constants in one program (`mil.ExpertsPart`, `tools/coreai/mingexperts`): 0.40 GB; one batched matmul over the experts fails the compiler ("Dram legalizer internal error"), an expert's own two linears compile (81 s for four slot sizes) and run on the Neural Engine: a call 11 / 14 / 19 / 37 ms at 8 / 16 / 32 / 64 rows an expert; a load 0.03–0.06 s, also after 4 GB of other programs. 19 layers are 7.6 GB, past the M1's ~3 GB held, so a prompt loads each in turn. Wired in as an option (`TextOptions.Experts`, `minghidden convert -experts`: a program a layer after its text part, slots of 16 or 64 rows by the prompt's length, more calls while an expert has rows left; `TextEncoder.HostExperts` forces the CPU): on the M1 the text encoder took 6.7 s against 3.5 s with the CPU's MXFP4 (46 tokens and the 256 queries, warm; 67 s the first time the 19 programs load), `proj_directvlm` 0.102 from the reference against 0.070, the picture the same (24.9 dB between them). So the CPU stays the default on the M1; Macs that hold more of the Neural Engine's programs are not measured.

### Numbers (Apple)

| Model, machine | Generation | Prompt | Memory |
|---|---|---|---|
| Qwen3.6-35B-A3B, M3 16 GB (MacBook Air 15, macOS 27.2) | 10.9–11.0 tok/s (8 prompts × 150 tokens) | 2602 tokens 21.0–21.5 s; 621 tokens 8.1 s | process 0.75 GB + Neural Engine 1.94 GB = 2.69 GB, plus 6–7 GB of page cache |
| gpt-oss-20b, M3 16 GB, quiet | all wired 17.0–18.1; budget 4.3 GB 17.5–18.1 | 3914 tokens 33–38 s | process 0.5 + budget + Neural Engine 1.44 GiB |
| gpt-oss-20b, M3 16 GB, busy page cache | 12.2–12.4 → 14.1 tok/s with the CPU changes of the generation section | 707 tokens over 8 prompts 14.2–14.5 s | |
| gpt-oss-20b, M4 32 GB | wired 17.4–18.0 | 2157 tokens 26.7–30.5 s | |
| gpt-oss-20b, M2 16 GB (MacBook Air), memory to spare | default budget (ceiling 3.1 GB) 13.9; all wired 14.2–14.4; unwired 13.6–13.7 | — | |
| gpt-oss-20b, M2 16 GB, other apps as usual | budgets of 3–6 GB with prefetch 12.4–12.6 | — | |
| gpt-oss-20b, M2 16 GB, memory short (page-ins 23–58 GB a run) | default budget: English 10.1, code 8.8 | 77–89 tokens 2.3–3.3 s | |
| LFM2-8B-A1B, M3 16 GB | 15.0–16.1 | 1503 tokens 8.6–10.9 s | 8.0 GB |
| LFM2-8B-A1B, M2 | 12.0–13.7 | 1624 tokens 13–14.5 s | 8.0 GB |

- Qwen3.6 step at 10 tok/s (106 ms): experts 51 ms, Neural Engine about 55 ms (a GDN part 1.3 ms, head about 8 ms). Since then, layers whose experts are all in memory went 0.57 → 0.36–0.42 ms; layers that read (about 30 %) stay at 1.6 ms. Another process taking 3 GB dropped 9.8–11.5 to 8.4 tok/s.
- Qwen3.6 prompt of 2602 tokens: experts about 17.5 s (reading 14.6 GB about 4 s), Neural Engine parts and attention about 3.5 s.
- gpt-oss-20b M2 step (memory short, 96 ms): experts 24 × 2.39 = 57 ms, 37 Neural Engine calls about 32 ms (about 0.85 ms each), host attention 12 × 0.53 = 6.4 ms. With memory to spare (80 ms) the experts take 41 ms. The 37 parts read 1.09 GB of weights a token (head 436 MB), about 34 GB/s: weight reads, not the fixed cost of a call.
- gpt-oss-20b M2 prefetch (other apps as usual): +2 % at 6 GB, +4 % at 4 GB; with it, 3 GB is as fast as 6 GB. It adds 2–3 GB of page-ins a run for wrong guesses.
- gpt-oss-20b M2 `reader.need` (memory short, against `moe.need=0`): English 9.3 → 10.1, code 7.9 → 8.8 tok/s; a layer that met an expert not in memory 18.5 → 8.6 ms; prompts of 77–89 tokens 4.8–6.8 → 2.3–3.3 s. Speed then follows the count of experts not in memory (English 4.6–4.8 % of layers, code 7.2–7.8 %).
- Power, M2 16 GB, gpt-oss-20b: about 7.0 W whatever the wiring; 0.50 J a token with memory to spare, 0.71 J while reading experts from disk. M3: 8.96 W, 0.52 J.

## Qualcomm: parts on the HTP, experts on the CPU (LFM2-8B-A1B)

- The Hexagon NPU through the stock driver (HNRD 2.41) takes no expert's weights at run time at the speed of weights held in a graph: inputs in shared memory, `Gather`, predication and switched ops were measured ([qualcomm.md](qualcomm.md), section 4). The published fast forms (EStream, llama.cpp's Hexagon backend) run DSP code of their own, which HNRD refuses
- So the parts (convolutions, attention, routers, the dense layers) are Core ML programs lowered to QNN graphs on the HTP, cut at every MoE layer and every attention layer as Core AI's (`llm.PlanRouted`; 29 parts for LFM2-8B-A1B), and the experts run on the CPU in MXFP4 with `experts.Host`, as gpt-oss's and Qwen3.6's on a Mac
- The experts are written at the conversion from the checkpoint's bf16 (`experts.WriteMXFP4File`, `llm.ConvertRoutedGraph`): `qnn/lfm2moe-experts-mxfp4.safetensors`, 3.83 GiB in 94 s, one file for both programs. No derived checkpoint. `ConvertTiers` hands a MoE model to the backend's `GraphNPU.ConvertRouted` (`internal/llm/backends.go`)
- LFM2-MoE's `expert_bias` (the choice's bias) is read with them (`MXFP4.ChoiceBias`, `Host.ChoiceBias`); the CPU path had passed none
- Windows: `safetensors.File.Map` maps the file (`MapViewOfFile`) as on Unix. Read into the heap, the experts' 4.1 GB let the collector grow the engine to 16 GB private (20.5 GB peak) over a long prompt; mapped, 0.94 GB private. I8MM (SMMLA) is detected on Windows (`IsProcessorFeaturePresent` 66): 128 rows a layer 21–27 → 10.5–11.9 ms

| LFM2-8B-A1B, Snapdragon X2 Plus (2026-12-03) | |
|---|---|
| Short answer (400 tokens) | 42.7–48.1 tok/s (parts in fp16: 30.9–32.7) |
| Prompt of 5753 tokens | 17.5–17.9 s (fp16 parts 16.3–16.5; without I8MM 26.0–26.3) |
| After it | 32.7–35.3 tok/s (fp16 parts 27.0–27.3) |
| A step (q 1) | 36.9 ms: experts 22 × 0.48 ms on the CPU, 29 parts and 6 attention calls on the HTP |
| Engine after a long prompt | 0.94 GB private; working set 2.7 GB, 9.3 GB at its peak (the experts' file pages) |
| First preparation | 3 min 48 s (conversion, the experts' file, compile 1 min 44 s); later loads 12–14 s |

- The parts in int8 with 16 bit activations (model-recipes.yaml `qualcomm.convert`), the routers (`feed_forward.gate`) in fp16. Their ranges are measured on the CPU with the parts cut at the experts, their caches inside, and the experts between them (`calib.MeasureRouted`): 89 of 89 linears, 1 min 38 s
- KL a token over 128 tokens of two texts (README, Go), against the CPU's float32 with the same MXFP4 experts (`calib.RoutedCPU`; `TestQNNKL`): HTP fp16 0.199 / 0.049 (top-1 81 / 94 %), int8 0.150 / 0.069 (82 / 92 %). Against each other 0.23 / 0.09, and keeping one class of linears in fp16 (embedding and head, `conv.in_proj`, `conv.out_proj`, the dense MLPs, attention) changed nothing: the experts a row chooses follow small differences (fp16 against fp16 again: 0)
- Prompt experts on the HTP: measured, not taken ([qualcomm.md](qualcomm.md), section 4)
- Not done yet: fewer calls a step (29 parts and 6 attention calls), the qnn-ARCH package (refuses a MoE model)

### gpt-oss-20b on Qualcomm (2026-12-04)

- The same form: 37 parts on the HTP (fp16), the experts on the CPU from the checkpoint's MXFP4 as Apple's (`HostRouted`, nothing written; the experts' pack of the sources), 24 to 27 s to load
- Answers right in English and Japanese (thinking, then the final channel) after two fixes of the HTP's fp16 ([qualcomm.md](qualcomm.md), section 3)
- First 12.1–12.4 tokens/s: a step of 84 ms, the experts 24 × about 1.0 ms (0.70 back to back alone: workers waking between the NPU's calls), the full attention 12 × 1.6–2.0 ms over chunks of 8192 (the shorter chunks' form for the Hexagon NPU, `paged.Single`, gives no m and l to add the sinks to), the head 11.9 ms (fp16, 1.16 GB)
- Shorter chunks of 512 to 4096 in the model's form for a model with sinks (`*.attnN-sinks.mlpackage`, listed beside the manifest in `*.sinks.json`, `llm.ReadSinkSmaller`; the manifest's fields are hashed by the Core AI versions): 17.7–18.3 tokens/s, 79 tokens of prompt 1.2–1.4 s
- `BONSAIAI_DEV=mxfp4.spin=US`: idle workers poll that long before sleeping. 3000: 20.1–20.2 tokens/s (the experts' p99 10 → 3 ms); 1000: 18.5–20.0. Not the default yet (power not measured)

| gpt-oss-20b, Snapdragon X2 Plus (2026-12-04) | |
|---|---|
| Generation, short | 17.7–18.3 tok/s (20.1–20.2 with `mxfp4.spin=3000`) |
| Generation after 5534 tokens | 14.5 tok/s |
| Prompt of 1363 tokens | 12.9 s (106 tok/s): a 128-token call 1122 ms, the experts about 0.33 ms a row's layer (M2: 0.139), the attention 12 × 19 ms |
| Prompt of 5534 tokens | 98.9 s (56 tok/s) |

- A second long prompt after one of 5534 tokens failed to load: "Failed to map buffer", "Could not allocate persistent weights buffer", the engine ended (0xc00000aa). Open
- Windows: `mem.Physical` was 0 (`GlobalMemoryStatusEx` now), so the experts were never wired: 2.0 ms a layer, p99 10 ms. Wired (`VirtualLock` with the working set's minimum raised) 1.0 ms
- Not done: the NPU's mappings after a long conversation (above), the prompt's experts (rows of several calls a run, as the Mac's wave; I8MM on Oryon), the long context's attention, the head in int8, the parts' calibration (the CPU's reference needs a model split at its attention for gpt-oss), memory a machine

## AMD: IRON (Ryzen AI 9 365)

The NPU reads only pinned buffers (banks). An expert's position in its table is chosen at call time: the scratchpad words of a command (at most 32 words) are added to the shim DMA's addresses (`Affine`), so an operator reads the chosen experts in place, with no copy.

### Qwen3.6 decode

- A layer is 2 commands with an empty host step between (decode has 81 commands a step):
  - **A**: the mixer, residual, post-attention norm, router GEMV (256 rows + 1 shared-gate row), `MoERoute`.
  - **B**: the experts. One operator `MoEExperts` (gate/up and down in one program, as gpt-oss's `MX4Experts`; the activation goes through DRAM). Its table holds the routed experts and then the shared expert as the last entry. SiLU × up × routing weight is applied at the gate/up exit (`moe_glu`), and the residual is added at the down exit.
- **`MoERoute`** (`kernels/moe_route.cc`, one core, vectorized, 0.1 ms): top 8 (ties to the lower index), softmax over the chosen (bf16, as transformers), shared sigmoid. It writes command B's scratchpad words (`id × expert bytes`). Which words to write comes from a table filled at export from IRON's lowering (`params.txt`, `Qwen35Moe.program_rows`).
  - Its output is a feedback buffer used as B's ctrl scratchpad (manifest `fed`; `Run.UseScratchpad`). The host never reads the logits.
  - The feedback buffer must be in the device heap (`BufferInstructions`); an ordinary BO as scratchpad fails with `ERT_CMD_STATE_ERROR`. The command processor reads device addresses, but the shim DMA uses the process's virtual address (PASID), so relocations of a heap buffer use the virtual address (`buffer.dmaAddr`).
- **Gated DeltaNet operator** (`tools/amd/iron_gdn.py`, `kernels/gdn.cc`): 8 columns × 2 cores; the recurrence after mlir-aie's `gated_delta_rule.cc`. The short conv (`gdn_conv`, history in the state's first pair of each column) and the gated norm (`gdn_norm`, y/rms(y)·silu(z) in float32, norm weight folded into `out_proj`) run inside the operator. The operator reads and writes the checkpoint slots directly (`gdn_operator(slots=)`). q/k SiLU once per key head (`gdn_gather_conv_v`). in_proj (8704) and z (4096) share one table of 12800 rows (200 column blocks, 25 per column).
- Attention layer: q, k, v and gate in one table (9216 rows); q/k norms written to one state so RoPE runs once. Residual added in the out_proj / o_proj GEMV (`into_linear`).
- **`stepBarrier`**: before each decode step, an empty instance of the decode ELF runs on a separate hardware context (0.3 ms). Without it, command 0 after the last layer's B hangs (`ERT_CMD_STATE_TIMEOUT`) once the conv is inside GDN. The cause is unknown; running the barrier on the same context also hangs.
- Formats: experts and head q4 (q4nx), mixers q8.

### Qwen3.6 prompt (chunks of 256)

- A scratchpad cannot hold 2048 positions, and no DMA groups tokens by data-dependent indices. So the prompt does:
  - **A**: mixer, residual h (copied to state `moe_h`), normed hn, router logits (C × 320).
  - **Host route** (`moe_route`, `topK` selection): top 8 per token; rows sorted by expert; per-expert counts (512 words: 256 counts plus the pad count); only real rows written.
  - **B**: shared expert (q4 Linear), `MoEGroupGateUp`, `MoEGroupDown` (`tools/amd/iron_moep.py`, `kernels/moe_rows.cc`). The weight stream is static: every expert's weights flow once a pass; each core loops an expert's row count read from the data. Pad rows go last, are read through and output 0.
  - **Host combine** (`moeHostCombine`, split per token over CPUs): out = h + shared gate × shared + Σ weight × expert row (float32, rounded to bf16 once).
- Rows per expert per pass `MOE_CAP` = 256 (= the chunk), so a chunk is always one pass. gate/up and down are spread over a column's 4 cores, each core holding half a block (16 outputs, one q4nx strip). 256 rows then fit in 32 KB of accumulators.
- Go reads the manifest's `cap`, so old exports still run.
- When a chunk needs several passes, the host writes hn back before each later B (`moeRoute.hn`). IRON's allocator had put B's output over hn.
- Conv in prompts: IRON `CausalConv1d` with its own state. The GDN operator skips the pair slots (`pairs=True`). BonsaiAI copies history between the conv state and the GDN pairs around each chunk (`internal/llm/iron/convpairs.go`, manifest `conv_pairs`).
- Host steps are described in the manifest (`host`) and run by Go between commands (`internal/llm/iron/moe.go`).

### gpt-oss-20b on AMD

- **mx4 experts** (`tools/amd/iron_gptoss_moe.py`, `kernels/moe_mx4.cc`): q8's block shape (32 outputs × 320 inputs), e2m1 nibbles, the MXFP4 exponent byte kept as the scale (put into bf16's exponent field in the kernel), the block's bias. 4.3 bits a weight. Decoded as sign × max(m, 2m − 4, 4m − 16). 2880 = 9 × 320, so no input padding; gate/up outputs padded to 3072.
- **Sinks** (`tools/amd/iron_sinks.py`, `kernels/mha_sinks.cc`): the P×V core adds 2^(sink·log2e − m·scale·log2e) to the row sum l before the final divide. Starting the softmax state at the sink was wrong: the device's exp2 is up to 2× high far below 0. Only the P×V worker program of IRON's MHA is replaced. `sink_form` was added to the operator args because IRON's compile cache keys on them.
- Residual padded to 3072 (norm weight × sqrt(2880/3072), eps × 2880/3072). Head rows padded to 201216; BonsaiAI reads the first 201088. Attention projections q8, head q4 (GPTQ codes optional via `--q4-codes`), router bf16, embedding on the host. Window layers read only the window.
- **Decode as one resident array** (`GptOssStep`, `tools/amd/iron_gptoss_layer.py`, `kernels/gptoss_layer.cc`): every layer op is a phase of one array. A command = previous layer's experts (E) → q/k/v with RMSNorm, bias and RoPE (Q) → attention (A) → o_proj with bias and residual (O) → router (R) → routing (T: writes the next command's scratchpad words). The last command is [E, head (H)]. 25 commands a token, the PDI loaded once (`unexpanded_loads`), no step barrier (`no_step_barrier`; `BONSAIAI_DEV=iron.barrier=1/0` overrides).
  - Projections in q8x blocks of 5504 bytes, the size of an mx4 block. The prompt dequantizes the same q8x tables (`Q8XDequant`), so there is one copy.
  - Head read in place from the q4 table as 5504-byte windows stepping 5120 bytes. A row's two partial sums are added by BonsaiAI (`logit_parts`).
  - KV in one array for decode (`cache.kv`); BonsaiAI joins and splits it with the prompt's key and value arrays (`joinKV`, `splitKV`). Window layers keep a 128-row ring (position % 128); `ringsTo` rebuilds it after rewinds. `TestKVRingRewindOnDevice` checks it.
  - One exponential `gl_exp32` (32 lanes, 2^k·p(f), bf16 two-limb) for softmax, glu and routing weights.
- **Prompt experts** (`MX4GroupGateUp`, `MX4GroupDown`): host routing (`moeHostRouteMX4`). Each block is decoded straight into bfp16ebs8 (mantissa = 2·e2m1, exponent = E + 5, exact for weights; activations rounded to 8-bit mantissas) for the bfp16 matrix instruction `mac_8x8_8x8T`. The bf16 `mmul<4,8,8>` on AIE2P is emulated with broadcast macs.
  - Slots: `SLOTS = 40`, `CAP = 56`. Slot e < 32 holds expert e's first rows; 8 overflow slots take busy experts' further rows (positions as per-call words, `slot<i>`). A weight block is decoded once into the core and shared by the slot's rows. A chunk that does not fit runs in 2 passes.
- The host reads logits with AVX2 (`vecops.BF16ToF32`, `f32.Axpy`) and top k skipping 256-blocks (`vecops.MinMax`).

### Expert places (`--expert-places P`)

- The export holds P places a layer in the bank plus, for Qwen3.6, the shared expert as the last entry. The places are zero in the bank and holes in the image file (sparse). The full tables are in `experts.bin` (per layer: all gate-up, then all down). Manifest `experts_pool`. Every Qwen3.6 operator reads the shared expert as "the last in the table", not index 256.
- Load (`PlaceExperts`, `experts.Placement` from bonsaiai-chat): fills places by core, then app counts, then index. bonsaiai-chat passes `experts_core` and the app's counts only when the model is called by name (`chat.LookupFor`); an export directory has no definition.
- **Decode, device routing** (gpt-oss-20b all/24-place variants, Qwen3.6): commands run one at a time. Before a fed command, the host reads the routed words back, copies chosen experts not in a place over the least recently used place (none chosen this token; core last), and rewrites the words to place positions (`route`, `placeChoices`). Kernels are unchanged. The wait costs about 1.2 ms a token (gpt-oss, 24 commands).
- Scores: +1 a use, × 0.995 a token (half-life about 140 tokens), seeded with the counts' steady state.
- **Decode, host routing** (`--host-route`, `internal/llm/iron/route.go`; gpt-oss 16 GB export and 120b): a layer's command ends after attention. The host reads the residual (`yo`), runs RMSNorm and the router on the CPU (`router.bin`, transposed float32), takes top 4 and softmax, and writes the next command's position words and routing weights (`moe_rw<l>`). Then it guesses layer l+1's top 4 and reads missing ones into l+1's places in the background (`guessNext`, `expertPool.inflight`). vs device routing (20b): median cosine 0.99998, KL 0.0095; 50.3 → 51.9 ms a step.
- **Prompt** (`poolPasses` / Qwen3.6 `poolRowPasses`, `rowsPass`): experts already in a place go in the first pass; others are copied into places of experts not needed later, before their pass. `TestPoolRowPasses` checks it. LFM2-MoE's prompt runs a few experts a pass (the rows form's 8, the gathered form's 4: [amd-llm](amd-llm.md)), so each pass's experts get places as a decode step's do (`placePass`, counted as the prompt's loads); its dense layers have an empty entry in `experts_pool`.
- **Copying**: 4 goroutines copy from the page cache mapping, then clflush (`SyncToDevice`). With `directReads` (the experts file is at least half of physical memory; `BONSAIAI_DEV=iron.moe.direct=0/1`), reads use O_DIRECT through per-goroutine staging buffers (the bank mapping rejects O_DIRECT with EFAULT), 8 pieces an expert. Measured costs: gpt-oss expert (14.3 MB) 1.1 ms from page cache, 2.6 ms O_DIRECT (vs 9.4 ms by faults); Qwen3.6 expert (1.97 MB) 0.4–0.7 ms O_DIRECT, 0.1–0.3 ms from cache.
- `BONSAIAI_DEV=iron.moe.check` compares every place with `experts.bin` after filling and at close. Place exports give the same logits bit for bit as all-expert exports (same weights, other places).

### Ling as a text encoder (Ming-Image)

- Ming-Image-0.2-Design's language model (`bailing_moe_v2`, Ling-mini-2.0's shape: 256 experts of 2048 x 512, 8 a token chosen among 4 of 8 groups by sigmoid + bias, a shared expert) as an image model's text encoder (`iron_bailing.py`): the prompt alone, hidden states out, no head. The decode step is Qwen3.6's MoEExperts with MoERouteSigmoid built with the groups (`moe_route_sigmoid.cc` ROUTE_GROUPS, ROUTE_SHARED); a prompt chunk is LFM2-MoE's gathered slots only (the image model's prompts are long), the shared expert slots of every row (its weights held once).
- Shared places (`--shared-places`, `ExpertsPool.SharedPlaces`): every MoE layer reads one set of P places (a prompt runs a layer at a time); copying into a place empties it for the other layers. 4 places in all: 832 -> 472 MiB of NPU buffers, the same speed; no decode step.
- Ming's prompts (38 / 227 / 1407 tokens, experts read with O_DIRECT): 3.0 / 5.2 / 13.2 s. The image model's condition against Ming's float32 (centered relative error): 0.08–0.11 with q, k, v in q8; every projection q4 0.10–0.16. GPTQ codes (`ming_ling_gptq.py`, 56 min) gave 4 % less; residual-stream rotation more error (below and [quantization](quantization.md)).

### Numbers (AMD, Ryzen AI 9 365)

| Model, export | Pinned / peak | Decode | Copied per choice | Prompt |
|---|---|---|---|---|
| gpt-oss-20b, all | 12.22 GiB + RSS 0.3 | 20.2 tok/s (49.4 ms; ctx 4096 52.3, 7680 56.1) | — | 256 tokens 1.8–1.9 s; 2248 tokens 15.5 s |
| gpt-oss-20b, P = 24 | 9.44 GiB | 19.0 | 2.4–2.6 % | 2248 tokens 17.1 s |
| gpt-oss-20b, P = 16, host route, O_DIRECT (16 GB) | 7.7 GiB peak | 14.4 | 3.5 % | 1217 tokens 10.5 s |
| Qwen3.6, all (48 GB) | 24.4–25.2 GiB | 8.8–8.9 tok/s (112 ms) | — | 1173 tokens 14.1 s; 256-token chunk about 2.5 s |
| Qwen3.6, P = 128 (24 GB) | 14.9–16.0 GiB | 7.5–7.6 | 6–7 % | 1173 tokens 19.1 s |
| Qwen3.6, P = 32 (16 GB, O_DIRECT) | 7.2–7.6 GiB | 5.8–6.0 | 33–38 % | 1173 tokens 29.7–29.8 s |
| gpt-oss-120b, P = 56, host route, O_DIRECT, prefetch (64 GB) | 32.05 GiB + 1.0 | 9.7–9.9 | 3.2 % | 74 tokens 6.1 s |
| LFM2-8B-A1B, all | 5.31 GiB + 0.1 | 19.3 tok/s (51.7 ms) | — | 33 tokens 0.9 s; 1024 tokens 2.3 s |
| LFM2-8B-A1B, P = 16 (AMD under 16 GB) | 3.06 GiB + 0.1 | 15.0–15.9 (62.8–66.9 ms) | 11–22 % | 33 tokens 1.1 s; 1024 tokens 2.5 s |
| LFM2-8B-A1B, P = 16, O_DIRECT | 3.06 GiB + 0.1 | 12.3–14.5 (69–81 ms) | 11–22 % | 33 tokens 1.8 s; 1024 tokens 3.0 s |

- gpt-oss-20b accuracy: vs HF float32 top 4/4, cosine 0.9968–0.9997; KL over 5 texts mean about 0.03. Energy: 0.92 J a token including the prompt (15.6 W while running).
- Qwen3.6 accuracy (q4 rounded, as models.yaml exports): cosine 0.989–0.995 vs HF float32 (32-token prompt and 8 greedy steps), top 9/9; two calls stay below `ironlm`'s 0.99 threshold. With GPTQ codes (`qwen36_gptq.py`, `--q4-codes`): 0.989–0.997, CPU KL 0.0243 → 0.0185. Place exports are bit-identical to all-expert exports.
- Qwen3.6 export: 29–37 min, peak RSS 36–50 GiB depending on P. A 16 GB machine cannot export it and takes it from the source. 20.1 GB `experts.bin`, 1.97 MB an expert.
- gpt-oss-20b export: 3 min 16 s, peak RSS 38 GB.
- gpt-oss-120b (64 GB machine, 59 GiB to the OS): vs HF, 32 tokens and 3 steps, cosine 0.9978–0.9992, top 3/4 (the miss: the reference's first and second were p 0.052 and 0.036, and it chose the second). Next-layer prefetch (top 4): misses 9.8 → 3.1 %, 9.2 → 9.7–9.9 tok/s. Counts from 110 prompts (`~/.cache/bonsaiai/moeusage/gpt-oss-120b-amd`): the top 56 take about 84 % of choices (20b's 16 of 32: 81 %); passing the core (515, 14.3 a layer) as `experts_core`: copies 3.1 → 2.8 %, 10.0 tok/s.

## What limits speed

| Path | Limit now |
|---|---|
| gpt-oss-20b AMD decode | DMA: 2.53 GB a token at 55 GB/s = 46 ms against 49.4 ms run (93 %). The rest: command boundaries (0.1 ms each, firmware start; 24 a token) and fixed phase cost (A, R, T about 70 µs a layer) |
| Qwen3.6 AMD decode | Operators loaded onto the cores each time one follows another (not one resident array like `GptOssStep`). GDN operator 1.06 ms, mostly load and stream setup |
| Qwen3.6 AMD prompt | Expert kernels expand q4nx to bf16 and use 16-lane vector MACs: compute-bound (weights stream alone at about 40 GB/s). With places, a pass streams the shared expert and all P places, and a 256-token chunk touches about 200 experts a layer |
| Places on AMD | The copy of misses (P = 32: about 50 ms a token); device routing gives no time to prefetch |
| gpt-oss-120b | SSD bandwidth (about 300 MB a token read) |
| Qwen3.6 Mac generation | Experts missing from memory (about 30 % of layers, 1.5 MB an expert); the Neural Engine parts (about 55 ms); cores slow after sleeping during a part |
| Qwen3.6 Mac prompt | Expert compute: 0.085 ms a row a layer even with ≥ 16 rows an expert; the 4-bit → int8 unpack costs per row |
| gpt-oss Mac 16 GB | Page cache share: experts not in memory, read from the SSD. The M2 kernel is 1.05 ms a layer (about 50 GB/s, 83 % of a plain 8-thread read; `BenchmarkGenLayer`), close to the M3's 0.9. In chat 1.64–1.76 ms: the rest is misses and cores waking after a part. The earlier 1.85 ms (29 GB/s) came from page-ins, sleeping cores and heat |

## Pitfalls

- **Neural Engine**: `matmul (1×1)·(1×N)` (inner dim 1) is computed wrong on the M3 through Core AI: use a broadcast mul.
- **IRON region allocator does not count host-step reads**: a buffer the host reads can be overwritten by a later op. The host must read only the output of the op just before the host step, or a copy in a state. This caused hn being overwritten (NaN; broken shared expert in later passes), and gpt-oss's hn breaking at 24 layers but not 2.
- **Shim channel task queue is 4 deep**: keep at most 3 outstanding per channel. Two hangs in a row left the SMU dead (`aie2_smu_init: Access power failed`) until reboot. `MoEExperts` hung when down's 9 streams were queued ahead: `iron_moeprobe.AHEAD` = 2.
- DMA: a 1-D size ≤ 1023 words; descriptor repeat ≤ 64; a command scratchpad ≤ 32 words; scratchpad reads are hoisted to the start of the runtime sequence (device-written words are not seen mid-command).
- An array-key arg that differs between layers (gpt-oss `kvn`) makes separate arrays and reloads every command (1.80 → 4.27 ms a layer) while checks still pass: watch the times.
- Core program memory 16 KB, data memory overflows; vector loads must be 64-byte aligned; `vector.extract<8>` with a runtime index returns wrong values; llvm-aie crashes on some loops and alignments.
- `--command-per-step` exports give unreliable Qwen3.6 prompt logits (cosine 0.32). A 2-layer truncated checkpoint routes most tokens of layer 0 to the same 8 experts, unlike the full model.
- `--check` at export fails for `qwen35moe --q4` (host reference GEMM gets q4 tables); check with `ironlm -record` and `iron_qwen35_check.py ref --stream` instead.
- Polling `bonsaiai status` every 0.5 s while a model loads was followed once by a firmware mailbox timeout and a dead SMU (cause not confirmed). While measuring, another process on the NPU makes one-command-at-a-time decoding much slower.
- **Measuring on the M2 MacBook Air** (otherwise the settings' differences are lost in noise):
  - The fanless Air reaches `thermal pressure` heavy (`bonsaiai status`) after 1–2 runs in a row, and the same setting drops 12.8 → 8.7 tok/s. Wait for nominal (about 60 s), then 45–60 s more, before each run.
  - Compare `vm_stat` Pageins before and after a run. Safari and other open apps read 100–450 MB/s system-wide during generation, 7–36 GB a run.
  - Alternate the settings run by run (3 runs each), not one setting after another.
  - After Core AI's compiled cache is lost, the first run recompiles (about 40 s): compare from the second run.
- On AMD, the pinned amount is the size of the `/dev/accel/accel0` mapping in smaps. `bonsaiai status` shows resident memory on Linux.
- **Mac**: bonsaiai-chat writes thinking to stderr: compare text from stderr's "ready" line to "[prompt". Core AI's cache is per process name: renamed test binaries add 1.8 GB each. Measure with `--experts-key off` or the app counts bias hit rates.

## Not adopted

Apple:
- Inkling 2's experts re-rounded to MXFP4 for the existing kernels: 11 % weight error from the NVFP4 (cosine 0.994, layer 8's expert 0) and 12 % from the MXFP8 (layer 21's). gpt-oss's 6.6 % re-rounding already gave 2–3× the KL. NVFP4 runs as released (`mxfp4.RowsNV`).

AMD:
- Moving experts in frequent rounds: replaying gpt-oss routing traces gave 81.8% hits when refreshed every 450 tokens (0.83 GB read per 1,000 tokens), 85.3% with 8 experts every 16 tokens (6.5 GB), and 89.0% on every miss (140 GB). The small hit-rate gains cost 3–8× more reads; the existing prefetch makes misses cheaper.
- Skipping or penalizing unloaded experts (float32 reference only): dropping the lowest of gpt-oss's top 4 cut misses 29% but gave KL 0.014 on generated answers and 0.095 on wikitext-like text; dropping one of Qwen3.6's top 8 gave KL 0.0095. Outputs change, and no NPU implementation was tested.
- Copying chosen experts into a work state, then GEMV: bytes moved 3 times, `Copy` reads 26 GB/s at best. Reading in place by per-call offsets replaced it.
- Down as "a column = an expert": needs 7 adds to sum, 1.7× `MoEDown`. A one-row GEMM of a transposed down is slower than GEMV.
- Requantizing gpt-oss experts to q4nx: weight error 6.6 %, KL 2–3×. mx4 kept.
- gpt-oss attention in q6: KL 2–3× (CPU). GPTQ on all of gpt-oss: wiki-ja worse (0.027 → 0.066); only the head uses GPTQ codes.
- Prompt GEMM over real rows only: `valid` is in units of 256 rows, no gain; per-row GEMV is slower.
- Keeping Qwen3.6 prompt experts pre-dequantized (bfp16): more pinned memory.
- Qwen3.6 prompt gate/up with bf16 `mmul` 8×8×4: not faster (code reorder via `filter_even`/`filter_odd` about 290k cycles a call; per-row scale and min eat the gain).
- Qwen3.6 B and the next A in one command (81 → 41 commands): 17.6 → 17.6 ms.
- Double-buffered GDN state objects: data memory overflow; input-only no gain.
- One command a token for gpt-oss: device-written scratchpad words are not reread inside a command (cosine 0.877). `ERT_CMD_CHAIN`: same or slower (19.3–19.6 vs 19.6–19.7 tok/s).
- gpt-oss: smaller expert core programs (IRON unrolls by ObjectFifo depth), KV writes straight from GEMV/RoPE/`QGEMVQKV` (one more switch), norm weights folded into the table (q8 error changes the top token), glu by tanh (6 KB less PDI, bf16 precision), router GEMV inside `MoERoute` (costs a switch), 2 cores a column for `MX4Experts` (compute 2.39 ms), x placed in memtile once (`repeat_count`) or 8-row output objects (no gain), bfp16 attention scores (3.6 % error), bf16-only exp (routing weights 1.3 % off), contiguous KV read (hung).
- Core experts on Qwen3.6 with 32 places: copies rose 34.4 → 36.7 %. A core over half the places is left out, and models.yaml's core for Qwen3.6 serves the Mac.
- **gpt-oss-120b in models.yaml**: 32 GiB pinned and about 10 tok/s bound by the SSD; suits a GPU. Revisit with NPUs over 80 TOPS and cheaper memory. Export: `iron_export_lm.py iron_gptoss_lm:GptOss CKPT OUT --max-seq-len 8192 --prefill-chunk 256 --expert-places 56`.
- `not_on` naming an NPU vendor: not merged (catalog conflict); no longer needed since Qwen3.6 runs on Apple.

Apple:
- Routing `gather` on the Neural Engine, and any Intel form: neither NPU runs it.
- Core AI's MX types: GPU only (M3–M5). An exact MXFP4 lookup on the Neural Engine costs 49 ms an expert. So the experts run on the CPU.
- Drafts for a MoE model: experts run row by row, 7 drafts are 8 rows of experts (2.3 vs 14.1 tok/s on LFM2-8B-A1B). Cache tiers: each tier is an export with all the experts.
- Wiring experts that exceed 3/4 of memory (Qwen3.6 on 16 GB): slower at every budget.
- Prefetching 16 for Qwen3.6 (7.3 tok/s, wrong guesses eat SSD reads); 8 for gpt-oss (no better than 4, worse when memory is short); a guess from two layers back (80–85 % top 4, more reading).
- Keeping workers spinning (`mxfp4.Hold`, spinners): 0.55 → 1.0 ms, and the Neural Engine parts slow by as much. Thread QoS `USER_INTERACTIVE`: no effect.
- SMMLA pad threshold (other than 6): no difference. 2 rows × 4 vectors SMMLA: slower than SDOT.
- Other replacement policies for wired experts: all 72–74 % average hit.
- gpt-oss attention: plain lut8 (KL 0.284), int8 (slow on the Neural Engine); GPTQ codes for `lut8r` attention or lut6 head are not the default (not better on every text; codes not shipped).
- Keeping core experts resident as constant `lut4` programs on the Neural Engine during decoding while running cold misses on the CPU in parallel (M1): lowers CPU time 1.18–1.34× back to back, but with a 1.2 ms inter-part gap Core AI dispatch overhead raises wall time from 1.52 → 3.79–7.05 ms on `gpt-oss` and 0.33 → 2.66–3.39 ms on `Qwen3.6` (with worse CPU time too), drops cosine to 0.9916–0.9934, and consumes 1.4–1.9 GB of wired memory plus per-layer ANE program slots. Decoding stays on the CPU.
- Running prompt experts via Accelerate `cblas_sgemm` on AMX (M1): single-thread AMX takes 596.7 ms wall (600.4 ms CPU) on 512 rows of `gpt-oss`, slower and higher CPU time than the Neural Engine prefill offload (160.1 ms wall, 484–522 ms CPU).
- Adaptive ratio pruning of low-weight routed experts (`BONSAIAI_DEV=moe.min-ratio=R`): much lower KL than a fixed drop (`R=0.12` gives mean KL 0.00077 vs 0.034 / 0.0022, saving 6.6–7.3 % of expert calls), but changes outputs so off by default.
- Prefill dynamic weights as `int8 + cast`, duplicate-unpack elimination, and async writeback (`internal/llm/experts/prefill.go`, `internal/mxfp4.DequantizeInt8` NEON kernel): unpacking MXFP4 32-element blocks into per-row `int8` (`[-96, 96]`) plus row scales halves dynamic weight memory and DRAM traffic. Combined with skipping/copying duplicate experts within a slot/batch and overlapping `F16ToF32` + `Axpy` writeback in a dedicated goroutine, Apple M2 `BenchmarkHostPrefillNPU` (512 rows) improved from 46.30 to 36.25 ms (**-21.7 %**, 276 → 353 tok/s) on Qwen-like (`2048×1024`) and 87.63 to 81.99 ms (**-6.4 %**, 243 → 260 tok/s) on gpt-oss-like (`2880×2880`), with `Dequantize` itself dropping from 98.5 to 74.5 µs (**-24.4 %**). On real `gpt-oss-20b` (M2 / 16 GB, 203 tokens), outputs matched CPU bit-for-bit with Prefill 26.0 → 27.1 tok/s and Decode 3.3 tok/s.
- `F_NOCACHE` direct reads for cold experts (`internal/llm/experts/host.go`, `nocache_darwin.go`, `BONSAIAI_DEV=moe.nocache=N`, default `2`, `0` disables): during 1-token decode, non-resident experts with layer usage `<= N` are read via an `F_NOCACHE` fd into pooled scratch buffers for `runRow` to avoid evicting hot experts from the OS page cache (`TestHostColdNoCache` verifies bit-exact match against mmap).
- Parallel Shared Expert (ANE) and Routed Experts (CPU) (`internal/llm/chain/chain.go` `canOverlapNext`, `internal/llm/qwen35/moe.go`, `BONSAIAI_DEV=moe.parallel-shared=1`, off by default): overlaps an independent NPU part (split shared expert not consuming `moe_o_<layer>`) with CPU `runExperts`. Measured on Apple M2 / 16 GB `Qwen3.6-35B-A3B` (67-token Prefill + 64-token Decode), outputs matched exactly, but 51-part unified (Prefill 19.7 tok/s, Decode 7.2–8.6 tok/s) outperformed 91-part split (Prefill 18.1 tok/s, Decode 5.7 tok/s) because Qwen3.6's shared expert is tiny (`H=2048, I=512`, ~3.1M params/layer), so +40 ANE dispatches and bandwidth contention outweigh the overlap. Kept behind the flag for models with larger shared experts (e.g., Llama 4, Qwen2-57B-A14B, DeepSeek-V2/V3, >=15–20 MB/layer).
- Capping CPU workers to P-cores and pre-waking before ANE completion (`BONSAIAI_DEV=mxfp4.workers=N`, `mxfp4.prewake=US`, off by default): measured on Apple M2 / 16 GB `Qwen3.6-35B-A3B` (67-token Prefill + 64-token Decode), default (8 workers, no prewake) gave 5.1 tok/s vs `workers=4` 5.0 tok/s, `prewake=200` 5.1 tok/s, and `workers=4+prewake=200` 4.9 tok/s. Because `runRow` already uses dynamic work-stealing and does not wait for un-woken workers, excluding E-cores or nudging workers early did not improve throughput; kept off by default.

## Open

- Qwen3.6 Mac: prompt expert compute (about 13 s of 21 s excluding reads); missed-expert reads in generation; cores slow after sleeping (keeping one spinning slows the Neural Engine parts); 24 GB and larger Macs not measured (budget wiring, `experts_core`); KL not measured; whether the inner-dim-1 fix changed dense Qwen3.5.
- gpt-oss Mac: top-2 vs top-4 prefetch on an M3 with other applications busy (if top 2 is slower there, set `fewWhenShort` back to 4). The wake-up after a gap between layers (0.15–0.3 ms a layer, even all wired): changing how workers are woken did not shorten it.
- Qwen3.6 AMD: prompt with places (P = 32 is 2.2× all; ideas: compute misses on the CPU, widen places during prompts); decode prefetch (needs host routing); GPTQ codes (`qwen36_gptq.py`, 4.3 h, 18 GB) not in the models.yaml export; one resident array for the decode step; prompt experts on the matrix unit (q4nx group scales are not powers of two and must be applied to partial sums).
- gpt-oss AMD: more than 56 places (prompt slots `COUNT_WORDS` 64); per-layer place counts (the array key needs equal sizes); attention below q8 with GPTQ (36 % of a layer's transfer); KV laid out [group][position][key, value] for long contexts; draft verification for MoE.
- Computing missed experts on the AMD host CPU instead of copying them: not tried. `internal/mxfp4` has NEON only (amd64 takes the slow Go path, `mxfp4_other.go`); it needs an AVX-512 VNNI (VPDPBUSD) kernel and a round trip between the NPU array and the CPU each layer.
- gpt-oss-120b: push the export (70 GB) to the model source (NAS, `bonsaiai-dev models push`).
- AMD's ONNX Runtime GenAI gpt-oss-20b figures (Related work) on the same machine: no environment, not measured.

## Related work

| Work | Relation |
|---|---|
| NPUMoE (arXiv 2604.18788, Core ML, prompts only) | Agrees: no gather on the Neural Engine |
| EStream (2609.06551, Hexagon) | Per-call slot offsets as AMD's scratchpad words; O_DIRECT reads like `directReads` |
| MoE-CORE (2610.01950), Fate (2502.12224), Mixtral offloading (2312.17238) | The next-layer router guess used on both vendors |
| 2505.16056, 2609.04895 | A cache of about 2× the active experts suffices; BonsaiAI's decayed counts are LRFU-like |
| 2412.00099 (cache-conditional routing), HOBBIT (2411.01433) | Change outputs: only behind a KL check; not done |
| AMD ONNX Runtime GenAI gpt-oss-20b (INT4, CPU routing) | 13.4 tok/s in 13.7 GB all resident, 2.4 in 2.7 GB with 24 dynamic layers; BonsaiAI 20.2 in 12.2 GiB, 17.2 with 16 places in 6.9 GiB (not on the same machine) |
| FastFlowLM gpt-oss-20b (Q4_1, closed kernels) | 18.2–19 tok/s on XDNA2 |
| llama.cpp Hexagon | MXFP4 experts decoded in an NPU kernel, 18.4 tok/s |
