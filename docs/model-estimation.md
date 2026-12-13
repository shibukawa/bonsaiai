# Model evaluation record

[日本語](model-estimation.ja.md)

A record of models checked for whether they are worth running on the NPUs. Models left out of the catalog (models.yaml) are kept here too, so that the same work is not repeated. One section per model (or family); new ones go at the bottom. Each section gives:

- The verdict (added to the catalog, left out, or deferred) and why
- Where and when it was measured, and what it was compared with (models already in the catalog for the same use). A model only estimated from its config.json and weight headers, without running it, says so
- Where its ported code stays, and links to the detailed records (design/)

Candidates surveyed but not yet ported go in survey documents such as [small-models-survey.md](small-models-survey.md).

## Ouro (looped language models) — 2026-11-22

Checked whether a looped language model, which runs the same layers several times a token, is worth using on the NPUs. The port is ByteDance's Ouro (`internal/llm/ouro`, `tools/amd/iron_ouro.py`, the tokenizer's `gpt2Digits`); the model's code was removed on 2026-12-05 (last in `54b6ab59`), the tokenizer's stays. **Verdict: not in the catalog.** Taking speed, memory and quality together on the NPUs, LFM3-1.7B is still the best small chat model.

The structure and checks are in the Ouro section of [LLM models](design/llm-models.md), the AMD export in the porting notes of [amd-llm](design/amd-llm.md). Steps to put it back in the catalog: [not-adopted/ouro.md](not-adopted/ouro.md).

### Candidates

| Model | Size | Loop | Verdict |
|---|---|---|---|
| Inkling 2 Small (thinkingmachines) | 594B total, 17B a token (MoE) | none | × not looped, far too large for an NPU |
| Inkling 2 Mini (thinkingmachines) | 26.4B MoE, 3.4B a token | its 12 layers 6–17 three times | deferred (estimate in the Inkling 2 Mini section below) |
| **Ouro-1.4B-Thinking** (ByteDance) | 1.4B | all 24 layers four times | ported and evaluated (below) |
| Ouro-2.6B-Thinking (ByteDance) | 2.6B | all 48 layers four times | checked on the CPU only; lut8 breaks down (KL 0.13), so not exported for AMD |

ByteDance's paper (arXiv 2510.25741) claims reasoning on par with 4B models for 1.4B and 8B models for 2.6B. BonsaiAI did not benchmark quality.

### Ouro-1.4B-Thinking measured (Ryzen AI 9 365, AMD's NPU)

- Format: MLP and output matrices 6 bit, attention 8 bit, embeddings on the host. Context 2048.
- Against HF (`ironlm -forced` on readme.md, 256 + 64 tokens, `forced_logits.py`): 6 bit KL 0.026, top-1 agreement 98.4 %; bf16 KL 0.0022.
- Speed: decode 268 ms a token at 300, 357 ms at 2047 (3.7–2.8 tokens/s); 3.6 tokens/s in bonsaiai-chat. Prompts about 400 tokens/s.
- Memory: 2.79 GiB pinned on the NPU (1.6 GB of it the KV cache), 0.82 GB of the process, 3.8 GB in all.
- Output tried: on "17 × 23" it made a mistake once, noticed it and redid the sum. Mostly English, no tools.

| Model (AMD) | Decode | Pinned |
|---|---|---|
| LFM3-1.7B q4 | 16.8–16.9 tokens/s | 1.64 GiB |
| PLaMo 3 2B q4 | 89 ms (11.2 tokens/s) | 2.16 GiB |
| Qwen3.5-2B q6 | about 120 ms | 1.97 GiB |
| **Ouro-1.4B-Thinking q6** | 268–357 ms (3.7–2.8 tokens/s) | 2.79 GiB |

(The others' figures are from [amd-llm](design/amd-llm.md) and [USAGE_LLM_AMD](../USAGE_LLM_AMD.md).)

### Findings

- **Compute grows with the loop count.** A token costs what a 96-layer model's does. Decoding on the NPU is bound by reading weights, so it is that many times slower: a third to a fifth of the speed of models with weights of about the same size.
- **Weights and download do not grow, the KV cache does.** Each pass keeps its own cache, so Ouro's is four times a 24-layer model's. Ouro also gives all 16 heads their own K and V (no GQA): 768 KiB a token, 16 times a 24-layer model with 4 K/V heads (48 KiB). The weights (about 1.1 GB at 6 bit) are fixed while the cache grows with the context: at 2048 the cache already exceeds the weights, at 8192 it is 6.4 GB. The smaller the model, the more this shows.
- **The weights cannot be rounded small.** Each weight is read four times, so its rounding compounds: lut4 on the CPU gave KL 5.1 (unusable), AMD's 4 bit KL 0.13. Unlike ordinary small models it needs 6 bit or more. The 2.6B, at 192 layer runs, gave KL 0.13 even with 8 bit tables (lut8).
- **The NPU needed a fix of its own.** All four passes read the same weights, so IRON's command cuts (by the weights a command reads) never came: a prompt chunk was one command, and its 233 MB of control code did not fit the 64 MiB device heap. Cutting a command every 12 layer runs fixed it (`install_cuts`).
- **The reference needs old software.** The remote code fails on transformers 5 and needs 4.54. transformers 5 also replaces GPT2Tokenizer's pre-tokenizer and drops Ouro's Digits step.

### Outlook

- A looped model should pay off where the weights are large and only some layers loop. Inkling 2 Mini is such a case (next section).
- Left for Ouro: the Neural Engine and Intel's NPU were not tried; fewer passes (`total_ut_steps` 3) were not measured for speed or quality.

## Inkling 2 Mini (looped MoE, estimate only) — 2026-11-22

thinkingmachines/Inkling-2-Mini (Apache 2.0, revision b85c3cfa), estimated without running it from config.json, the README and the safetensors header (shapes and types only, read with a range request). **Verdict: deferred.** Its experts do not fit a 16 GB machine, so it is for machines of 24 GB and more, and its many new parts make the port large.

### Structure

- 24 layers, hidden 2304. Attention with 24 query heads and 8 K/V heads (GQA), head_dim 128. Layers 5, 11, 17 and 23 attend globally, the other 20 in a window of 1024. Vocabulary 201024, context up to 1M.
- Every MLP is an MoE: 8 of 128 experts (no shared expert), intermediate 1152; the router has a bias, route_scale 8.
- Loop: layers 6–17 (12 layers) run three times with the same weights, 48 layer runs a token. Rank-64 gates run between passes (`controllers`, forget and gain).
- Parameters (from the header): text 26.07B (experts 24.46B, attention 0.64B, embeddings and head 0.93B), vision tower 0.32B, plus an MTP for speculative decoding (3 layers, 0.64 GB). The README gives 3.4B active a token, 5.4B effective with the passes.
- Only a quantized checkpoint is published (about 20 GB): experts of layers 0–19 in 4 bit (NVFP4: an FP8 scale per 16), of layers 20–23 in FP8 (E4M3). No bf16 release.
- Parts BonsaiAI does not have: `attn_res` (the residual gathered by attention over the outputs of blocks of 6 layers, with a query vector per layer), short convolutions (width 4) on the residual and on K and V, cross-pass queries (`middle_cycle_cross_pass_*`), attention sinks, relative position logits (d_rel 16, extent 1024), log scaling of attention, L2 clipping of q and k, a norm on V, soft caps on the MLP's gate and up (4, 25), a logit soft cap of 30.

### Memory estimate (AMD, in Qwen3.6's form: experts 4 bit, attention 8 bit, embeddings on the host)

- Weights: experts about 13.0 GB, attention and the rest about 0.7 GB, head about 0.25 GB: about 14 GB on the NPU. Embeddings (0.93 GB in bf16) on the host.
- KV cache (bf16, assuming each pass keeps its own): global attention runs 8 times a token (layers 5 and 23 once, 11 and 17 three times each), 32 KiB a token; the windowed layers' 40 runs hold 160 MiB whatever the context.

| Context | KV cache | Against the weights on the NPU |
|---|---|---|
| 8192 | 0.41 GiB | 3 % |
| 32768 | 1.16 GiB | 9 % |
| 131072 | 4.16 GiB | 32 % |

  If the passes share their caches, global attention is 16 KiB a token; the model's code will tell which.
- Against Ouro-1.4B the cache a token is 24 times smaller (32 KiB against 768 KiB). Against the weights it is 3 % at a context of 8192, where Ouro's is 145 % at 2048. Since only half the layers loop, with GQA and windowed attention and large weights, the loop's extra cache hardly shows.
- In all, about 14.5 GB on the NPU at a context of 8192 and 1–1.5 GB of the process. Holding every expert on the NPU needs a machine of 24 GB or more. On 16 GB, as with gpt-oss-20b and Qwen3.6, only some experts would stay in place and the others be read from the disk. But each of the three passes picks its own experts, so a middle layer uses up to 24 a token, and more are read from the disk.
- Download about 20 GB (19.5 GB of the model and 0.64 GB of the MTP).

### Speed estimate (AMD)

- Weights read a token: experts 48 runs × 8 about 1.6 GB, attention 48 runs about 1.4 GB (8 bit), head 0.25 GB: about 3.2 GB.
- Time a layer run from models already measured: gpt-oss-20b (19.4 tokens/s with every expert in place, 24 layers) 2.1 ms, Qwen3.6-35B-A3B (8.5 tokens/s, 40 layers) 2.9 ms. 48 runs make 100–140 ms a token (7–10 tokens/s), slower still for the new parts: **5–9 tokens/s** (not measured).
- Much slower and heavier than LFM3-1.7B (16.8 tokens/s, 1.64 GiB). Its README benchmarks it beside Gemma 4 31B and Qwen3.8-27B, though, so those are what it should be compared with.

### If it is ported

- Reference: transformers supports it (the HF blog in the README); check first whether it needs a newer transformers.
- Quantization: rounding NVFP4 again into BonsaiAI's 4 bit (q4nx) rounds twice. Find out whether NVFP4's blocks of 16 with FP8 scales map onto q4 tables as they are.
- The MoE parts (routing on the host, expert places, experts read from the disk) come from gpt-oss-20b and Qwen3.6. New code: the parts BonsaiAI does not have (above) and the gates between passes.
- Apple: the README lists Macs of 32 GB and more. BonsaiAI would run the experts on the CPU, as for Qwen3.6.

## Nanbeige4.3-3B (looped, estimate only) and FrogNano-4B (coding agent) — 2026-12-10 to 11

Small models for coding were looked for. **Decision: Nanbeige4.3-3B is passed over. FrogNano-4B goes into the catalog for Apple (the M1's form and the M2's lut8, both measured) and AMD (AMD FastFlowLM's overlays, measured).**

### Nanbeige4.3-3B (`Nanbeige/Nanbeige4.3-3B`, Apache-2.0, estimate only)

- A looped model: 22 layers (hidden 3072, Q 48 × 128, KV 8) run twice with the same weights (`num_loops` 2, `model.norm` between the passes). 3.15B in the body, a vocabulary of 166144 (an output layer of its own). It has an official DFlash2 drafter (0.87B)
- A token computes 44 layers. Estimated on an M3: lut6 holds 2.56 GiB, 91 ms at 1K (11 tokens/s), 236 ms at 16K. Each pass keeps its own cache: 176 KiB a token (2.75 GiB at 16K). The memory of a 3B model and the speed of a 7B one: as Ouro, not for the NPU (a step is the weights' reading)
- Japanese: 132 of its tokens hold hiragana, 113 katakana (69563 kanji); kana are nearly a token a character. Its language tags are en and zh alone
- Made for GPUs (vLLM / SGLang). Its port would be small (Llama's layer and `llm.Looped`), but it is passed over for the above

### FrogNano-4B (`microsoft/FrogNano-4B-2609@1844d060`, Apache-2.0)

- Qwen3.5-4B post-trained as a coding agent by reinforcement learning alone on 1,500 synthetic repository tasks. Its structure, tokenizer and chat template are Qwen3.5-4B's: the `qwen35` converter reads it as it is (`bonsaiai-dev models inspect`: a definition is enough). It claims 61.5 % on SWE-bench Verified (the base 39.4 %), English and Python first
- Checks (CPU, against HF fp32): fp16 0.001 or less a layer, argmax 30/30, KL 0.0000; lut8 KL 0.0025 / 0.0009 (30 / 108 tokens)
- KL of the body by format (against fp16, 128 tokens): lut8 0.0014, lut6 0.0198 (rotated 0.0181), gate in lut4 0.0405, gate and up in lut4 0.0560, the whole MLP in lut4 0.10, all lut4 0.31. The output layer and the Gated DeltaNet's output side (`out_proj`) take 4 bits worst
- **The M1's form (16 GB)**: lut6, `mlp.gate_proj` and `mlp.up_proj` in lut4, the output layer `lut6r`, the multi-token prediction layer, no program for prompts (models.yaml's `chips: {M1: ...}`, [model-table](model-table.md) 6.3). 2.72 GiB on the Neural Engine. 18.1 to 18.5 tokens/s generated after short prompts; a prompt of 2080 tokens read in 18.7 s, 8.1 tokens/s after it. agentbench's 8 Go problems (dev): 8/8, 43 to 338 s each
- Forms that failed on the M1: lut6 alone (2.94 GiB) and with a function of 128 rows for prompts (2.96 GiB) ran at 1.5 tokens/s. With one of 32 rows (gate and up in lut4) it held 2.81 GiB and ran at full speed after short prompts, but at 2.0 tokens/s after long ones (two functions taken in turn reload even under the limit)
- As an agent it sometimes calls a tool inside thinking it never closed (3 of 29 rounds): `qwen35Format.Parse` takes those calls (PR #571)
- **The M2's form (M2 16 GB, 2026-12-11)**: the recipe's lut8 with the program of 128 rows for prompts and the multi-token prediction layer (`qwen35-r2-lut8-h-p8192-c262144-sr-q8-q128-last`). 4.05 GiB on the Neural Engine, at full speed (no reload as on the M1). 21.6 to 25.9 tokens/s generated after short prompts (Go code 25.5 to 25.9, Japanese 21.6 to 24.8; 48 to 57 % of the drafts accepted); a prompt of 2041 tokens read in 3.8 s (about 540 tokens/s), 22.8 to 22.9 tokens/s after it. The process's peak footprint 1.70 GB (6.1 GB with the Neural Engine's). The first run compiled the generating program on the device in 16 min 46 s (the prompt program in 2.4 s); later loads 0.4 s. A context of 114688 on 16 GB (36 KiB a token, 3.94 GiB)
- **agentbench (M2 16 GB, config check, 2026-12-11/12)**: 121 of 130 (93 %, 95 % 87–96 %): Go easy 57/60, Go polyglot 0/5, Python easy 59/60, Python polyglot 5/5. No false claims, no tests changed; 90 s, 6.9 rounds and 1956 tokens generated an exercise. The 9 failed: timeouts (go/twelve-days, go/simple-linked-list, python/ocr-numbers), the steps' limit (go/rational-numbers, go/palindrome-products), cut by the context (go/pov, go/alphametics, go/book-store), its check failing (go/simple-cipher). Power while running (powermetrics, the whole machine): 7.2 W (CPU 2.0, GPU 0, ANE 5.25), about 0.65 kJ an exercise
- bonsaiai-agent's default (`-m agent`, models.yaml's use agent): FrogNano-4B from 16 GB on Apple's, AMD's and Qualcomm's NPUs, LFM3-1.7B below 16 GB and on Intel's
- Qualcomm (a Snapdragon X2 Plus 32 GB, 2026-12-13, the package qnn-v81): generation 22–26 tokens/s on code (power mode at best performance; 17.5–18.7 on prose before), the multi-token prediction layer's drafts, 4 rows a call; a prompt of 2512 tokens in 6.1–6.8 s with the program that reads prompts (from 24 GB: 15.3 GB of the system's commit charge), 4 tokens a call below 24 GB (443 tokens in 7.7 s; 9.2 GB). agentbench not run there
- In the catalog (models.yaml `FrogNano-4B`, recipe version 1): lut8, the M1's form in `chips`, both chips' exports and their multi-token prediction layers' pinned (`chat/M1`, `chat/M2`, `mtp`, `mtp/M1`). Not picked by a use: by name (`-m FrogNano-4B`)
- **AMD (Ryzen AI 9 365, 2026-12-11)**: AMD FastFlowLM's purpose-built Qwen3.5-4B overlays (its dev kit at c8106a2, MIT; [design/amd-flm.md](design/amd-flm.md#qwen35-4b-frognano-4b)), not IRON: every layer whole on the NPU in one run, the q4_k head as a guest of the layer's context, the prompt on the acc16 matmul overlay with the short convolution, the Gated DeltaNet and attention as its guests, and an 8-row check of drafts. The export holds the device images alone (`tools/amd/flm_prepare.py` and the finish step `flm: qwen35`, 4.42 GB with the drafter), a context of 32768
- Speed and memory: decode 48.5 ms a step (20.5 tokens/s in chat, 19.8 at 2K), a prompt of 2048 tokens in 1.24 s (1654 tokens/s); 4.08 GiB pinned, 4.9 GB with the process (the drafter's included): one form for every machine (16 GB included)
- Drafts, checked 8 rows at once (78 ms a check, the decode's 1.6 steps): the prompt lookup's where it matches 3 tokens or more, else a block of 7 from the DFlash2 drafter `vllm/Qwen3.5-4B-DFlash2` (Apache-2.0, 5 layers on the verify context's draft app, our own 64k draft vocabulary; a cycle about 105 ms: draft 21, check 75, commit 3), held back by a gate where it does not pay. A code edit 20.4 → 62 tokens/s with the same answer, English code generation 20.5 → 24.6, a short Japanese answer 20.4 → 17.8 (the drafter's blocks keep 1.1 tokens there). The drafter adds 0.70 GB to the export and 0.47 GiB pinned
- KL against HF fp32 (256 rows after 256 tokens, the BOS first; README / GPL-3 / Go / wiki40b-ja / wikitext-2): 0.095 / 0.154 / 0.124 / 0.169 / 0.071, about half the q4_k quantization and half the kernels' bfp16 arithmetic (the prompt path against decode alone 0.017). An importance matrix (`tools/ref/imatrix.py`) moved it by text either way (0.078 / 0.142 / 0.149 / 0.171 / 0.067): not used
- First tried: Qwen3.5-4B's IRON export (`iron_qwen35`) with its recurrent states in a ring of 4 slots (Qwen4-35B-A3B's), q4 7.7 tokens/s (KL 0.035 / 0.039 / 0.032 / 0.075 / 0.028), q6 6.1; replaced by the above
- agentbench on AMD (the dev split's 22 Go problems, `check`): 19 solved (86 %, 95 % interval 67–95 %; easy 19/20, polyglot 0/2), no false claims, a mean of 121 s and 10.3 rounds. Failed: `twelve-days` and `simple-linked-list` (the check still failing after 14 and 19 rounds), `pov` (an answer of 2048 tokens cut by the agent's `-n`). Generation in the agent's rounds about 23.6 tokens/s with the drafts
- Not checked: agentbench on tasks in Japanese and on the M2, GPTQ (it does not run on a machine of 16 GB), the M1's memory measured (estimated at 4.6 GB from its Neural Engine's 2.72 GiB and the M2's process)
