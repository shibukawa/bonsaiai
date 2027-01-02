# Nemotron-H models

[日本語](llm-nemotron.ja.md)

NVIDIA's Nemotron-H mixture of experts models (`nemotron_h`, NemotronHForCausalLM):
Nemotron-Labs-Cascade-3-30B-A3B (post-trained from Nemotron 3 Nano 30B-A3B). In development, on the
way Qwen4-35B-A3B took ([llm-qwen.md](llm-qwen.md)): the Core AI programs, checked on the CPU
against a float64 reference, and the Snapdragon path on ggml's graphs (`internal/llm/ggmldec`), run
and measured on a Snapdragon X2 Plus, and AMD's NPU on FastFlowLM's Qwen4 overlays (`internal/llm/flmdec`'s NH), run
and measured on a Ryzen AI 9 365; the host's experts and the derived checkpoint are not done.
How the host runs experts is in [moe.md](moe.md).

## State

| Part | State |
|---|---|
| `internal/llm/nemotronh` (arch `nemotron_h_moe`, on the whitelist) | config, the Core AI programs cut at the E blocks, the KV cache, the convolutions' windows and the scan's state held by the host |
| Checked | CPU interpreter (milcpu) against the float64 reference: logits 2.1e-7 relative, steps of 3, of 4 with padded steps in the middle and of 1 token 2.2e-7 (Windows x64) |
| Snapdragon (ggml) | `ggmldec.OpenNemotronH` and `WriteNemotronHGGUF`: runs on HTP0 (layers 7-51) and the CPU (0-6), measured (see "Snapdragon"); the chat engine runs it (`internal/chat`'s ggml models, its chat format `NemotronH`) |
| Catalog | models.yaml's `Nemotron-Labs-Cascade-3-30B-A3B` (machines of 32 GB, Snapdragon only), the recipe's `qualcomm.ggml` (experts Q4_0: quality first; a cache of 32768); its `ggml-hexagon` package v1 (model.gguf and tokenizer.tok, 18.91 GB) written by `bonsaiai-dev models package` (`WriteNemotronHCascade3GGUF`) and in the sources, `bonsaiai-chat` answering from it through bonsaiaid; not yet on the hub (models.yaml's `hub` pin) |
| AMD (FastFlowLM's overlays) | `flmdec.NHModel`: the decode on Qwen4's decode overlay, the prompts on its prefill overlay, both as they are (see "AMD"); the chat engine runs its export (`internal/chat`'s `loadFLMNH`); the recipe's `amd` (`flm_nemotronh_prepare.py`, finish `flm: nemotronh`), version 1: made by `bonsaiai-dev models package` (36 min, the GGUF read from the hub), in the NAS's sources and pinned (models.yaml's `exports`), run from the NAS alone (the NAS-only check, 2027-01-01); on the hub (`bonsaiai/Nemotron-Labs-Cascade-3-30B-A3B` at eb861854, models.yaml's `hub`; its files' SHA-256 checked against the entry) |
| Not yet | the host's experts (not gated, relu²: `experts` takes gated ones only), the derived checkpoint, the Neural Engine |
| Tokenizer | `internal/tokenizer`'s `tekken` style (Mistral's pattern): the release's `tokenizer.json`, 45 golden cases and 3045 random strings as HF tokenizers |
| Not run | `bonsaiai-dev check` with the release (no PyTorch reference: see "Reference") |

## Structure (`modeling_nemotron_h.py` of the release)

52 blocks after `hybrid_override_pattern` (`MEMEM*EMEMEM*…`): 23 Mamba2 (M), 23 mixtures of experts
(E), 6 attention (*); `-` (a dense MLP) is supported too. Each block is `x + mixer(norm(x))`
(NemotronHRMSNorm, `w * x`, eps 1e-5). Hidden 2688, vocabulary 131072, the output layer not tied.

- **Mamba2** (NemotronHMamba2Mixer): `in_proj` (10304 rows) gives z (4096), xBC (6144) and dt (64,
  one a head). xBC through a depthwise causal convolution of 4 taps with its bias, then silu: x
  (64 heads of 64), B and C (8 groups of 128 states). Head h reads group h / 8. dt = softplus(dt +
  dt_bias), no clamp (`time_step_limit` (0, inf)). The scan: S ← exp(dt·A) S + dt·x ⊗ B, y = C S + D x,
  A = −exp(A_log). The gated norm (`rmsnorm_fn`, `norm_before_gate=False`): y·silu(z), normed in 8
  groups of 512, times the weight. `out_proj`.
- **Attention**: 32 heads over 2 kv heads of 128, no RoPE (the config's `rope_theta` is not read), no
  norms of q and k, the scale 1/√128.
- **Experts**: 128 of 2688 × 1856, 6 a token, not gated: `down(relu(up x)²)`. The router
  (NemotronHTopkRouter, its weight fp32 in the forward): the sigmoid of the logits; the top 6 by the
  score plus `e_score_correction_bias` (F32 in the checkpoint); weights the scores renormalized, times
  2.5 (`routed_scaling_factor`). `n_group` 1. The shared expert: one of 3712, relu² too.
- `A_log`, `D`, `dt_bias` are bf16 in the checkpoint, the bias of the choice F32.

## Programs (Core AI)

Cut at the E blocks (`llm.PlanRouted`): 24 parts. A part from E block N adds
the routed experts' `moe_o_N` and runs the Mamba2 and attention blocks after it up to the next E
block's norm (`moe_x_N`), router logits (`moe_logits_N`, fp16 weight) and shared expert. A part may
therefore hold several blocks after an E block, which `blocks.BuildRouted` (one routed layer a part)
does not build: the package writes its parts itself rather than change `internal/llm/blocks`, which is
in every export's code (`internal/recipe`'s version tests). Qwen4 cuts at 41 parts; M1 calls up to 30 parts at full speed ([llm-qwen.md](llm-qwen.md)).

- **The scan over chunks** (`ssdChunks`, 16 rows): Mamba2 is the Gated DeltaNet's chunk form without
  the delta rule's correction (q = C, k = B, v = x·dt, the decay's log dt·A). With G the prefix sums of
  dt·A in the chunk: `y = ((C Bᵀ) ∘ exp(G_t − G_j) ∘ tril) v + exp(G) ∘ (C S₀)`, `S = exp(G_c) S₀ +
  Bᵀ (exp(G_c − G_j) ∘ v)`. The prefix sums and their differences are linears over the row of dt·A
  (Qwen3.5's), the differences clamped to ≤ 0 before exp. A chunk of one row uses broadcast products,
  not a matmul of an inner dimension of 1 (wrong on the Neural Engine).
- **State the host holds**: `kv_k_N`, `kv_v_N` (attention), `win_conv_N` (3 rows × 6144) and
  `st_ssm_N` (1, 64, 128, 64) per Mamba2 block. `step_valid` multiplies dt, so a padded row neither
  decays nor writes the state. `step_window` picks the convolution's window after the step's tokens.
- **relu² in fp16**: the up projection's output divided by 8 before relu², the down projection's
  weights times 64 (`relu2Div`): a square of 256 or more is past fp16's range. Whether 8 is enough is
  not measured on the release.

The state is 23 × 2 MiB in fp32 (vLLM keeps it in fp32, `--mamba-ssm-cache-dtype float32`); the
programs hold it in fp16, not yet checked on the Neural Engine. The KV cache is 6 KiB a token in fp16
(6 layers × 2 kv heads × 128 × 2).

## Reference

The release's `modeling_nemotron_h.py` imports `mamba_ssm` and `causal_conv1d` unconditionally. Its
`torch_forward` (the path without CUDA) disagrees with itself: the chunked prompt spreads B and C over
the heads with `repeat(1, 1, heads/groups, 1)` (`[g0, g1, …, g0, g1, …]`), its cached step with
`expand` (`[g0 × 8, g1 × 8, …]`), as the CUDA kernels do. The programs and the float64 reference
(`build_test.go`) follow the kernels. A PyTorch reference for `bonsaiai-dev check` needs that path
fixed and the CUDA imports stubbed (or transformers' own `nemotron_h`, not checked).

The release is 63 GB in bf16. As Qwen4's, the whole model is not compared with PyTorch in fp32; the
plan is a check of a few blocks a layer at a time (`tools/ref/stream_weights.py`: the first M, E and
* blocks) and the quantized model's KL and its own answers' perplexity
([new-model-checklist.md](new-model-checklist.md)).

## Snapdragon (ggml: `internal/llm/ggmldec/nemotronh.go`)

The model on ggml's graphs as Qwen4's (llama.cpp's `nemotron_h_moe` graph; GenieX v0.14.0's ggml, the package made with b13041's tools):
the token table read by the host from the mapped file, the layers placed from the last within
`NemotronHTPBytes` (16000 MiB) on the HTP session, the first ones on the CPU (its matrices in
`CPU_REPACK`), the scan's state (2 MiB a Mamba layer) and the convolution's window f32, the KV cache
f16.

- **The GGUF** (`WriteNemotronHGGUF`): bartowski's Q8_0 GGUF (33.6 GB) read from the disk or over HTTP
  by ranges (32 MiB pieces on 8 connections; the package's `WriteNemotronHCascade3GGUF` reads bartowski's
  repository at a pinned commit, its Q8_0 and its importance matrix: 23 minutes from the hub, the same bytes as from the disk), the routed
  experts turned into Q4_0 by ggml's quantizer with bartowski's importance matrix, the rest as it is:
  18.9 GB, written in 70 s. `NemotronHQuant` picks the experts' type and the layers' other matrices to
  turn (and into what), Q4_0 or IQ4_NL (see "Quantization"). The HTP's `MUL_MAT` and `MUL_MAT_ID`
  (llama.cpp 56354d9) take Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, IQ4_NL, MXFP4, the K-quants and others, a
  quantized type only with rows that are whole blocks: the K-quants' 256 do not divide 2688 and 1856
  (the dense matrices' 4096 they do). The trailing dims of 1 that bartowski's file gives every tensor are
  dropped.
- **The Mamba-2 mixer**: `ggml_ssm_scan` (bound in `internal/ggml` for it; the HTP runs it) after
  `ggml_ssm_conv`; head h reads group h/8 in the scan itself. The scan's `y` is made contiguous before
  use: with ggml-hexagon's lowering to f16 (`GGML_HEXAGON_OPLOWER`) the strided view of the scan's
  result read NaN on HTP0 (`TestNemotronHTiny` with only an M block; right with the lowering off).
- **The routing**: sigmoid scores, the choice by the scores plus `exp_probs_b`, the chosen scores
  normed to sum 1 times 2.5, as llama.cpp's `build_moe_ffn`.
- **nhScale** (`{64, 1, 64, 64}`): the inputs of the projections back to the residual (the experts'
  down, the shared expert's, `ssm_out`, `attn_output`) times the site's scale, the outputs over it (for
  the experts folded into their weights): ggml-hexagon's decode products quantize activations to Q8_0
  with an fp16 scale that is flushed below 6e-5 (`inScale`'s note). The shared expert's relu² overflows
  fp16 at 128 and 256 (NaN) and gains nothing from 8 or 16; HTP0 against the CPU, 160 tokens (about
  ±0.02 between runs):

  | Scales (experts, shared, ssm, attn) | A token a step KL | Whole KL |
  |---|---|---|
  | none | 0.049 | 0.080 |
  | 64, 64, 64, 64 | 0.036 | 0.050 |
  | 64, 1, 64, 64 (the default) | 0.041 | 0.054 |
  | 64, 8, 64, 64 | 0.073 | 0.074 |
  | 256, 8, 256, 256 | 0.056 | 0.073 |

  64 for the shared expert did not overflow over these 160 tokens, but with 128 failing it leaves no
  room; 1 is the choice.
- **The chat** (`internal/chat`): `openGGML` opens the GGUF's `nemotron_h_moe` as `nemotronh`, whose
  format (`NemotronH`, `internal/chat/nemotronh.go`) writes what the release's `chat_template.jinja`
  does: always a system turn, the tools declared as XML elements, calls in Qwen3-Coder's XML, the
  responses in a turn of the tool role, every earlier answer's thinking kept (its
  `truncate_history_thinking` off), `<think></think>` for no thinking; 10 conversations against
  transformers' `apply_chat_template` (`testdata/nemotronh_template.json`, tools/ref/template_golden.py).
  The session (`nemotronhstate.go`): the attention layers' K and V the rows, the Mamba-2 layers'
  windows and scan states the state (46 MiB).
  `TestNemotronHGGMLChat` on HTP0 (the experts-only GGUF, greedy): "The capital of Japan is Tokyo."
  without thinking; 富士山です。 after 91 tokens with it; with the thinking on, a call of
  `get_weather` {"city":"Tokyo"} and after its response an answer from it, the conversation's 284
  tokens read again from the kept state. With the thinking off it answered the weather from nothing,
  calling no tool.
- **Checks of drafts** (`nemotronhstate.go`, the prompt's drafts: chat's `LookupDraft` and its
  policy): the next token and 3 drafts in one call (CheckRowsN), the windows and scan states
  copied aside first, each Mamba-2 layer's convolution input and dt of the check's rows kept; a
  check that keeps fewer rows runs those layers' convolutions and scans again for the kept rows
  alone from the states before it (replay: the graph reads the copies, no copy back), as Qwen4's
  Gated DeltaNet. On HTP0 the Mamba-2 layers' states, their copies and rows are in its host buffer
  type (HTP0-HOST, which the CPU reads too) and the replay runs on the CPU alone: the HTP's session
  keeps the lowering of its last graph only (`cached_uid`), and a replay there made the next
  check's call lower its graph again. `TestNemotronHTiny` checks
  them (rows of 4 keeping 1 to 4, the CPU and HTP0) and fails with the replay, the states' copy
  back or the rows' offset broken; `TestNemotronHCheckReplay` on the release: on the CPU device
  the checks' rows are the steps' logits exactly, on HTP0 0.026 of the logits' range apart on
  average (their products round otherwise than a step's), not growing over 90 tokens.
  Cost on HTP0 after 512 tokens (`TestNemotronHCheckCost`, a step 37.9 ms):

  | Rows a check | Keeping all | Keeping 1 (with the replay) |
  |---|---|---|
  | 2 | 1.55 steps | 2.03 |
  | 4 (the default) | 2.26 | 2.62 (2.41-2.54 with the replay on the CPU from the copies) |
  | 8 | 5.05 | 5.60 |

  Eight rows cost twice four (each row's experts its own). In the chat (`TestNemotronHGGMLDrafts`,
  greedy, no thinking): a Go function rewritten with a variable renamed 26.6 -> 31.0-32.0 tokens/s
  (81 drafted, 61 kept, 42 calls for 101 tokens); 150 words of prose 25.8 -> 24.3 (3 drafted, none
  kept: the policy stops drafting). The prose differs between the two from its 42nd token: after
  " coll" HTP0's step gives "anges" over "ides" by 0.97 of a logit, the check's row "ides", the
  CPU device "apses": the HTP's rounding of a step, not the drafts.
- **The tokenizer**: `internal/tokenizer`'s `tekken` style, o200k's pattern without the contractions
  and with single digits (`\p{N}`). The prompt is the chat template's with the thinking off
  (`<think></think>`), no BOS (the release's tokenizer adds none; the GGUF says `add_bos` true).

Measured (Snapdragon X2 Plus, 31.6 GB, 2026-12-30):

| What | Result |
|---|---|
| `TestNemotronHTiny` (a small f32 GGUF against a float64 reference written in the test, whole, a token a step, calls of 3) | CPU 1.1e-4 relative; HTP0 3.0e-3 (1.8e-3 at the wide shapes); broken 19 ways, each caught on the CPU |
| Answers (greedy) | "The capital of Japan is Tokyo."; 富士山 (3,776 m); a Go function reversing a string by runes |
| HTP0 against the CPU device (same GGUF, 160 tokens; HTP0 layers 14-51) | a token a step: mean KL 0.039, top-1 148/160; whole: 0.047, 145/160 |
| Ours (CPU, steps) against llama.cpp (CPU, master, same GGUF) | top-1 153/160, KL over llama.cpp's top 20 0.032 (median 0.0017: a few positions, one 1.87) |
| Against Q8_0 (llama.cpp, CPU; GenieX v0.13.0, layers 9-51 on HTP0) | ours on HTP0, a token a step 149/160, top-20 KL 0.070; whole 145/160, 0.102; llama.cpp's own Q4_0-experts GGUF (CPU) 147/160, 0.073 |
| Load | 66 s (HTP0's repacking) |

Speed on GenieX v0.13.0 (2026-12-30), a cache of 8192, a prompt of 2048 random tokens, 128 generated
(ggml's 4 CPU threads; the first column of the default then with the threads below):

| Placement | Prompt | Generated | System power while generating |
|---|---|---|---|
| CPU 0-13, HTP0 14-51 (13500 MiB) | 326 tokens/s | 26.8 tokens/s | 28.9 W |
| CPU 0-8, HTP0 9-51 (15000 MiB, the default) | 419 | 25.3 | 26.7 W |
| the default, 6 threads for the prompt | 504 | 25.1-25.6 | 26.5 W |
| CPU 0-6, HTP0 7-51 (16000 MiB) | 471 | 22.9 | 25.1 W |
| CPU alone | 119 | 25.6 | 36.9 W |

On GenieX v0.14.0 (2027-01-02; 256 generated, the prompt on every core, two runs of two each):

| Placement | Prompt | Generated |
|---|---|---|
| CPU 0-17, HTP0 18-51 (12000 MiB) | 337-356 | 29.3-29.6 |
| CPU 0-13, HTP0 14-51 (13500 MiB) | 384-417 | 29.7-30.1 |
| CPU 0-8, HTP0 9-51 (15000 MiB) | 468-507 | 29.7-31.2 |
| CPU 0-6, HTP0 7-51 (16000 MiB, the default) | 513-569 | 29.6-31.5 |

16500 MiB and more do not map on the session (error 0x200). 3 step threads are as fast as 4. With
the recipe's cache of 32768 and a prompt of 16384, 16000 MiB reads it at 445-466 tokens/s and then
generates 26.0-26.3 (15000: 428-439 and 26.2); the process's peak working set 20.41 GB (4.35 GB
private), the system's commit 20.6 GB above idle (models.yaml's memory).

What was tried for speed (2026-12-31):

- **The CPU's threads** (`NemotronHCPUThreads`, `NemotronHPromptThreads`): the CPU layers bound the
  prompt, the memory a step. Of the X2 Plus's 6 cores, 4 threads (ggml's default) read 424 prompt
  tokens/s and generated 25.2, 5 468 and 23.0, 6 504 and 22.4: more threads, slower steps. So a call
  of more rows than a check's takes every core, a step or a check 4.
- **The placement again** with those threads: 13500 MiB (CPU 0-13) 411 and 26.7, 12000 MiB (CPU
  0-17) 353 and 26.7; 15000 stays.
- **The output layer on the HTP's session** (on the CPU with the first layers, its 374 MB of Q8_0
  read there a token): a split less, a generated token no faster (23.8-24.9 tokens/s), a little less
  energy; left on the CPU. The steps are bound by the memory wherever they run: a token reads about
  2.8 GB (the Q8_0 dense matrices 1.8 GB of it), 25 tokens/s about 70 GB/s.
- **A check against a step in turn** (as the chat runs them, two graphs of two shapes): 1.07-1.09
  of the two apart, a call's graph built in 1.2 ms and allocated in 0.6; the states' copy aside
  1.8 ms and the replay's graph 2.8 ms alone. A step's graph is kept while its shape is (the cache
  padded to 256 positions); a check's has a scheduler and a slot of its own since (2027-01-01), no
  graph built in turn, the ratio the same (1.05-1.10): the HTP's lowering is what a switch costs. On
  GenieX v0.14.0 a check of 4 keeping 1 took 82.7-89.4 ms with that slot and 84.0-88.5 without, so it
  was taken out again.
- **A check keeping fewer rows** (2027-01-01): 19-23 ms over one keeping all, of it the copy back
  and the replay 6 ms; the rest the next call's lowering again on the HTP (above) and the CPU's read
  after the copy back. The replay from the copies: 8-16 ms over; with the states in HTP0-HOST and
  the replay on the CPU: 4-10 ms over, a check keeping 1 of 4 106-108 ms to 94-96. The steps the
  same (25.1 / 25.2 / 25.4 tokens/s, HEAD and the two, 512 tokens three times each). Chat's drafts
  (`TestNemotronHGGMLDrafts`) do not tell them apart: the policy picks by measured times, so which
  rows a check reads, and so the HTP's rounding and the text, change from run to run. On GenieX
  v0.14.0 (2027-01-02, twice each): a check of 4 keeping 1 90.9-95.8 ms before, 87.0-90.2 with them
  (keeping all 78-93), the replay 2.2-3.7 ms, the steps the same (31.6-32.4 ms, 30.8 tokens/s); the
  replay's logits against a step's 0.021 of the range on average, no top-1 changed.
- **The output layer in 5 or 4 bits** (Q8_0's 374 MB read on the CPU a token; `NemotronHQuant.Output`;
  the importance matrix has none for it), six runs of 512 tokens each: Q5_0 25.2 tokens/s (the
  default 25.1), KL 0.071 (0.070), top-1 148/160; IQ4_NL 25.6, KL 0.074, 143/160. Not adopted:
  2% for quality.
- **The experts in MXFP4** (2027-01-02, GenieX v0.14.0, 16000 MiB; written by
  `WriteNemotronHGGUF` with MXFP4 (type 39) allowed for the experts, a change not kept; from the
  Q8_0 GGUF, the importance matrix not weighting its rounding): 17.98 GB
  against 18.90, CPU 0-3 and HTP0 4-51. Against llama.cpp's Q8_0 (top-20 KL, top-1 of 160), a token
  a step 0.110 / 147 against Q4_0's 0.083 / 144, whole 0.187 / 139 against 0.093 / 146; the prompt
  509-544 tokens/s against 518-557, generated 27.0-27.3 against 29.5-31.3. Not adopted: worse and
  slower (the HTP's MXFP4 products are slower than its Q4_0 ones).
- **A drafter**: the model has no multi-token prediction layers (Nemotron 3's Super and Ultra have
  them, Nano not), and no EAGLE head was found. The family's smallest, Nemotron 3 Nano 4B, is dense:
  2.3-4 GB a token against this model's 2.8, so no draft pays.
- **ggml's newer builds** (the same GGUF and code, HTP0, 512 tokens, twice each):

  | ggml | Prompt | Generated | A step | A check of 4 keeping 1 | Top-1 / KL a token a step |
  |---|---|---|---|---|---|
  | GenieX v0.13.0 (b13041, pinned) | 497-501 | 25.0-25.5 | 38.8-39.0 ms | 90.6-92.6 ms | 149 / 0.070 |
  | GenieX v0.14.0 (llama.cpp 223a76a, a signed HTP catalog) | 503 | 30.1-30.9 | 33.4 ms | 83.8 ms | 149 / 0.078 |
  | llama.cpp master of 2026-12-24 (test-signed) | 501-502 | 30.3-31.1 | 32.1-33.0 ms | 83.2-90.0 ms | |
  | the same with the MUL_MAT_ID prefetch fix (#36275) | 508-511 | 31.1-31.9 | 31.7-32.0 ms | 87.1-89.0 ms | |

  Most of it is in v0.14.0 (the HTP's changes after b13041: HVX in FA and MM #34650, the fusions),
  pinned for every ggml model since (tools/ggml/bundle). With it and 16000 MiB, a token a step
  against the CPU device: KL 0.064, top-1 147/160 (whole: 0.073, 150/160).

The HTP makes the prompt 3.5 times faster and a token's energy a quarter lower; a generated token is
as fast on the CPU (3B active parameters a token).

On GenieX v0.13.0 (15000 MiB), a cache of 32768 (the recipe's), a prompt of 16384 random tokens: the prompt 409-421 tokens/s, 21.2
generated tokens/s at that depth; the process's peak working set 18.97 GB (4.78 GB private: the rest
the mapped GGUF), the system's commit 40.18 GB against 20.92 idle, so 19.3 GB (models.yaml's memory until v0.14.0 and 16000 MiB, above).
The 6 attention layers' cache is 6 KB a position (0.2 GB at 32768); the release's 1048576 positions
are not tried.

### Quantization

A token's decode on HTP0 (`GGML_HEXAGON_PROFILE`, the experts-only GGUF) is 24.4 ms of the HTP's time,
bound by memory at 75-105 GB/s: `ssm_in` (Q8_0, 2688×10304) 5.3 ms, the experts' down 4.3 ms and up
3.4 ms, `ssm_out` and `attn_output` 2.7 ms, the shared expert's down and up 2.0 ms each. The dense
matrices in 4 bits halve their part; against Q8_0 (as above, HTP0, a token a step, 160 tokens; about
±0.02 between runs):

| Experts | Dense matrices | GGUF | A token a step KL (top-1) | Whole KL (top-1) |
|---|---|---|---|---|
| Q4_0 (the default) | Q8_0 | 18.9 GB | 0.070 (149) | 0.102 (145) |
| IQ4_NL | Q8_0 | 18.9 GB | 0.072 (146) | |
| Q4_0 | `ssm_in` Q4_0 | 18.6 GB | 0.131 (143) | |
| IQ4_NL | `ssm_in` IQ4_NL | 18.6 GB | 0.111 (139) | |
| Q4_0 | the shared expert and attention Q4_0 | 18.6 GB | 0.149 (141) | |
| Q4_0 | `ssm_out` Q4_0 | 18.8 GB | 0.381 (138) | |
| Q4_0 | `ssm_in`, the shared expert, attention IQ4_NL | 18.3 GB | 0.109 (146) | 0.138 (142) |
| Q4_0 | all Q4_0 | 18.2 GB | 0.447 (134) | 0.411 (138) |
| Q4_0 | `ssm_in`, the shared expert, attention Q5_0 | 18.4 GB | 0.129 (140) | 0.171 (137) |
| Q4_0 | all Q5_0 | 18.3 GB | 0.155 (143) | |

`ssm_out` is the one that cannot take 4 bits; IQ4_NL's grid does better than Q4_0 on the dense
matrices, not on the experts (and its writing takes 300 s for 70). Speed (as above, GenieX v0.13.0, the
budget of 15000 MiB):

| GGUF | Placement | Prompt | Generated | A generated token's energy |
|---|---|---|---|---|
| Experts Q4_0 (the default) | CPU 0-8, HTP0 9-51 | 419 tokens/s | 25.3 tokens/s | 1056 mJ |
| + `ssm_in`, the shared expert, attention IQ4_NL | CPU 0-6, HTP0 7-51 | 327 | 32.1 | 845 mJ |
| the same, 6 threads for the prompt | CPU 0-6, HTP0 7-51 | 411 | 31.5-31.9 | 855 mJ |
| + `ssm_in`, the shared expert, attention Q5_0 | CPU 0-7, HTP0 8-51 | 363 | 30.1-30.9 | 957 mJ |
| + all the dense matrices Q5_0 | CPU 0-6, HTP0 7-51 | 376-388 | 30.8-31.5 | 908 mJ |
| All Q4_0 | CPU 0-6, HTP0 7-51 | 472 | 33.7 | 791 mJ |

The mixed GGUF generates 27% faster for 0.04 more KL; its prompt is slower than all Q4_0's at the same
placement, so the HTP's IQ4_NL products are slower than its Q4_0 ones in the prompt. The default stays
the experts alone. Q5_0 (5.5 bits a weight, which the HTP takes in blocks of 32) is no better than
IQ4_NL on those matrices (0.129 against 0.109) and slower; with `ssm_out` too, 0.155.

## AMD (FastFlowLM's overlays: `internal/llm/flmdec/nh*.go`)

AMD FastFlowLM has no Nemotron-H. The model runs on FastFlowLM's Qwen4-35B-A3B overlays as they are, the ones
`flmdec` already drives for Qwen4 ([amd-flm.md](amd-flm.md)): no kernel of its own, no rebuild.

- **Decode** (`decode.xclbin`, its resident run: the host posts phases of BD entries the hub pushes). The dense
  matrices are Q8 rounds (`OP_GEMV_Q8` on the 16 channels, requantized from the GGUF's Q8_0 with bf16 scales):
  `ssm_in`, `ssm_out`, attention's q | k | v and o, the head. The in-features are padded to whole blocks of 256 (the
  hidden 2688 to 2816, an expert's 1856 to 2048, the shared expert's 3712 to 3840), the padding's weights and inputs
  zero. A mixture is two phases: the routed experts' up projections (`OP_GEMV_Q4K`, the 6 chosen experts' pairs of
  32-row units spread over 10 channels, a channel's range at most two experts: a header and two weight BDs) beside
  the shared expert's up (Q8 on the other 6 channels, `flmdec.Sub`); then, relu² on the host, their down
  projections (two tasks a routed channel, each expert's input its own). The host routes (sigmoid scores, the top 6
  by the scores plus the bias, normed times 2.5), runs Mamba-2 (the convolution, the scan in float32 with an AVX2
  row, the gated group norm), the attention (float32 keys and values, the keys split over 20 workers) and the norms.
  Not the Qwen4 engine's on-device routing: its `OP_DOT` takes rows of at most 2304 and its hub softmax top 8.
- **Prompts** (`prefill.xclbin`): every product over a pass's rows (up to 1024) at once, reading the decode's
  weight units in place. The layout is chosen for it: the dense rounds at 4 units a group (64 rows, the prefill
  array column's group), the experts' up and down as pairs of 32-row units. In-features past a multiple of 512 are
  streamed one column block more (`DQWeights.ExtraCB`: the units after the group, x zero there; the buffers keep
  4 units of slack), the shared expert's 6 channels named (`DQWeights.Ch`). A mixture is two runs (the shared
  expert's up with the experts' up, relu² on the host, then the downs). The host's Mamba-2 runs the rows a (head, 8
  state rows) at a time, the attention as blocked sgemm products per kv head (128 query rows a block, the softmax
  unnormed on the vector unit, its sum dividing the output). Two passes run at once (`NHPromptPasses`, each its own
  runner and buffers, 0.66 GB): a pass takes a layer's Mamba-2 or attention state once the pass before has left it,
  so one pass's host work fills the other's NPU waits; the logits are bit for bit a pass at a time's.
- **Checks of drafts** (`nhcheck.go`, the prompt's drafts: chat's `LookupDraft` and its policy): the next token and
  up to 7 drafts as a pass on the prefill overlay, every row's logits by the head on the decode overlay; the Mamba-2
  windows and states copied aside first, and a check that keeps fewer rows puts them back and runs those layers'
  convolutions and scans again for the kept rows from the pass's in_proj rows. Against decode steps from the same
  state (512 tokens in): each of 8 rows KL 0.0005-0.02, the same top token; after keeping 3, the next steps KL at most
  0.011, the same tokens. A check costs about 5 steps (4 rows 204 ms, 8 rows 276 ms as a pass, the 8 heads 56 ms more;
  a step 66.6 ms): each row brings its own 6 routed experts, whose weights are read whichever overlay runs them (the
  8-row pass's experts 195 of its 276 ms), so only the dense products are shared. Chat (greedy, no thinking): a Go
  function with a variable renamed 15.0 -> 15.8 tokens/s (84 drafted, 52 kept, 49 calls for 101 tokens); 150 words of
  prose 15.2 / 14.7 (the policy drafted none). A check that shares the experts' reads would need a kernel of several
  rows an expert on the decode overlay (its cores' 64 KB hold one row's x now).
- **Export** (`WriteNHExport`, the finish step `flm: nemotronh`): the device images (`nh-layerNN.bin`,
  `nh-upNN.bin`, `nh-dnNN.bin`, `nh-lm.bin`), `host.safetensors` (the norms, Mamba-2's small tensors, the routers
  in float32, the token table's Q8_0 rows), the release's config and tokenizer: 21.05 GB. Written from bartowski's
  Q8_0 GGUF, read by ranges from the hub (`gguf.OpenAt`, `internal/httprange`; the same bytes as from the disk), the
  routed experts fitted in Q4_K by its importance matrix (`QuantizeQ4KUnitImp`, llama.cpp's weights: importance
  times √(σ² + w²)); 226 s from the disk. The pipeline does not download the release's weights for it.

Measured (Ryzen AI 9 365, 59 GB, 2027-01-01):

| What | Result |
|---|---|
| Answers (greedy) | "The capital of Japan is Tokyo."; 富士山 in three sentences; a Go function reversing a string by runes; through the chat engine (`TestNemotronHFLMChat`) a `get_weather` call and the answer from its response, 284 tokens read again from the kept state |
| Against the GGUF's Q8_0 on the host (`NHRef`, the same host code; 128 tokens of English / Japanese prose) | KL 0.051 / 0.033, top-1 116/128 each; perplexity 11.6 / 12.9 against 11.0 / 12.5 |
| The Q4_K experts alone (`NHRefQ`: the export's experts in exact float32) | KL 0.044 / 0.033: the overlay's bf16 arithmetic adds little |
| Each product against the host on the same units (`FLMDEC_CHECK=1`, random weights) | dense and shared below 1e-3; the experts' up 0.6 %, down 1.3-1.9 % (the kernel's bf16 partial sums; relu²'s inputs are all positive) |
| Decode | 14.9-15.1 tokens/s (66 ms a step, 55.7 on the NPU); about 79 ms after 8192 positions, 94 after 16384 |
| Prompt | 1024 tokens 2.3 s (448 tokens/s), 100 in 0.8, 2048 in 3.2, 4096 in 6.6, 8192 in 14.2, 16384 in 34.1 (the attention in fp32: 4096 6.9, 8192 16.3, 16384 40.5; one pass at a time: 4096 10.1, 8192 22.7, 16384 61.9); through the chat engine 284 in 1.6 s (19.8 as decode steps). After 2048 tokens the passes' logits against decode steps': KL 0.0115, the same top token |
| Memory | the resident peak 23.1 GB (a cache of 32768, a prompt of 16384), of it 21.6 GB the pinned buffers |

A decode step by part (`FLMDEC_PROF=1`, ms): the mixtures 29.4, `ssm_in` 14.4, the head 7.0, `ssm_out` 6.2, attention's
products 3.4, Mamba-2 on the host 3.0, the router 1.0. The NPU reads about 2.87 GB a token (`ssm_in` 0.71, the
mixtures 1.36, the head 0.39) at 46-56 GB/s: bound by memory; fewer bytes (a 4-bit `ssm_in`) would be the next step,
which cost quality on the HTP. What was tried: the host's silu in float64 (0.39 ms a Mamba layer) to the vector
sigmoid (0.12); the prompt's convolution a channel at a time (strided) to a row at a time, its attention a key at a
time to sgemm, the scan by heads (64 over 20 cores) to (head, 8 rows): 1024 tokens 2.9 to 2.3 s. Long prompts: the
softmax's scalar passes on the vector unit (8192 tokens: the attention 8.3 to 7.2 s); then two passes at once (4096
10.1 to 7.1 s, 16384 61.9 to 41.4); three gained 0.2 s at 4096 for 0.66 GB more. At 16384 the host's attention is 37 s
of the 40.5: about 13 TFLOP at 455 GFLOPS, near what the CPU's fp32 sgemm sustains. So the attention's two products are
bf16 (`MulBF16`: an 8 x 32 kernel of AVX512-BF16's VDPBF16PS, 1.3-2.2 times the sgemm's; the keys and values packed
once a pass): 16384 tokens 34.1 s, 8192 14.2, 4096 6.6; after 2048 tokens KL against decode steps 0.0058 (fp32's
0.0115). Not on the NPU: the prefill overlay's
products write bf16 (too coarse for the scores), and a head's 128 values fill a quarter of its 512-value tiles.

## Tests (`internal/llm/nemotronh`)

- `TestAgainstFP64`, `TestPartsOneByOne`: a small model (`MEM*EM-E`: 8 Mamba2 heads of 4 over 2
  groups, attention 4 over 2, 8 experts of 32, 2 a token) against the float64 reference over 21
  tokens (two chunks of the scan): the hidden state after each E block, `moe_x_N`, the hidden state
  after the last block (NoHead), the logits.
- `TestCachedSteps`: steps of 3, of 4 (valid 4, 2, 4, 1, 3, 4, 3) and of 1 with the host's state.
- `TestCascade3Config`: the release's config.json, its tensors' shapes, 24 parts.
- Broken on purpose, 18 ways, each fails: B and C groups interleaved, no D, the norm not grouped, no
  silu(z), no conv bias, the decay scaled, no state carried between chunks, the state not decayed, no
  step_valid, no decay within a chunk, relu for relu², no causal mask, no shared expert, the conv taps
  reversed, the kv heads swapped, the window off by one, `moe_o_N` not added, no final norm.

## Unresolved

- The host's experts: an ungated layout (up only) and relu² in `experts.Host`, `internal/lowbit` and
  IRON's MoE kernels; `HostRouted`, `HostDerived` (the experts to MXFP4 and q2k/q3k a layer at a time).
- The Neural Engine: the scan's state and its products in fp16, `relu2Div`, the chunk length.
- AMD: checks that share the experts' reads (a kernel of several rows an expert).
- Snapdragon: the package on the hub (its pin in models.yaml); the quality of the
  HTP's decode (a token a step KL 0.070 against the CPU's Q8_0, top-1 flips the CPU does not make).

## Not adopted

- Comparing the whole model with PyTorch in fp32: the release is 63 GB in bf16.
- The experts in Q3_K by padding their rows to 256 (2816 and 2048): the HTP holds Q3_K in tiles of 4
  bits a weight, so an expert is 5.4 MB to Q4_0's 5.6, and the padded GGUF (15.95 GB) failed the HTP
  session's mapping ("buffer mapping failed", then an exception).
