# Qwen models

[日本語](llm-qwen.ja.md)

The dense Qwen chat models: Qwen3 (0.6B, 1.7B), Qwen3.5 (0.8B, 2B, 4B; Gated DeltaNet) and
Qwen2.5-Coder (Qwen2). The mixture of experts Qwen3.6-35B-A3B is in [moe.md](moe.md). Drafts
(prompt lookup, Qwen3.5's MTP layer) are in [llm-decoding.md](llm-decoding.md). The KV cache,
the split at the attention and the tiers are in [llm-engine.md](llm-engine.md). AMD's exports are
in [amd-llm.md](amd-llm.md).

## Models

| Model (models.yaml) | Arch | Apple format | AMD | machine | Memory (Apple) | Notes |
|---|---|---|---|---|---|---|
| Qwen3-0.6B (`qwen3:0.6b`) | `qwen3` | lut8 | no export | 8 | 1.6 GB (M1 1.1) | smallest download (1.5 GB), weak at facts |
| Qwen3-1.7B (`qwen3`, `qwen3:1.7b`) | `qwen3` | lut8 | no export | 8 | 2.1 GB (<16 GB), 2.3 GB (≥16 GB) | `prefill: off` below 16 GB |
| Qwen3.5-0.8B (`qwen3.5:0.8b`) | `qwen35` | lut8 | `--q4 --mlp q6 --head q6 --verify 3` | 8 | 1.5 GB (`tier: none` on 8 GB; 2.3 GB from 16 GB on M2+) | `no_think` |
| Qwen3.5-2B (`qwen3.5` on 8 GB) | `qwen35` | lut6 | same as 0.8B | 8 | 2.2 GB (AMD 2.4) | `no_think`; writes code |
| Qwen3.5-4B (`qwen3.5:4b`) | `qwen35` | lut8 | `--q4` | 24 | 4.2 GB | strongest at code for its size |
| Qwen2.5-Coder-7B-Instruct | `qwen2` | lut4 + GPTQ codes (`codes: faace07a`) | no export | 16, `not_on: [M1]` | 4.4 GB | no thinking, context 32768 |

- On a Mac `bonsaiai-chat` runs only Core AI. All parts of all these models are on the Neural
  Engine with Core AI. The generating program and the prompt program are two functions of one
  `.aimodel`, so the weights are held once ([Core AI](apple-coreai.md)).
- Intel: the IR converts (`bonsaiai-convert -backend intel`; the architecture's lut8 becomes int8).
  Not measured on the NPU.
- Facts: every small Qwen here gets Japanese facts wrong (Mt. Fuji's height, the author of
  『こころ』, the longest river). HF fp32 gets them wrong the same way, so it is the model, not the
  port or the quantization. They are not in the chat recommendations of MODEL.md.

## Qwen3 (`internal/llm/qwen3`)

Structure: RMSNorm, per-head norms on q and k then RoPE (θ = 1e6), GQA (16 / 8 heads,
head_dim 128), SwiGLU. The output matrix is the embedding (`tie_word_embeddings`; the
checkpoint's `lm_head.weight` is a copy and is not read). 0.6B and 1.7B are the same code
(1.7B: hidden 2048, 28 layers, MLP 6144).

- Rejected configs: `rope_scaling`, windows, `attention_bias`, `layer_types` other than
  `full_attention`. transformers 5's `rope_parameters.rope_theta` is read.
- fp16: the residual grows to 8141 (0.6B, from layer 2) and 14573 (1.7B). Norm inputs are scaled
  by 1/64 before squaring, as in Gemma 4, **except the entry norm of layer 0**: its input is the
  embedding (max about 0.1), and 1/64 makes the square underflow to NaN.
- All 28 layers attend. To split at the attention, the first part has no layers
  (`llm.NoLayers`): layer 0's norm and projections only, outputting `attn_q_0` and K / V.
- Split or not (`llm.Unpaged`, `pagedChunk`):
  - Core AI: split at the attention by default, with the short chunks. Context 40960, cut to a
    quarter of memory (32768 on 16 GB). On an M2 or later a whole program for short conversations
    sits in front (`--tier`, 1024 for Qwen3-0.6B; see [llm-engine.md](llm-engine.md)). M3,
    Qwen3-0.6B lut8: split 36.1 tokens/s (unsplit 19.1); 2149-token prompt 1.7 s (3.6 s).
  - Other backends: one unsplit program with the cache inside (`UnpagedContext` 4096). Split only
    with `--paged N` (`--paged 1024` gives 32768).
  - Pitfall: an unsplit cache of 8192 or 16320 compiles and loads but Core ML's predict fails
    (56 K/V inputs, 0.94 / 1.9 GB).
- Chat (`chat.Qwen3`, `internal/chat/qwen3.go`): ChatML, Hermes-style tools (`<tools>` JSON,
  `<tool_call>{"name": …, "arguments": {…}}</tool_call>`), thinking kept only for answers after
  the last question. Arguments as Python's `json.dumps` (`1e20` → `1e+20`). `Render` writes
  `<think>\n` itself so the stream starts inside the thinking (as Qwen3.5). Matches jinja2 on 9
  conversations (`template_golden.py --text-content`: list contents are made strings first, as
  vLLM does).
- Checks: fp64 reference 1e-4 (tied and untied), layer by layer, cached, split. Real weights
  (`bonsaiai-dev check`, 32 tokens):

  | | fp32 / fp16 | lut8 | lut6 |
  |---|---|---|---|
  | 0.6B | KL 0.0000, 32/32 | KL 0.0139, 31/32 | 0.2425, 23/32 |
  | 1.7B | KL 0.0000, 32/32 | KL 0.0181, 32/32 | 0.3148, 25/32 |

- Qwen3-1.7B is byte for byte MOSS-SoundEffect v2.0's `text_encoder/`. models.yaml pins its
  revision and the two files' `sha256`; `fetch` hard links (or copies) a file of the same SHA-256
  from the other model's directory and checks it (`sameFile`, `TestSameFile`). See
  [distribution.md](distribution.md).
- Below 16 GB Qwen3-1.7B runs one program (`prefill: off`); the generating program reads prompts
  8 tokens a call. `--prefill on` adds the prompt function (+0.3 GB with Core AI).
- Speed (Core AI, M1): Qwen3-0.6B 32 tokens/s, Qwen3-1.7B 22 tokens/s.

## Qwen2 / Qwen2.5-Coder (`qwen2`, in `internal/llm/qwen3`)

Qwen3's layer without the per-head q/k norms, with biases on q, k and v. No `head_dim` in
config (hidden / heads = 128). `Qwen2Arch`, `ParseQwen2Config`; paging, cache and `LastRow`
are Qwen3's.

- Chat: `chat.Qwen25`, Qwen3's no-thinking form plus Qwen2.5's fixed system line when there is
  no system message. Matches `apply_chat_template` on 9 conversations (tools, calls, results).
- Checks: a synthetic Qwen2 (bias, no norms, no head_dim, tied and untied) 1.6e-5 against fp64;
  without the bias it fails at 0.70. Real 7B layers 0–2 and the head against a layer-at-a-time
  float32 reference (`tools/ref/ref_qwen2.py`; the 7B in float32 is 30 GB and does not fit on
  16 GB): 7e-5–6.6e-4 per layer, logits 4e-7.
- MLP wider than the Neural Engine's 16384 axis (7B: 18944) is split in multiples of 32 columns:
  gate and up by rows, down by columns (`blocks.Graph.MatrixSlice`; the tables and indices are
  of the whole matrix, so values and codes are unchanged). In one piece every part fell off the
  Neural Engine (0.1 tokens/s). Split MLP part: 2.94 ms (125 MiB, 44 GB/s). `Qwen2Arch.Revision`
  1. 14B's 13824 is not split.

### Weight format

The architecture default is lut8. The 7B in models.yaml is `format: lut4` with GPTQ codes.
CPU, all 28 layers chained, KL against the float32 reference on a 64-token chat
(`TestRealChained`):

| Format | KL mean | median | top-1 | 7B weights |
|---|---|---|---|---|
| lut4 uniform | 0.90 | 0.41 | 36/64 | 3.5 GB |
| lut4 k-means | 0.47 | 0.20 | 45/64 | 3.5 GB |
| lut4 k-means weighted by input E[x²] (`palette.QuantizeWeighted`) | 0.23 | 0.078 | 51/64 | 3.5 GB |
| **lut4 whole-row tables + GPTQ (default, Neural Engine usable)** | **0.131** | **0.051** | **54/64** | 3.5 GB |
| same, `--format-for down_proj=lut8` | 0.078 | 0.035 | 57/64 | +0.95 GB |
| same, attention lut8 | 0.105 | 0.043 | 55/64 | +0.44 GB |
| lut4, tables per 32 columns + GPTQ (wrong on the NE, see below) | 0.060 | 0.038 | 62/64 | 4.5 bit |
| lut6 k-means | 0.18 | 0.078 | 50/64 | 5.3 GB |
| lut8 | 0.0012 | 0.0008 | 63/64 | 7.1 GB |

- Calibration: the repo's Go, Python and English/Japanese READMEs, 512 tokens each (not the
  evaluation chat). Input E[x²] from `ref_qwen2.py --stats`.
- GPTQ (`tools/ref/qwen2_gptq.py`): layer at a time, calibration through the quantized layers,
  inside a layer q/k/v → o → gate/up → down. Tables are fixed first by weighted Lloyd; GPTQ picks
  only each weight's index. down's H (18944²) is 1.4 GB in float32. 77 min for the 7B on M1.
- Codes are written as `palette.Codes` (`index.json`, `.idx`, `.tab`; `palette.CodesWriter`).
  `bonsaiai-chat --codes DIR` converts with them. The codes hash is in the program name, so a
  converted export can come from a source; converting needs `models/NAME/codes-HASH` or `--codes`.
- **The Neural Engine silently gets per-column-block tables and scales wrong** (Core AI,
  macOS 27.2, M1): it uses the first column block's table for every column. int4-g32/g128 and
  int8-g32 are wrong too (cosine 0.966–0.984); per-row int4 and whole-row lut4 are exact. Core
  AI's CPU is right, so it is the NE compile. Core AI programs refuse column blocks at conversion
  (`blocks.Graph.rowsOnly`). Core ML (int8-gN to the CPU) and Intel keep them. See
  [apple-coreai.md](apple-coreai.md), [quantization.md](quantization.md).

### On hardware (M1 16 GB, Core AI, `qwen2-r1-lut4-gptq-faace07a`)

- Convert 2 min 35 s (29 programs), first load 1 min 15 s, then 0.5 s. All on the Neural Engine.
  Answers right (an iterative Go Fibonacci, goroutines in two sentences).
- 0.8–0.9 tokens/s: 4.0 GB on the NE is over the 2.8 GiB an M1 holds at full speed, so the
  weights reload every call. Hence `not_on: [M1]`. With all weights resident the estimate is
  about 0.1 s a token (not measured). M2 runs 3.65 GiB at full speed (measured with Core ML).
- Memory: NE 4.0 GB, process 0.35 GB. 6.3 GB during the first conversion.

## Qwen3.5 (`internal/llm/qwen35`)

Ported from `modeling_qwen3_5.py` (transformers 5.22). Checkpoints are image+text
(`Qwen3_5ForConditionalGeneration`, tensors `model.language_model.`); text-only (`qwen3_5_text`,
`model.`) is read too. The vision tower (`model.visual.`) is not converted. Sharded safetensors
(`model.safetensors.index.json`) are read (`llm.OpenWeights`).

### Structure

- Three Gated DeltaNet (GDN) layers then one full-attention layer, repeated. 4B: 32 layers
  (24 GDN, 8 attention), hidden 2560. 0.8B / 2B: 24 layers (attention at 3, 7, …, 23). Vocabulary
  248320, output tied to the embedding.
- RMSNorm is zero-centered (`1 + w`), except the GDN's last norm (`Qwen3_5RMSNormGated`: `w`,
  gated by `silu(z)`). `1 + w` is rounded to fp16 once (rounding w first moves ~3% of elements).
- Full attention: `q_proj` gives the query and an output gate per head (256 + 256), QK norm,
  RoPE on the first 64 dims only (`rotate_half` within them), GQA (4B: 16 heads, 4 KV), output ×
  `sigmoid(gate)` per channel. mrope's 3 positions are equal for text, so it is plain RoPE.
- GDN: `in_proj_qkv` → depthwise causal conv (width 4) + silu; q and k L2-normalized (q also
  × 1/√128; L2 norm written as `RMSNormWith` with eps 1e-6/n times 1/√n). Key heads are shared by
  value heads (`repeat_interleave`; 4B 16 → 32, 0.8B/2B 16 = 16). Decay
  `exp(-exp(A_log) · softplus(a + dt_bias))`, write strength `sigmoid(b)`, state S (128 × 128 per
  value head): `S ← S·decay; S ← S + kᵀ((v − kS)·β); o = qS`.
- MTP layer (`mtp.`): used for drafts, see [llm-decoding.md](llm-decoding.md).

### State

- **Whole-replaced state `st_`** (`llm.Cached`): the GDN state cannot be written per position.
  The program takes `st_rec_N` (1, heads, 128, 128) and outputs `st_rec_N_new`; the host
  replaces the input with it. The conv window is `win_conv_N` (last 3 rows), as LFM3.
- Padding must not change the state: `StepInputs` passes `step_valid` (1 token, 0 padding), and
  padding gets β = 0 and g = 0.
- `Mark`, `Rewind`, `Resume`, `Migrate`, `chain.Share` treat `st_` as `win_`
  (`llm.CacheInput`, `llm.HeldInput`).
- The host keeps the state in fp16. Over 3276 tokens the loss does not drift (positions 2048–4096
  3.356 / 3.310 vs PyTorch fp32).
- Partial draft acceptance: `state-rows` replays the kept rows on the host; otherwise
  `Speculate` reruns. See [llm-decoding.md](llm-decoding.md).

### Gated delta rule over chunks

Row by row (the `delta=rows` form, removed 2026-11-26), the state (4B: 32 × 128 × 128 fp16 = 1 MiB a layer) is read and
written 5 times a row: ~1.3 GB a step over 24 layers, 30% of the 4.25 GB weights.
`deltaRuleChunks` (flash-linear-attention's `chunk_gated_delta_rule`, WY form) reads the state
as `k S0` and `q S0` and writes it once per chunk of 8 rows. With G_t = g_1 + … + g_t
(log decay), Γ_t = exp(G_t):

- (I + N) U = diag(β)(V − diag(Γ) K S0), N_tj = β_t exp(G_t − G_j) k_t·k_j (j < t)
- O = diag(Γ) Q S0 + (Q Kᵀ ⊙ exp(G_t − G_j)[j ≤ t]) U
- exp above the diagonal is taken of min(·, 0) then masked, so it cannot overflow. Padding rows
  (β 0, g 0) leave the state alone.

Neural Engine pitfalls found:
- An (8 × 8)·(8 × 8) matmul pushes the whole part off the NE (k·kᵀ with inner 128 and
  (8 × 8)·(8 × 128) stay on). So no inverse: N is nilpotent, U = B − N(B − N(B − …)) by 7
  (8 × 8)·(8 × 128) products.
- Cumulative sum G and differences G_t − G_j are a constant `linear` over g's rows.
- A tiny test program (45 ops) is put on the CPU whatever its shape, so placement must be probed
  inside a real-sized program.
- The NE miscomputes a matmul of inner dimension 1 (M3). A chunk of one row (Q=1) uses `mul`
  instead (`Revision` 2).

Result (M2, Core AI, 4B): GDN part 9.51 → 8.23 ms (≈56 GB/s, near the 62 GB/s ceiling), its
first compile 15.8 → 7.0 s, model step (Q=8, 9 parts) 96 → 83–89 ms, 128-token prompt 511 →
304–344 ms. Same error per part; greedy text can differ in near ties (summation order).

### Neural Engine numerics

The ANE's own `silu` and `softplus` broke long prompts (lut8 per-position KL 0.33 / 0.76 on
Japanese / English; Core ML CPU ~0.003). Fixes, now in `builder`:

| Problem | Fix |
|---|---|
| ANE `softplus` returns 0 for some inputs (decay 1.0 instead of 0.003–0.13) | `relu(x) + log(1 + exp(−|x|))` |
| ANE `silu` off by 1.4%, worst in the small tail; the key L2 norm magnifies it (30% on rows of size 0.001–0.01) | `x / (1 + exp(−x))` (0 for x < −11). Also the gate and the MLP |
| o = qS terms ~1e-5, below fp16's normal range (6e-5): o off 6%, the gated norm makes it 17% | q × `oScale` (1024), a separate `mul` by 1/`oNormIn` (64) before the norm, eps × (1024/64)² |

- The division is not the norm's `inScale`: that would scale the weight by 1/64 into fp16
  subnormals.
- `TestNoNeuralEngineActivations` checks that programs have no `silu` or `softplus`. `abs` and
  `log` were added to `internal/milcpu` and `internal/ovlower`.
- After the fixes (M3, lut8): per-position KL 0.0073 (JA, 27/27) and 0.0052 (EN, 29/31); 3276-token
  loss 3.362 vs PyTorch 3.354; passkeys 3/3 at 3,276, 12,895 and 59,797 tokens.
- Other models use `blocks.SiLU` too (see [apple-neural-engine.md](apple-neural-engine.md)).

### Formats

| Size | Default | Why |
|---|---|---|
| 0.8B | lut8 | lut6: fp16's next token 242/283 (lut8 274), gets 17 × 23 wrong |
| 2B | lut6 (`Config.Format`, hidden 2048) | next token 260/283 of lut8, perplexity 3.75 vs 3.83, same 10/12 questions; 1.32 GiB vs 1.78 |
| 4B | lut8 | lut6 KL 0.031–0.135, 21–24 of 26–30 tokens; answers break |

- Real weights against HF / PyTorch fp32 (`bonsaiai-dev check`): 0.8B fp32 per layer ≤0.0002,
  argmax 32/32, KL 0.0000; lut8 KL 0.0076. 4B all 32 layers (layer-streaming reference
  `tools/ref/ref_qwen35_stream.py`; activations up to 121, no fp16 overflow): fp16 KL
  0.0000–0.0001, lut8 0.0015–0.0050.
- 2B has no fp16 program: the last layer and head make 1.04 GiB, over one part's limit.
- lut4 repeats phrases or miscounts on 0.8B and 2B.
- The MTP layer inherits `Format` (lut6 on 2B).
- **The 2B's lut6 export is rotated** (`-rot`, see [quantization](quantization.md)): weights pass
  through an orthogonal Q, the host tables are `tables-rot.safetensors` (E Q in fp16, 1.02 GB; source key
  `qwen35-rot`). The MTP layer is not rotated: its two inputs (the token embedding and the last hidden
  state) are turned back on the host (`mtpDrafter.plain`, `llm.Unrotate`), then the final norm's
  1 + w is applied. M2, 2B lut6, temperature 0, 200 tokens with MTP: 45.1–45.4 → **51.4–52.4 tok/s**,
  drafts accepted 95/220 → 108/215; 12 questions 9 → 10; NE KL 0.054 → 0.029. The first run after the
  change re-exports and compiles (about 5 min on the 2B).
- 0.8B and 4B (lut8) are not rotated: 0.8B 61.6–62.1 → 63.6–64.5 tok/s, 4B 22.8 → 22.9–23.1, same
  answers on the 12 questions.
- AMD: q4 with the MLP and head at q6 for 0.8B / 2B (they fall apart on long English text at 4
  bits), see [amd-llm.md](amd-llm.md).

### Split at the attention, context, last row

- Split before and after the full-attention layers (`llm.Paged`); the host attends over chunks
  with weightless programs. The part before passes `attn_q_N`, `kv_k_N_new`, `kv_v_N_new` and
  the output gate `attn_gate_N` (1, seq, 16, 256; per channel, LFM3's is per head). GDN state and
  conv window stay inputs of each part. 4B: 9 parts; 0.8B / 2B: 7.
- Context 262144 (`max_position_embeddings`). KV per token: 4B 32 KiB (8 GiB at 262144; 114688 on
  16 GB), 0.8B / 2B 14 KiB (3.38 GiB).
- `LastRow`: the prompt program computes the head for the last row only (`last` one-hot before
  the final norm). Without it the 128 × 248320 output is 60.6 MiB.

### Tokenizer and chat

- tokenizer.json uses NFC and a split rule unlike GPT-4's (`[\p{L}\p{M}]+`, digits one at a time,
  `\p{M}` out of the symbols). `golang.org/x/text/unicode/norm` is a dependency. IDs match HF
  tokenizers (`TestQwen35`, `TestSplitQwen35`). 0.8B / 2B / 4B tokenizers are identical.
- `chat.Qwen35` ports chat_template.jinja: tool declarations with Qwen's text in the system,
  thinking kept only after the last question, arguments JSON for objects and arrays, else
  Python `str()` (True, None). Matches 9 rendered conversations. Parsing is `chat.Parse` (XML, as
  LFM3).
- Thinking: 0.8B and 2B think only when `enable_thinking` is true (template default), so
  models.yaml has `no_think: true`. Asked to think, 0.8B hit the 1024 budget on all 4 test
  questions repeating itself. See [llm-decoding.md](llm-decoding.md).

### Measured

| | Machine | Generation | Prompt | Neural Engine | Start |
|---|---|---|---|---|---|
| 4B lut8 + MTP | M2 16 GB, Core AI | 20.5–21.9 tokens/s | 2041 tokens 4.0 s | 4.05 GiB | first 14 min 39 s (compile 13 min), then 0.7–0.8 s |
| 2B lut6 | M1, Core AI | 20.0–21.0 tokens/s | | 1.67 GiB + process 0.39 GiB | first 1 min 20 s, then 1.6 s |
| 0.8B lut8 | M1, Core AI | 25.3–27.0 tokens/s | | 0.99 GiB + process 0.39 GiB | first 5 min 9 s, then 2.3 s |

- 4B on an M1: 3.96 GiB of lut8 is over the 2.86 GiB the M1's NE holds at full speed; about 1
  token/s. Use 2B on an M1.
- First conversion peaks the process at 6.0 GiB for 2B, 3.0 for 0.8B; on 8 GB machines the
  converted programs are meant to be fetched ([distribution.md](distribution.md)).
- Core ML compiled Qwen3.5's 128-token GDN parts very slowly (0.8B 15–26 min, every start when
  evicted from its ~3.5–4 GiB cache); Core AI keeps them (0.7 s second start).

## Qwen4-MoE (`internal/llm/qwen4`)

Qwen4-35B-A3B (`qwen4_moe`) replaces Qwen3.6-35B-A3B in models.yaml (2026-12-06: Qwen3.6's entries in
models.yaml and model-recipes.yaml removed, its code kept). Done so far: the config,
the n-gram embedding on the host, the Core AI programs (`qwen4moe`, registered) checked on the CPU
interpreter, the derived checkpoint, the chat format, and models.yaml (its memory an
estimate), the AMD export (`iron_qwen4:Qwen4Moe`, "AMD" below), the Core AI export pinned
(`qwen4moe-lut8-c2048-q1-q128-last.coreai/v1`, made on an M1, 2026-12-07) and the n-gram table as
an entry of its own (`converted/MODEL/any/ngram`, `chat.NGramKind`: the derived checkpoint's
`ngram.safetensors` alone, keyed by the release's commit and the derived checkpoint's version),
which a prepare on a Mac and on AMD's NPU takes from the sources into the cache's
`context/OWNER/NAME/ngram` (`chat.PrepareContextTables`), so that a machine that converts nothing
reads neither the release nor the derived checkpoint. The program that reads prompts takes 32
tokens a call (model-recipes.yaml `prompt_rows`, version 2), not the 128 of the other models split
at their experts: on an M1 (2026-12-08) the 41 parts with a function of 128 rows beside the one
that generates were more than its Neural Engine keeps loaded, and every call reloaded them (0.6
tokens/s; called in turn, 30 parts ran at 1.6 ms a call and 32 or more at 12 ms; a part alone 1.5
ms). The weights were not it: lut6 (2.12 GiB) and lut4 (1.62 GiB, less than Qwen3.6's 1.98, which
runs at 8 tokens/s) stayed at 0.6–0.8, and models.yaml's `hold_mib` (2867 for the M1) counts the
weights alone. With 32 rows: 9.1 tokens/s and 840 tokens of prompt in 24 s (64 rows: 8.7 and 26 s;
no prompt program: 8.7 but 5 tokens of prompt a second), in lut8. `internal/llm/qwen4`'s
`TestBenchExportPartOnNeuralEngine` (`BONSAIAI_TEST_QWEN4_PARTS`: an export's `PART.aimodel#q1`, comma
separated) loads the parts and calls the first N in turn, which shows such a step in minutes;
`TestBenchPiecesOnNeuralEngine` times a part's pieces alone. Not yet: a run on an M2 or later (the
same export). The sparse attention's indexer past 2051 tokens runs on the host with the programs
split at their attention ("Split at the attention, the indexer on the host" below; PR #502 had not
reached main and was merged in version 13). AMD has it too (the host step `qsa`: below). The comparison with PyTorch on the real checkpoint
(`bonsaiai-dev check`) is not done: the release is 114 GB. The token mixers are Qwen3.5's written again
in `internal/llm/qwen4`, not shared: `internal/llm/qwen35` was in Qwen3.6's exports' code hash.

### Structure (`modeling_qwen4_moe.py`, transformers 5.26.0)

Qwen3.5-MoE's layers (40: three Gated DeltaNet to one attention; 256 experts, 8 a token, a shared
one; the router and the experts as Qwen3.6's) with:

- **Gated residual**: the residual stream is `hc_count` (4) streams of 2048. Before each token
  mixer and each MLP the streams are normed (a zero centered RMS norm a stream), mixed into one by
  a sigmoid gate of rank `hc_lowrank` (256), and the block's output is added to each stream times
  `2·sigmoid(w·x/4)` of its own. A last mixer makes one stream before the final norm. The host's
  experts' cut (`llm.Routed`) then carries 8192 values and 4 weights, not 2048.
- **N-gram embedding (PLE)** at layer 1 (`ple_layer_ids: [2]`, 1-based): below.
- **Sparse attention**: an indexer (4 heads of 128 and one key, RoPE on 64) scores groups of 4
  tokens (their keys averaged); the best `indexer_budget` (2048) tokens' groups and the unfinished
  last group are attended to. Up to 2051 tokens every group is chosen and the attention is the
  dense causal one (`Config.DenseContext`): a program of no more positions has no indexer.
- The Gated DeltaNet's output gate is `output_gate_type` (sigmoid; Qwen3.5's is silu).
- `reasoning_effort` (xhigh, high, low, off) is only the chat template's: a system line and
  `<think>` or `</think>` at the start of the answer. The programs are the same for every effort.
- Stop tokens: `<|im_end|>` (248046) and `<|endoftext|>` (248044, the n-gram's end of text).

### Programs (Core AI)

As Qwen3.6's, the model is cut at every layer's experts (`llm.PlanRouted`): a part is one layer's
step between two of the host's. The streams cross a cut as two outputs the next part takes by name
(`internal/llm/chain`, as `attn_gate_N`): `hc_res_N` (1, seq, 8192), the streams the MLP's output is
added to, and `hc_inj_N` (1, seq, 4), its weights; `y` is the shared expert's output, to which the
next part adds the routed experts' `moe_o_N` before injecting. The router and the experts read the
MLP's gated residual mix (`moe_x_N`); there is no post-attention norm. The n-gram embedding's rows
are the input `ngram` (1, seq, 2048) of layer 1's part; its convolution's window is `win_ple_1`
(9 rows of 8192), picked for a step of several tokens by `step_window_ple`.

The indexer is in a program whose cache and step pass `DenseContext` (`indexer.go`): its raw keys
in a cache as the attention's (`kv_idx_N`, 128 a position), the groups' keys made each step (the
cache's groups of four rows, rotated by constant tables; the group the step begins in from up to
three of the cache's rows and the step's, which the host's `idx_pick`, `idx_align`, `idx_back` and
`idx_rope_*` place by position), a score a token (its group's), and the attention's mask from them.
The Neural Engine has no top-k and the programs' lowering no comparison (`internal/coreai/ailower`,
in every Core AI export's code hash), so the budget's threshold is found by 20 halvings: the
tokens at least θ counted as `clip((s - θ)·4096 + 1, 0, 1)` and summed, kept against
`budget - 1/2`; the selection is the tokens at least 1/4096 under the last θ that kept it (the
count takes a token just under θ in part, where the halving can settle). Groups tied with the
budget's last are all taken (torch.topk takes some): with a tiny model's random weights several
groups score 0 (every head's relu) at the threshold, and the reference without that rule was 2-4 %
off on those rows. Masks of the eligible tokens (complete groups) and of the tail come from the
host by position (`mask_idx_eligible`, `mask_idx_tail`). Checked against the float64 reference with
the same tie rule past the tiny model's dense context (35): 2.3e-5 at once, 3.5e-5 in steps of 3
and of 1; each of nine deliberate breaks fails it. models.yaml's context is 8192, the caches in the
programs. On the Neural Engine (M2 16 GB, `TestFullSizeOnNeuralEngine`: Qwen4-35B-A3B's sizes but
4 layers, 8 experts and a vocabulary of 4096, lut8, synthetic weights): the programs of a cache of
8192 with the indexer load in 2 min 8 s (compiled), and after 2000 tokens their logits are 0.0023
(relative) from those of a cache of 2048 without it; past 2051 tokens a step of a token takes 13 ms
for the 4 layers.

Tests (`internal/llm/qwen4/build_test.go`): the parts chained with a host's experts against a
float64 forward written from `modeling_qwen4_moe.py`, relative error 3.1e-5 on the logits and under
1e-4 on every layer's streams; steps of 3 tokens (the last padded) and of 1 token with the caches,
windows and states the host keeps, 4.9e-5. Each of eight deliberate breaks (the injection's weight,
the n-gram convolution, its dilation, its window's pick, the signed square root, the gate's
activation, the mix's 1/hc, the window after a token) fails them.

The chat engine adds the `ngram` rows to a token's row (`llm.ContextInputs`, `internal/llm/context.go`):
computed from the token and the two fed before it, so a rewind or a speculative step needs no state
of its own. The table is opened from `ngram.safetensors` beside config.json.

### Measured (M2 16 GB, macOS 27.2, 2026-12-05)

The real model, `bonsaiai-dev models package Qwen4-35B-A3B/coreai` (derived over HTTP/1.1 from
Hugging Face at 3-13 MB/s: 5 h 18 min), lut8, a cache of 8192 in the programs, 41 parts all on the
Neural Engine (2.52 GiB there; Qwen3.6's 1.81). The first load compiles them in 22 min. Answers
are right (Japanese, English, French, code; thinking and answer apart), and a prompt of 5310 tokens
(past the dense context) gave a sound summary.

| Same machine, 6 prompts × 150 tokens, warm | Generation | Prompt of ~35 tokens |
|---|---|---|
| Qwen4-35B-A3B | 3.3-3.9 tok/s | 3.1-3.8 s |
| Qwen3.6-35B-A3B | 5.7-6.8 tok/s | 2.0-2.9 s |

Prompt of 5310 tokens: 278 s. A token (about 278 ms): the experts about 140 ms (a layer 3.0-3.9 ms,
16-23 % of the experts chosen not in memory, the page cache holding 2.0-2.7 of their 17.1 GB;
Qwen3.6's 1.85 ms, 10 %, 4.3 GB), the Neural Engine about 118 ms (a Gated DeltaNet part 1.6-1.9 ms,
an attention part 5.7-6.5 ms reading its cache of 8192, 18.5 MB a call; the head 7 ms).

The host's guess of the next layer's experts runs the next router on this layer's `moe_x` as it is
(no norm before Qwen4's routers; `HostExperts` names them, the pack holds them): 59-65 % of the
experts run in its top 8 (Qwen3.6's 81 %). Bringing in its top 8 (as many as a token picks, the
default) reads so many wrong experts that they push out those in use: 3.2-3.5 tok/s; 2
(`experts_prefetch: 2` in models.yaml, `experts.Placement.Prefetch`) 4.4-5.4; none 4.5-5.3.

A tier of 2048 (`Prepare` keeps the tiers of models whose experts the host runs; its programs
without the indexer while the conversation fits): an attention part 1.9 ms a token, not 6.0, but
the Neural Engine holds 3.01 GiB, not 2.52, and on this M2 with other apps (4.6 GB in the
compressor) the experts' share of the page cache falls by as much: 4.2-5.3 tok/s. So the tier is
models.yaml's from 24 GB (`variants`), not measured there.

### Split at the attention, the indexer on the host

With Core AI the model runs split at its attention (`llm.Paged`): the part before an attention
layer outputs its queries, keys and values, the output gate, the injection's weights (`hc_inja_N`)
and the indexer's queries and raw keys (`idx_q_N`, `idx_k_N`); the host attends over its cache in
chunks (1024 to 8192), and the next part injects the attention's output into the streams. The
indexer is the host's (`llm.Indexed`, `qwen4.hostIndexer`, `decode.Session.indexMasks`): the raw
keys of every position, the groups' keys made as they complete (the mean through `k_layernorm`,
which the host's tables hold, `llm.HostTensors`), and past `DenseContext` each query's groups by
their scores (the program's rule for ties), narrowed into the layer's masks of the chunks. Within
the dense context it does nothing. Checked on the CPU interpreter with the test as the host
(`TestPagedSteps`): 3.5e-5 from the reference in steps of 3 and of 1 past the tiny model's dense
context; five deliberate breaks of the host indexer fail it.

M2 16 GB, the same 6 prompts × 150 tokens: 4.4-5.0 tok/s. A prompt of 5310 tokens 82 s (278 s with
the cache in the programs), then 4.3 tok/s with the indexer narrowing every attention layer; the
answer sound. The first load compiles in 4 min 35 s (22 min before); the Neural Engine holds
2.11 GiB.

The indexer's raw keys are a cache the session holds (`kv_idx_N_new`, 128 values a position):
the prompt store keeps them with the attention's keys and values, and the indexer makes its groups'
keys again from what `ImportRows` writes. A token whose attention the indexer narrows has its
chosen positions' keys and values gathered into one chunk of the shortest attention program that
holds them (4096 for the budget's 2048), one call a layer however long the sequence
(`attendGathered`; `BONSAIAI_DEV=idx.gather=0` reads the whole cache masked instead). The host's
choice is 2.6 ms a layer at 31K tokens (`BenchmarkChoose31K`).

Context 32768 (models.yaml), M2 16 GB, a document of 31413 tokens with a pass phrase at 10 %:
read in 617.7 s (51 tok/s); the phrase found every time, after a fresh read and after the prompt
store's restore. Generating after it: 2.6 tok/s right after the read (the read pushed the experts
out of the page cache), 4.2-4.7 tok/s from the prompt store with the gathered attention and 4.3
masked: at this length the experts set the speed, not the attention. The host's cache 0.70 GiB at
32K.

### Context 131072: the host's cache in a format of its own (Mac)

The context is 131072 (models.yaml). On the Mac the Gated DeltaNet's state is one input of the
session, without the slots every 256 tokens of the AMD export. What grows to 128K is the host's
cache, 22.5 KiB a position (the keys and values of the 10 attention layers 20 KiB, the indexer's
raw keys 2.5 KiB), 2.81 GiB in fp16. So the session holds it in a format of the host's
(`decode.Session.SetKVFormat`, `internal/llm/decode/kvstore.go`):

- **Formats** (models.yaml's `kv`, by the machine's memory): `f16`, `int8`, `int4`. The integer ones
  give each 32 values an fp16 scale (the largest magnitude / 127, / 7) and symmetric integers, a row
  (position × head) at a time, so a step writes its own rows alone. The indexer's raw keys are
  `int8` with `int4` too (the choice of groups kept). At 128K `int4` holds 0.87 GiB, `int8` 1.49 and
  `f16` 2.81 (the indexer's group keys 0.16 besides). 16 GB runs `int4`, 24 GB `int8`, 48 GB `f16`.
- **Attention** (`attendStore`): for each layer's call, the positions some query of the step sees
  (up to its own; those the indexer keeps where it narrows) are gathered, back in fp16, into the
  buffers of the shortest attention program that holds them, or of the longest in several calls,
  merged. The mask is each query's positions and its indexer's choice. Within the dense context
  (2051) every position; past it a step of one token reads the budget's 2048 alone, and a chunk of
  the prompt the union of its 32 rows' choices (the chunked cache read every chunk, masked).
- **Decoding**: NEON (`kvstore_arm64.s`): the integers to float32, times the scale, rounded to fp16
  once (bit for bit Go's `decodeI8Go` / `decodeI4Go`). A row of 256 values in 61 ns (int8) and
  56 ns (int4) on an M1: about 5 ms a token for 2048 positions × 10 layers × keys and values.
- **Prompt store and putting aside**: `ExportRows` gives fp16 (the store's files as before). `Save`
  (a conversation put aside for another) keeps the rows in the session's format (0.87 GiB at 128K in
  `int4`), and the chat engine keeps those it puts aside within a sixteenth of the memory
  (`putAside`).
- **The store's marks**: the recurrent states and the logits, about 31 MB each, held in memory until
  the reading is stored: every 512 tokens made about 8 GB at 128K. Now every 512 up to 8192, every
  4096 up to 32768 and every 16384 after (`nextMark`, 27 at 128K).
- Test (`TestKVFormatSessions`): with an attention program in Go, the chunks and `f16`, `int8` and
  `int4` give the reference over keys and values through the format to fp16's precision (a prompt
  in calls of 4 over several chunks, the indexer narrowing past 40, a layer of the last row alone,
  then a token at a time), and import, export and a `Save` come back. Taking the indexer's mask
  out, or gathering the wrong positions, fails it.

On the real weights (`TestKVFormatsOnQwen4`, `BONSAIAI_TEST_QWEN4_KV`): M1 16 GB, the experts in `2bit`, 8192
tokens of the design documents (7936 in calls of 32, the last 255 one at a time), the logits
against `f16`'s (2026-12-08):

| Format | Prompt | Generation | Perplexity | Same top token | KL mean / worst | Held at 8K |
|---|---|---|---|---|---|---|
| `f16` (host) | 35.8 tokens/s | 8.45 tokens/s | 11.42 | — | — | 180 MiB |
| chunks (before) | 30.5 | 8.00 | 11.40 | 245 / 255 | 0.019 / 0.30 | 180 MiB |
| `int8` | 32.8 | 8.16 | 11.14 | 236 / 255 | 0.021 / 0.41 | 96 MiB |
| `int4` | 33.7 | 8.25 | 11.56 | 230 / 255 | 0.042 / 0.68 | 56 MiB |

The same fp16 values in the chunks and on the host already differ by a KL of 0.019 (the order of
the sums, the recurrent states' fp16 drift). `int8` is within it, `int4` about twice it (perplexity
+1.2 %). 16 GB takes `int4` for the memory (`kv: int8` in models.yaml goes back). Held on the host,
prompts read faster too (the union of the choices alone).

A needle at 120K (M1 16 GB, `int4`, the daemon and `bonsaiai-chat` under `tools/memwatch`,
2026-12-08): a pass phrase at a tenth of 120,136 tokens of the repository's documents and code.
Read in 2338 s (51 tokens/s), the phrase answered (the 10 tokens after it at 2.7 tokens/s: the read
pushes the experts out of the page cache). The same text with another question read 5,468 tokens
alone from the prompt store's mark at 114,688 in 142 s, then 5.1 tokens/s at 120K, the phrase
right again. The process's footprint went from 5.7 to 9.3 GB over the read (the host's cache 0.85,
the store's marks 0.84, the indexer's group keys 0.15 GB and the Go heap's slack), 11.6 GB for a
moment while the store was written (12.6 with the Neural Engine), the free memory 28 % at least;
the prompt store 3.5 GB. Since, the indexer's choices reuse their arrays (40 MiB new a call).

### Derived checkpoint and chat format

`bonsaiai-dev mxfp4 -o DIR hf:Qwen/Qwen4-35B-A3B` (`qwen4.DeriveMXFP4`, also `llm.HostDerived`)
writes the n-gram table first (`ngram.safetensors`), then a file a layer with the experts in MXFP4
as Qwen3.6's, leaving out the vision encoder, the MTP layer, the indexer and the table's shards, and
the compatible tokenizer (`tokenizer-compat/tokenizer.json`) as `tokenizer.json`. Its reads go over
HTTP/1.1 connections of their own (`qwen4.NewHTTPSource`). The chat engine opens the table beside
config.json, or in the derived checkpoint of the release's (`derived/OWNER/NAME`), or beside the
experts' pack.

`chat.Qwen4` renders what `encoding_qwen4.py` (`Qwen4ChatEncoder`) does, checked against its output
(`testdata/qwen4_template.json`): a system turn "Reasoning effort is set to E." first, the tools
after it; every earlier answer with its thinking in a tight `<think>…</think>` (preserve_thinking,
the encoder's default, always: the request's flag cannot say "not given"); tool results as turns of
the role tool; the answer opened by `<think>`, or `<think></think>` for off. The effort is the
request's `reasoning_effort` (`chat.Options.Effort`: none and minimal are off, medium is high), off
when thinking is turned off unless low was asked, high by default.

### N-gram embedding on the host

A token's 16 rows (8 heads each for the bigram and the trigram) of a table of 160,003,584 rows of
128 (41 GB in bf16): the token and the one or two before it, each times a multiplier, XORed, modulo
a prime per head (`NGram.Rows`; the tokens before the last `<|endoftext|>` count as that token).
The multipliers and the primes are computed from the config and checked against the checkpoint's
buffers when the table is written and against the table's when it is opened.

- **Format** (`ngram.safetensors`, `qwen4.WriteNGramTable`): the rows in MXFP4 (`internal/mxfp4`'s
  encoding), a row 68 bytes (64 of 4 bit values, then 4 e8m0 scales), 10.88 GB. The rows begin the
  data on a 16 KB boundary. 4 bit from the start; not compared with bf16.
- **Reading** (`NGramTable.Embed`, `EmbedF16`): the file mapped, `MADV_RANDOM` so a fault reads only
  its page; a token reads 16 rows. Nothing is wired; the page cache keeps what the texts touch.
- **Writing** (`bonsaiai-dev ngram -o FILE hf:Qwen/Qwen4-35B-A3B`): the shards read in pieces of
  16384 rows (4 MB), 12 at once, each over an HTTP/1.1 connection of its own (over HTTP/2 the reads
  share one connection, about 3 MB/s from Hugging Face), encoded and written in place. `FILE.progress`
  records the pieces written: a run cut off goes on where it stopped. Measured (M2 16 GB, 2026-12-04):
  13.4 MB/s read (about 50 minutes for the 41 GB), 130-147 MB RSS.

### Experts in 2 and 3 bits by the machine's memory

The experts in MXFP4 are 17.15 GB, which a machine of 16 GB does not hold: about 19 % of the
experts a token picks were read from the disk. The host also runs them in `internal/lowbit`'s
formats, after llama.cpp's K quants, chosen by the machine's memory (`models.yaml`'s `experts`, the
plans in `model-recipes.yaml`'s `apple.experts`): `2bit` on 16 GB, `3bit` on 24 GB, MXFP4 from 32 GB.

- **Formats** (`internal/lowbit`): super blocks of 256 values with an fp16 `d`, sub blocks of 16
  with a 4 bit `k`, each value an odd level times `d·k` (q2k: ±1, ±3, 2.31 bits a value; q3k: ±1 …
  ±7, 3.31 bits). The bytes are laid out for NEON: two blocks of 32 share 16 bytes, so that a mask
  and three shifts give 16 codes in the order of the host's input vector (`at`), and Q3's high
  bits sit where a shift and `BIT` insert them. A dot product is a TBL for the levels, one for each
  block's `k`, `MUL`, two `SDOT`s and an `FMLA` by the block's scale: an expert's gate and up
  (1024 rows of 2048) in 69 µs (q2k) and 84 µs (q3k) on a core of an M2, against MXFP4's 49 µs. Four vectors at once (`Rows4`, a prompt's rows), the rows unpacked once: a prompt of 3199 tokens read in 44.5 s against 58 s a vector at a time (MXFP4: 47.5 s, with its hot experts on the Neural Engine).
- **Plans** (`experts.ParseLowbitPlan`): `2bit` after Unsloth's UD-IQ2_XXS split of the model (the
  down projection one step above the gate and up, the later layers higher), with the gate and up of
  layers 4-7 in q3k and of 28-31 in q2k (`0-3:q2k/q3k,4-7:q3k/q3k,8-23:q2k/q3k,24-27:q3k/q3k,
  28-31:q2k/q3k,32-39:q3k/q3k`), 11.77 GB; `3bit` every layer in q3k, 13.3 GB. Each group of 4
  layers' gate and up tried in the other format (`bonsaiai-dev lowbit -reuse`: the packs' matrices
  copied, a plan in a minute), the perplexity of 12 of the model's own answers against Unsloth's
  split's 2.70: raised to q3k, layers 0-3 2.66, 4-7 2.63, 8-11 2.66, 12-15 2.65, 16-19 2.63, 20-23
  2.64; lowered to q2k, 24-27 2.74, 28-31 2.72, 32-35 2.78, 36-39 2.80. The swap of 4-7 and 28-31:
  2.66, and the docs 11.36 against 11.49 (a second swap, 16-19 and 24-27, no better).
- **q2i** (`internal/lowbit/q2i.go`, after llama.cpp's IQ2_XS): a group of 8 values (in the
  vector's order) a pattern of 8 magnitudes (1, 3 or 5) of a table of 512, the ones this model's
  experts' rows most often round to (`internal/lowbit/gengrid`), its index (9 bits) and 7 signs
  (the 8th's makes the negatives even) 16 bits; a sub block of 16 a 4 bit `k`, a super block of 256
  an fp16 `d`: q2k's 74 bytes. On the gate and up of layers 5 and 20, the error weighted by the
  importance 14-19 % less than q2k's (1024 patterns, 2.44 bits: 30 % less; 256, 2.19 bits: as q2k).
  Its NEON kernel loads each group's pattern and signs by their index: an expert's gate and up
  127 µs (q2k 69), four vectors at once 183 µs (q2k 150). `2bit` with q2i for q2k: the perplexity
  of the model's own answers 2.61 (q2k 2.66), of the docs 11.08 (q2k 11.36, MXFP4 11.10). Encoding
  is slower (about 50 s a layer's gate and up, q2k 13 s). A pack names its formats (its metadata's
  plan), which tells q2i from q2k.
- **Neural Engine's weights** (tried, not adopted): the Gated DeltaNet's `in_proj_qkv` and
  `in_proj_z` in lut6 or lut4 (Unsloth's Q4_K for them), 0.18 and 0.36 GiB less: the programs
  of 8 tokens a call 10 % and 16 % slower on the Neural Engine (248.5 and 262.0 ms a call against
  225.9), the smaller tables' lookups costing more than the bytes save. The parts' time is about
  0.2 ms a call and the weights at 39 GB/s (GDN 46.5 MB 1.40 ms, the attention's 24.5 MB 0.90 ms
  and 16.9 MB 0.64 ms): 51 calls a token, one each side of the CPU's experts, cannot be merged.
- **Weights** (llama.cpp's imatrix): `experts.Stats` sums, per expert, the squares of each column
  of the inputs of its gate and up and of its down products as the model runs
  (`Placement.Stats`, `BONSAIAI_DEV=moe.stats=FILE`); a row's error is weighted by the means, with
  8 rows of the layer's mean added to each expert's. The texts are `experts.CalibTexts`, 17419
  tokens of this project's English and Japanese docs and Go code.
- **Making** (`chat.makeLowbit`, a builder): after the programs, the statistics measured with the
  model prepared with the MXFP4 pack (about 35 minutes on an M2 16 GB), then the release's bf16
  experts (`llm.HostLowbit`, `qwen4.ReleaseExperts`: the release's directory in the cache, else
  Hugging Face) encoded a layer at a time (`experts.WriteLowbitPack`, about 13 minutes). Both are
  entries of the sources (`experts-stats`, `experts-lowbit`): another machine takes the pack
  alone, without the MXFP4 pack. By hand: `bonsaiai-dev lowbit`.

- **Tried and not adopted** (M2 16 GB, 2026-12-05): each sub block's scale refined by least
  squares on its codes and `d` searched over a few (llama.cpp's make_qkx): the weighted error of
  layers 5, 20 and 35 0.2 % less, not worth the encoding's time. The importance measured over 12
  answers of the model to varied prompts (dialogue, code, arithmetic, translation, 4370 tokens) as
  well: the perplexity of 12 other answers and the docs 6.18 against 6.20 (MXFP4 5.62). The
  importance itself counts: without it the weighted error is 8 % (q2k) and 20 % (q3k) more. On the
  model's own answers 2bit is 10 % above MXFP4, on the docs 3.7 %: what is left is the formats',
  which a codebook (llama.cpp's i-quants, Unsloth's IQ2_XXS) or more bits would narrow.

Speed-ups since (M2 16 GB, `2bit`, 2026-12-06):
- **A prompt's experts in the background** (`chain`'s `tier.runMany`): a routed part's experts run
  on a goroutine of their own in batches of 4 steps (512 rows) while the Neural Engine goes on with
  the part for the next steps, and then with the next part for the steps whose experts are done,
  where the two took turns (the CPU at 2.8 cores of 8). A prompt of 3211 tokens read in 35.4 s
  against 44.0 (`BONSAIAI_DEV=moe.pipe=0` the old way), one of 31418 in 450.7 s against 603.7.
  Batches of 1, 2, 4 and 8 steps: 39.4, 37.7, 37.7 and 38.9 s (a prompt of 3211 tokens, twice):
  the stages' fill and drain are small, so stages overlapped across (`decode/wave.go`) would add
  a few % at most. Experts wired or not while generating: 8.1-8.3 tokens/s either way (the
  placement's moves of about 1 GB cost nothing seen).
- **The host's indexer** (`hostindexer.go`): the groups' scores by NEON (4 heads of 128 in one pass
  over a group's key, `score_arm64.s`) and the budget's threshold by a selection, not a sort:
  `Choose` at 31K 2.48 → 0.22 ms a layer. Generating after 31418 tokens: 8.4 tokens/s against
  5.1, as after a short prompt. `Choose` is called a query a goroutine at once: its arrays are a
  call's own (a `sync.Pool`).

- **Tried, not adopted** (M2 16 GB, `2bit`, 2026-12-06):
  - *Checking a draft a call (q2), toward the MTP layer's drafts*: the programs of 2 tokens a call
    for the drafts of the prompt (lookup), at first 6.0-8.3 tokens/s against q1's 7.7-9.3: each call
    ran its experts on 2 rows and a draft refused ran the call again. Then a call without a draft
    runs its experts on its row (chain's `stepRows` counts `step_valid`), and the program of 2 tokens
    outputs the Gated DeltaNet's rows and its windows with the step's rows (`state-rows`), from which
    the host brings the state to the rows it keeps (`ReplayState`, as Qwen3.5's): code that copies
    the prompt 9.1 tokens/s against 8.3, prose 7.8 against 8.7 (twice in turn). No better on the
    whole, so Qwen4's recipe gives no `routed_draft`; the means stay for the MTP layer's drafts
    ("The MTP layer's drafts" below).
  - *The experts of small weight skipped* (`BONSAIAI_DEV=moe.min-ratio=R`: those under R of the
    top's weight, the others' weights scaled to the same sum), `2bit`: the perplexity of the model's
    answers and the docs 2.51 and 11.02 (none skipped), 2.52 and 11.09 (R 0.1), 2.60 and 11.37
    (0.2), 2.87 and 11.92 (0.3); generating 9.15, 8.98, 9.17 and 9.45 tokens/s. A layer's experts
    run over the cores, and those skipped are the less used: the time hardly falls.
  - *A prompt's hot experts on the Neural Engine with the experts in 2 and 3 bits* (the MXFP4
    pack's `tryRunPrefillNPU`, each row of a lowbit matrix made int8 with a scale of the row): a
    prompt of 3210 tokens read in 186 s against 36 on the CPU. Making a hot expert's whole
    matrices int8 costs more than its rows on the CPU (`Rows4`), and with the experts in the
    background the Neural Engine is the busier side already.

**The MTP layer's drafts (Mac, Core AI)** (M1 16 GB, `2bit`, 2026-12-10; the recipe's default:
`routed_draft: 2` in `apple.convert`, version 14. `BONSAIAI_DEV=routed.draft=1` makes the programs
of a token a call, for comparing):

- How: the model's generating program takes 2 tokens a call (`routed_draft` 2, `state-rows`) and
  the MTP layer (`mtp.*`, the AMD section's formulas) drafts one token every call. A call of the
  model reads the next token and the draft, and goes two tokens on when the draft is kept.
  - The model: with `hidden-out` its last part also outputs `h`, the 4 streams before the mixer
    (1, rows, 8192) (`internal/llm/qwen4/build.go`). Its export is
    `qwen4moe-lut8-h-…-sr-q2-last-q32-last.coreai`.
  - The MTP layer (`internal/llm/qwen4/mtp.go`, `-arch qwen4moe-mtp`): a Qwen4 model of one layer,
    by the same builder. Two parts (up to the router; from the experts to the mixer), the host
    running the layer's own 256 experts in MXFP4 between them. Its attention is the dense one
    inside its program, over a cache of 1024 rows from where the drafts start (`routedMTPCache`;
    full, it starts anew from the last 64 rows). 1.8e-7 from the float64 reference
    (`TestMTPAgainstFP64`; with the cache `TestMTPCachedSteps`).
  - The weights: the derived checkpoint has no MTP (as before). Only when the MTP program is
    converted, `model-mtp.safetensors` is made in the derived folder (`qwen4.DeriveMTP`: `mtp.*`,
    the experts in MXFP4, the shared `lm_head.weight`; 2.7 GB read from Hugging Face, 1.55 GB
    written, 82 s). The model's own exports do not change (rebuilt, their programs are the same
    bytes).
  - The export `qwen4moe-mtp-lut8-dv2-ds1-c1024-q2-last.coreai` runs from its own files: two parts
    (0.05 GiB), the experts' pack `experts.safetensors` (0.43 GB, `llm.PackExperts`), and in place
    of the output layer the index `draftscan.bin` (0.15 GB) with `draft-vocab.json`.
  - The output layer: the MTP program ends at its mixer's output (2048), and the CPU reads every
    row of `lm_head` of the draft vocabulary (dv2, 74272 rows) as int8 dot products (`DraftScan`,
    `writeDraftScan`; the output layer is not tied to the embeddings, so the index is in the export).
  - The model's output layer a row at a time (`decode.Program.RunTail`, `speculateTail`): the
    program of 2 tokens gives the logits of the one row `last` picks, and its last part runs again
    for the second row only when the draft was kept.
- Measured on the way (a Japanese explanation, 80 tokens, temperature 0; the default q1 gives
  8.9-9.2 tokens/s at 109 ms a step):
  - The MTP layer's output layer (74272 rows, lut6r) on the Neural Engine: with the model's 51
    parts an M1 reloaded at every call (1070 ms a step, 1.5 tokens/s; the cliff of `chips.M1`).
  - The same programs on the CPU (`BONSAIAI_DEV=mtp.units=cpu`: one Core AI program on the CPU
    alone): 26.6 ms a draft, 9.3 tokens/s (33 of 45 drafts kept).
  - Without the output layer, the index on the CPU: the layer's two parts stay on the Neural
    Engine with no cliff, 8.7 ms a draft. Reading a sixth of the index's clusters kept 30 of 48
    drafts, half 32 of 47, all 35 of 44 (7.6 to 8.7 ms a draft): all are read.
  - The two rows' output layer at once: the last stage took 29.5 ms (q1's 8.1). A row at a time
    8.9 ms, and 8 more when the draft is kept; the step of 2 tokens 162 to 144 ms.
- Measured (`bonsaiai-chat --no-think -n 200`, in turn with the default; kept drafts over the
  drafts of the 200 tokens):

  | prompt | default (q1) | MTP drafts | kept |
  |---|---|---|---|
  | a Japanese explanation, temperature 0 | 8.8 | **9.8-10.3** (+11-17 %) | 76 / 123 |
  | Go code, temperature 0 | 8.6 | **10.7** (+24 %) | 93 / 105 |
  | an English explanation, temperature 0 | 8.8 | **9.9** (+13 %) | 76 / 122 |
  | a Japanese explanation, default temperature | 8.8 | 9.5-10.1 | 62-75 / 123-127 |
  | Go code, default temperature | 8.6 | 10.6-10.9 | 95-96 / 102-104 |
  | an English explanation, default temperature | 8.7 | 9.0-9.9 | 56-78 / 104-124 |

  Memory (`tools/memwatch`, two answers of 200 tokens): the footprint 0.41 to 0.71 GiB (the index's
  0.15 GB and more), the experts wired 3.64 to 4.04 GiB (the MTP layer's experts, 0.43 GB), the
  Neural Engine 2.58 to 2.48 GiB, together at most 6.54 to 7.14 GiB; the least free memory 34 to 30 %.
- Checked before it became the default (2026-12-10):
  - The logits: the same text read a token a call and two a call (every third call refusing its
    draft), compared (`TestDraftCheckOnQwen4`, the last 256 of 1024 tokens of the docs): the same
    top token 100 of 103 (a call's first row), 97 of 102 (the row of a kept draft), 48 of 50 (after
    a refused one), KL mean 0.015 / 0.012 / 0.019, perplexity 8.51 (a token a call 8.61). As far
    apart as two layouts of the host's caches were (KL 0.019).
  - By use (default to drafts, tokens/s): an answer of 1400 tokens 9.1 to 9.7 (426 of 879 drafts
    kept; it goes on past the MTP cache's 1024 rows), with thinking 8.7 to 11.4 (74 of 80), after
    a prompt of 5035 tokens 8.0 to 8.4 (read in 64.5 to 67.3 s), the same prompt resumed from the
    prompt store 7.6 to 8.8.
  - From the pinned exports alone: an empty cache took the model's and the MTP layer's exports
    from the NAS and, reading no recipe, gave Japanese 10.0 and Go code 10.5 tokens/s; the same
    with Hugging Face as the only source (`bonsaiai/Qwen4-35B-A3B`, ready in 2 min 48 s).
  - The three exports made again by the code after main was merged in (#542, #565), compared:
    only the Core AI programs' `metadata.json` differ (when they were written); the programs,
    the manifests, the tables, the experts' pack and the index are the same. The pins and the
    commit on Hugging Face are those made again (the NAS's packs a frame a file).
  - The form of 24 GB (the tier of 2048, `3bit`): run on this M1 16 GB from the pinned exports
    (`TestDraftFormOnQwen4`: 300 tokens after a prompt of 1900, moving from the tier of 2048 to the
    long one on the way): 115 of 184 drafts kept, the text a continuation of the docs. Its speed is
    not measured (the `3bit` pack and the programs with the tier do not fit 16 GB).
- Open: measuring on an M2 and later, a run of the form of 48 GB (the MXFP4 experts).

Power and CPU (M2 16 GB, `2bit`; `powermetrics` every 0.5 s, the engine's CPU by `ps` every second,
memwatch; 2026-12-06): idle 0.71 W; reading a prompt of 3194 tokens (46.6 s) the CPU 10.93 W, the
Neural Engine 1.00 W, the engine 279 % of a core (the experts' rows on the CPU, the clusters 76 % (E)
and 86 % (P) active), 164 mJ a prompt token over idle; generating (8.4-8.7 tokens/s) the CPU 4.59 W,
the Neural Engine 2.03 W, the engine 164 %, 696 mJ a token over idle. The GPU 0 W throughout. The
memory at most 7.95 GB: the footprint 1.77 GB, the experts wired 3.91 GB, the Neural Engine 2.64 GB.

The plan of now raises the gate and up of layers 16-23 to q3k as well (`0-3:q2i/q3k,4-7:q3k/q3k,
8-15:q2i/q3k,16-27:q3k/q3k,28-31:q2i/q3k,32-39:q3k/q3k`, 12.31 GB): the model's own answers 2.53 and
the docs 11.00 (16-19 alone, 12.04 GB: 2.57 and 11.02), generating at 9.9-10.3 tokens/s as the plan
of 11.77 GB did (10.0-10.4, in turn on an M2 16 GB). A needle at 10 % of 31422 tokens found with the
experts in 2bit (the prompt read in 603.7 s, 5.1 tokens/s after it).

With q2i and the bits moved (11.77 GB), against MXFP4 in turn on the same M2 16 GB: 7.7-10.0
tokens/s against 7.1-8.2 (6 prompts × 150 tokens). MXFP4's 5.2-5.9 below was with 8 experts brought
in ahead (`ai/text/engine` did not pass `experts_prefetch` then), and q2k's numbers likewise.

Measured (M2 16 GB, the Neural Engine's programs in lut8 for all):

| experts | size | perplexity (6035 tokens of other text) | generation (6 prompts × 150 tokens) |
|---|---|---|---|
| MXFP4 | 17.15 GB | 11.10 | 5.2-5.9 tokens/s |
| 2bit | 11.77 GB | 11.51 | 7.4-8.3 tokens/s (the first kernel) |
| q2k/q3k in every layer | 10.70 GB | 11.88 | 9.1-10.0 tokens/s |

### AMD (IRON, `tools/amd/iron_qwen4.py`)

Built on Qwen3.6's export (`iron_qwen35:Qwen35Moe`, [moe.md](moe.md)): two commands a layer in the
decode step (A: the mixer and the routing, B: the experts), prompt chunks of 256 tokens routed on
the host. The experts in q4, the mixers, the gated residual and the n-gram projections in q8, the
places (`--expert-places`) as Qwen3.6's. The context is `--max-seq-len`'s: past 2051 tokens the
sparse attention's indexer chooses the keys, on the host (below).

- **Sparse attention** (`IndexedAttention`, the 10 full attention layers; the host step `qsa`,
  `internal/llm/iron/qsa.go`): the device projects q, k and v as Qwen3.6's gated attention does
  (q normed and turned) and the indexer's queries and key (`index_qk_proj` as two q8
  projections), a call's rows into the states `qsa_q`, `qsa_k`, `qsa_v`, `qsa_iq`, `qsa_ik`. These
  layers have neither a KV cache nor an MHA on the device. Between two commands the host:
  - keeps each layer's keys, values and indexer keys by position (`qsakv.go`, pages of 1024
    positions in memory the system may page, not pinned) as `KVFormat` says: bf16, int8 (a scale a
    head) or int4 (a scale every 32 values), read back rounded to bf16. The chat engine picks it by
    the machine's memory (`KVFormatFor`: bf16 from 48 GB, int8 from 24, int4 below);
    `BONSAIAI_DEV=iron.kv=bf16|int8|int4` overrides it. ExportRows / ImportRows carry them as bf16
    after the device caches' rows (the prompt store's format is unchanged);
  - keeps each layer's groups' keys (4 positions' indexer keys averaged, rounded to bf16, normed,
    turned to the group's first position), computing those a call completes; a call from `start`
    (or ImportRows from its first row) forgets those reaching it;
  - for a row at position p past 2050, scores the complete groups (ReLU of each indexer head's
    q·k, summed, / √128; the queries normed and turned at p), keeps the best 512 (ties to the
    lower group: transformers' `topk` leaves them unspecified) and the unfinished group up to p;
    up to 2050 every position up to p;
  - attends each row over its positions (`sgemm` on blocks of up to 16 rows whose positions
    together are at most 8192, a KV head at a time, in f32 from the bf16 cache) and writes the
    heads' output into `qsa_o`, which the gate and o_proj read.
  - The MTP layer keeps the device's dense attention (its drafts are checked).
- Checked: `tools/ref/ref_qwen4.py`'s attention takes the selection's mask (`qsa_mask`); against
  transformers' `Qwen4MoeTextAttention` (a tiny random layer, eager) it is the same to 3e-7 when
  dense, and past the budget differs only in rows where groups tie at a score of exactly 0.
  `TestQSAAgainstReference` checks the Go step against a float64 reference (chunks, steps, a
  check of 3 rows, a rewind). A 4-layer synthetic checkpoint with `indexer_budget` 16 (sparse
  from position 19; `ref_qwen4.py synth --indexer-budget 16`), `--max-seq-len 512`: a prompt of
  300 tokens and 3 steps at cosine 0.99985-0.99994 against the reference (the same top token;
  the dense reference is at 0.9987 of the sparse one), a prompt run by decode steps 0.99995, the
  check of drafts (`ironlm -verify`) 0.99993-0.99996 of the decode steps (2026-12-08). With the
  rows on the host: bf16 the same; int8 0.99985-0.99992 (the check of drafts 0.99886-0.99996: one
  row's choice of groups tipped by the rounding, random weights' near ties); int4 0.99906-0.99990,
  the last step's top token another (the reference's margin 7.88 against 7.75). Real weights'
  KL over a long text is still to measure.
- Host time a full attention layer (`BenchmarkQSA`, Ryzen AI 9 365, random data, int8 rows): a
  256-row chunk 27 ms within 2048, 156 ms at 32K, 306 ms at 128K; a decode step 3.7 ms at 32K, 5.8
  ms at 128K. Ten layers at 128K: +3.1 s a chunk, +58 ms a token. The keys and values a call reads
  are decoded to f32 once (their union, up to 32K positions, `qsaMaxUnion`), past it a block of
  rows at a time (random data's rows choose apart; a real text's overlap more).
- **State ring** (`--state-ring K`, `iron_qwen4.RING`; `internal/llm/iron/ring.go`): the recurrent
  states (each Gated DeltaNet's, its prompt convolution's, the n-gram convolution's) take K + 1
  slots, not one per 256 positions (66 MiB each over the 30 layers: 33 GB at 128K): slot 0 the
  zeros, chunk k's in slot (k - 1) % K + 1. The host gives each call the slot it reads and the one
  it writes (the values `ckpt_read`, `ckpt_write`, which `ring_call` turns into the start and
  position `iron_qwen35`'s slot formulas take: that file and `iron_export_lm.py` unchanged, so the
  other models' exports keep their keys) and keeps the position each slot's state follows: a call
  or `StateAt` from a position whose state the ring dropped is refused. The chat engine goes back
  past the ring to its marks (up to 8 in memory: turns, prompt ends, learned points of
  divergence) or to the prompt store. Checked (`ironlm -ring`, the 4-layer checkpoint, a ring of
  3 and 4 under a prompt of 1200 tokens): read again from the last boundary the same logits, the
  first boundary refused, a mark at the end put back after 512 steps the same step.
- The MTP layer's cache is `MTP_CACHE` (4096) rows: its positions are its own from where it began
  drafting (`chat.ironSession.mtpDraft` begins them again past `Model.MTPCache`), not the
  sequence's, and ExportRows leaves it out.
- Marks: `Model.StateBF16` (the chat engine's under 48 GB) gives the float32 states in bf16 (half
  of 66 MiB; the folded Gated DeltaNet's convolution rows, bf16 pairs inside its float32 buffer,
  kept as they are: `conv_pairs`), back at cosine 0.99995 (int8 rows; 0.998 with int4). The prompt
  store takes a mark every `marksEvery` tokens: 512, or further apart where a mark is more than
  half the rows' bytes of 512 positions (Qwen4: 3072 in bf16).
- An export of `--max-seq-len 131072 --state-ring 4` of the 4-layer checkpoint: its banks 4.12 GiB,
  against 4.08 at 512 (the RoPE tables): nothing on the device grows with the context.
- **Real weights** (2026-12-08, the 16 GB variant's arguments with `--max-seq-len 131072
  --state-ring 4`, from the release in the cache): exported in 30.6 min, 46 GB at most; banks 6.06
  GiB against 6.30 GiB of the 2048 export of the same places (its states 454 against 716 MiB).
  Short questions answer as before (「日本の首都は東京です。」, the Go function reversing by runes),
  5.4 tokens/s.
  - At a depth of 32K (`ironlm -forced`, a 32,768-token prompt of the repository's Japanese
    design notes and Go code, then 128 tokens fed), against the keys and values in bf16: int8 KL
    0.030 (median 0.013, p95 0.149), top-1 92.2 %; int4 KL 0.044 (0.026, 0.136), 90.6 %. Two bf16
    runs are the same to the bit (KL 0), so this is the rounding's. Perplexity over the 128 tokens
    8.96 / 9.18 / 8.62.
  - A passphrase a tenth of the way into 32K, 64K and 128K tokens of Japanese notes, asked at the
    end (int4): answered every time (「みかん色のペンギン 7413」).
  - Prompt: 51 tokens/s at 32K, 49 at 64K, 46 at 128K (128K in 47 min); decode 200-216 ms a step at
    32K (about 180 within 2048), 4.4 tokens/s at 128K. Host RSS 13.5 / 15.0 / 17.7 GB at 32K / 64K
    / 128K, the mapped experts.bin and n-gram table counted.
- Memory at 128K (the real model, estimated): pinned, the states' 4 + 1 slots and 2 spare (about
  0.46 GB, under the 0.73 GB of today's 2048 export's 11) and the MTP cache (8 MB); on the host
  (pageable), 23 KB a position in bf16, 11.6 KB in int8, 6.6 KB in int4 (3.0 / 1.5 / 0.85 GB), the
  groups' keys (0.17 GB), up to 128 MB of a call's f32 keys and values, the marks (33 MiB each in
  bf16).

- **Streams** (a row of 4 × 2048): IRON has no operator that mixes the streams nor one that
  multiplies a row by a value of its own, so `tools/amd/iron_hc.py` (`kernels/hc.cc`) adds four:
  - `HcNorm`: each stream's RMS norm times (1 + w), a core a stream (IRON's weighted RMSNorm
    takes rows of at most 4096).
  - `HcMix`: Σ sigmoid(u_k)·hn_k / 4, over 8 columns, each core 256 channels of every stream.
  - `HcScale`: a row into the 4 streams by each stream's weight: 2·sigmoid(g_k) (the injection) or
    g_k itself (the n-gram gate).
  - `PleGate`: the n-gram embedding's gate of each stream, on one core (the dot product is the
    whole row).
  - The 1/4 (silu(down/4), inject/4) is in the projections' rows, and the injection's 4 rows ride
    after the down projection's, padded to 64 (one projection of 256 + 64 rows, 5 q8 column
    blocks). The first streams are the embeddings through HcScale(x, 0) (2·sigmoid(0) = 1).
  - The experts add nothing: the residual the decode step's `MoEExperts` adds at its down exit and
    the one of a prompt chunk's host combine are buffers of zeros. The experts' output is injected
    in the next command, as the mixer's is.
- **N-gram**: the host reads the rows of a call's tokens from the table (`ngram.safetensors`, the
  same MXFP4 table as Apple's, mapped) into the device buffer `bonsaiai_ngram_rows` (256 × 2048
  bf16, `internal/llm/iron/contextrows.go`). The rows come from the tokens recorded by position, so
  rewinding and checking drafts work as they are; after a prompt restored from the store
  (`ImportRows`) the chat engine's tokens fed (`Model.History`) give them. The table is looked for
  in the export's directory, then the cache's `derived/*/*`, and checked against the config when
  opened (`chat.OpenIronContextRows`). It is not in the export (10.9 GB, shared by the three
  variants of places).
  - The convolution (4 taps, 3 rows apart) is IRON's `CausalConv1d` of 10 taps (zeros between),
    its state a slot per prompt-chunk boundary as the other recurrent states.
- **Gated DeltaNet**: the gated norm takes sigmoid(z) (Qwen3.5's silu(z)). The decode step's
  operator (`gdn.cc`'s `gdn_norm`) takes silu only, and its cores have 48 bytes of program memory to
  spare (a sigmoid of its own overflowed them by 0.5 to 1 KB). So the operators are given, in place
  of z, w with silu(w) = sigmoid(z) (`iron_hc.sigmoid_as_silu`, `kernels/sigmoid_silu.cc`: s =
  sigmoid(z), the root of w σ(w) = s by 3 Newton steps from 2s (more gain nothing once w is rounded); w rounded once to bf16, so silu(w)
  is s to bf16's precision). `gdn.cc` and `iron_gdn.py` are unchanged (Qwen3.5's and Qwen3.6's
  export keys too). A prompt chunk's norm takes the float32 silu (`iron_silu`).
- Tokenizer: the release's tokenizer.json is tiktoken's; `tokenizer-compat/tokenizer.json` is
  copied into the export (`chat.checkpointFiles` fetches it).

Checks: a checkpoint of the real shapes cut to 4 layers with random weights
(`tools/ref/ref_qwen4.py synth`, a small n-gram table) against the same script's numpy float32
reference (`ref_qwen4.py check`: build_test.go's float64 reference's formulas, the n-gram rows from
the MXFP4 table), through `ironlm`.

- Results (Ryzen AI 9 365, 2026-12-04): a prompt chunk of 24 tokens and 3 greedy steps, each at
  cosine 0.9972-0.9974 (random weights magnify the rounding; the one top token that differs is a
  near tie, 8.72 against 8.61). The prompt run a token at a time by decode steps: 0.9973-0.9974. A
  reference that drops the n-gram's context is at 0.74, so the host's hashing and the device's
  n-gram block are checked too. `iron_hc`'s operators match numpy at 1 and 256 rows (`iron_hc.py
  check`, within one bf16 ulp).
- Decode time (4 layers): a layer's A 3.2-3.7 ms (6.5 ms at layer 1, with the n-gram block), B 0.8
  ms. About 180 ms a token over 40 layers (about 5.5 tokens/s with every expert), against Qwen3.6's
  112 ms: the gated residual adds about 12 operators to A a layer.
- Real weights (the export of 32 places, 2026-12-04): exported in 29.7 min at 31 GB of RSS at
  most, 81 decode commands. Asked the capital of Japan it answers 「日本の首都は東京です。」; asked for a
  Go function reversing a string by runes, correct code and explanation over 200 tokens (`ironlm
  -format qwen4moe -prompt`). Decode 4.5-4.6 tokens/s (32 places, experts copied in from
  experts.bin), a 34-token prompt in 3.5 s, 12 W while generating.
  - Against the float32 reference (`ref_qwen4.py check`) the cosine is 0.96-0.98, under `ironlm`'s
    0.99. Rounding the reference's streams to bf16 alone puts it at 0.974-0.979 of itself and makes
    its first token the NPU's (as does a reference on the export's q4 / q8 weights, `--quant`): this
    model's streams held in bf16 drift that much (the release is bf16 too). Qwen3.6 was at
    0.989-0.995.
- **Fused decode** (`HcInjectNorm`, `kernels/hc.cc`'s `hc_inject_norm`): the injection (HcScale),
  the add and the next norm (HcNorm) are one operator, a core a stream: the
  mixer's injection with the MLP's norm, the MLP's with the next layer's norm (not before the n-gram
  layer) or the final mixer's, the first streams with layer 0's norm. 4 operators fewer a layer; a
  prompt chunk keeps them apart. The same layers' A commands: 3.74 / 6.48 / 3.67 / 3.23 → 3.44 /
  6.25 / 3.24 / 2.77 ms (about 9 %).
- **`HcUpMix`** (`kernels/hc.cc`'s `hc_upmix_*`): the mixing gate's silu, up projection (q8) and HcMix
  as one operator. The up projection's rows are permuted (`iron_hc.up_order`) so that column c's
  1024 outputs are the 4 streams' 256 channels it mixes; the core runs `q8_mv.cc`'s calls a column
  block at a time and adds σ(u)·hn in float as they come (`iron_q4` unchanged). A prompt chunk's
  HcMix reads the permuted u (`permuted`). The same 4-layer checkpoint's A commands: 3.47 / 6.10 /
  3.35 / 3.00 → 3.21 / 5.84 / 3.03 / 2.56 ms (about 0.3 ms a layer). The export of every expert:
  decode 161-164 → 150-153 ms (6.2 → 6.6 tokens/s), the same logits.
- The n-gram embedding's key and value projections as one (they read the same rows; a decode step
  cuts one GEMV).
- Measured: an operator's cost is not its count alone. Five copies of one operator in one design add
  per copy: HcNorm 10 µs, SiLUF32 (256) 8 µs, HcMix 25 µs, the q8 GEMV (down 320 × 8192) 75 µs, (up
  8192 × 256) 48 µs, SigmoidAsSilu (4096) 88 µs. The configuration of switching to another operator
  is not in these.
- A prompt chunk's n-gram rows are computed by 8 goroutines (`contextReaders`): a token's 16 random
  reads of the table were page faults in turn where the page cache did not hold them. A 256-token
  chunk: 4.37-4.40 → 4.09-4.12 s with the table out of the page cache, 4.01-4.06 s with it in
  (the same).
- The export of every expert (fused): 30.4 min, 55 GB of RSS at most, about 56 GB of free disk with
  the banks' temporary files (32 GB ran short at the end). Decode 160 ms (6.2 tokens/s), a 16-token
  prompt in 2.2 s. The same cosines against the float32 reference as unfused (the prompt's 0.96254,
  the decode steps' top tokens). `bonsaiai-chat chat -m DIR` reasons, then answers
  「日本で一番高い山は、標高約3776メートルの富士山です。」 (5.9 tokens/s).
  - Pitfall: `bonsaiai-chat` asks the `bonsaiaid` that runs. An old daemon built from main
    (`~/go/bin/bonsaiaid serve`) does not know Qwen4 and refuses with "needs Like, or Kind and From";
    one of this branch (another socket, `BONSAIAI_DAEMON_SOCKET`) runs it.
- **Prompt chunks** (256 tokens, every expert): 4.04-4.10 → 3.53-3.54 s, 16 tokens 2.18 → 1.94 s,
  the same logits. Measured on the 4-layer checkpoint exported a command an operator
  (`--command-per-step`), Qwen4's heavy operators were HcMix (5.04 ms at 256 rows, two a layer),
  HcNorm (1.22 ms) and SigmoidAsSilu (2.5 ms).
  - HcMix: 4 rows a DMA object, split at the memory tile a row a core, 2 cores a column
    (`MIX_CORES`): 5.04 → 2.88 ms. With 4 the memory tiles lack DMA channels for its two inputs'
    splits.
  - HcNorm: the same, 4 cores a stream (`NORM_CORES`, the weight one object to the 4): 1.22 → 0.50 ms.
  - SigmoidAsSilu: 6 → 3 Newton steps (from 3 on the error is w's bf16 rounding).
  - What is left is mostly the experts (MoEGroupGateUp / Down, `iron_moep` shared with Qwen3.6) and
    the q8 projections' QDequant + GEMM: of the real chunk's 3.74 s, the layers' expert commands are
    about 1.3 s.
  - Not adopted: a prompt HcInjectNorm (a core would take 3 inputs; it has 2 input channels).
- **The real 40-layer chunk, a command an operator** (`--command-per-step`, the NPU's 3.52 s):
  MoEGroupGateUp 27.0 %, MoEGroupDown 13.8 %, ProjectionGEMM 11.3 %, SigmoidAsSilu 10.8 %,
  GatedDeltaRule 9.4 %, HcMix 6.1 %, QDequant 5.4 %.
  - SigmoidAsSilu took 12.7 ms each in the real model (2.5 ms in the 4-layer one): IRON's SiLU
    operator chose a poor layout. The same kernel on a fixed layout of 8 columns × 4 cores
    (`GateSilu`, 3.39 ms at 256 × 4096): the chunk 3.38-3.45 → 3.10 s.
  - The host steps (route, combine): a fresh 16 MB buffer a layer, its pages faulted in at 1.7 ms
    a layer. Reused buffers and AVX2: 171 → about 120 ms a chunk (Go shared with Qwen3.6 and others).
  - The experts (MoEGroupGateUp / Down): without the gate-up's arithmetic 29.3 → 24.2 ms (256
    experts × 256 tokens), so a rewrite on the matrix instructions saves under a fifth; the DMA runs
    at about 18 GB/s, under the bandwidth. Four rows an expansion: 29.3 → 31.2 ms (slower, not
    adopted). What is left looks like a row an object's synchronization, not confirmed.
  - The experts' gate-up on objects of 8 rows (`iron_moep.group_operators(sb=8)`, moe_rows.cc's
    `moe_gu_tile` on `aie::mmul<4, 8, 8>`; the host's x stream by `rowsPassTiles`, each expert's rows
    padded to 8, the stream's fixed rest read past by the cores, its count in the counts' word 257):
    gate-up + down 29.9 → 23.9 ms (256 experts × 256 tokens; 4 rows 26.6 ms, 16 do not fit a core's
    memory); the chunk 3.10 → 2.88-2.90 s, 895 tokens 11.5 s (78 tokens/s). The host step's `sb`
    names the layout; exports without it keep the row-at-a-time one.
  - The experts expanded once an expert (2026-12-09, against AMD's FastFlowLM v1.0.15 Qwen4, whose
    experts of a 2048-token chunk take 11.6 ms gate-up + 10.7 ms down on Strix Halo, about our time
    for 256 tokens): measured, most of the time grew with the rows (256 / 512 / 1024 tokens 22.4 /
    39.2 / 72.0 ms, about 8 µs a row). Without the arithmetic, 1024 tokens' gate-up 38 → 19.5 ms and
    down 38 → 10.2 ms (the down's `moe_dn2` expanded q4 again every two rows, on vector MACs). A shim
    DMA channel tops out at about 3.4 GB/s (the gate-up's x sent twice, for the gate and the up; the
    down's a four times, a column block each; all at that rate).
    - Gate-up: a core expands its 16 out-features × 256 in-features to bf16 once an expert and
      k-block (`moe_gu_deq`, 8 KB); an 8-row tile only multiplies (`moe_gu_mm`). Before, every tile
      expanded them again.
    - Down: a core expands its 16 out-features × 512 of an expert's column block once
      (`moe_dn_deq`, 16 KB) and runs the rows four at a time on the matrix unit (`moe_dn_rows`, the
      rest one at a time through the same function). Exports with `sb` only.
    - The operators (`iron_moep.py check --experts 256 --sb 8`): 256 / 512 / 1024 tokens 22.4 →
      17.3, 39.2 → 21.1, 72.0 → 34.5 ms; q2k in 48 places 23.7 → 9.8 ms, q3k in 192 places 28.6 →
      17.5 ms. The cosine to the reference the same or higher (the down alone 0.999971 → 0.999997:
      weights rounded to bf16 once, sums in float32).
    - Exports of the real-shaped 4-layer synthetic checkpoint (`~/.cache/qsawork/ckpt`'s shape, 3
      GDN + 1 attention), 256-token chunks: every expert 855 → 930 tokens/s (the MoE command 25.5 →
      19.5 ms a layer), q2k in 48 places 493 → 528 (MoE 81.7 → 73.0 ms), q3k in 192 places 650 → 710
      (49.5 → 42.0 ms). Agreement with the float32 reference (`ref_qwen4.py check --quant`, 300
      tokens) unchanged (prompt cosine 0.99985 / 0.99980, every top token the same). The real 16 GB
      export (old) spends 11.4 s of 19.4 s on the MoE for 1024 tokens (3.0 s of copies), so under a
      tenth is expected at 40 layers (not yet re-exported from the real weights).
  - Not adopted, or not yet:
    - 1024-token chunks: every expert, 4 layers 1395 tokens/s (the old code's 1024 1170, 256 855),
      the MoE command 75 → 37.5 ms a layer. But IRON's streams have fixed lengths, so a short prompt
      runs the whole chunk: 2-8 tokens 0.19 → 0.38 s (4 layers), which delays every chat turn's
      answer, so 256 stays. A version of large chunks for long prompts alone would pay (two
      versions, with the state ring and the marks kept in step).
    - With places a pass streams x and a at the chunk's fixed row count (48 places: 5.5 passes a
      chunk, about a fifth of the rows real), which is where it stops. DMA lengths set per call
      would help.
    - The gate-up's x once: weights alternating gate and up by k-block would do, but a shim BD has 4
      dimensions (a 5120-byte block in 2048-byte pieces takes 5); reordered in the mem tile, a core
      would hold both expansions, about 68 KB, past its 64 KB.
    - The GDN layers' prompt command A (41.8 ms for 256 rows, 129 ms for 1024) is the next largest.
      FastFlowLM runs the delta rule on the host (`qwen4_moe_forward.cpp`).
- **A decode step waits only where it must** (2026-12-09, `runCommands` in
  `internal/llm/iron/model.go`): a decode version with a host step (`qsa`) or routed places waited
  for each of its 81 commands in turn (`syncEach`), and every 128K export shipped has `qsa`. Now it
  waits only before a host step or a routing reads the commands before's output; the others queue
  on the same hardware context (the old way: `BONSAIAI_DEV=iron.sync`). The real 16 GB export (48
  places): decode 187 → 177 ms (5.3 → 5.6 tokens/s), the 1024-token prompt's record and logits
  bit-identical.
- **A decode step's Gated DeltaNet on the host** (2026-12-09, `--host-gdn`, `iron_qwen35.HOST_GDN`,
  `internal/llm/iron/gdn.go`; FastFlowLM's split of its decode): a GDN layer's GatedDeltaRule (0.79
  ms) and SigmoidAsSilu (0.23 ms) leave the device. The host step `gdn` reads the projection's row
  (before the convolution, in `gdn_layout`'s columns), z and the convolution's taps, runs the
  convolution, silu, the l2 norms, the gates, the recurrence and the gated norm without its weight
  (sigmoid(z)), and writes the y out_proj reads. The state stays in the layer's checkpoint slots in
  GatedDeltaRule's layout (`iron_gdn.state_order`, the convolution's rows in a pair ahead of each
  column's run), read and written in place (`stateSlot`'s slots; clflush of 2.2 MB about 30-100
  µs), so a prompt chunk and a check of drafts keep the device's operators on the same state. The
  recurrence runs a 16-column × dk block at a time on AVX2/FMA (`gdn_amd64.s`, checked against the
  plain Go `gdnBlockGo`), a column a goroutine: about 0.09 ms a layer.
  - IRON takes a state only a host step writes for bf16 (`Image.buffer_dtype`), so with
    `--host-gdn` iron_qwen35 gives such states their own dtype (the shared export code is left
    alone: other models' versions do not change).
  - The 4-layer synthetic checkpoint: decode 24.0 → 22.1 ms (about 0.55 ms a GDN layer, the host
    step's 0.24 ms and one wait included). Agreement with the float32 reference unchanged;
    `ironlm -verify` (a check of 2 rows, a check after keeping) and `-ring` (read again from a
    boundary, back to a mark after 512 steps) PASS. At 40 layers (30 GDN) about 16 ms a token
    (about a tenth) is expected (not yet re-exported from the real weights).
  - Not adopted: the experts' command (0.78 ms a layer) streams about 2 MB a column on one channel,
    near its 3.4 GB/s; two channels would need more input channels than a core's two, a rewrite of
    the operator. The gated residuals' mixes (two a layer, about 0.9 ms) on the host would make three
    device segments a layer, the waits and the host's time added in series, for little.
- **From 48 GB, decode steps on AMD FastFlowLM's decode overlay** (2026-12-09, `internal/llm/flmdec`,
  `internal/llm/iron/flm.go`, the recipe's variant 48): FastFlowLM v1.0.15's split of Qwen4's decode
  (15.1 tokens/s on Strix Halo) taken as it is. The NPU runs the products in one resident run of 16
  stream cores (each layer's two gated residuals, the token mixer's projections, the MoE; the final
  mixer and the LM head); the rest (norms, mixes and injections, the n-gram embedding, the GDN
  recurrence, attention, the shared expert's gate) on the host in float32. The overlay is built from
  FastFlowLM's MIT developer kit by `tools/amd/flm/build.sh` (patched for `flmdec.GUUnit`'s order of
  an expert's gate | up units) and embedded in `internal/llm/flmdec/overlay`. Powered by FastFlowLM.
  - One table of experts: the export's experts in FastFlowLM's Q4_K units (`--experts-format q4kf`;
    `iron_moep.q4kf_quantize` byte for byte `flmdec.QuantizeQ4KUnit`), read by the prompt chunks'
    MoE (`iron_moep`'s q4kf operators, x in one pass, at most 112 rows an expert) and the decode
    overlay alike. Rounded once from the release's BF16: layer 10's 16 experts 7.4 % relative weight
    error (13.3 % through the derived MXFP4); real perplexity (128 Japanese tokens) 41.88 → 36.71.
  - The state is the IRON model's (`iron.Model` holds a `flmdec.State`): the n-gram rows from its
    tokens, the n-gram convolution and the GDN layers in their checkpoint slots (the ring's; GDN by
    `GDN.runRow` in `gdn_layout`'s columns), full attention in the qsa stores with the sparse
    attention as it is. Nothing is copied between prompts and decode steps. Checked both ways: the
    overlay's steps after an IRON prompt, and IRON's chunk and decode after the overlay's steps
    (perplexity 10.593 against 10.624 with IRON alone).
  - The export's `flm/` (the recipe's finish step `flm`, `flmdec.WriteExport`): the overlay's
    device images of the layers, head and LM head (2.6 GB) and the tensors the host reads
    (`host.safetensors`, 1 GB with the embeddings), written only for a variant whose experts are
    q4kf (`flmdec.TakesExport`). The export's IRON decode version stays (`BONSAIAI_DEV=iron.flm=0`):
    the prompt's operators on one row, routed on the host (`decodeRoute`), reading the row's 8
    experts alone at per-call offsets (`iron_moep.group_operators(picked=True)`,
    `SparseMoe.picked_body`: group i the i-th of them in the tables' order, the value
    `e<layer>_<i>`; a shim channel's task queue is 4 deep, so the experts' runs are queued 3 at a
    time and the last awaited). The operators alone 1.4 ms a layer (16 ms streaming every table);
    the real step 558 → 204-209 ms, the top token 52 of 64 the overlay's, logits cosine 0.967.
  - Real (40 layers, 128K): export 33 min, 23 GB. A chat answer (`ironlm -flm -prompt`, 200
    tokens): prose and Go code both 11.8 tokens/s, 1.28 J a token (the 48 GB variant before, q4 with
    drafts checked and MTP: prose 6.8, code 8.1). The IRON prompt's (q4kf) logits after 256 tokens
    against the overlay's alone: cosine 0.989 (the q4 48-place variant 0.941).
  - A step's parts (`FLMDEC_PROF=1`, after a prompt of 256 tokens): of 86 ms the NPU 65 (MoE 18.4,
    the GDN's input projection 15.8, the mixes 11.1, the LM head 9.4, out_proj 7.2, the attention's
    projection 4.1: each the time its weights take on the 16 channels), the host 19. The host's was
    46.6 ms at first:
    - the mixes' sigmoid vectorized, the injection weights (they read xn alone) while the NPU runs
      the gate: 11.6 → 1.3 ms
    - the GDN states (2.2 MB a layer) shown to the device only before a call of the export's
      versions reads them, read back only after one (`flmState.toDevice`; two clflushes a step
      before): 9.4 → 5.2 ms
    - the n-gram table's rows (16 a token, anywhere in 10.9 GB) faulted in together
      (`NGramTable.touch`), and with the n-gram block's key and value (67 MB of weights) in a
      goroutine beside layer 0: 11.3 → 2.3 ms
  - Past 2051 tokens (sparse attention): 48 steps after a prompt of 2600 tokens agree with IRON's
    decode (top token 46 of 48, logits cosine 0.990); a step 94 ms (attention 11.6 ms: a call of
    one row splits its keys' positions over the idle threads (`qsaPart`) and vectorizes the
    softmax's exp; 20.7 ms on the kv heads' two threads before).
  - Not adopted: drafts checked on the overlay (MTP); by the numbers it does not pay. A check
    runs two rows (the token picked and the draft) and moves 1 + a tokens at acceptance a. A step
    is 65 ms of NPU (dense products 36.5, mixes 11.1, MoE 18.4) and 19 of host. Two rows can share
    only the dense products (the same weights streamed); the MoE's experts differ by row (the 8
    columns are one row's 8 experts) and the host's part is a row's. And a core's data memory (64
    KB) is nearly full with one 8 KB x buffer: two rows' x fit only the products of 2048
    in-features (the GDN's and the attention's projections, the LM head: 29.3 ms). With those on
    two rows a check is about 101 ms of NPU + 34 of host + 12 of the MTP layer = 147 ms: prose (a =
    0.57) 10.7 tokens/s (under the 11.6 without drafts), Go code (a = 0.89) 12.9 (+11 %). With
    every dense product and the mixes on two rows (the cores' memory laid out again): prose 12.1,
    code 14.5. IRON's check of 2 rows (214 ms) is slower than two of the overlay's steps (172 ms).
  - The NPU's 65 ms is its weights' streaming, which is most of the distance to FastFlowLM's 15
    tokens/s (Strix Halo; this is Strix Point).
- **From 48 GB, prompts on FastFlowLM's prefill overlay too** (2026-12-10, `internal/llm/flmdec`'s
  `prefill_seq.go` / `prefill.go` / `prompt.go`, `iron.Model.Prompt`): after the decode steps the
  prompt was the widest gap (IRON's chunk of 256 tokens 3.2 s, about 80 tokens/s; FastFlowLM notes
  2K tokens in 3.86 s on Strix Halo). FastFlowLM's prefill (`FLM_Xclbin/Qwen4/prefill_overlay` and
  its qwen4_moe engine's split) taken as it is. One overlay: a product that dequantizes its weights
  to bfp16, on all 32 cores (an array column a group of 64 output rows, 32 channels with the GLU; a
  core row m rows of x). The weights are the decode overlay's units read in place (the dense
  rounds' Q8_0 half blocks, the experts' Q4_K: `flm/`'s images and the q4kf tables, no copy). A
  layer's products are 10 (the two gated residuals' down and up, the token mixer's in and out
  projections, the shared expert's gate | up and down, the routed experts' gate | up and down; in 7
  runs: "the host side made again" below); the rest is the host's, a row a token (norms, gates and
  injections, the n-gram block, the GDN recurrence, attention, the router and its top 8, the
  experts' combine). The last token's mixer and LM head are the decode overlay's.
  - The host side (`overlay_host.hpp`'s `gen_switch` / `gen_dq_seq`) in Go, word for word
    FastFlowLM's (`testdata/prefill_gold.bin.gz`: 10 cases written by
    `tools/amd/flm/prefill-gold.cpp` with FastFlowLM's headers). The base xclbin holds the cores'
    programs alone; routes, BDs and locks are written by a run (the switch, 3918 commands,
    `overlay.Qwen4PrefillSwitch`). Here (Linux's amdxdna) what a run wrote does not last to the
    next: a second run without the switch times out (FastFlowLM's own run.exe too), so every run
    switches (as FastFlowLM does on its HRX; a run of the switch alone is 0.4 ms). The experts'
    gate | up stay in bonsaiai's unit order (`GUUnit`): one BD a column (half units × 4 × 8 column
    blocks, a pass's repeat 128 units on).
  - The state stays the IRON model's (`flmdec.ChunkState`, `iron/flm.go`): the GDN the pass's rows
    a tile at a time (`GDN.rowsRun`), the projection's rows and the output handed over as the
    device's bf16 (`LinearRows`); attention the qsa chunk path (the sparse one too). A pass is up
    to 1024 tokens (`iron.flm.rows`), the states' slots at the chunks' (256) boundaries written
    within it.
  - Checks: the 4-layer model's pass of 256 tokens against decode steps, logits cosine 0.9998. The
    real one: the 64 tokens after 1024, perplexity 9.37 (9.17 with the prompt a step at a time),
    top token 61 of 64; 700 tokens in one pass, then again from the boundaries 256 and 512: cosine
    1.00000; decode after 2600 tokens (sparse attention): perplexity 2.21 (IRON's decode 2.23).
  - Real times (the NPU to itself): prompts of 37 / 256 / 1024 tokens from IRON's 1.78 / 3.10 /
    12.7 s to 0.58 / 1.43 / 3.2-3.4 s (about 310 tokens/s at 1024). A pass of 1024: the NPU 1.1 s
    (0.62 of it the routed experts), the host 2.3 s (GDN 0.56, attention 0.26, gates 0.24, bf16
    conversions 0.45, the router 0.16, ...). A product of 256 rows is 0.5 to 1.5 ms. Chat (`ironlm
    -flm`): a prompt of 37 tokens 1.84 → 0.66 s, generation 11.8 tokens/s as before.
  - The NPU's lock: with another process's model on the NPU (bonsaiaid's), the hardware contexts
    take turns a command, 24 to 33 ms each (a run of one command too). The measuring tools
    (`tools/amd/flmdec`, `ironlm`, `irongraph`, `ironcheck`) take `llm.LockNPU` as chat does.
  - **The host side made again** (the same day; `prompt.go`'s `pass`, `deltarule.Run`,
    `GDN.rowsRun`): a pass of 1024 tokens was 1.1 s of NPU against 2.3 s of host, and the host's
    time was memory traffic before arithmetic (the streams are 33 MB; a layer read and wrote about
    900 MB). Prompts of 1 / 37 / 256 / 1024 / 2048 tokens from 0.24 / 0.58 / 1.43 / 3.39 / about
    6.8 s to 0.08 / 0.45 / 0.95 / 2.0 / 3.44 s (about 500 tokens/s at 1024, 600 at 2048). Chat's
    prompt of 37 tokens 0.66 → 0.48 s, generation 12.0 tokens/s.
    - A row's work together: the block's output added, the norm and the bf16 row packed for one
      row at a time, with no float32 array of the normed streams, the gates or the outputs kept
      through a layer (the norm is computed again at the gate: cheaper than an array of it). A
      block's output stays in the device's buffer; the next norm reads and adds it a row at a time
      (`pending`). Places in A and B (`preLay`): a product reads one and writes the other. This
      step's logits are the same bit for bit (3.39 → 2.45 s).
    - Runs joined (`GenDQRun`): stages in one run, the in-features, units and activation written
      to the cores between them (the kernel reads them within every call). The shared expert's and
      the routed experts' gate | up and down are 4 stages of one run (10 → 7 runs a layer). The
      switch goes as block writes of registers that follow each other (the same writes in the same
      order: 0.27 → 0.14 ms a run, 3918 → 1722 commands). The sequence that is FastFlowLM's word
      for word (`GenDQSeq`) stays for the check.
    - The GDN recurrence (0.59 → 0.39 s): `Block` sweeps a block twice a token. A prompt knows the
      next token, so the sweep that writes the state's rows sums the next token's S^T k and S^T q
      from them: one sweep (`deltarule.Run`, AVX-512, rows in fours). A block's 16 value columns
      are recurrences of their own, so a block (8 KB) goes through a tile of 128 rows and stays in
      the first cache: 256 blocks over every core, not 8 columns. The rounding's order changes
      (alone: 895 of 1.2 M values differ by an ulp of bf16); the real model's perplexity of the 64
      tokens after a prompt, over six windows (prompts of 200 to 1024 tokens), is 12.11 (12.23
      before). Its parts: the recurrence 0.17 s, the rows' own work (convolution, SiLU, norms)
      0.11, the gated norm 0.05, the gather 0.03.
    - Two passes at once (`PromptChain`, for parts of 640 tokens and more): a pass alone leaves
      the NPU idle while the host computes and the host idle while the NPU runs. Two passes fill
      each other's waits. What orders them is the sequence's state alone: a layer's State's part
      (GDN, the attention's store, the n-gram block, the n-gram rows) comes after the pass
      before's. Each pass has its own runner's buffers (A 150 MB, B 110 MB) and arrays; the NPU's
      turn goes to the one that waited. 2048 tokens 4.70 → 3.44 s, 1024 tokens 2.30 → 2.0 s, 768
      tokens 1.88 → 1.74 s, slower at 512 (an expert's weights are streamed once a pass, so two
      half passes are more work for the NPU: the experts' run is 5.5 / 10.9 / 13.0 / 15.9 ms a
      layer at 37 / 256 / 512 / 1024 tokens). The same bits as the same passes one after another
      (the 4-layer model under the race detector too). Three or four passes at once: within 7 %
      at 4096 tokens (`iron.flm.passes`). The experts' run in several, to let the other pass's
      short products in between, was slower.
    - Short prompts: a pass streams a layer's dense weights once whatever its rows (about 46 MB,
      240 ms for one token), so parts of 1 or 2 tokens go as decode steps (`flmStepRows`). The
      experts' run is about 31 µs a job (the 4 core rows are parallel, so the rounding up to 64
      rows itself was no time). The router is kept with the experts as
      columns (`routerOf`), and a product of under 480 rows is split by rows (`mulRows`: sgemm ran
      it on one core with only 16 panels of columns, 4 ms a layer at 256 tokens).
    - Also: the cache flushes (about 180 MB a layer) over the CPUs, the n-gram block's arrays kept.
    - Small steps (the same day): what a pass puts through a sigmoid or a SiLU is bf16, so the
      function is a table of the 65536 values (`flmdec/lut.go`, made with f32's functions: the
      same results). Attention packs its rows to bf16 and converts its output by rows over the
      CPUs (0.31 → 0.24 s); the GDN's tile is a chunk (256 rows), 8 parallel parts a layer in
      place of 24 (a parallel part waits some 0.2 ms for the CPUs to take it up). 1024 tokens in
      one pass 2.26 → 2.17 s, the same bits. In the end 1 / 37 / 256 / 1024 / 2048 tokens are
      0.08 / 0.45 / 0.94 / 2.03 / 3.35 s.
  - **The decode step's host side** (the same day; `StepAt`, `GDN.column`, `QSA.runOne`): a step
    86.2 → 80 ms (65 of NPU, 15 of host), chat's generation 12.0 → 12.7 tokens/s (1.14 J a token).
    The loops a value at a time and the arrays made each call went to the vector code the prompt's
    pass uses (norms, the gate's sum, injections, the n-gram block's product, the experts'
    combine, the GDN row: 105 → 43 µs alone). Attention's call of one dense row reads the stores'
    bf16 rows as they are (`flmdec.DotBF16`: AVX512-BF16's VDPBF16PS; a head a goroutine; before,
    every position was decoded to f32 again each step and layer): 3.0 → 1.9 ms at 256 positions,
    10.5 → 5.6 ms at 1900. Positions under e^-30 of a head's best weight are not read. The
    perplexity of the 64 tokens after a prompt over six windows: 11.98 (12.23 before).
    - Found: the decode step's 65 ms of NPU is some 2.9 GB of weights a token streamed at about
      50 GB/s (the LM head alone 509 MB, 9.6 ms). The GDN's 5 ms is its state, 66 MB, read from
      memory and written back each token; more threads do not change it.
    - Tried and not kept: the router by bf16 products (this CPU's VDPBF16PS is no faster than a
      float FMA: 117 → 143 ms at 1024 tokens), attention's rows kept in f32 between steps (twice
      the memory, slower), attention split by ranges of positions (cache lines handed between
      cores), a column's GDN heads on more goroutines (no change).
  - Not yet: a prompt's host is the GDN (0.36 s: the recurrence's 0.17 is every core's FMAs),
    attention (0.24 s), the norms and gates (0.13 s each), the router (0.12 s); its NPU is the
    experts (0.64 s), near the floor: an expert's run is about 31 µs whatever its rows, the time
    of 16 rows a core row (the kernel's least). The export's IRON prompt version stays
    (`BONSAIAI_DEV=iron.flm.prompt=0`).
- **The experts' command's timeouts** (2026-12-09, `iron_moep.await_all`): a prompt chunk's experts'
  command hung until amdxdna's timeout (TDR) about once in 1000 to 4000 (4 to 7 of 2000 chunks of
  256 tokens of a 4-layer model, whatever the tables' format or the operators' version, those of
  before 2026-12-08 too). The cause: the operators' sequences ended on their outputs' drains alone.
  With no padding rows (a chunk of exactly 256 tokens, a decode step's one row) the cores still read
  the rest of x's stream and the tables of the experts after the last one with rows when the last
  output leaves, and the command ended with those transfers on the shim's channels (padding rows'
  zeros are written after everything is read). The fills are awaited too now (`wait=True`). The
  operators alone (256 tokens, no padding): stopped within 2800 to 4400 runs before, none in 25000
  after, the same time (15.8 ms). The 4-layer export: 3000 chunks and 3500 decode steps without
  one; the real one: 64 chunks and 300 decode steps (about 14500 experts' commands).
  - Besides: an experts' command that times out runs again with its inputs (the host's) written
    again (`runMoECommand`; a decode step's `decodeAgain`). With an export of before the fix: 6 of
    3000 chunks ran one again, the logits the same bit for bit.
  - gpt-oss's operators (`iron_gptoss_moe`) cannot do the same: the prompt's two (MX4GroupGateUp /
    Down) await fills and drains in a TaskGroup; the decode step's three (MX4GateUp / Down /
    Experts) have fills not awaited, but their cores read every weight before the last output
    (no input is read past), so no transfer is left when the outputs are drained.
- **Checking drafts and MTP drafts** (`--verify 2 --mtp`, 2026-12-05):
  - The MTP layer (transformers' `MtpLayerHC`, `mtp.*` 0.86B): `fc_embedding(norm(embed(t+1)))`
    added to `fc_hidden` of each of the model's last streams (group norm), Qwen4's decoder layer
    (full attention, MoE, gated residuals), its own mixer, the model's head; one draft a step.
    Acceptance before building (`tools/ref/ref_qwen4_mtp.py`, float32, greedy, 200 tokens of answers
    the export wrote): Japanese prose 0.71, Go code 0.94; with its attention on the answer's rows
    alone (no MTP cache of the prompt) 0.67 / 0.90, so the export keeps none for the prompt.
  - The check of 2 rows (`iron_verify`, `verify_forward`): the decode step's operators over the rows.
    Each MoE layer is routed on the host (host step `moe_route_rows`: the router's logits of the rows
    read, each row's experts as the values `e<layer>_<8 row + k>`, MoEExperts a row at a time); the
    router one batched GEMV (`num_batches`); HcInjectNorm and HcUpMix take the rows (`rows`), the gated
    residual's down and injection one QGEMVRows read in place (`iron_hc.Within`); GatedDeltaRule
    with `steps=2` reading its slot in place and writing every row's state into `rows_state` (one
    copy of 2.2 MB to the slot where three were 0.36 ms each; `steps=2` fits a core only with its
    own code unrolled none, `--Xopt=-unroll-threshold=0`); the head one q4 QGEMVRows
    (`q4_mvr_*`, the codes expanded once for the rows: 12.2 → 7.2 ms, `iron_q4.Q4_ROWS`, Qwen4
    alone). `Keep` also puts back the n-gram convolution's state from its window (`keepConv`).
    A 4-layer model: 48.9 → 33.9 ms (2.08 → 1.44 decode steps). The real model: 260 ms against
    168.8 ms a step (1.54), cosine 0.9996 / 0.9993 to decode steps, the same top tokens
    (`ironlm -verify` PASS).
  - The MTP version (`mtp_body`, `Model.MTP`): R ids, the model's last streams of the last call's rows
    (`bonsaiai_mtp_h`: the decode step's row, a prompt chunk's last, a check's rows), every row's
    logits; its KV cache by positions counted from where its drafting began (RoPE sees offsets
    alone). 16.5 ms; cosine 0.987 to the float32 reference, the same top token (`ironlm -mtp`,
    `ref_qwen4_mtp.py --device`).
  - Chat (`internal/chat/iron.go`'s `mtpDraft`): after each call the MTP layer on its rows (2 rows
    kept: row 1's guess; 1: row 0's), the prompt's draft where longer and agreeing; a step without a
    draft runs the decode step. The check's control code (62 MB) does not fit the 64 MiB heap beside
    the decode step's (49 MB): made for each call (under 1 ms), the heap's EAGAIN taken as ENOSPC.
  - Measured (`bonsaiai-chat`, 200 tokens, `--no-think`, its default temperature): Japanese prose
    6.4 → 6.3 tokens/s (64 % of 122 drafts kept), Go code 6.4 → 7.4 (88 % of 106). A cycle (check
    and MTP) is about 260 ms.
  - Then: the check's recurrent states in spare slots (`iron_verify.ROWS["slots"]`: the GDN
    checkpoints get R slots more; a check writes its rows' states there and the next reads the one
    kept in place, the call's value `verify_slot`; `iron.Model.flushVerify` puts it into its slot
    before a decode step, a prompt chunk or a mark; Keep 3.5 → 0.02 ms), each row's experts' output
    read in place by HcInjectNorm (`iron_hc.Rows`), and the MTP head on a draft vocabulary
    (`draft_vocab`: dv2 and code's tokens led by a symbol, a tab or a newline; 88576 of 248320 rows,
    98.9 % of the tokens of the Japanese and of the Go answer; `draft-vocab.json`). The check 260 →
    214 ms (1.43 decode steps of 150), the MTP layer 16.5 → 10.9 ms. Chat: prose 6.4 → **6.8**
    tokens/s (57 % of 127), Go code 6.4 → **8.1** (89 % of 106).
- **The experts in 2 and 3 bits on 16 and 24 GB** (2026-12-06, `tools/amd/iron_lowbit.py`,
  `kernels/kq.h`, `kq_mv.cc`, `--experts-format`):
  - The Mac's K quants (`internal/lowbit`: each row's 256 values a super block with a scale d, each
    16 a 4-bit k, odd levels) laid out as q4nx's blocks (32 out-features by 256 in-features, d in
    bf16 by out-feature, the codes [k][16 m]; 3 bits' high bit a 128-bit mask a unit): q2k 2368 and
    q3k 3392 bytes a block (2.31 and 3.31 bits a weight, q4nx 5). Relative RMS error on layer 20's
    experts: q4nx 0.071, q3k 0.158, q2k 0.315 (the Mac's numbers).
  - The NPU decodes more to multiply: a 12800 × 2048 GEMV q4 0.64 ms, q2k 0.90, q3k 1.06 (from 1.06
    and 2.22: the high bit by `aie::select` on a mask, the scales once a block). MoEExperts (decode)
    q4 0.56, q2k 0.67, q3k 0.77 ms; the prompt's gate-up tiles and down (256 × 256) 23.1, 30.0,
    30.2 ms.
  - A layer's tables take one format (the gate-up's and the down's blocks share MoEExperts' stream
    and its objects' size), so the Mac's 16 GB plan (down in q3k) is a plan by layer here.
  - Full model, a prompt of 256 tokens then 768 fed (`ironlm -forced` now prints the perplexity),
    a Japanese design document / Go code: q4 7.257 / 3.938 (156 ms a step), q3k 7.530 / 3.982
    (164.5 ms; a 895-token prompt 12.25 s against 11.5), 0-23:q2k,24-39:q3k 8.414 / 4.322
    (162 ms), the same rounded with the columns' importance (`--experts-stats`,
    `tools/ref/ref_qwen4_stats.py`: 4096 tokens of the repository's documents and code) 8.141 / 4.301.
  - 48 places with the 2 bits (16 GB's recipe): the same perplexity as every expert held, 19.4 % of
    the decode steps' choices copied in (7.9 ms a step, from the page cache on this machine), 175 ms
    a step. Under a 12 GB memory cap (`systemd-run --user --scope -p MemoryMax=12G`) with
    experts.bin out of the page cache first (`posix_fadvise` DONTNEED): 18.2 % copied in, 16.2 ms
    a step, 181 ms a step (5.5 tokens/s). The recipes: 16 GB the 2 bits in 48 places, 24 GB q3k in
    192, 48 GB q4 (with the check of drafts and MTP).
- **16 GB in 3 bits, the places' guesses** (2026-12-06):
  - q3k in 40 places (about the memory of 2 bits in 48, the places' tables 1.9 GiB): rounded with the
    statistics 7.570 / 4.051 (the 2 bits 8.141 / 4.301), 179 ms a step (the 2 bits 175), under a 12 GB
    cap with experts.bin out of the page cache 191 ms (181). With the check of drafts and MTP: Go code
    5.8 → 6.9 tokens/s, prose 5.7 → 5.8; the check PASS (decode 165 ms, a check of 2 rows 251 ms). The
    16 GB recipe stays 2 bits in 48 places (the speed on a 16 GB machine first), now with the check of
    drafts and MTP, as 24 GB's q3k in 192 places (neither measured with them).
  - The next layer's experts guessed (`internal/llm/iron/guess.go`, the export's `router-guess.bin`,
    the manifest's `experts_pool.guess`): after layer l's choices have their places, layer l+1's router
    runs on the CPU on layer l's normed input (in a goroutine, while the NPU runs layer l's experts)
    and its top 8 (`BONSAIAI_DEV=iron.guess=N`) are copied into the places. Of layer l+1's choices the
    top 16 hold 75 %, the top 8 58 % (256 tokens). Copied in 22.4 → 14.9 % of the choices (8), 11.3 %
    (16), a step's copies 5.9 → 4.0 ms; from the page cache 175-184 → 172 ms a step, under the 12 GB cap
    197 → 191 ms (24 guesses 208 ms: the misses' reads and the guesses' share the disk). The guess on
    the critical path (the router reads 2 MiB a layer) made a step 178 ms, hence the goroutine.
  - The 2- and 3-bit rounding 128 rows at a time over threads (`iron_qwen35.quantize_experts`, the
    same bytes): 6 experts 1.2 → 0.31 s; the real q3k export's experts about 2 hours → 30 minutes.
- Not yet: a 16 GB machine itself, the 24 GB variant measured, 24 GB as q4 in 128 places (the same
  memory, perplexity 7.26).
- Not yet: the export of 128 places and its speed, the check's attention layers' row copies,
  fusing a prompt chunk's operators, fusing the n-gram convolution (IRON's CausalConv1d of 10 taps;
  layer 1 alone, 2 % at most).

## Not adopted

- Qwen4 on AMD, the decode step's injection and norm with the next down GEMV in one operator
  (HcInjectGEMV: each of the GEMV's columns made the four streams' injection and norm into its own x,
  column 0 sending out h, column 1 hn): alone HcInjectNorm and QGEMV 0.324 → 0.214 ms, 81 of them a
  step, the perplexity the same (7.2568 / 3.9376), but the decode step the same (150-156 ms) and chat
  with MTP the same (prose 6.4-6.7, code 7.7-8.0 tokens/s): in the step's command the operator alone's
  saving does not show.
- Qwen4 on AMD, the 2- and 3-bit kernels without the codes' conversion to bf16 (1 + q / 8's bits made
  straight, 0x3F80 | q << 4, the levels' offset 2 q - top through each sub block's sum of x into the
  scale): a 12800 × 2048 GEMV alone q2k 0.813 → 0.677 ms, q3k 0.995 → 0.932 ms, but the experts'
  operators the model runs the same (MoEExperts q2k 0.523 → 0.540 ms, the prompt's tiles and down
  22.7 → 23.0 ms): the weights' stream bounds them, not the unpacking. The int8 matrix unit would
  also quantize the activations, for the same nothing.
- Qwen4 on AMD, a check's two rows' experts as their union in one operator: the 16 choices are 12.0
  experts on average (`BONSAIAI_DEV=iron.union`), but IRON's DMA lengths are fixed at the export, so
  the stream cannot follow the union's size; 16 fixed slots stream 17 experts' tables against
  MoEExperts twice (18), about 2 % of a 214 ms check.
- Qwen4 on AMD, the 2- and 3-bit experts: a weighted least squares' scale after each sub block's codes
  (llama.cpp's refinement): the error the same (0.3046 → 0.3043 weighted, q2k); the format's grid
  holds it. The gate-up in q2k and the down in q3k in one layer: the blocks share a stream, and
  q2k's padded to q3k's size would take q3k's memory.
- Qwen4 on AMD: the mixers' projections in q4 (`--attn q4`, the gated residuals' kept q8): the decode
  step's GDN layer 2.95 → 2.90 ms (the 2048 → 12800 GEMV alone: q8 0.64 ms, q4 0.58 ms on one core a
  column, 0.48 ms on two: the cores' dequantization bounds it, not the bytes), while the 256-token
  prompt's top token changed (cosine 0.962 to the q8 export's logits).
- Qwen4's decode step a command an operator (`--command-per-step-decode`, a 4-layer model): a GDN
  layer's command A is GatedDeltaRule 0.79 ms, the in-projection 0.68, the out-projection 0.34, the
  gated residuals' operators 1.1 (down GEMV 0.21 and HcUpMix 0.27 each twice, HcInjectNorm 0.14),
  GateSilu 0.23, the router 0.30 (each with about 0.06 ms of a command's own); the experts' command
  B 0.72. No one operator holds most of it.

- Qwen4 on AMD: prompt chunks of 512 tokens: long prompts only 7-8 % faster (1024 tokens 13.26 →
  12.15 s), short ones slower (16 tokens 1.99 → 2.58 s, 256 tokens 3.20 → 3.72 s).
- Qwen4 on AMD: checking drafts through a prompt chunk: its MoE layers stream every expert's weights
  whatever the rows (the 16-token prompt's fixed 1.9 s). The check of drafts routes each row on the
  host instead (above); routing on the device would take 16 words a row of command B's 32.
- Qwen4 on AMD: leaving out MTP drafts the layer gives a low probability (`BONSAIAI_DEV=iron.mtp.min`,
  after the check's spare slots): none 6.8 / 8.0-8.3 tokens/s (prose / code), 0.3 6.7 / 8.0, 0.5
  6.0-6.3 / 7.2. (A first measurement had the key unregistered in `internal/dev.Keys`, which ignores
  it: its differences were the sampling's.)
- Qwen4 on AMD: a check's two rows' experts as one operator over their union: the rows choose 12.0
  experts together on average (8 to 16; 5781 layers of two answers, `BONSAIAI_DEV=iron.union`), so
  about 13 of the 18 expert passes (with the shared one once) a layer, perhaps 18 ms of a 225 ms
  cycle; the union's size changes by the call, which MoEExperts' streams and loops do not. Not built.
- Qwen4 on AMD: fusing the gated residual's operators further for the decode step (HcInjectNorm into
  the down GEMV, the down GEMV into HcUpMix): in one ELF the chain is 0.51 ms, HcInjectNorm 0.09 of it,
  so about 5-6 ms a token each (4 %); the check of drafts came first.
- Qwen4 on AMD: SigmoidAsSilu as an epilogue of the Gated DeltaNet projection's GEMV (`GemvGate`, an
  operator fewer): a GDN layer's A command 0.15 ms slower (3.21 → 3.35 ms). The 12800 × 2048 GEMV
  went 520 → 778 µs: the Newton steps run in turn in the GEMV's 8 cores, slower than an operator of
  their own (88 µs).
- Qwen4 on AMD: the gated residual's down projection in q4 (about 2 ms a token): the reference with
  that projection alone quantized is at cosine 0.9876 of float32 in q8, 0.9760 in q4 (twice the
  error), and this model is sensitive to rounding (its streams in bf16 alone change the first
  token). The up projection's 256 in-features cannot be q4 (multiples of 512).
- Qwen4 on AMD: writing the n-gram rows during layer 0 of a decode step: the first command reads
  them (`Copy`), and it would pay only where the page cache lacks a token's 16 rows.
- Qwen4 on AMD with places: guessing the next layer's experts on the host (`--host-route`): the
  router reads the gated residual's mix, which on the host is about 4.7M weights a layer.

- lut6 for Qwen3.5-0.8B / 4B, lut4 for any Qwen3.5: accuracy (see Formats).
- lut6 for Qwen3: KL 0.24 / 0.31.
- Per-column-block tables or scales on Core AI: the NE uses the first block's table (wrong
  answers, part cosine 0.56–0.84 on the 7B). Whole-row tables + GPTQ instead.
- Max-scaled norm (divide by the row max before squaring) for the GDN gated norm: worse on the
  ANE (17% → 40%); the cause was o's magnitude.
- Inverting (I + N) with (I − N)(I + N²)(I + N⁴): the 8 × 8 products leave the NE.
- A Qwen3.5 pair of Q=1 and Q=64 programs: compile did not finish in 24 min (Core ML).
- Sharing Anima's text encoder with Qwen3-0.6B: it is Qwen3-0.6B-Base, a different checkpoint.
- A `gemma2` chat type for Sana's Gemma 2: same size as Gemma 4 E2B, which exists.
- Qwen2.5-Coder on an M1: 0.8 tokens/s (`not_on: [M1]`).

## Open

- Qwen3.5-4B on 16 GB machines: models.yaml says `machine: 24`; M3 / M2 numbers above are with
  one model loaded.
- Qwen2.5-Coder-7B on M2 and later (speed, whether 4.0 GB runs at full speed); 14B (7.0 GB at 4
  bits, checkpoint 29.5 GB, not converted); KL on other evaluation text; long chats and agent
  tasks; an AMD export (q4nx's 32-column scales would be finer than the NE's tables).
- Qwen3 / Qwen2 on AMD (no export) and Intel's NPU (not measured).
- Qwen3.5 on Intel's NPU; the 2B's lut6 KL against HF bf16; GPTQ lut6 for Qwen3.5; long-context
  passkeys and agent tasks on 0.8B / 2B.
- Qwen3.5-4B lut4 on an M1 (fits at full speed, 10.9 tokens/s) needs the KL and passkey checks.
