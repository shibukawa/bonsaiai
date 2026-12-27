# Decoding: drafts, think budget, loops

[日本語](llm-decoding.ja.md)

How `chat.Engine` generates beyond one token a step: speculative decoding with prompt-lookup
drafts and Qwen3.5's MTP drafts, the think budget, and finding loops. On all backends; AMD's
verify program is in [amd-llm.md](amd-llm.md). The cache and the split are in
[llm-engine.md](llm-engine.md).

## Flags and defaults

| Setting | Default | Meaning |
|---|---|---|
| `--draft N` | 8 | tokens per call of the generating program; drafts = N − 1. 0 or 1: off (Q=1) |
| `--mtp` | `auto` | also draft from the checkpoint's MTP layer when it has one (Qwen3.5), else from the recipe's block drafter (LFM3-1.7B, Gemma 4 E2B, [below](#block-drafters)); `off`: prompt only |
| `BONSAIAI_DEV=mtp.drafts` | 2 (`mtpDrafts`) | MTP drafts in a row |
| `BONSAIAI_DEV=routed.draft=N` | the recipe's `routed_draft` | Mac: a model whose experts the host runs (Qwen4-35B-A3B's is 2: the MTP layer's drafts, [llm-qwen.md](llm-qwen.md)) checks N − 1 drafts a call; given, the exports are this machine's own, not the pinned ones (1 for none) |
| `BONSAIAI_DEV=mtp.units=cpu` | | Mac: the MTP layer's programs on Core AI's CPU (the Neural Engine by default) |
| `BONSAIAI_DEV=mtp.scan.top=N` | the index's | clusters read when the MTP layer's hidden state is scored on the CPU (`DraftScan`) |
| `BONSAIAI_DEV=mtp.trace` | | each check of drafts on standard error: the token before, the drafts, how many were kept, the token picked, and the time of a call of the MTP layer |
| `BONSAIAI_DEV=dflash=0` | | no block drafter (the export without its features) |
| `BONSAIAI_DEV=dflash.gate=0` | | the drafter's drafts every time, no gate |
| `BONSAIAI_DEV=dflash.catchup=N` | 128 | the most context rows the drafter reads before a block |
| `BONSAIAI_DEV=dflash.prompt=rows` | | every prompt row's features to the drafter (slower prompts on Gemma 4) |
| `BONSAIAI_DEV=iron.drafts=0` | | AMD: do not use the verify program |
| `BONSAIAI_DEV=iron.mtp=0` | | AMD: prompt drafts only, where the export has an MTP version (Qwen4 `--mtp`) |
| `BONSAIAI_DEV=iron.mtp.min=P` | 0 | AMD: check an MTP draft only when the layer gives it probability P or more |
| `--think` / `--no-think` | on, unless the model's `no_think` | let the model think first |
| `--think-budget N` | 1024 | thinking tokens before it is made to answer; 0: no limit |
| `--rep` | 1.05 | repetition penalty on the answer's tokens |
| `-n` | chat 0 (until the cache is full), agent 2048 | answer length cap |
| API `reasoning_effort`, `chat_template_kwargs.enable_thinking` | | override `--think` and `no_think` per request (`Server.thinks`) |

Logs and stats (`chat.Stats`): `Drafted`, `Accepted`, `Calls` (`(a of d drafts accepted, c
calls)`), `ThinkCut` (`thinking cut at N tokens`), `ThinkLooped` (`thinking cut going round in
circles`), `Looped` (`stopped repeating itself`).

## Speculative decoding

Why: on the Neural Engine a call costs about the same for 1 or 8 tokens (M3, LFM3-1.7B lut4,
Core ML: Q=1 61.5 ms, Q=8 72.0 ms (+17%), Q=64 103.2 ms). Q=8 pays off at 0.15 accepted drafts a
call. Agents copy what they read into what they write, so answers repeat the prompt.

### One program for generation

- With `--draft 8` the generating program is Q=8, and steps without drafts run on it too. Two
  programs are loaded as before: generating and prompt reading.
- Reason: switching programs costs (M3, Core ML: alternating Q=1 and Q=8, 35 ms a switch on a
  quiet machine, over 100 ms under swap). Switching per draft made no-draft calls 2× slower.

### Prompt-lookup drafts (`LookupDraft`)

- The tokens after the latest earlier occurrence of the last n tokens, n = 4 down to 1, up to k.
- 1-grams are drafted too: checking is free at Q=8 (replay of 56 requests: 3..2-gram 1.552
  tokens/call, 4..1-gram 1.673, +7.6%).
- Draft length is cut by the answer cap, the cache left and the think budget left.

### Acceptance is exact

- `Generate` passes "1 real token + k drafts" to `speculate`. Draft i is kept if it equals the
  token sampled from position i−1's logits. The first mismatch's sample, or the last row's when
  all match, is the next real token.
- Greedy output is identical to one token a step. With temperature the distribution is unchanged
  too: each kept token is exactly the token sampled at its position. No rejection sampling, so
  no correction and fewer hits. Drafts cannot add repetition.
- Each kept token goes through `take` (stop tokens, think budget count, `emit`, repeat check,
  limits).

### Keeping part of a step (`decode.Session.Speculate`)

- `Step` is split into `run` (write inputs, run) and `keep(v')` (write the first v' rows to the
  cache). `accept` reads per-row logits (`row(i)`) on demand.
- Full-attention caches: rows past the position are masked, so rejected rows are left. Rings
  write only i < v'. Conv windows: take rows v'..v'+W of `win_*_new` (W+Q rows). No copies.
- Whole-replaced state (Qwen3.5's GDN `st_`): the output state is after all rows, so it cannot be
  cut. Two ways:
  - `state-rows` (`llm.StateReplayer`, `qwen35.Config.ReplayState`, program suffix `-sr`, the
    draft-checking program only): the program also outputs `st_rec_N_rows` (1, value heads, rows,
    dk+dv+2: k, v, β, decay per row); the host advances the delta rule from the pre-step state for
    the kept rows only (fp32, parallel per head). One call. 0.8B: 66 KB a layer.
  - Fallback: rerun the kept tokens (the input buffer still has the pre-step state). Two calls.
- AMD (IRON) has its own verify program and keeps the row state on the device (`iron.Model.Keep`);
  no host replay. See [amd-llm.md](amd-llm.md).

### Measured (prompt lookup)

M3 16 GB, Core AI, LFM3-1.7B lut6, `bonsaiai-chat serve`, temperature 0, no thinking, the same prompt three
times (the runs agreed within 1%):

| | Prose, 300 tokens ("how a bicycle gear works") | Copying a 1159-token Go file back, 600 tokens |
|---|---|---|
| `--draft 8` | 49.5 tok/s (20.2 ms/token) | 285 tok/s (3.5 ms/token) |
| `--draft 0` (Q=1) | 44.8 tok/s (22.3 ms/token) | 44.8 tok/s (22.3 ms/token) |

- On Core AI the Q=8 program costs about what Q=1 does, so drafts are 10% faster even on prose; copying
  text the prompt holds is 6.4× faster. (On Core ML, Q=8 cost more: an agent task gained 1.2–1.5× and
  thinking with nothing to copy was 10–15% slower.)
- Hits: tool-call XML, repeated commands (`go run main.go`), summaries restating earlier text.
  Free prose rarely hits (28 of 340 on a "why is the sky blue" answer).

## Qwen3.5 MTP drafts

The Qwen3.5 checkpoints carry one multi-token prediction layer (`mtp.`). BonsaiAI uses it as the
draft model.

### The layer (`internal/llm/qwen35/mtp.go`, `-arch qwen35-mtp`)

- Ported from vLLM's `qwen3_5_mtp.py` (transformers has none). At position t: the embedding of
  token t+1 and the model's final hidden state h_t (after the last norm), each through a
  zero-centered norm (`pre_fc_norm_embedding`, `pre_fc_norm_hidden`), concatenated embedding
  first, `fc` (2d → d), one full-attention layer `mtp.layers.0`, `mtp.norm`, the model's head →
  logits of token t+2.
- As an `llm.Model` it is 2 layers: layer 0 is the front (norms, concat, fc) so that `-paged` can
  split before the attention (layer 0's attention cannot run on the host). Inputs `x` and `hid`.
  With a cache it also outputs its own `h`; drafts after the first read that instead of the
  model's (as vLLM).
- The model side: Arch param `hidden-out` (program suffix `-h`) outputs every row's final h;
  `decode.Session.HiddenRows` returns the kept rows.
- Checks: fp64 reference of vLLM's forward 1.3e-7 (`TestMTPAgainstFP64`), cached, `Truncate`,
  split (`TestMTPCached`, `TestMTPPaged`). Swapping the concat order fails 8 tests.

### The drafter (`internal/chat/mtp.go`, `mtpDrafter`)

- After each model call it receives the kept tokens' h (`Engine.recordHidden`). Before drafting it
  feeds the positions whose next token is known (Q=8, `LastRow`); the last row's argmax is draft
  1, later drafts one token a call. Then `decode.Session.Truncate` back to the real position
  (all its state is per-position KV, so no marks).
- Positions start from `base`: RoPE attention sees only relative positions. On a rewind or a new
  conversation it keeps the common prefix (`sync`). More than 512 positions behind (`mtpStart`)
  it restarts there instead of reading the whole prompt.
- If a prompt-lookup draft agrees with MTP's first and is longer, it is used.
- `TestMTPDrafts`: output identical to one token a step; first drafts equal a fresh MTP pass.
- Conversion (`chat.Prepare`, `--draft` ≥ 2, `--mtp auto`): model `-h`, draft-checking program
  `-sr`, MTP program `qwen35-mtp-<format>-p8192-[dv2-]c262144-q8-last`.

### Partial vocabulary (`draftVocab`, rule `dv2`, Core AI only)

- The MTP head is the model's 248320 rows: 11.4 of 13.6 ms of an MTP step (4B, M2), twice per
  model step. Drafts are checked by the model, so a vocabulary subset changes no answer; it only
  loses drafts outside it (as FR-Spec). `llm.Options.HeadRows`, `llm.SelectRows`.
- Rule: IDs < 32768, plus tokens with kana, of 1–2 kanji, or of ASCII symbols and spaces only;
  padded to a multiple of 16. About 74K rows (30%): 97% of Japanese text, 96% of English and Go.
  Low IDs alone cover English 95% but Japanese only 65% (its tokens are spread over the vocab).
- Listed in the export's `draft-vocab.json`; `mtpDrafter.token` maps back. The rule is in the
  program name.
- Effect (4B, M2, Core AI): MTP part 2 0.68 → 0.26 GiB, MTP step 13.6 → 6.6–6.9 ms, same bytes of
  answer. With the MTP attention also on short chunks (`AddSmaller`): MTP step 6.5–6.8 ms,
  generation 20.5–21.9 tokens/s.

### Measured (MTP)

M1 16 GB, Core ML, `--prefill off`, temp 0, tokens/s (accepted / drafted), with `state-rows`:

| Drafts | 0.8B code | 0.8B Japanese | 2B lut8 code | 2B lut8 Japanese |
|---|---|---|---|---|
| prompt only (`--mtp off`) | 32.1 (79/696) | 25.8 (11/323) | 23.5 | 19.3 |
| MTP 1 | 40.9 | 27.4 | 29.6 | 21.6 |
| **MTP 2 (default)** | **43.8 (169/308)** | **30.3 (90/263)** | **32.4** | **20.1** |
| MTP 3 | 40.1 | 23.7 | 33.9 | 17.5 |

- `state-rows` vs rerun: prompt-only 26.1 → 32.1, MTP 2 38.1 → 43.8.
- 2B lut6 on M3: 18.3–24.5 → 27.2–43.7 tokens/s with MTP, 4 answers still right.
- Greedy text can drift after ~30 tokens: the NE's fp16 rounding depends on the rows run together
  and the host replay is fp32. Bit-identical on the CPU checks.

## Block drafters

A model whose recipe (model-recipes.yaml's `apple.convert`) names a drafter drafts with a small
model that guesses a block of tokens in one call from the model's layers' features (DFlash-style),
of which a call of the model checks 7. Core AI only. A model with an MTP layer uses that instead.

| Model | Drafter | Features it reads | Output layer | Neural Engine |
|---|---|---|---|---|
| LFM3-1.7B | `LiquidAI/LFM3-1.7B-DFlash2@2e542886` (LFM Open License, Liquid AI's own DFlash2, 0.34 B, a block of 16, `internal/llm/dflash2`'s Liquid checkpoints; since 2026-12-23) | the outputs of layers 2 / 6 / 10 / 18 / 22 (from 0, the residual after the layer) | the model's embedding over `dv2` (40464 of 128000 rows) | +0.30 GiB |
| LFM3-VL-2B | `LiquidAI/LFM3-VL-2B-DFlash2@dcde2473` (LFM Open License, LFM3-1.7B's form, 2026-12-23) | the text model's layers 2 / 6 / 10 / 18 / 22, the image's rows too | `dv2` | +0.32 GiB |
| Gemma 4 E2B | `google/gemma-4-E2B-it-assistant@2d874ef7` (Apache-2.0, Google's MTP assistant, 12 M weights in fp16, `internal/llm/gemma4`'s Assistant, `internal/chat/assist.go`; since 2026-12-24, below) | the model's final hidden state after the norm (`hidden-out`) and its keys and values of layers 13 / 14 | its own embedding table on the host, over the tokens of its 32 best of 2048 clusters | +0.02 GiB |
| Gemma 4 E4B | `google/gemma-4-E4B-it-qat-q4_0-unquantized-assistant@27f8d204` (Apache-2.0, for the QAT release, E2B's form with 2 kv heads; since 2026-12-27, below) | the final hidden state after the norm (`hidden-out`) and the keys and values of layers 22 / 23 | as E2B's | +0.03 GiB |

Until 2026-12-24 Gemma 4 E2B drafted with rasyosef's DFlash2 (`rasyosef/gemma-4-E2B-it-dflash2@6eb3ade2`,
0.32 B: the states entering layers 3 / 13 / 23 / 33, the model's embedding over the whole vocabulary,
+0.47 GiB), not an official one, which the measurements below up to "Gemma 4 E2B with Google's MTP
assistant" are of. Until 2026-12-23 LFM3-1.7B drafted with Lottolabs'
(`Lottolabs/LFM3-1.7B-DFlash-Drafter@12fd1c5b`, 0.16 B, `internal/llm/lfm3dflash`: the outputs of
layers 2 / 12 / 23 RMS-normalised without weights, the embedding cut to 65536 tokens, +0.24 GiB),
which the measurements below up to "LFM3-1.7B with Liquid AI's drafter" are of.

Liquid AI's checkpoint is DFlash2 under LFM's names (`mlp.w1`/`w3`/`w2`, `out_proj`,
`q_layernorm`), with RoPE on pairs of adjacent dims, every layer full attention seeing the whole
block, and no mask token in its config (LFM3's `<|pad|>`, 124893: lfm3-metal's `lfm.py`).
`dflash2.LiquidWeights` reads it under sglang's names, each head's query and key rows (and norms)
reordered from pairs to halves, which gives the same scores with the program's neox rotation
(`TestLiquidAgainstFP64` against a float64 reference that rotates pairs, as lfm3-metal's
`rope_il`). Its context is cut to the last 2048 positions (the ring; lfm3-metal keeps them all).
Liquid's runtimes check a tree of 15 drafts (5.9 tokens a check on their benchmarks with thinking);
here a call checks a chain of 7.

### Conversion (`internal/chat/dflashbuild.go`)

- The recipe: `drafter: OWNER/NAME@COMMIT` (pinned to a commit), `drafter_head` (when the model's
  output layer is not where the drafter expects it), `drafter_vocab: all` (else a DFlash2
  drafter's output layer is over `dv2`)
- With drafts (`--draft` 2 or more), `--mtp` not `off`, no MTP layer and not
  `BONSAIAI_DEV=dflash=0`, `planChat` fetches the drafter's `config.json` from the sources and gives
  the model's export the Arch param `taps` (named `-taps2.12.23` and so on). Each part outputs
  `tap_K` (1, seq, hidden); `decode.Session.TapRows` gives the kept rows' features
- The drafter is an export of its own, `ARCH-lut8-COMMIT8-VOCAB.coreai` (`convertDrafter`):
  `model.aimodel` (lut8, its output layer lut6 with a row scale), the drafter's `config.json`
  (`drafter.json`), `draft-vocab.json`, and a DFlash2 drafter's candidate selector's two codebooks
  (`selector.safetensors`, mapped by the host). From a source when one has it, else converted here
  from the drafter's checkpoint and the model's output layer
- Pins: an export that records `taps` needs a pin of the slot `drafter[/FORM]` too (`takePinned`);
  without one the run builds. LFM3-1.7B and Gemma 4 E2B pin their exports with `taps` and their
  drafters (2026-12-09: `chat/M1` to `chat/M2/16g`, `drafter`, `drafter/16g`; LFM3-1.7B again
  with Liquid AI's drafter on 2026-12-23, its Core AI version 6). The chat
  (`bonsaiai-chat`) and the agent (`bonsaiai-agent`) go through the daemon's `ai/text/engine`, which
  passes `Config.Drafter` on
- Without `taps`, the programs' bytes are as before (compared with main on small LFM3 and Gemma 4
  models in 5 to 6 shapes)

### Running (`internal/chat/dflash.go`, `dflashDrafter`)

- After each call of the model, the kept rows' features join the context (`Engine.recordHidden` →
  `record`): a ring of the drafter's window (2048) the host holds
- A draft: the rows waiting are added 8 at a time (the last call drafts); from the 7 rows' logits, a
  DFlash2 drafter takes the top 16 candidates and the selector's lattice's greedy path, Lottolabs'
  each row's argmax
- Only the last 128 rows waiting are read (`dflashCatchUp`, `BONSAIAI_DEV=dflash.catchup`): no
  reading every row 8 at a time after a long prompt or a pause (322 calls for Gemma 4's drafter
  after a prompt of 2020 tokens)
- Gemma 4's prompt programs compute the KV-sharing layers (15 on) for the last row only, so layers
  23 and 33 have no features there. Computing every row (`BONSAIAI_DEV=dflash.prompt=rows`) takes a
  prompt of 2020 tokens from 0.37-0.42 to 1.31-1.37 s; by default they stay as they are and the
  context starts with the generated rows

### Against the prompt's drafts (`internal/chat/dflashgate.go`)

- A prompt lookup match of 3 tokens or more takes the lookup's drafts (`dflashLookupMatch`, as in
  Lottolabs' runtime)
- The gate: each check of the drafter's drafts also tells how far the prompt's drafts at that chance
  would have gone (against the tokens the check kept). It compares the tokens advanced over the
  check's time plus the drafter's (the drafter) and over the check's time (the lookup). After 16
  checks where the drafter is below 90 % of the lookup, the next 64 chances take the lookup alone,
  then it tries 16 again; each trial that fails doubles the pause (up to 512). Each trial is judged
  on its own checks, and checks while the drafter's context has fewer than 32 rows do not count. A
  request starts it anew (`resetRequest`); `BONSAIAI_DEV=dflash.gate=0` turns it off
- On Core AI a check of 8 rows costs about one of 1 (LFM3 22.5-22.9 against 22.0-22.5 ms, Gemma 4
  33.2-34.5 against 31.3-32.8 ms), so what the drafter must beat is the prompt's drafts, not none

### Measured (block drafters)

M3 16 GB, macOS 27.2, 2026-12-10. Exports by the build path (no pins): the drafter from the sources,
the programs converted here. 6 prompts (Japanese 0-1, English 2-3, code 4-5) and a summary of 2020
tokens of the docs (6). Greedy, no thinking, two rounds in turned orders, means. Tokens/s (tokens a
check advanced). `TestBlockDrafter` (`BONSAIAI_TEST_DRAFTER=MODEL`).

LFM3-1.7B, 150 tokens:

| | q1 | prompt drafts (today's default) | drafter (default) | no gate |
|---|---|---|---|---|
| Japanese 0 | 45.3 | 63.5 (1.44) | 57.8 (1.46) | 55.9 (1.55) |
| Japanese 1 | 45.2 | 52.2 (1.18) | 53.9 (1.52) | 54.0 (1.52) |
| English 2 | 45.6 | 50.8 (1.15) | 69.3 (1.95) | 69.4 (1.95) |
| English 3 | 45.7 | 44.9 (1.01) | 54.2 (1.53) | 54.4 (1.53) |
| code 4 | 45.8 | 48.2 (1.09) | 64.7 (1.83) | 64.1 (1.83) |
| code 5 | 45.8 | 52.5 (1.18) | 92.3 (2.59) | 89.2 (2.59) |
| mean 0-5 | 45.5 | 52.0 | **65.3** | 64.5 |
| summary 6 | 40.0 | 52.8 (1.38) | 53.5 (1.49) | 47.3 (1.47) |

At 400 tokens the mean goes 55.1 → 66.6 (Japanese 0 69.5 → 63.5, 1 59.2 → 56.3; English and code
1.24-1.72×; the summary 54.7 → 53.1).

Gemma 4 E2B, 150 tokens:

| | q1 | prompt drafts (today's default) | drafter (default) | no gate |
|---|---|---|---|---|
| Japanese 0 | 31.6 | 33.6 (1.10) | 29.9 (1.14) | 29.1 (1.27) |
| Japanese 1 | 31.8 | 33.9 (1.11) | 30.6 (1.15) | 29.5 (1.28) |
| English 2 | 31.7 | 34.9 (1.15) | 50.1 (2.21) | 51.1 (2.21) |
| English 3 | 31.9 | 32.0 (1.05) | 40.6 (1.79) | 40.7 (1.79) |
| code 4 | 31.9 | 36.4 (1.19) | 71.6 (3.12) | 72.3 (3.12) |
| code 5 | 32.0 | 38.7 (1.27) | 97.1 (4.29) | 98.4 (4.29) |
| mean 0-5 | 31.8 | 34.9 | **53.3** | 53.5 |
| summary 6 | 30.8 | 37.3 (1.28) | 44.4 (1.95) | 44.6 (1.95) |

At 400 tokens the mean goes 38.0 → 53.1 (Japanese 0 37.9 → 34.5, 1 37.7 → 35.1; English and code
1.21-2.07×; the summary 36.2 → 44.2).

- On English, code and the summary the gate does not hold the drafter back: as fast as without it.
  On Japanese it does, and is faster than no gate (3-4 % on Gemma 4), but in 7 of the 8 Japanese runs
  (2 models, 2 prompts, 2 lengths) 5-11 % short of the prompt's drafts alone (the other 3 % faster):
  each answer pays a trial of 16 checks. Both drafters saw little Japanese in training (Lottolabs'
  README has multilingual its weakest)
- A check of 8 rows: LFM3 22.5-22.9 ms (1 row 22.0-22.5), Gemma 4 33.2-34.5 ms (31.3-32.8). A
  drafter block: LFM3 5.6-5.9 ms, Gemma 4 11.6-12.7 ms. Loading 1.2 s (first), 0.0 s (after)
- Output: the drafter on the ANE against a float32 reference, LFM3 logits cosine 0.99980 and drafts
  the same 885 / 917, Gemma 4 candidate logits cosine 0.99993 and 226 / 280 (when ported). Where an
  output parts from q1, the top two logits are one fp16 step apart (0.000-0.016), and the prompt's
  drafts and q8 without drafts part at the same places (the rows run together change the rounding)
- Other conditions (the same machine; the prompt's drafts alone → the drafter; means of the 6
  prompts, tokens/s; 2026-12-10; `BONSAIAI_TEST_DRAFTER_THINK`, `_TEMP`, `_LONG`, `_MEMORY`):

  | Condition | LFM3-1.7B | Gemma 4 E2B |
  |---|---|---|
  | thinking (a budget of 1024), 400 tokens | 54.4 → **69.0** | 37.9 → **53.2** |
  | temperature 0.7 (top-p 0.95, repetition 1.05, the same seed a prompt), 150 tokens | 50.3 → **57.8** | 33.8 → **52.5** |
  | 300 tokens after a prompt of 6020 tokens of the docs | 45.0 → 43.0 | 32.1 → **36.0** |
  | an 8 GB machine's form (`m.On(8)`), 150 tokens | 46.0 → **60.6** | 35.3 → **53.0** |

  With thinking the gate holds the drafter back on no prompt, Japanese ones too, and it beats the
  prompt's drafts (Gemma 4's Japanese 0 36.8 → 48.0: the thinking is written in English). At
  temperature 0.7 LFM3's gain about halves (fewer drafts match), Gemma 4's is as greedy. After 6020
  tokens Gemma 4's drafter goes past its window of 2048 at 1.69 tokens a check, the prompt read as
  fast (1.24-1.29 s); LFM3's gate holds it back there, 4 % short. On the Neural Engine LFM3 holds
  2.60 → 2.84-2.85 GiB (the 8 GB form 1.32 → 1.59 GiB, no tier), Gemma 4 1.64 → 2.10-2.12 GiB (its
  8 GB form the same). Not measured on chips other than the M3, nor on a machine of 8 GB
- How the gate came about: the first form, against no drafts (q1), lost to the prompt's drafts on
  LFM3's Japanese 0 (55.5 against 63.1). Counting the catching-up calls in the drafter's cost held it
  back on English too (69.4 → 50.0). Carrying the means from trial to trial kept it held back after a
  story's opening (40.7 → 33.5). Trials of 8 held it back on English by mistake (50.1 → 37.8). Today's
  (16 a trial, from 32 rows of context, below 90 %) holds it back on neither English nor code

### LFM3-1.7B with Liquid AI's drafter (2026-12-23)

M3 16 GB, macOS 27.3, the load average under 4 (other sessions' tests slowed every call a third
before: 23.5 to 33 ms). The same 6 prompts, 150 tokens, greedy, no thinking; the build path in
one session for the three, the pinned exports (from the sources, `BONSAIAI_TEST_DRAFTER_CHIP=M3`)
for the rest. Tokens/s (tokens a check advanced).

| | prompt drafts | Lottolabs' drafter | Liquid AI's (two rounds) |
|---|---|---|---|
| Japanese 0 | 62.0 (1.44) | 54.5 (1.46) | 70.5 / 69.1 (2.31) |
| Japanese 1 | 51.4 (1.18) | 52.8 (1.52) | 58.3 / 56.6 (1.88) |
| English 2 | 49.6 (1.15) | 67.5 (1.95) | 81.0 / 81.3 (2.63) |
| English 3 | 43.5 (1.01) | 53.2 (1.53) | 63.1 / 56.5 (2.05) |
| code 4 | 46.6 (1.09) | 62.5 (1.83) | 94.7 / 87.4 (3.19) |
| code 5 | 50.9 (1.18) | 90.5 (2.59) | 105.6 / 98.4 (3.41) |
| mean 0-5 | 50.7 | 63.5 | **78.9 / 74.9** |

- A check of 8 rows 23.3-24.3 ms with either drafter's features or none (the five taps cost
  nothing); a block of Liquid AI's 9.0-10.8 ms (its program 7.7-8.8) against Lottolabs' 5.8-6.0.
  Over the whole vocabulary (`drafter_vocab: all`) a block took 18-22 ms (the host's top 16 of 15
  rows of 128000 logits, and a larger output layer), slower than Lottolabs' in all
- A check of 16 rows (`BONSAIAI_TEST_DRAFTER_DRAFT=16`) advanced as far (code 5: 3.41 → 3.95, the
  others within 0.05) for 25-27 ms a check: a chain past 7 drafts is rarely kept
- The Neural Engine holds 2.61 GiB without a drafter (the export without taps), 2.92 GiB with it
  (Lottolabs' 2.84-2.86); the 8 GB form 1.64 GiB
- Other conditions (the pinned exports; the prompt's drafts on the drafter's export → the drafter;
  means of the 6 prompts):

  | Condition | Liquid AI's | (Lottolabs', 2026-12-10) |
  |---|---|---|
  | 150 tokens, and the summary of 2020 tokens (6) | 48.0 → **74.0**; summary 50.3 → **53.2** | 52.0 → 65.3; 52.8 → 53.5 |
  | thinking (a budget of 1024), 400 tokens | 52.3 → **79.2** | 54.4 → 69.0 |
  | temperature 0.7, 150 tokens | 49.8 → **65.2** | 50.3 → 57.8 |
  | after a prompt of 6020 tokens: the 6 prompts; the 300 tokens after it | 49.4 → **75.6**; 41.0 → 37.3 | 45.0 → 43.0 |
  | an 8 GB machine's form (`m.On(8)`), 150 tokens | 41.3 → **67.3** | 46.0 → 60.6 |

  In the 300 tokens after 6020, past the drafter's ring of 2048, its blocks are 32 of 219 chances
  (the gate holds it back at 160, a long lookup match takes 27): 1.37 tokens a check in all, 9 %
  short of the prompt's drafts alone. Not measured on chips
  other than the M3

### LFM3-VL-2B with Liquid AI's drafter (2026-12-23)

M3 16 GB, lut8, greedy, no thinking.

- The 6 prompts, 150 tokens (`TestBlockDrafter`, the build path, two rounds; the load rose to 12
  in the first): the prompt's drafts 22.6 and 22.7 tokens/s, the drafter 33.4 and 37.4 (1.85-2.63
  tokens a check against 1.06-1.33), a check of 8 rows 44-58 ms, a block 11-15 ms. The Neural
  Engine holds 2.10 GiB without the drafter, 2.42 GiB with it
- Describing a picture (`bonsaiai-chat -m LFM3-VL-2B --image FILE "Describe this picture in
  detail." -n 150`, the 3 pictures of `tools/coreai/prebuiltcheck/testdata`, through this
  checkout's bonsaiaid, the pinned exports): before (the export without features, the prompt's
  drafts) 30.3-31.3 (a dog), 32.1-32.6 (a collage of a person), 30.2-31.5 (text); with the drafter,
  but the first call of the programs, 58.8-62.6, 50.0-59.4 and 62.0-70.1 (93 of 380, 90 of 402 and
  74 of 259 drafts kept, against 1, 7 and 1). The answer on the text picture is another (111
  tokens against 81, as right): the export with features rounds otherwise there
- `BONSAIAI_DEV=dflash=0` given to `bonsaiai-dev daemon` did not turn the drafter off in its engine

### Gemma 4 E2B with Google's MTP assistant (2026-12-24)

`google/gemma-4-E2B-it-assistant` (transformers' Gemma4AssistantForCausalLM, drafting with
SinglePositionMultiTokenCandidateGenerator) is not a block drafter: 4 layers of 256 that reuse the
model's keys and values of its last layers of each type before the shared ones (13, sliding, and 14,
full: `shared_kv_states`), drafting a token a step at one position. A step reads the model's
embedding of the token (scaled by sqrt(1536)) beside a hidden state of 1536: for a round's first, the
model's final one after the norm at the position before (`hidden_states[-1]`, the Arch param
`hidden-out`); after it, the step's own (`post_projection`). Its output layer is 2048 clusters of 128
tokens: the program gives the clusters' logits and the final norm's output, and the host scores the
4096 tokens of the 32 best against the assistant's embedding table (bf16, 262144 x 256, in the export
beside the program, `assistant.safetensors`, with `token_ordering`), on 4 goroutines.

- The model's keys and values are copied into the program's inputs as the model writes them
  (`decode.Session.CacheRow`, a round copying the positions not copied yet or written anew, 0.01 ms):
  the sliding layer's 512 positions as a ring, the full layer's last 2048 (`assistCache`; a step over
  8192 took 1.12-1.26 ms, over 16384 it is off the Neural Engine). transformers' sliding mask sees 513
  positions (pos-512 to pos) and the position of the token just picked, whose keys the model has not
  written (a refused draft's at that point, in transformers): here the 512 the ring holds before it
- Checked: the step against a float64 reference from modeling_gemma4_assistant.py, 1e-4
  (`TestAssistantMatchesReference`, failing with the mask off, RoPE a position off, or `layer_scalar`
  off); the model's rows of layers 13 / 14 and `h` against the reference
  (`TestTargetCacheRows`); the real assistant on PyTorch's inputs after a prompt of 21 tokens
  (`TestAssistantAgainstTorch`): fp16 within 0.4-0.9 %, lut8 9-12 % (so the export is fp16), the
  host's pick PyTorch's draft in both
- Estimated with PyTorch (bf16, the 6 prompts, 150 tokens): 1.65-4.05 tokens a round, a mean of 2.49
  with 7 drafts (rasyosef's DFlash2 on the Neural Engine, no gate: 2.33). Japanese 1.83-1.92 against
  1.27-1.28
- Measured (M3 16 GB, the 6 prompts, 150 tokens, greedy, no thinking, the load average under 4, the
  two drafters in turn in one session):

  | | DFlash2 (rasyosef) | Google's assistant (lut8) | Google's assistant (fp16, the default) |
  |---|---|---|---|
  | Japanese 0 / 1 | 26.1-27.7 / 26.3-28.5 | 42.1-43.5 / 37.8-38.5 | 44.5-46.7 / 41.2-41.8 |
  | English 2 / 3 | 45.8-46.0 / 35.2-37.1 | 49.0-50.4 / 40.1-42.4 | 52.3-55.2 / 43.5-45.0 |
  | code 4 / 5 | 59.7-66.6 / 80.7-89.0 | 63.5-66.0 / 66.2-68.8 | 70.6-71.5 / 71.4-75.2 |
  | mean | 48.5 / 46.3 | 50.1 / 51.2 | **53.9 / 55.9** |
  | tokens a check | 1.12-4.29 | 1.70-3.00 | 1.72-3.06 |
  | a block / a round | 11.9-14.7 ms | 8.2-9.8 ms | 7.5-9.3 ms |

  A step 0.8 ms of the program and 0.3-0.4 ms of the host's pick (one goroutine 1.5-2.3 ms), a check
  of 8 rows 33-36 ms. The Neural Engine holds 1.66 GiB, DFlash2's 2.10. DFlash2 still keeps more on
  code 5 (4.29 against 3.06 tokens a check). Not measured on chips other than the M3, nor with
  thinking, sampling or long prompts

### Gemma 4 E4B with Google's MTP assistant (2026-12-27)

`google/gemma-4-E4B-it-qat-q4_0-unquantized-assistant@27f8d204` is E2B's assistant for E4B's QAT release (2560 wide): 4
layers of 256, 2 kv heads (E2B's 1), on the model's keys and values of layers 22 (sliding) and 23
(full). The code is E2B's (`internal/chat/assist.go`, the recipe's `drafter`); the model is Google's
quantization-aware release (`gemma-4-E4B-it-qat-q4_0-unquantized`) in lut6.

- Measured (M3 16 GB, the 6 prompts, 150 tokens, greedy, no thinking; 7 drafts a call):

  | | without the assistant | Google's assistant |
  |---|---|---|
  | Japanese 0 / 1 | 16.2 / 16.0 | 25.0 / 24.9 |
  | English 2 / 3 | 15.9 / 14.8 | 31.3 / 22.5 |
  | code 4 / 5 | 15.3 / 19.0 | 38.5 / 45.9 |
  | mean | 16.2 | **31.3** (a run before: 29.0) |

  A call of the model 65 ms (8 rows), a step of the assistant 1.3 ms of the program and 0.7-1.7 ms
  of the host's pick; 1.6-3.4 tokens a check. The Neural Engine holds 3.36 GiB. A code answer of
  300 tokens with thinking (bonsaiai-chat): 37.3 tokens/s
- The measurements above are of the plain release's assistant (`google/gemma-4-E4B-it-assistant@8d0031ea`),
  the same programs. The two in turn in one session: 29.2 (plain) and 29.3 (QAT) tokens/s, the QAT one keeping a
  few more drafts on prose (Japanese 69 / 70 against 68 / 65, English 84 / 61 against 83 / 56) and a few less on
  code; the QAT one taken, the M1's too (models.yaml `chips`, its programs otherwise: lut4 MLP)
- Fewer drafts a call (programs of 7, 6 and 5 rows): 31.3, 32.1 and 31.7 tokens/s, within the runs'
  spread; the default 8 kept
- lut4 for the release trained for q4_0: against lut8, 81 % of the next tokens the same (lut6 95 %),
  a call of 8 rows 76.6 ms against 82.1: not taken. Not measured on the M2, nor with long prompts

## Think budget (`chat.ThinkLimit`, `chat.Request.Think`)

- Inside thinking (between the template's open and close marks, or a prompt `Render` ends inside
  the thinking), after `Budget` tokens without closing, the template's `End` (a "no more time"
  sentence plus the close mark; `Template.Think`; LFM3 `</think>`, Gemma 4 `<channel|>`) is fed as
  if the model generated it, Q tokens per `step`. The fed tokens go to `emit`, so streams see the
  close. A request that offers tools gets a sentence that says to call one or answer: after "must
  answer now" a small model says in words that its work is done, in the middle of it.
- Where the program that reads prompts gives no logits (`-kv`), the last tokens of `End` go
  through the one that generates, as a prompt's do: the token after `End` needs logits.
  `Generate` fails rather than pick a token from none (it picked 0, Gemma 4's `<pad>`).
- If the model opens `<think>` by itself in no-think mode, the same budget counts from the open
  mark.
- Why: an OpenCode title request (587 tokens, no tools) thought 3440 tokens for 226 s while the
  real request waited (M3, LFM3-1.7B).
- Per-model default: models.yaml `no_think` (`chat.Model.NoThink` → `Engine.NoThink`) when
  `--think` is not given (Qwen3.5-0.8B and 2B think in loops; see [llm-qwen.md](llm-qwen.md)).
- `TestThinkBudget`: `End` after the budget, fed tokens reach `emit`, logits match reading
  everything from the start within 2e-3.

## Loop detection (`chat.repeats`, `internal/chat/repeat.go`)

Why: small models go round in circles (LFM3-1.7B on "Tokyo's 23 wards": rewriting the list in
the thinking, then in the answer for thousands of tokens). With `-n 0` and a 262144 context that
can run for hours. `--rep` only weakens literal repeats.

Real answers repeat too (a draft copied fair, tests with the same setup lines, JSON keys, table
rows). The difference is how often: a fair copy is the 2nd time, a loop keeps coming back a 3rd
time and more. "Seen once before" overlaps (0.50–0.92 in loops, 0.58 in a normal thinking);
"seen twice or more" separates (normal: lines at most 7/16, 8-grams at most 50/256).

| Counter | Rule |
|---|---|
| Lines | lines with ≥ 2 words (tokens with a letter), hashed by tokens; loop when 12 of the last 16 are a 3rd+ occurrence. Lines without words (`}`, `---`, number-only rows) are not counted. Digits stay distinct (merging them stops on date and weather tables) |
| 8-grams | loop when 230 of the last 256 positions end an 8-gram seen 3+ times (loops without newlines, any period) |
| `looping` | the last 64 tokens are one pattern of period ≤ 16 |

- Thinking and answer count apart (reset at `<think>` / `</think>`): writing twice in thinking and
  once more in the answer is fine.
- In the answer: stop (`Looped`). In the thinking: close it and make it answer, as at the budget
  (`ThinkLooped`).
- Token kinds (newline, letter) are built from the tokenizer's vocabulary at the first
  generation; engines without a tokenizer count 8-grams only.
- Checked: on 24 logged normal thinkings and answers it never fires; it fires on the 23-ward
  loops. It is tuned to be late rather than cut a real answer (one 23-ward answer ran ~3700 tokens
  before it stopped).
- Tests (`repeat_test.go`, `TestThinkLoop`): 20 names cycled in shifting order found after 2
  rounds; fair copy of 40 lines, 20 tests with the same setup, 120 rows differing only in numbers
  not found; a newline-free period of 100 found after 200 tokens.

## Not adopted

- Rejection sampling (keep a mismatched draft with some probability): exact match keeps the
  distribution without correction.
- Switching between Q=1 and Q=8 by whether there are drafts: switching costs 35 ms or more.
- Q=4 for drafts: a call only 2 ms (3%) cheaper than Q=8, and 3 drafts give 10% fewer tokens a
  call than 7.
- 3..2-gram or first-occurrence lookup: 1.552 / 1.550 tokens/call vs 4..1's 1.673.
- 3 MTP drafts: fewer hits and slower on Japanese; each draft pays a head pass.
- Draft vocabulary of low IDs + kana + single kanji (`dv1`, 43618 rows): missed 説明, 計算, ```
  and fell from 82 to 67 accepted drafts, slower than the whole vocabulary.
- A default answer length cap: long answers would be cut. Loops are detected instead.
- `--rep 1.1` against loops: weakens literal repeats only.
- Counting "seen once before" for loops: overlaps with normal answers.
- Speculative decoding through AMD's prompt-chunk program: fixed cost of 4.5 decode steps a call;
  prompt lookup accepts 1.07–1.3 a call. A dedicated verify program instead
  ([amd-llm.md](amd-llm.md)).
- Removing the Core AI shim's input copy: about 0.5 ms a call (4% of a 4B step); views of the
  caller's buffer were slower.

## Open

- MTP drafts on Intel. AMD has them for Qwen4 (an export's `mtp` version, `internal/chat/iron.go`'s
  `mtpDraft`, one draft a check: [llm-qwen.md](llm-qwen.md)). The Mac's Qwen4 has them too
  (`qwen4moe-mtp`, the recipe's `routed_draft: 2`; on an M1 Japanese 8.8 to 9.8-10.3 and Go code
  8.6 to 10.7 tokens/s).
- Time to the first MTP draft after a long prompt (up to 64 calls).
- argmax over fp16 logits to skip converting 248320 values.
- Drafts at temperature 0 vs 0.1 on agent tasks; acceptance on OpenCode's long XML turns.
