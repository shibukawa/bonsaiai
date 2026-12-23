# Apple Neural Engine

[日本語](apple-neural-engine.ja.md)

Facts about Apple's Neural Engine (ANE) that hold whichever backend drives it: limits, numeric
pitfalls, prompt programs, the lock between processes and the ANE's memory. The backends are
[Core AI](apple-coreai.md) (what the commands use on macOS 27) and [Core ML](apple-coreml.md)
(best effort: the library's default and the developer tools).

## Limits

| Limit | Value | What BonsaiAI does |
|---|---|---|
| Weights per program | Core ML: 0.99 GiB runs on the ANE, 1.02 GiB falls to the CPU (M1–M3; M4 2 GB). Core AI's own limit is in [Core AI](apple-coreai.md) | Split by layers ([Core ML](apple-coreml.md)), or at the attention ([LLM engine](llm-engine.md)) |
| Any tensor dimension | 16384 fits; 16385 puts the ops on the CPU (M3), even an identity naming the output | `llm.NeuralEngineMaxDim`; KV caches in chunks of 16384 (`CacheChunks`); wide outputs, inputs and concats split |
| Weight tables (lut) | One table per 16 rows only | Pad rows to a multiple of 16 and slice back (`blocks.LinearPadded`); see [Quantization](quantization.md) |
| `gather` | Core ML: on the CPU. Core AI: `gather_nd` with int16 indices runs on the M2 and M3, not on the M1 ([below](#gather-and-run-time-weights)) | One-hot matmul; embedding rows looked up on the host; the experts' scales by `gather_nd` on the M2+ |
| ANE compile cache (system, `aned`) | LRU of about 4 GiB by bytes (3.2–4.8 GiB; about 3.5 in effect); not visible without sudo. A miss reruns `ANECompilerService` at load: tens of seconds to minutes a program | `-prefill auto` keeps one program when two would pass `compileCacheBytes` (3.5 GiB); keep what runs every step smallest. A start is good when the second **and third** starts take a few seconds |
| Parts run in turn (M1 only) | Up to 2.86 GiB held: full speed; from 2.97 GiB every call is about 12× slower (828 vs 72 ms a token). M2 runs 3.65 GiB, M3 3.96, M4 3.62 at full speed | `neuralEngineHold` = 2.8 GiB on an `Apple M1`: `-prefill auto` keeps one program if two plus the programs beside them (MTP, towers) pass it; warns when one alone does |
| Programs per process | 112 (M2, Core AI): the 113th load fails (`no ANE resources`) and Core AI silently runs it on the GPU | `coreai` counts its live ANE programs and warns near the limit. gpt-oss-20b uses about 84 |
| Call floor | About 160–175 µs a call (M2, Core AI). No switch cost seen across 112 programs | Few, large calls |
| Elementwise ops | 16–20 GB/s (sum of 3 tensors), no cliff past 2 MB (M2) | |
| 1×1 conv | Time flat up to 256 output channels, then grows (1024: 500 µs, 4.3 TFLOP/s) | No reason to split wide convs |
| Run-time weights (input arrays) | Half the speed of constant weights (26 vs 50–52 GB/s, M2) | See [MoE](moe.md) |
| Attention scores | Past about 64–68 MiB a score tensor, q kᵀ and softmax run 2–3× slower per score (Core ML) | Chunk queries (`mil.DitQChunk`), but measure first: Whisper's 90 MB was not faster chunked |

### Weight format speed (M2, Core AI, constant 4096×4096, lut tables per 16 rows)

| Format | 1 row | 64 rows | Weight elements/s (1 row) |
|---|---|---|---|
| fp16 | 742 µs | 808 µs | 22.6 G (45 GB/s) |
| int8 (per row) | 466 | 506 | 36.0 G |
| lut8 | 449 | 515 | 37.4 G |
| lut6 | 387 | 477 | 43.4 G |
| int4 (per row) | 329 | 379 | 51.0 G |
| lut4 | 351 | 382 | 47.9 G |

Minus the 160 µs floor: fp16 about 58 GB/s, int8 and lut8 about 55 GB/s (bytes decide), lut4 tops
out near 90 G elements/s. lut8 takes 0.6× the time of fp16; lut4 is 1.3–1.4× faster than lut8.

On an M3 (16 GB, 2026-12-09, `aicheck limits -only formats`), one row: fp16 1963 µs, int8 1053,
lut8 452, lut6 388, lut4 308, int4 (per row) 303 µs; fp16 and int8 are over twice as slow as on the
M2. **int4 with a scale per 32, 64 or 128 elements along K (`int4-g32` and so on, the shape of
llama.cpp's Q4_0 or FLM's Q4_K) does not go on the Neural Engine: it runs on the GPU** (one row
371–433 µs, 64 rows 1181–1202 µs). The Neural Engine's 4 bits are tables per 16 rows (lut4) or a
scale per row (int4) only.

## Ops the ANE does not run, and their stand-ins

Seen through Core ML's compute plan (Core AI's own pitfalls are in [Core AI](apple-coreai.md)). The
stand-ins are in the graphs for both backends.

| Op or form | Past what | Stand-in |
|---|---|---|
| `sin`, `cos`, `floor`, `round`, `ceil`, `mod`, `sign`, `cast` | Always | Rounding as `(v + 1536) − 1536` with 1536 an input (a constant is folded away); series after a range reduction |
| `gather` | Core ML always; Core AI with int32 indices, or on the M1 | One-hot matmul. On the M2 and M3, `gather_nd` with int16 indices runs ([below](#gather-and-run-time-weights)) |
| `reduce_sum` of exponentials | Varies by compile | Sum with a matmul by ones |
| Attention copying K/V with `tile` | Always | `SDPAGrouped` (op order alone changes placement) |
| A 262144-vocabulary `reshape`; `transpose` in the last part | That op | Reorder on the host (PLaMo 3; Gemma 4's softcap on the host) |
| `conv_transpose` (M1) | Strides 5 and 7; 8, 4, 3 run but are off | Polyphase conv |
| Dilated conv, `max_pool` (M1) | Dilations 17–48; windows 9 and 13 | Shifted copies + 1×1 conv; chains of window 5 |
| Depthwise conv (M1) | Over 4096 channels | Chunks of ≤ 4096 |
| An 8×8 by 8×8 matmul (Qwen3.5 GDN chunk) | Always | 7 products of (8×8)·(8×128) |
| (3, 39) conv + ReLU (Basic Pitch) | Always | Not solved |

## Gather and run-time weights

Looked at for mixtures of experts (2026-11-18 to 20, M1, M3 and M2, Core AI, `tools/coreai/aicheck`).
How BonsaiAI runs experts is in [MoE](moe.md).

- The ANE compiler has gather parts: the `anec` ops `gather_nd`, `dynamic_input_view`, `top_k`,
  `sort`, `param_linear`, `mx_dequant` and others (strings in the dyld shared cache). Core AI's
  primitives include `gather_nd_v1`, `gather_along_axis_v1` and `slice_v1` (begin at run time).
- Path: Core AI's primitive → MPS dialect → MPSGraph cuts out the ANE regions and asks
  `ANEValidateNetworkCreate`. Its reply per op (`support`, `errorMsg`) shows only in
  `log stream --level debug`; on the M3 it reads `<private>`.

| Op | M1 | M2, M3 |
|---|---|---|
| `gather_nd`, `gather_along_axis`, int32 indices | GPU | GPU |
| The same, int16 indices | Refused (below) | ANE, values right |
| `slice_by_index` with begin at run time | GPU | GPU |
| `matmul` with weights as inputs (fp16, or int8 + `cast` + scale) | ANE | ANE |

The M1's validation, shape by shape:

| Form | Reply |
|---|---|
| int32 indices | Incompatible element type for ANE: expected fp16, f8E4M3, si8, ui8, si16, or ui16 |
| int16, whole rows | Invalid gather axes size 1, must be 3 |
| Index (1024, 3) | Invalid gather index tensor width size 1024, must be 1 |
| Index (32, 32, 1, 3) | Invalid gather index tensor channel size 96, must be 3 |
| Index (1024, 1, 3) or (1, 1024, 1, 3): every rule met | **Cannot decompose layer on this architecture** |
| int16 begin of a dynamic slice | MPS takes int32 or int64 only (`mps.strided_slice`); the process crashes |

So the M1 has no gather on the ANE. On the M3 the ANE's gather reads about 3 G elements/s (1 M
elements 0.33–0.36 ms), a sixth of reading constant weights; one `gather_nd` a chosen item beats one
for all K (K 4: 1.53 vs 6–7 ms); an int8 table gathered K at once falls to the GPU. Gather suits small
tables (the experts' scales, embedding rows), not the experts' weights.

Run-time weights:

- M1, 8 rows × 2880 × 2880: constant fp16 0.52 ms, constant int8 0.35, input fp16 0.61, input int8 +
  cast 0.54. Copying the inputs every call: fp16 1.16, int8 0.72 (about 29 GB/s).
- A program takes **at most 5 experts on the M1** (10 run-time weight matrices): 6 jump from 5.00 to
  21.53 ms (gpt-oss shape) and 1.79 to 7.78 ms (Qwen3-30B-A3B shape). Not the count or size of inputs.
  The M2 and M3 have no such step (M3, Qwen shape top-5 / 6 / 8: 1.13 / 1.34 / 1.76 ms).
- Binding: Core AI keeps a few hundred MB of arrays bound to the ANE; past that, each binding
  reallocates (about 5 GB/s, M1). One layer of 4 layers' experts chosen at random: M1 20.83 ms against
  2.18 for constants (copying the chosen into K bound slots: 8.93); M3 4.38 ms. On the M3 the cost grows
  with the count and the size of the arrays (LFM2-8B-A1B shape: 1 layer 1.81 ms, all 22 layers,
  7.75 GB, 5.32 ms).
- Real LFM2-8B-A1B on the M3 (`aicheck moeserve`, `tools/ref/lfm2moe_ane.py`): experts per-row int8,
  scales by `gather_nd`, every layer's experts held. 48 tokens the same as the bf16 reference, KL
  0.0019, 99.0 % of experts the same; a layer and row: router 0.33 ms + experts 2.7–3.0 ms.
- 4-bit experts lose to int8 (1.7–2.6 ms a layer, M3): two codes in int8 taken apart with `floor_div`
  8.7–11 ms and NaN on the ANE; int4 arrays with `blockwise_shift_scale` on the GPU; int4 cast 85 ms;
  MX constants and inputs not on the ANE; a uint4 code with a table 49 ms an expert. So gpt-oss-20b's
  experts run on the CPU ([Core AI](apple-coreai.md)).

## Numeric pitfalls

The placement report does not show wrong values. Compare on the ANE against a CPU run of the same
program.

### Hardware rules (M2, Core AI, `aicheck rules`; Core AI's CPU has none of them)

| Rule | Detail | What BonsaiAI does |
|---|---|---|
| A linear's or conv's sum must stay under 2^15 | 32768 gives Inf (32256 right), **partial sums too** (+1/−1 halves of 1024 inputs: sum 0 but Inf). `reduce_sum` is right to 51200 | Range control (MaxScaled, residual scales). The per-row int8 overflow below is likely this rule |
| Slice of the last axis starting at 1..14 mod 32 | Values over 4094 become Inf. Starts 0 and 15–31 right; other axes unaffected | `aicheck lint`, `BONSAIAI_DEV=ailower.notes=1`. Of 27 exports only LFM2-8B-A1B's top-4 routing weights (≤ 1) hit it: harmless |
| softplus fused as log(1 + exp(x)) | 0 for x > 10.4 | `relu(x) + log(1 + exp(−|x|))` |
| Tiny products inside a matmul | Dropped below about 2^-16 (fitted on attention data; products of 1e-6 summed over 512 give 0). Elementwise mul keeps them. In attention's `matmul(e, v)` with small values it erased the many lightly weighted keys (o off by up to 79 %, see [LLM engine](llm-engine.md)) | Scale up, divide later: the split form's attention multiplies e by 1024/l before the product |
| matmul with inner dimension 1 | (1,8,M,1)·(1,8,1,128): M = 1 rel. error 0.28; M = 64 right | Written as a mul (outer product) |
| Activations as 33-point piecewise lines | sigmoid, silu, tanh, gelu max rel. error 0.0009–0.0016 | See below |
| Division by a constant | Fine as a product | Lowered as `x × (1/c)` |

### Activations

- The ANE's `silu` is 1.4 % off, worse on small tail values; `x · sigmoid(x)` gives the same values.
  Use `blocks.SiLU` (`x / (1 + exp(−x))`) and `builder.softplus` everywhere. KL against PyTorch fp32
  (English / Japanese, M3): LFM3-1.7B lut8 0.058 / 0.012 → **0.022 / 0.0048**; PLaMo 3 Translate 2B
  lut8 0.0067 / 0.0069 → **0.0053 / 0.0042**; Qwen3.5 (silu + softplus) 0.33–0.76 → 0.005–0.007. Cost:
  a 3790-token prompt +9 %, a generation call +3 %.
- `sigmoid` through a deep CNN drifts (RTMDet-s, 80 SiLUs: box 98 px off vs 7.5 on the CPU). Write it
  with exp (`onnx.Program.ExpSigmoid`).
- The tanh `gelu` is fine (Gemma 4: no change when rewritten).
- **Two activations of one program must be laid out the same way** (M1, `coreai-build`'s h13g
  programs; known-issues 16). The h13g compiler keeps one kernel for all the activations with the
  same constants (the exp and the inverse of every sigmoid and silu, the tanh of every gelu) and
  gives it the size of the last one. An activation over a tensor laid out with its rows as
  channels reads a set of coefficients a channel (8 or 16 × 128 bytes), one over a `Linear`'s
  output a single set: when the last one is of the second kind, the first reads past the kernel,
  and the M1 never ends the first call (or its finishing service crashes). `llirtasks -check`
  reads a compiled program for such tasks; `bonsaiai-dev prebuild` refuses one. What the builders do
  (2026-11-27, every part of Qwen3.5-0.8B, LFM3-1.7B and Gemma 4 E2B then has none):
  - an activation over heads `(1, rows, heads, dim)` is applied before the reshape into heads,
    over `(1, rows, heads·dim)` (Qwen3.5's `silu(z)` and the sigmoid of its attention's gate);
  - a gate of a few values a row (16 heads) is repeated to 64 values, activated, and cut back
    (`blocks.WideAct`: Qwen3.5's `beta` and decay, LFM3's attention gate). A reshape to
    `(rows, 1, 1, n)` is not enough for these;
  - Gemma 4's gate of the per-layer inputs runs its gelu and the product with the inputs over
    the transposed tensors `(1, n, rows)`, the gate's values as channels like the MLP's
    (`gemma4`'s `builder.gate`). Applying both gelus over `(rows, 1, 1, n)` also left no such
    task, but moved the MLP's 6144 values out of their channels and cost 20 to 27 % a call.

  Time of a call on the M1, compiled on the device, before and after (ms; 8 rows, 128 rows):
  Qwen3.5-0.8B `model.part2` 3.23 → 3.13, 10.69 → 10.64; LFM3-1.7B `model.part2` 3.75 → 3.78,
  10.93 → 10.79; Gemma 4 E2B `model.part2` 3.65 → 3.75, 9.99 → 8.77, `model.part5` 5.06 → 5.09.

  The h13g compiler alone does this: the same parts before these changes, compiled for h14g to
  h17g, have no such task (`model.part2` of the three models), nor do the 790 h14g and h15g
  prebuilt programs of the image models that were read.

### Values

- **Per-row int8 overflows on large outputs**: the ANE multiplies the int8 codes and applies the row
  scale after, so an output of 13000 (Qwen3-VL-8B at the attention sink) became NaN. lut8
  dequantizes to fp16 first and is right.
- Values near fp16's limit (SANA 1.5 `<bos>` row 38 000; SpectroStream up to 1.2e7) give NaN on the ANE
  only. When a norm follows, scale the linear by 1/64; otherwise power-of-2 scales.
- A constant scale next to a linear is folded into its weight, which can push products under fp16's
  normal range (T5's outlier rows: cosine 0.36). Multiply the projection's output instead.
- Fill padding rows with real tokens (an eps of 0 in fp16 gave NaN).
- A one-row computation that every later layer reads (a timestep embedding) drifted up to 1 %;
  compute it on the host in float32.

### How to check

1. Compare the same program on the ANE and on the CPU (`BONSAIAI_DEV=coreai.units=cpu`,
   `BONSAIAI_DEV=coreml.units=cpu`), per position (KL of logits, or cosine), counting padding apart.
2. Compare with the reference run in fp16 before hunting a cause. If HF's fp16 drifts as much, the
   port is not wrong (Whisper's encoder: an attention sink at silent positions, not an ANE error).
3. Convert the first N layers (`bonsaiai-dev convert -layers N`) and find where the drift starts.
4. Bisect a graph op by op between the ANE and the CPU interpreter (`TestBisect` in
   `internal/vision/detect`), or move one part at a time to the CPU.

`bonsaiai-dev check` on the CPU does not show any of these.

## Prompt programs

Reading weights dominates a call: 64 rows cost 1.06× of 8. So the prompt program reads more rows
per call and computes logits for the last row only.

- Paged models read prompts at `pagedPrefillSeq` = 128 tokens a call (`…-q128-last`). Unsplit
  models keep 64 so the key axis stays ≤ 16384. Intel keeps 64 without `LastRow`.
- `llm.Options.LastRow` (LFM3, Gemma 4): the last row is taken by a product with a one-hot input
  `last` (gather is off the ANE on the M1 and with Core ML), so y is (1, 1, vocab).
- Gemma 4 with KV sharing: from the first shared layer on, all layers run on one row (`attendOne`).
- Numbers on Core AI are in [LLM engine](llm-engine.md).

## Lock between processes

Two processes using the ANE at once froze an M1 (predictions never returned, unkillable processes,
back after about 20 minutes). So:

- `llm.OpenDevice` takes an exclusive flock on `bonsaiai/neural-engine.lock` in the user cache for a
  Core AI or Core ML device and holds it until the process ends. The file is always in the user's
  cache (`~/Library/Caches/bonsaiai`): a process on another cache (`BONSAIAI_CACHE`) waits for the same
  lock (until 2026-11-26 it lay under the cache, and a session with a cache of its own ran on the
  ANE beside another). The second process prints
  `waiting for the Neural Engine: process N (NAME) is using it …`. Tools that open a provider directly
  take `llm.LockNPU`.
- After taking the lock, `settle` waits until the previous process's programs are gone from the ANE
  (`mem.NPUWired`, polled every 0.1 s, up to 30 s). The holder writes the non-bonsaiai share it found
  (`base N`) as the file's second line.
- Why: a process's programs stay on the ANE after it ends (up to 7 s on a busy machine); a process
  that loads meanwhile may fail (`Request cancelled`). Another process compiling can also make a
  working program fail.
- The lock cannot be skipped (`BONSAIAI_NPU_LOCK` was removed on 2026-11-22). Other sessions may
  hold it for hours: queue ANE work.
- A process started by one that holds the lock runs under it (`BONSAIAI_NPU_LOCK_FD`, the lock
  file's descriptor passed on: `tools/coreai/aicheck locked CMD`). The lock is not skipped: the
  parent keeps it, so that no other session takes the ANE between the commands of a series.

## Neural Engine memory

- Weights on the ANE appear in neither the process's RSS, its footprint nor `aned`. They are kernel
  wired memory under `com.apple.driver.AppleH11ANEInterface`. `mem.NPUWired` reads it with
  `mach_memory_info` through purego (no root), finding the zone by name. Idle: 144–192 KiB.
- It is the whole machine's value: measure with the lock held.
- The same weights in two programs (Q=8 and Q=128) are held twice: LFM3-1.7B lut6, 2.43 GiB
  (1.21 GiB × 2).
- A program compiled just now is not on the ANE right after loading; it comes on at its first call.
  `bonsaiai-chat` logs "the Neural Engine holds N GiB", adding "so far" when it is under half the
  weights.

## Ideas brought over from AMD's FastFlowLM (checked on Qwen4-35B-A3B)

Of the [FastFlowLM comparison](amd-flm.md), the ideas that hold for the ANE too, as an NPU a little
apart from the CPU, were checked on Qwen4-35B-A3B (experts on the CPU in `2bit`, the Neural
Engine's parts in lut8) on 2026-12-09. The machine: an M3 of 16 GB, macOS 27.2, with the usual
applications open, 4.7–6.4 GB of swap, and almost no budget to wire experts (memory pressure:
`budget 4.3 → 0.0 GB`). Every measurement ran under one lock, so that no other experiment on the
machine overlapped it.

Most of FLM's speed (an array that is never configured again, fewer submissions) is what Core AI
does already: nothing to bring to the ANE. A dense model's step is its weight reads (an M1's
LFM3-1.7B: 26.8 of 31.2 ms, [performance](performance.md)). Routing on the device cannot be done
either: no way is seen for a core of the ANE to rewrite DMA descriptors.

| Idea (FLM's section) | What was checked | Result |
|---|---|---|
| A. In a prompt, the CPU's experts and the ANE's parts overlapped a few chunks apart (§2) | Already in main (`chain`'s `tier.runMany`, `moe.pipe`; on an M2, 3211 tokens 44.0 → 35.4 s). A prompt of 4143 tokens, `moe.pipe=0` and the default 4 in turn, 3 times | **No difference on an M3 of 16 GB**: off 90.3 / 102.4 / 88.6 s, on 104.9 / 108.9 / 72.3 s. The experts take 56–99 s and read their file 19–29 GB over in the 4143 tokens (the pack is 12.3 GB). Overlapped, an expert row takes 0.38–0.60 ms rather than 0.33–0.43, which undoes the ANE time hidden. It pays where the experts fit in memory |
| B. The ANE's parts in 4 bits (§7, §9) | `TestWeightFormatsOnQwen4` (`internal/chat/weightquality_darwin_test.go`): 2048 tokens of the docs (1792 in 32s, 255 one at a time), logits against lut8. lut8 and lut6 in turn, 3 times | **lut4 not adopted**: KL mean 0.415 (worst 5.07), the same top token 198 / 255, perplexity 4.872 → 6.116 (+26 %), 6.80 tokens/s (lut8 6.88). **Nor lut6**: KL 0.091 (worst 1.50), 224 / 255, perplexity 4.964 (+1.9 %). Generating, lut8 6.88 / 5.57 / 5.59 / 5.90, lut6 7.29 / 5.34 / 3.91 / 5.94 tokens/s: lost in the spread. The ANE's weights shrink by only about 0.5 GiB of 2.11, and a step is the experts' reads. lut8 run again gives the same values (KL 0). Fine scales along K as Q4_K's do not go on the ANE ("Weight format speed" above) |
| C. A strong drafter (DFlash 2; FLM's Inkling 2 12.3 → 30.2 tokens/s) | The unofficial `RadixArk/Qwen4-35B-A3B-Dflash2` (5 layers reading the features of layers 19 / 23 / 27 / 31 / 35) ported to one Core AI program (0.36 GiB, 13–16 ms a block), Qwen4's export given the feature outputs (`tap_K`) and a program checking 8 rows (`sr-q8`) (a trial, not merged). The drafter on the ANE against a float32 reference: candidate logits cosine 0.99990, drafts the same 227 / 280. 6 prompts (2 Japanese, 2 English, 2 code) × 150 tokens with q1, q8 without drafts, LookupDraft and DFlash2, twice in turned orders | **Not adopted**: a check advances 1.97 tokens in Japanese, 2.00–2.42 in English, 3.75–4.55 in code. But a call of 8 rows costs about 2.5–3.5× one of q1 (339–613 ms against 127–207): the ANE's parts only about 1.5×, but the 8 rows choose different experts and the CPU's experts go from 1 row a layer to 7.7–8.0 (215–468 ms). It pays only past about 3 tokens a call: DFlash2 is 1.1–1.3× q1 on code (6.02–7.41 against 5.45–6.79 tokens/s) and 20–45 % slower on Japanese and English (4.02–5.61 against 4.86–7.94). LookupDraft (1.03–1.29 tokens a call) is slower on all. With real features the residual stream reaches 18,000–128,000, past fp16, so the drafter holds it at 1/16. On dense models it pays ("DFlash-style drafts on dense models" below) |
| D. The next token's first-layer experts brought in during the output layer (§2, "hide the next work under the output layer") | At the last layer, read in the first layer's experts of the token before that are not wired (a trial, `moe.wrap`). 6 prompts × 150 tokens, off and on in turn, 3 times | **Not adopted**: of the first layer's experts out of memory, 21.4–22.4 % were brought in in time (1514–1590 of about 7100): the next token picks the same first-layer experts only about a fifth of the time. Generating, off 4.97 / 6.08 / 6.17, on 5.63 / 6.53 / 5.97 tokens/s (means of the 6 prompts): no difference. A fifth of one layer's misses in 40 is under 1 ms a token |

### DFlash-style drafts on dense models

C checked on dense models, without experts (M3 16 GB, 2026-12-09, trial code). Since then the
default for LFM3-1.7B and Gemma 4 E2B (with a gate against the prompt's drafts,
[Decoding](llm-decoding.md#block-drafters)); the figures below are the trial's. Measured as for Qwen4
(6 prompts × 150 tokens, greedy, no thinking; q1, q8 without drafts, LookupDraft and the drafter in
turned orders, twice, under one lock).

**Gemma 4 E2B** (`rasyosef/gemma-4-E2B-it-dflash2@6eb3ade2`, Apache-2.0, speculators' DFlash2, 0.32 B):
**it pays**.

- A call of 8 rows takes 33.2–34.5 ms, about the same as q1's 31.3–32.8. The drafter takes 11.6–12.7 ms
  a block; a checking step is about 46 ms (about 1.4× q1), so it pays past about 1.4 tokens a call.
- Generating: code 76–106 tokens/s (2.4–3.3× q1, 3.57–4.84 tokens a call), English 41–51 (1.3–1.6×,
  1.90–2.31), Japanese 27.4–30.6 (about q1's 30.7–32.2 or a little slower, 1.25–1.38). LookupDraft
  31.7–39.1.
- The drafter reads the states into layers 3 / 13 / 23 / 33 (= the outputs of layers 2 / 12 / 22 / 32,
  after the PLE and `layer_scalar`; checked in speculators' and vLLM's sources). Its output layer is the
  whole vocabulary (262144 rows: dv2's would keep 22 % and miss code and English). +0.465 GiB on the
  Neural Engine.
- Layers 23 and 33 are among the KV-sharing layers, which the prompt program (q128-kv) computes for its
  last row only. Computing every row makes a prompt of 2020 tokens take 1.31–1.37 s rather than
  0.37–0.42, and generating drops to 26.8 tokens/s while the drafter reads the 2020 rows 8 at a time
  (322 calls). Starting the drafter's context from the generated rows instead (`dflash.prompt=gen`):
  0.42 s and 41.7 tokens/s (q1 30.5–30.8; 1.97 tokens a call; measured once). That is the better way.
- The drafter on the ANE against a float32 reference: candidate logits cosine 0.99993, drafts the same
  226 / 280. The output equals q8's without drafts on 6 of 7 prompts (the other parts where
  LookupDraft's does: the number of rows changes fp16 rounding).
- Limits: the full layer's context is cut at 2048 positions (all of it in training). Japanese was
  hardly in its training data and is drafted badly.

**LFM3-1.7B, Liquid AI's own** (`LiquidAI/LFM3-1.7B-DFlash2@2e542886`, LFM Open License, 0.34 B,
DFlash2 with a block of 16): **it pays more**, and is LFM3-1.7B's drafter since 2026-12-23.

- M3 16 GB, 6 prompts of 150 tokens, the load average under 4: the prompt's drafts 50.7, Lottolabs'
  drafter (below) 63.5, this one 74.9–78.9 tokens/s (Japanese too above the prompt's drafts). It
  advances 1.9–3.4 tokens a call (Lottolabs' 1.5–2.6) for 9–10 ms a block (program 7.7–8.8) over
  `dv2`'s 40464 rows; over the whole vocabulary a block took about 20 ms. +0.30 GiB on the Neural
  Engine. A check of 16 rows advanced as far and cost more. Its runtimes' tree of 15 drafts is not
  ported ([llm-decoding.md](llm-decoding.md), block drafters)

**LFM3-1.7B** (`Lottolabs/LFM3-1.7B-DFlash-Drafter@12fd1c5b`, LFM Open License, 0.16 B, its own 3
layers, until 2026-12-23): **it pays**.

- A call of 8 rows takes 22.5–22.9 ms, about +2 % over q1's 22.0–22.5 (far below the +17 % measured
  with Core ML). The drafter takes 5.6–5.9 ms a block (its program 5.2–5.5, the host about 0.4): 28.3 ms
  a round, so it pays past about 1.28 tokens a call.
- Generating (means of 2 rounds): q1 45.4, q8 without drafts 44.4, LookupDraft (today's default) 51.9,
  **the drafter 64.6 tokens/s** (1.42× q1, 1.25× LookupDraft); by prompt 51.9–92.6 (92.6 on one code
  prompt). It advances 1.47–2.63 tokens a call, 1.76 on average (LookupDraft 1.16), below the author's
  2.34 (teacher-forced, on other hardware). On one Japanese prompt LookupDraft is faster (63.4 against
  51.9). The author's runtime uses LookupDraft when the n-gram matches 3 tokens or more and the drafter
  otherwise (the combination not tried).
- The drafter reads the outputs of layers 2 / 12 / 23 (from 0, after the FFN's residual add, no norm),
  RMS-normalised without weights. Its output layer is the target's embedding cut to 65536 tokens. lut8
  (the output layer lut6r): 0.24 GiB, +0.24 GiB on the Neural Engine.
- The drafter on the ANE against a float32 reference: logits cosine 0.99980, drafts the same 885 / 917.
  Where the output parts from q1, the top two logits are 0.000–0.016 apart (one fp16 step), as they are
  for q8 without drafts and for LookupDraft.

As checking 8 rows costs about what q1 does, on a dense model it comes down to the tokens a check
advances and the drafter's cost: LFM3's drafter is small (26 % of q1) and pays from 1.28 tokens,
Gemma 4's is 37 % and pays from 1.4.

For A–D on Qwen4, what decides is that on 16 GB the experts' reads take most of a step (61–76 % of a
layer's rows wait for reads, 2.3–3.5 ms a layer). The next layer's guess has 21 % of the experts run
in its top 2 (61 % in its top 8).

## Not adopted

- A 2.8 GiB budget on every chip: M2+ would lose prompt programs. Only the M1 loads fewer.
- `x · sigmoid(x)` for silu: same values as the ANE's `silu`.
- The exp form of `gelu` (Gemma 4): no change. The exp form of the VAE's silu in Anima: no change in
  images, VAE 15–20 % slower (Core ML; Core AI's export takes it all the same, as `coreai-build` fails
  on the native one: docs/design/image-apple.md).
- Prompt calls of 256 tokens: no faster than 128, heavier to load.
- Splitting attention queries by default: no gain on Whisper's 90 MB scores.

## Open

- Why two processes at once freeze the ANE. Intel and AMD were not tried; the lock is Apple only.
- Size and location of the system ANE compile cache (needs sudo). `bonsaiai-dev probe cache` results:
  the M2's are in [Core ML](apple-coreml.md); the M1, M3 and M4 are not measured.
- Which shapes at the 16384 limit fall to the CPU and which stay.
- The ANE's memory beyond weights (KV, intermediates) is not told apart.
- M1 Pro / Max / Ultra hold limit (taken as the M1's).
- `silu` rewrite not measured on LFM3-VL / Audio / Omni / d1, their towers and TTS.
