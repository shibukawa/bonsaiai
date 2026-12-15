# Qualcomm's Hexagon NPU (QNN, HTP)

[日本語](qualcomm.ja.md)

The entry point for what running on Snapdragon's NPU has taught us: its specifications and limits, the HTP's fast and slow operations, numerical traps, the lowering's rules, the runtime settings, power and the measuring tools, in one place. The detailed tables and their history stay in their own files, linked from here.

- The software layers and the license of what is distributed: [architecture.md](architecture.md), Qualcomm
- Speed and power of each change that paid: [performance.md](performance.md), "Language models: Qualcomm"
- Weight formats and A16W8's accuracy: [quantization.md](quantization.md), "Qualcomm Hexagon NPU (QNN, HTP)"
- The packages (`qnn-ARCH`), what they hold and their keys: [distribution.md](distribution.md)
- A model's values and versions (`qualcomm:`): [../model-recipes.md](../model-recipes.md), Qualcomm

## 1. Machine and software

| | |
|---|---|
| Development machine | Snapdragon X2 Plus (X2P42100, Hexagon V81, 8 MB VTCM, 32 GB, no efficiency cores) |
| NPU driver | qcnspmcdm 30.0.220.11010; the HTP through the Hexagon NPU Runtime Driver (HNRD) 2.41 |
| Front end | `QnnHtp.dll` 2.52 (QAIRT 2.52.0.261104), translated by Bao into `internal/qnn/qnnhtp` and linked on windows/arm64 (`noqnnbao` leaves it out; `BONSAIAI_QNN_LIB` names one) |
| Calls | QNN's C API through purego (`internal/qnn`), no cgo |
| ggml-hexagon | Most models run on llama.cpp's Hexagon backend instead ([qualcomm-hexagon.md](qualcomm-hexagon.md)): GenieX v0.13.0's libraries, zipped after the release's `bonsaiaid.exe` and extracted at first use under `%LOCALAPPDATA%onsaiai
ative`. They need the Visual C++ runtime (MSVCP140.dll; the [redistributable](https://aka.ms/vs/17/release/vc_redist.arm64.exe)); without it, or with `BONSAIAI_DEV=ggml=off`, those models run on QNN as before |
| Not tried | Snapdragon X (V73); Linux (HNRD is Windows only: Linux needs QAIRT's runtime, FastRPC and the CDSP firmware) |

- Without `QnnHtpV*Stub.dll` beside it, `QnnHtp.dll` switches to HNRD (the driver's `HTP\HtpUsrDrv.dll`), so the stock driver is all it needs. The device is offered only when the driver store holds `HtpUsrDrv.dll`
- **No Go callbacks into QNN**: Go's `callbackasm1` on windows/arm64 does not save F8–F15 (golang/go#82503). A logging callback corrupted QNN's floating-point state and reading a context back failed with "invalid hash bucket count". The logger has no callback; nor does any completion notice
- The work is graphs: QNN's operations (`qti.aisw`) are added and HNRD compiles them at `QnnGraph_finalize`. HNRD refuses custom op packages, so there are no kernels of our own. A graph executor like Intel's: programs are lowered from Core ML's MIL (`.mlpackage`) by `internal/qnn/qnnlower`

## 2. What HNRD 2.41 takes and refuses

| What | Result |
|---|---|
| `FullyConnected` weights: fp16, int8 with a scale a row (`AXIS_SCALE_OFFSET`), int4 with a scale a row (`BW_AXIS_SCALE_OFFSET`) | Taken |
| Scales by block (`BLOCK`, `BW_FLOAT_BLOCK`), LPBQ (`BLOCKWISE_EXPANSION`) | `NOT_SUPPORTED` (though the HTP op documents list them) |
| `FullyConnected` with a 16 bit integer input and an fp16 output | `MEM_ALLOC` at finalize: the output needs a range too |
| `MaskedSoftmax` | `MEM_ALLOC` at finalize |
| fp16 `RmsNorm` | Needs its beta input (a zero one) |
| `FP16_CLAMP_OVERFLOW` | Not taken |
| `QnnGraph_executeAsync`, a context's async queue depth | `NOT_SUPPORTED`; "Unsupported Qnn Context config option type: 3" |
| Profiling by operation (the detailed level) | `QNN_GRAPH_ERROR_SET_PROFILE`; only a graph's whole time |
| Performance votes: burst and RPC polling | Work; powersaver, balanced and high change nothing |
| `MatMul` weights as [in, out] | 129 GB/s seen once, never again: not the default |
| An input of the graph (4 MiB and more) that an add reads late, Anima's residual stream (1, 4096, 2048) added to at a block's end | `MEM_ALLOC` at finalize. A Reshape or Cast of the input is folded away and fails too; a product by 1 first does not (`qnnlower`'s `copyInputBytes`) |
| Three contexts of Anima's VAE stages at 1024 x 1024 at once (about 0.94 GB each) | "Failed to find available PD", err 14001 at reading back; two are fine |
| Context tensors (`QnnTensor_createContextTensor`: a weight graphs of one context share) | `NOT_SUPPORTED`. Two graphs of one context over the same weights hold them twice (64 MB of weights, a 128 MB binary): sizes of an image model cannot share their weights so (`TestShareWeights`) |
| Reading a context back | About 1.1 s for Anima's DiT group of 305 MB (int8), 1.5 for 567 MB (fp16): the accelerator's part 0.63 s, the host's 0.45 (`TestLoadProfile`). Four at once 0.6 to 0.85 of one after another |
| Saving and reading back contexts | Work (context blob 3.3.3); checked with `QnnContext_validateBinary` as read, compiled again when refused |

- A context run right after its compile may fail to allocate a later graph's weights ("Could not allocate persistent weights buffer", then `GRAPH_DOES_NOT_EXIST`): a compiled context is read back from its binary before it runs. `Failed to map buffer` still shows in the log while a model compiles (it runs once read back)

## 3. Numerical traps

- The HTP's `exp` is 5 % off above e^7, and Qwen3-0.6B went NaN within 4 layers: `blocks.SiLU` is lowered as x · `Sigmoid(x)`
- MIL's RMSNorm (a mean of squares) was 1 % off where a head norm's mean (6e-6) is below fp16's normal numbers: lowered to QNN's `RmsNorm`
- The integer path (16 bit activations) is weak against wide activations: Qwen3-0.6B has a 6388 and falls (KL 0.12 / 0.61), so it stays fp16. Only LFM3's family is int8 (model-recipes.yaml `qualcomm.convert`)
- LFM3-1.7B does not hold 4 bit weights: its MLP in int4 by row KL 1.99, g128 0.68, one layer alone 0.08. Its weights are already near Gaussian and a Hadamard rotation does not help. The output layer alone in int4: KL 0.015 → 0.035 and no faster
- One layer's error is 2e-4 in fp16 and 3.5e-4 in int8 and int4: the HTP's arithmetic, not the encoding
- The HTP's `LayerNorm` and `RmsNorm` keep rows of values to 8500 at the same error (2e-4 against float64; `TestLayerNormRange`): unlike the Neural Engine's fp16 squares they need no division by the row's largest magnitude first

- gpt-oss-20b's residual reaches 41540 (layer 6's experts' output on a prompt's first token). Two of the HTP's fp16 operations then fail, found by comparing each part with the CPU interpreter (`TestPartsAgainstCPU`: `BONSAIAI_TEST_QNN_PARTS_OUTLIER`, `_QK`, `_CAUSAL`, `_EXTRA` for values inside):
  - The norms' guard x / (max|x| + c): the HTP divides 128 rows by a reciprocal, 1/41536 is under fp16's normal range, and the row became NaN (from about 20000; one row of a program of 1 token held). Lowered as x · rsqrt(d) · rsqrt(d)
  - The attention's exp of scores masked by -1e4: Inf once q and k were large (spreads of 4 and 20), so l and o NaN. Lowered as exp(max(x, -64)), the same in fp16
  - The first for gpt-oss alone (`qnnlower.RootDivide`), the second for gpt-oss and Gemma 4 (`qnnlower.ExpFloor`, below), by the programs' metadata or, for the attention and mass programs, which have none, their description's title, so that no other model's compiled programs change; their compile cache key takes them (`rootdivide` for gpt-oss, `expfloor` for those of `ExpFloor` alone)
  - Before them, a prompt read in one call wrote NaN into the caches and the answer was tokens repeated; a program of 1 token a call was right ("The capital of Japan is" → " Tokyo.")
- The HTP's `exp` returns NaN or Inf, not 0, for inputs of about -1e4 and below (2026-12-04: the same scores with the mask at -5000 were right, at -9900, -10030 and -12000 NaN; not even monotonic). The mask's -1e4 less a row's largest score lands there. Gemma 4 does not scale its scores (it norms q and k instead), so even a small synthetic model had l and o NaN at the second key of a chunk, and the answer with them (`internal/llm/gemma4` `TestQNNPaged`; each output of a program against the CPU interpreter: `qnnlower` `TestPartsAgainstCPU`, a run's inputs through `BONSAIAI_TEST_QNN_PARTS_INPUTS`). exp(max(x, -64)) for Gemma 4 too (`qnnlower.ExpFloor`). After it the synthetic model's next tokens all match the CPU's, its logits within 0.026

## 4. Fast and slow operations

HNRD gives no time by operation, so these are the times of graphs cut after N operations (`qnnlower.CutOps`) and `internal/qnn`'s tests, with burst or RPC polling.

| Operation, shape | Time | Lesson |
|---|---|---|
| fp16 weights read (`FullyConnected`, 1 row, 8 × 4096²) | 87–95 GB/s (122–127 once) | A token's floor is reading the weights |
| int8 weights, fp16 activations | 1.2 × fp16 even at optimization 3 | Bound by the expansion; slower than fp16 at the default compile |
| **int8 weights, 16 bit activations (A16W8)** | 8 layers of 2048→7680→2048 in 1.32 ms (fp16 2.62) | Half the bytes at the read's floor: twice fp16, even at the default compile |
| A gated MLP of 128 rows kept in 16 bit integers (its Sigmoid and products too) | 4.67 → 1.38 ms a layer | Slower at 8 rows (4.0 → 4.6 ms): from 64 rows only |
| `ReduceMax` over 8192 keys (128 rows × 16 heads) | about 22 ms | Never ask for a row's max; the log-sum-exp two chunks' merge needs is dear |
| `LogSoftmax` over 4096 keys | 27.8 ms | Likewise |
| `Softmax` and the two products with keys and values (128 rows × 8192 keys) | 4.8 ms | One chunk's attention as one Softmax (`paged.Single`: 47.7 → 10.4 ms) |
| One elementwise op over the scores (same shape) | 4–5 ms | Fewer passes |
| A reshape of the scores | One pass | Keep them by kv head (10.4 → 7 ms) |
| fp16 elementwise over 128 × 7680 | [128, 7680] 330 µs, [1, 128, 1, 7680] 70, [1, 16, 8, 7680] 30 | Shapes differ tenfold, but laying the whole program out so did not speed it |
| Products of two activations (attention, 8 rows × 8192 keys) | 1.4–1.8 ms for two (0.2 to read them) | Repacked every call |
| Sums of shifted taps (7 slices, 7 products, 6 sums) | one `DepthWiseConv2d`: a 128 row part 9.54 → 9.10 ms | |
| One `Quantize` for the linears of one input | No change | The compiler already shares it |
| A call's end without polling | About 1.5 ms late (attn512 0.35 ms polled, 2.26 not) | Fewer calls a step, or poll |
| Copying inputs and outputs | About 0.27 ms for 8 MB | Cheap already; shared memory 0.57 → 0.30 ms |
| GELU over (1, 4096, 8192) after a linear | 366 ms over three dimensions; over (1, 64, 64, 8192) fused into the linear (23 ms the two) | Elementwise operations over many rows in four dimensions (section 5) |
| fp16 linear 4096 × 2048 → 2048 (8 layers) | 37 ms `FullyConnected`, 29 `MatMul` (7.4–9.5 TFLOP/s); A16W8 31 ms | Many rows are bound by the arithmetic: integers do not pay there |
| `LayerNorm` over (1, 4096, 2048) | 1.7 ms; 5.4 with the division by the row's largest magnitude before it | Section 3 |
| Self-attention of 16 heads × 4096 patches of 128 | 37 ms in chunks of 512 queries; 256 to 4096 alike | |

- Quantized weights with fp16 activations pay only at the compiler's optimization level 3. The integer path gains from it too (LFM3-1.7B's short answer 36.4 → 42.9–44.1 tokens/s)
- Programs over short chunks beat one program reading a large chunk: the shortest is 512 (`GraphNPU.ShortestChunk`: 8192 alone 11.1, from 512 15.3 tokens/s; 256 the same)

### A mixture of experts: the chosen expert's weights (2026-12-03)

The host picks a token's experts (llm.Routed), so the HTP must read weights it learns of at run time. With the stock HTP of HNRD 2.41 (no DSP code of our own) none of the ways reads them at the speed of weights held in a graph. LFM2-8B-A1B's shape: an expert is a SwiGLU of 2048 × 1792 (11 MB in int8), 4 of 32 a token; one row (a generated token), optimization 3, RPC polling (`internal/qnn` `TestDynamicExperts`, `TestSwitchedExperts`, removed from the tests with the conclusion below; they are in d1fbf562).

| A layer's 4 experts (44 MB of int8) | 1 row | 16 rows | Note |
|---|---|---|---|
| Held in the graph (int8 a scale a row, fp16 activations) | 0.92 ms | 1.22 ms | Every expert a graph of its own, or graphs of every choice: not a way |
| Held in the graph, fp16 | 1.00 ms | 1.11 ms | |
| Inputs in shared memory, int8, 16 bit activations | 2.45 ms | 2.68 ms | Repacked every call, it seems (16–18 GB/s) |
| Inputs in shared memory, fp16 | 5.22 ms | 5.37 ms | |
| Inputs, int8 `Dequantize`d to fp16 first | 10.9 ms | 12.2 ms | |
| Inputs, int8, fp16 activations | — | — | Finalize took 13 min at 16 rows |
| Every expert in the graph, the chosen one by `Gather` (16 bit activations) | 4.63 ms | 5.94 ms | Slower than inputs |
| The same, fp16 activations | 3.96 s | 63 s | A path off the HTP's |
| CPU, MXFP4 (`experts.Host`, NEON, 8+ cores) | 0.29–0.40 ms | | 22 layers 6.3–8.9 ms a token; 128 rows a layer 10.5–11.9 ms with I8MM (SMMLA), 21–27 without (measured with `TestHostTimeLFM2`, removed from the tests; it is in e5a23aa6) |

One expert picked from E held in the graph: the candidates' outputs chosen by `ElementWiseEqual` on the expert's number (an input) and `ElementWiseSelect`.

| Graph option | E 8 | E 32 |
|---|---|---|
| One expert alone (the floor) | 0.33 ms | 0.35 ms |
| Every expert summed (all read) | 1.76 ms | 6.14 ms |
| `ENABLE_PREDICATION` (19) | 0.82 ms | 2.01 ms |
| Neither, or `ENABLE_SWITCHED_OPS` (23) alone | `MEM_ALLOC` at finalize | |

A prompt's rows (2026-12-03, `TestDynamicExperts` QV_HIK, QV_ROWS, d1fbf562): every expert held in the graph, static int8.

| A layer's experts for a prompt's call | HTP | CPU (MXFP4, I8MM) |
|---|---|---|
| All 32 on all 128 rows, weighted (dense: a row uses 4) | 17.2 ms (fp16 activations), 24.7 ms (16 bit) | 10.5–11.9 ms |
| All 32 on 256 rows | 36.9 ms, 29.9 ms | |
| One expert on 16 / 32 / 64 / 128 rows (fp16 activations) | 0.46 / 0.73 / 0.54 / 2.70 ms | |
| The same, 16 bit activations | 0.33 / 0.60 / 0.59 / 1.36 ms | |

- Dense loses to the CPU: 7/8 of its work is for experts a row did not choose
- A graph an expert on its rows gathered: 128 rows (16 an expert) 11–15 ms a layer, the CPU's; 512 rows (64 an expert, a wave of 4 chunks) about 18 ms against the CPU's 44. It would hold the experts again in int8 on the NPU (7.75 GB for LFM2-8B-A1B, 704 graphs) beside the CPU's MXFP4: not taken

- Predication skips the weights of the experts not chosen, but each skipped candidate still costs about 53 µs: LFM2-8B-A1B's 4 of 32 would take about 8 ms a layer
- `ENABLE_SWITCHED_OPS` (QAIRT 2.52, HTP API 5.52: "candidate ops ... differ only in their const inputs (e.g. per-expert weights) ... only one candidate is selected and executed at runtime", for mixtures of experts) is taken with predication but changed nothing (0.89 ms at E 8); the graph's form it looks for is not documented
- `If` runs on QNN's CPU backend alone; `QMoE` (op set 2.15) on no backend
- The fast mixtures of experts on Hexagon published (EStream arXiv 2609.06551, llama.cpp's Hexagon backend with gpt-oss-20b at 18.4 tokens/s, MixMoMo, BigMoMo) all run DSP code of their own (FastRPC skels: an expert's address computed on the DSP and its tiles moved by DMA into the VTCM). HNRD takes none, and on Windows such code needs test signing. EStream's own baseline of a QNN graph an expert, switched at run time, is 6–21 times slower than it
- So the experts run on the CPU in MXFP4 (`llm.ConvertRoutedGraph`, `experts.WriteMXFP4File`); the parts (convolutions, attention, routers) on the HTP

### gpt-oss-20b's remaining time, measured (2026-12-04)

The attention programs of a chunk, a call on the HTP (`TestPartsAgainstCPU` `_TIME`, causal masks): the shorter chunks in the model's grouped form (with m and l, for the sinks) against `paged.Single`:

| Chunk | 1 row, grouped | 1 row, Single | 128 rows, grouped | 128 rows, Single |
|---|---|---|---|---|
| 512 | 0.23 ms | 0.23 ms | 9.5 ms | 0.69 ms |
| 1024 | 0.39 ms | 0.36 ms | 19.9 ms | 1.17 ms |
| 2048 | 0.67 ms | 0.44 ms | 50.6 ms | 4.3 ms |
| 4096 | 1.10 ms | 0.83 ms | 103.6 ms | 8.6 ms |
| 8192 | 2.61 ms (the model's program) | 1.50 ms | 112.6 ms | 22.8 ms |

- A prompt's attention in the grouped form is 10 to 14 times Single's (its ReduceMax): at 5534 tokens the 12 layers' about 1.35 s of a 128-token call's 2.2 s. A Single form that takes the heads' sinks inside (a column beside the scores before the one Softmax) would keep Single's time. Generation gains 0.1 to 0.3 ms a layer from 2048 keys
- The host's experts of gpt-oss-20b alone (`TestHostRowsTime`, wired, random choices): 128 rows 0.166 ms a layer's row, 512 rows 0.179–0.202, 1024 0.179–0.182: bound by computing, not by reading the weights, so rows of several calls together (the wave, off for gpt-oss: its sliding layers' rings are the programs' inputs, `decode`'s `waves`) would not speed them. In the chain (the NPU's calls between) 0.24 ms in a test's process, 0.33 in the engine
- The engine's priority: the shell these were measured from runs BelowNormal, which bonsaiaid and its engine inherited. Normal against BelowNormal in turn: 1363 tokens 13.0–13.2 s against 13.4–14.4, generation 18.0–18.2 against 13.1–17.7 tokens/s
- The prompt's experts allocate their arrays each layer (`runExpertsCPU`: about 18 MB a layer for 128 rows); they are in the 0.166 ms too
- SME (`IsProcessorFeaturePresent` 70; ID_AA64PFR1_EL1's SME field 1, not SME2) runs from Go (instructions as WORDs): a streaming vector of 64 bytes. SMOPA (int8 into int32) 3.3–3.6 TMAC/s, one unit for the cores (2 or 6 threads no more); FMOPA (fp16 into fp32) 0.74 TFMA/s. The NEON experts reach about 0.6 TMAC/s over 6 cores. MXFP4's scales a block of 32 (of the weights and of the int8 activations) do not fit SMOPA's sums over k; fp16 FMOPA beside the NEON cores could reach about twice

- The sinks inside Single (`paged.BuildSingleSink`, 2026-12-04): the sink as a key of its own (the queries `[q·scale | sink | 0...]`, the keys `[k | 0...]` and a last `[0... | 1 | 0...]`, its value zeros), so the scores come out of the product c+1 wide. 128 rows: 512 / 2048 / 8192 keys 1.44 / 3.91 / 22.4 ms, Single's time (against the grouped form's 9.5 / 50.6 / 112.6). Not taken: the sink as columns concatenated to the scores and sliced away (2048 keys 16–18 ms, 8192 138–148: the concat breaks the HTP's fusion of the mask, the softmax and the product; 32 columns instead of 1 the same). One row a call: the keys copied every call cost more (2048 keys 1.29 ms against the grouped form's 0.67), so a token's programs keep the grouped form. Files `*.attnN-sinksingle3.mlpackage` (a prompt's program) and `*.attnN-sinks.mlpackage` (a token's), listed in `*.sinks.json`
- gpt-oss-20b with them, the daemon at Normal priority: 1363 tokens 8.7–9.4 s (was 12.9–13.2), 5534 tokens 59.0 s (98.9); 51.6 s with `qnn.shared=0`
- The engine ended after a few clients: each client's session unloaded the model when it ended and the next loaded it again, and in the same engine process gpt-oss-20b's second load could not map its fp16 weights ("Failed to map buffer", "Could not allocate persistent weights buffer", the engine ended with 0xc00000aa). Five short chats in a row: the second failed. Not the cause: shared memory (`qnn.shared=0` failed after two long prompts; a cap on what is registered changed nothing), the experts wired (`BONSAIAI_DEV=moe.wire=0`: "Failed to map" at the first load 44 → 1, the second the same), an unload overlapping the next load. Now (2026-12-04):
  - bonsaiaid keeps a model its last client let go of for `ai.Linger` (5 minutes, `BONSAIAI_DEV=ai.linger=SECONDS`) and the next client takes it as it is: five chats, one load, the others ready in 0.1 s; a load of another model or a command that removes the cache unloads it first (`ai.EvictLingering`)
  - Closing the contexts gives everything back: what stayed (2.2 GB private) was the compiled contexts read into Go's heap. They are mapped now (`internal/mapped` on Windows): 78 contexts loaded with 0.27 GiB private, not 2.25
  - The parts in int8 with 16 bit activations (half the weights; calibrated on the CPU split at the attention, `calib.MeasureRouted`): "Failed to map" at the first load about 244 → 34, loaded in 15 s
  - The HTP's process domain (PD) holds about 2.8 GB ("Current PD has ~2811 MB in use" when a registration fails) and gpt-oss-20b fills it at its load: the prompt's and the step's programs each hold their weights (37 parts of 1.14 GB each, the head 553 MB of them). A long prompt's cache chunks then fail to register (`QnnMem_register` 0x1f43) and are copied instead: 5534 tokens in 55 s all the same
  - Closing every context does not give the domain all of its room back. A second load in the same engine (another client's settings: `--prompt-cache off` is a load setting, another shared model) then failed a long prompt with `QnnGraph_execute` 1003. The backend (and its domain) is now freed when its last device and graph close and made again at the next load (`BONSAIAI_DEV=qnn.renew=off` keeps it). The same run (a short chat, a reload, 1363 tokens, 5534 twice, two short chats with another reload): all pass with it, the 5534-token prompts fail without
  - A buffer whose registration with another graph had failed (kept as nil, copied) panicked when it closed (a session's chunks made longer for a longer prompt): the engine ended ("the session has ended"). Fixed; closed buffers also leave the graphs' lists. `BONSAIAI_DEV=qnn.live` shows the registrations and bytes of shared memory: 736 and 122 MiB at most here, so not the shared memory itself
  - The HTP has more than one process domain: a context goes to the first with room and, once that is full, to the next (pdId 2 and so on); a "Failed to map" is a context the earlier domain refused, and the load goes through. Shared memory registers into the domain of the context it registers with. `TestQNNLoadMany` (`_SMALLER`, `_RUN`, `_SHARED`, `_SKIP`): after gpt-oss-20b's 87 programs loaded and ran once each, the last attention program (in another domain) took 2120 MiB more, while the contexts of the first domain (about 2.8 GB) took none. In the engine the step chain's attention was in the first domain, and the prompt chain's parts filled it
  - Tried: (1) the attention programs loaded after every part (into another domain): no failed registration, but a token then crossed between the domains of the parts and the attention, 20 → 5 tokens/s (about 3 ms a crossing). Not taken. (2) The prompt chain without its last part (the head, 553 MB), running the step chain's last part on the row `last` picks (`chain`'s `borrowedHead`, on the HTP alone, `BONSAIAI_DEV=chain.borrowhead=off`): the greedy texts are the same, all three. Alone it leaves the first domain full (more of the prompt's parts go there first); the prompt's load has one part fewer. (3) As soon as the step chain loads, 512 MiB of shared memory registered with its attention program and held (`chain.Reserve`, `BONSAIAI_DEV=qnn.reserve=MB`), let go after the prompt chain loads: the first domain keeps room for the cache's chunks
  - With (2) and (3): failed registrations 190 → 0, "Failed to map" at the load 20 to 36 → 0. 120 tokens after 1363 tokens 21.1 → 23.5 tokens/s, after 5534 13.6 → 15.2 (against `qnn.reserve=0`, the same binary). The prompts: 1363 tokens in 8.0 s, 5534 in 51.0 s. The greedy texts as with (2) alone. Loaded in 22 to 25 s (15 to 18 before)
  - Now and then a client's connection is reset from the engine's side ("forcibly closed by the remote host", "the session has ended", the engine still running); it showed once before the reservation too. Four sets of 12 short chats (two with the reservation, two without): none. The cause is not known

## 5. The lowering's rules (`internal/qnn/qnnlower`)

| Rule | Where | Why |
|---|---|---|
| An int8 linear with ranges: `Quantize` → `FullyConnected` (uint16 × int8) → `Dequantize` | `RangesFile` (`qnn-ranges.json`) | The integer path is twice fp16 |
| Ranges measured on the CPU at the conversion (three texts × 256 tokens, the largest times 2, rounded up to m·2^e) | `internal/llm/calib`, `chat.calibrateQNN`, `qualcomm.calibration` | The same on any machine; not measured on the HTP |
| A gated MLP of calls of 64 rows or more stays in 16 bit integers | `findGatedMLP` (`GatedMLP`) | 3.4 times faster at 128 rows |
| Sums of shifted taps as `DepthWiseConv2d` | `findConvTaps` (`ConvTaps`) | 20 operations as one |
| A chunk holding the whole sequence attends with one Softmax (m 0, l 1), the scores by kv head | `paged.Single`, `GraphNPU.SmallerForm` | No `ReduceMax` |
| A step over several chunks takes the model's program (grouped) | `decode`'s `Program.Attn` | Single is for one chunk alone |
| SiLU as x · Sigmoid, RMSNorm as `RmsNorm` | `blocks.SiLU`, qnnlower | Section 3 |
| Elementwise operations, norms, reductions and softmaxes over the last axis of (1, R, C) with R from 256 run over (1, a, b, C), a × b = R | `rowsForm` (`RowsForm`) | Section 4: Anima's DiT block 527 → 215 ms (no vote). A language model's rows (8, 128) keep their programs (`TestImageRulesLeaveOthers`) |
| A norm of x divided by its rows' largest magnitude (`milpart.AbsScaled`) is built over x | `findAbsScaled` (`NormUnscaled`) | Section 3: four passes fewer a norm (a DiT block 158 → 156 ms) |
| An input of 4 MiB or more that an add or a sub reads is first multiplied by 1, over its rows' form | `copyInputBytes`, `copyInput` | Section 2's `MEM_ALLOC`. Over (1, 4096, 2048) as it was, the product was most of a DiT block's 52 ms of norms, modulations and residuals (5 ms so) |
| A linear of an fp16 or int8 weight over (1, R, K) with R from 256 is a 1 × 1 `Conv2d` over (1, a, b, K) | `convLinear` (`LinearConv`) | 4096 × 2048 → 8192: 16 ms, `FullyConnected` 26, `MatMul` 39; int8 weights as fast as fp16 within 6 % (`TestLinearForms`) |
| MIL's conv and upsample_nearest_neighbor as `Conv2d` and `ResizeNearestNeighbor` over NHWC, transposed in and out; `layer_norm` as `LayerNorm`, gelu as `Gelu` | `image.go` | The image models' programs |

- A change of the lowering raises `qnnlower.FormatVersion` (in the compile cache's and the packages' keys); a change of what a package holds raises `models.NAME.qualcomm.version` too (`TestQualcommVersions` checks)

## 6. Runtime settings

| Setting | Default | To change | Lesson |
|---|---|---|---|
| Performance vote | Poll the RPC up to 4 ms, clocks left to the driver (`qnn.PerfPoll`, `PollMicros`); `PowerPerformance` takes burst | `BONSAIAI_DEV=qnn.perf=burst\|poll\|burst-nopoll`, `qnn.poll=US` | Most of burst's gain is the polling (the clocks alone: 21.3 → 23.4). Polling spins a CPU core (3–4 W) but a token's energy stays within the noise. The backend takes the strongest vote of the devices open, again when one closes (`votes`): Anima opens its device with `PowerPerformance` (burst; a DiT block 159 → 133 ms) and a chat beside it keeps its polling once Anima closes |
| Compiler optimization level | 3 (`qnnbackend.OptLevel`, `DefaultOpt`), the same for compiles on the machine and `Prebuild` | `BONSAIAI_DEV=qnn.opt=N` (0: the driver's own) | The first compile is longer (1m37s for two programs) |
| Shared memory | Inputs and outputs shared with the HTP (`qnn.Shared`: the driver's `libcdsprpc.dll` `rpcmem_alloc` (heap 25, flags 1) and `rpcmem_to_fd`, registered as ION by `QnnMem_register`), in every context of a graph that uses them (`Shared.Register`) | `BONSAIAI_DEV=qnn.shared=0` copies | Copies were cheap; the attention's chunks read uncopied by both the generating and the prompt programs: a 128 row attention 60 → 52 ms |
| Compile cache | Context binaries (`.qnn`, `.qnn.json`; `.qnn.valid` once the driver took it, written when it is compiled or first checked, so that `QnnContext_validateBinary` runs once: it took about 1 s of each load of an image model's VAE stage), keyed by `bonsaiai-qnn-v1`, `FormatVersion`, the program's digest (with `qnn-ranges.json`), the front end's build id, HNRD, the HTP's architecture and the optimization level | | LFM3-1.7B starts in 12 s instead of 1m06s |

- The two programs (generating and prompt) hold the weights twice (3.4 GB each for LFM3-1.7B); not shared yet
- One program for short conversations (one part holding the cache) is faster without a vote (21.3 → 31.9) but the split programs win with polling (37.4): not taken, its switch removed

## 7. Power

- Measured with Windows' Energy Meter counters (`\Energy Meter(*)`: NPU, MEMORY, SOC, CPU_CLUSTER_1, SYSTEM rails; Energy in picowatt-hours, Time in ms): a 400 token answer less a 1 token one, leaving out the load and the prompt
- The SYSTEM rail is the whole machine with its idle power and moves 10–20 % from run to run; the NPU rail is steady
- LFM3-1.7B (today's default, polling): 54.5 mJ a token on the NPU for a short answer, 46.4 mJ after 5.5K tokens. The table by setting is in [performance.md](performance.md)

## 8. Measuring tools

| Tool | What |
|---|---|
| `BONSAIAI_DEV=timing` | A step's parts, attention calls and the host's time between calls (any backend) |
| `BONSAIAI_PROFILE=1` | A decode step's breakdown (the Mac's yardstick) |
| `qnnlower.CutOps`, `TestCutTimes` | The time of a program cut after N operations (instead of profiling by operation) |
| `internal/qnn`'s tests (`BONSAIAI_TEST_NPU=1`) | `TestWeightBandwidth`, `TestQuantBandwidth`, `TestQuantVariants` (`QV_ROWS`, `QV_OPT`, `QV_PERF`, `QV_ONLY`), `TestA16Weights`, `TestMLPPaths`, `TestAttentionParts`, `TestElementwiseShapes`, `TestShared`, `TestMatMulHNRD`, `TestLinearForms` (`QV_FORMS`: fp16, int8 and A8W8 linears of many rows), `TestBroadcastMul`, `TestShareWeights`, `TestLoadProfile` (`BONSAIAI_TEST_QNN_BIN`) |
| `internal/qnn/qnnlower`'s tests | `TestA16KL`, `TestQuantKL` (KL against the HTP's fp16), `TestChainKL` (KL of the HTP against the CPU interpreter over the programs bonsaiai-chat made, `BONSAIAI_TEST_QNN_MANIFEST`: a model too large for one graph), `TestPartsAgainstCPU` (each output of a part, `_EXTRA` values inside, `_INPUTS` a run's inputs), `TestGatedMLPSame`, `TestAttentionSpeed`, `TestOpList` |
| `internal/qnn/qnnlower`'s tests of the image models | `TestImageOps`, `TestProgramParts` (`BONSAIAI_TEST_QNN_PARTS`: any program on the HTP against the CPU interpreter, timed), `TestGeluSpeed`, `TestImageAttention`, `TestImageHeads`, `TestLayerNormRange`, `TestLoadBinaryTime`, `TestImageRulesLeaveOthers` |

## 9. Where it stands (LFM3-1.7B, 2026-12-02)

| | Snapdragon X2 Plus | M1 (Core AI) |
|---|---|---|
| Short answer | 46.1–46.7 tokens/s | 36.7 |
| After 5.5K tokens | 51.5 tokens/s | 41.6 |
| Prompt of 5508 tokens | 5.0–5.2 s | 4.2 s |
| KL against fp16 | 0.015 | |

int8 weights with 16 bit activations, `paged.Single`, optimization 3, polling.

LFM2-8B-A1B (a mixture of experts, its experts on the CPU: [moe.md](moe.md)): short answers 42.7–48.1 tokens/s, 32.7–35.3 after a prompt of 5753 tokens read in 17.5–17.9 s, the parts in int8 with 16 bit activations (2026-12-03).

Gemma 4 E2B and PLaMo 3 Translate 0.8B (2026-12-04; their packages not made yet, the first run converts, calibrates and compiles them), against the other NPUs' figures recorded (M1: Core AI; Ryzen AI: IRON, q4):

| | Snapdragon X2 Plus | M1 | Ryzen AI |
|---|---|---|---|
| Gemma 4 E2B, answer | **31.0 tokens/s** (fp16 with drafts 10.5, without 13.8, int8 with drafts 20.7) | 24.0–24.5 | 9.3–9.7 |
| Gemma 4 E2B, after a prompt of 3.5–5.9K tokens | 26.3–29.9 tokens/s | | |
| Gemma 4 E2B, prompt | 4054 tokens in 3.2 s (before the lookups ahead: 5923 in 6.9 s) | 4249 in 2.4–2.7 s | 4K in 7.8 s |
| PLaMo 3 Translate 0.8B | **57–66 tokens/s** (fp16 with drafts 25–32, without 41.6) | 38–44 | about 22 |
| PLaMo 3 Translate 2B | **24.4 tokens/s** (fp16: see below) | 19.0 | |
| PLaMo 3 Translate 8B | **5.9 tokens/s**, a prompt of 279 tokens in 6.2 s (one program of 8 tokens a call; of 1: 7.6–8.1 tokens/s and 35 s) | M3 10–11, M2 9–10 | |

Both now run int8 weights with 16 bit activations (the integer path, `qualcomm.convert` of model-recipes.yaml) and no drafts (`draft: 1`, read by `ai/text/engine` where the command and the definitions do not say):

- int8: Gemma 4 E2B's parts went from 55 to 25 ms a token, its output layer (805 MB in fp16) from 12.5 to 4.4 ms. KL against the fp16 programs (`TestChainKL` with `BONSAIAI_TEST_QNN_REF_MANIFEST`, 64 tokens of the README): Gemma 4 E2B 0.049 (median 0.018, p95 0.21, top-1 89 %; Apple's lut6 0.25 on the CPU check, AMD's q4 0.15), PLaMo 3 Translate 0.8B 0.0175 (top-1 94 %) and 0.0098 on GPL-3 (98 %). The calibration took 12 min on the CPU for Gemma 4 E2B's 277 linears
- PLaMo 3 Translate 2B and 8B (2026-12-05), int8 and no drafts as the 0.8B. 2B: KL against the fp16 programs 0.0108 on the README (top-1 96 %), 0.0071 on GPL-3 (99 %); in fp16 its programs took 30 min to compile and the engine ended at the first call (`0xc00000aa`), which int8 leaves behind. 8B: 225 linears calibrated in 1 h 7 min on the CPU; one program, as models.yaml's `prefill: off` says for every NPU: its prompt program of 128 tokens does not compile on the integer path (its 4096 × 4096 linears from 16 rows a call need 9 MiB of TCM against a VTCM of 8, "q::Reshape not sufficiently tiled to fit in TCM"; split by outputs too, 12 rows and fewer a call compile), and compiled on fp16 activations (its first part 225 ms for 128 tokens) it does not load beside the program of 1 token (`QnnContext_createFromBinary` MEM_ALLOC: the HTP keeps each program's 8 GB of weights). So its one program reads the prompts 8 tokens a call (`draft: 8`; its drafts are rarely right, 14 of 559): a prompt of 279 tokens 35.0 → 6.2 s, the answer 7.6 → 5.9 tokens/s, the whole translation (279 tokens in, 276 out) 71 → 53 s. 12 tokens a call compiled but answered noise: the HTP fused the keys' head norm, half rotation and RoPE wrong at 12 rows of 4 kv heads (NaN in one row, right once those values were made outputs: `TestPartsAgainstCPU` with `_EXTRA`); from 16 the integer path does not compile. Its KL against fp16 is not measured (that needs fp16 programs of 16 GB); int8 a row is finer than the 4 bit tables the Macs run
- No drafts: a model whose drafts run has only the program of 8 tokens a call for its steps, and on the HTP it costs more than one of 1 (Gemma 4 E2B: 81 against 61 ms in fp16, 50 against 29 in int8; LFM3's 8 rows cost the same as 1 on the integer path). Gemma 4 E2B's drafts from the prompt were right 64 times in 1157 on a story, PLaMo's 0 in 14 on a translation. AMD's policy of checking only the drafts that pay (`draftPolicy`) does not help here: without a program of 1 token, a step not checking drafts still runs the program of 8. The 2B and 8B of PLaMo 3 Translate take `draft: 1` too, their format left until they are run here
- A prompt's rows ahead of the NPU (`chat.Engine.lookAhead`): Gemma 4's rows (its int8 per-layer table and bf16 embeddings) were looked up between the prompt's calls, 0.59 of 2.07 s of the NPU waiting (a CPU profile of bonsaiaid's engine, `BONSAIAI_DEV=engine.pprof=FILE`); another goroutine now reads the next tokens' rows while the NPU reads a chunk: 0.05 s left
- Gemma 4 needed `qnnlower.ExpFloor` (section 3): before it its attention gave NaN. KL of the HTP against the CPU interpreter on the same fp16 programs: Gemma 4 E2B 0.0003 (top-1 46/48), PLaMo 3 Translate 0.8B 0.0001 (64/64). As one graph (`TestModel`) Gemma 4 E2B's 35 layers do not finalize (`MEM_ALLOC`); its parts of 2 GiB do. A graph of its first layers alone had logits 7 to 80 % off the CPU's with the same next tokens, which its parts as bonsaiai-chat runs them do not (above); not followed further
- A store's record keeps the recipe's fingerprint, and one made under another recipe is prepared again (`chat.CurrentRecipe`, [model-recipes.md](../model-recipes.md)): before it, a machine that prepared Gemma 4 E2B in fp16 kept running it after the recipe said int8. Short answers of PLaMo look slower (31 tokens/s for 37 tokens): a request's fixed cost. The engine's exit crashed after every run (`0xc0000005` in the driver's `HtpUsrDrv.dll`, LFM3-1.7B's too), leaving a process behind: the models kept after their last client (`ai.Linger`) still held their graphs and shared memory as the process exited. bonsaiaid's engine now closes them as it ends (`ai.EvictLingering`), and it exits cleanly

The other models bonsaiai-chat runs (2026-12-05, a Snapdragon X2 Plus, from their recipes: LFM3's family and d1 int8 on the integer path, PLaMo-Embedding fp16; the vision and audio encoders fp16 on the NPU):

| | test | result |
|---|---|---|
| LFM3-1.7B | chat | right, 42.0 tokens/s |
| Gemma 4 E2B | chat | right (17 × 23), 31.5 tokens/s; images and audio refused: its towers are converted for AMD's NPU alone (IRON), not to MIL, so neither here nor on a Mac |
| LFM3-VL-2B | an image (`dog.png`) | right (a Shiba Inu on a porch), 30.1 tokens/s; its encoder on the NPU |
| LFM3-Audio-2B | a clip of speech (Windows' synthesis, 5 s) | the transcript right but "room 11" for "room twelve", as the model's PyTorch reference hears it too (below), 49.4 tokens/s |
| LFM3-Omni-2B | the image; the clip | right; the same transcript, "Room 11" (below) |
| PLaMo 3 Translate 0.8B / 2B / 8B | ja→en, en→ja | right, 58.1 / 18.8 / 5.6 tokens/s (answers of 11 to 12 tokens) |
| PLaMo-Embedding-1B | `search` | each query's document first (cosine 0.87 / 0.78 / 0.75, the others 0.56 at most), 0.1 s a text |
| d1-2B, d1-Omni-2B | `systemone` | right (positive at 0.996, negative at 0.947) |
| LFM3-1.7B | `agent` (read go.mod) | right, 50.1 tokens/s |

The encoders' error (2026-12-05): on a clip's real features (the mask at 1 on its 783 frames; `TestPartsAgainstCPU` sets inputs named mask to 0, which had masked every frame), LFM3-Audio's encoder came out 3.96 % off the CPU interpreter in fp32, where the CPU rounding every value to fp16 is 0.73 %. It went past fp16 at the downsampler's SiLU (0.11 → 0.56 %, fp16 0.06 %) and in its adapter's exact GELU (0.6 → 2.65 %): the HTP's `Sigmoid` (its driver logs "High precision sigmoid is not supported by the user driver") and `Gelu` lose precision after a linear of many rows, laid out as rows by the image rules (`TestPreciseActivations`: alone they are 0.04 %). For the encoders (`qnnlower.PreciseActivations`: `lfm3-audio-encoder`, `lfm3-vision`) the sigmoid is 0.5 + 0.5 tanh(x / 2) and the exact GELU the tanh form: LFM3-Audio's encoder 3.96 → 0.82 %, LFM3-VL's 6.3 → 0.82 % (random inputs), fp16's own level; their compile cache key takes `preciseact`. The language models keep the HTP's Sigmoid (their SiLUs are in every step, and their packages stay). The transcript still says "room 11" for "room twelve", with the language model in fp16 too, and a slower clip ("room twelve ... room number twelve ... twelve chairs") gave "11" each time and "no chairs": not the HTP's any more. The model's own reference (its repository's `modeling_lfm3_audio.py` on PyTorch 2.15, fp32, greedy, on this machine's ARM64 CPU) hears the same: "...in room 11." for the README's ASR prompt and for the question, and on the second clip "...room number 11. Once. There are no chairs in 11.", nearly bonsaiai's words: LFM3-Audio-2B hears Windows' synthetic "twelve" as 11, and bonsaiai on the HTP follows the reference.

Two lowerings were missing for them: d1's programs (one program of 512 tokens) keep MIL's `pad` before LFM3's short convolutions, which the lowering did not take (`operation pad is not supported`; now QNN's `Pad`, `TestPad`); and PLaMo-Embedding's values, repeated for its query heads by a `Tile` of five axes after a linear, crashed the HTP at run time (`QnnGraph_execute` 1003, then 1007 for every call), as small a program as a linear, its reshape, a transpose, a reshape to five axes and the tile did (`TestTileFiveAxes`): the tile on four axes runs. Programs with such a tile (Anima's text encoder, LFM3's encoders, d1's, PLaMo-Embedding's) take `tile4` in their compile cache key, so they compile once more; their answers and errors stayed the same.

Packages for the HTP (`qnn-v81`, put on the NAS with `bonsaiai-dev models package MODEL/qnn-v81`, version 1 of model-recipes.yaml): Gemma 4 E2B 6.1 GB, PLaMo 3 Translate 0.8B 1.8 GB, 2B 5.9 GB and 8B 9.1 GB, beside LFM3-1.7B's version 2. From an empty cache with the NAS alone (Hugging Face off), PLaMo 3 Translate 0.8B downloaded its package only (1.79 GB at about 9.5 MB/s), loaded in 12 s compiling nothing, and translated at 50.8 tokens/s. LFM3-VL-2B 4.5 GB, LFM3-Audio-2B 4.3 GB and LFM3-Omni-2B 4.7 GB have packages too (version 1), their encoders in them ([distribution.md](distribution.md)): from an empty cache with the NAS alone, LFM3-Omni-2B downloaded its package only (4.59 GB at 17 MB/s, no checkpoint), loaded its two encoders on the NPU, and answered the image (a Shiba Inu) and the clip as before. Not packaged: d1 and PLaMo-Embedding (not chat models); each machine converts and compiles them (from the NAS's checkpoints). Packaging needed `BONSAIAI_QNN_LIB` before; it takes the QnnHtp.dll linked in now, where the Snapdragon's driver is (`HTPArch`, as `Enumerate`).

## 10. Not taken, not done

Details in [performance.md](performance.md), "Not yet verified", Qualcomm.

- 8192 keys as two chunks of 4096: the merge's log-sum-exp is dear (section 4)
- The output layer in int4, logits' top-k on the HTP, one `Quantize` for one input: no faster, or the host's time is small already
- Short chunks' attention on the CPU: inside bonsaiaid the CPU's clocks drop while the NPU runs, 1.5–3.6 ms a call
- Every elementwise value as `[1, rows, 1, n]`: the parts were no faster
- Not done: contexts past 32K, sharing the two programs' weights, Snapdragon X (V73), Linux, Snapdragon X2 Elite's efficiency cores
- Contexts for another HTP (qnn-v73) cannot be made here: HNRD compiles at `QnnGraph_finalize` for the HTP it runs on. A device made of platform info that says V73 and the X Elite's SoC (60) gave a context that differs from this machine's own by 12 bytes, as two compiles of its own do, and the V81's driver takes it (2026-12-04; the experiment's process ended with "SSR Triggered while sending exit packet", so it was not kept). A package for V73 is made on a Snapdragon X with the driver's HNRD, or offline with QAIRT's prepare library for that SoC (not tried; whether HNRD takes such a context is not known)
- The context blob's version decides which drivers read a package (2026-12-04): HNRD 2.41 writes blob 3.3.3 (read by QnnSystem from a context it compiled) and reads it and older ones, refusing newer ones (QAIRT 2.42's 3.3.4, 2.52's 4.0; 2026-12-05, below). So a package `qnn-v81` made here is read by HNRD 2.41, by a newer HNRD presumably (it should read older blobs; not checked), and not by an HNRD older than the blob. Such a machine does not fail: `readQNNPackage` has the driver check the smallest context (`QnnContext_validateBinary`), and on a refusal the model is converted and compiled there as without a package (the checkpoint downloaded, the first compile: LFM3-1.7B about 1 min). This fallback was not tried on an older driver. The packages are best made by what the oldest driver of the users reads (an older SDK, or HNRD on a machine of an older driver). Their key does not hold the driver or the blob's version (`qnnPlace`), so packages for older and newer drivers cannot sit side by side yet: the blob's version in the key or the folder would allow it
- QAIRT 2.52's SDK, tried 2026-12-04 (`internal/qnn`'s `TestOfflineCompile` and `TestOfflineRun`, `qnn.API.NewOfflineBackend`: a device of the custom configs ARCH and SOC): its arm64 `QnnHtp.dll` is the same file as the one linked in, and with or without the `QnnHtpV*Stub.dll` it ends on HNRD, which compiles for its own HTP (v81 and v73 gave the same bytes). Its x86-64 `QnnHtp.dll` (with `HtpPrepare.dll`), loaded by a windows/amd64 build under Prism's emulation, prepares on the host for the architecture asked (v81 and v73 differ, 0.2 s for a small graph): offline building works from an x86-64 Windows, and so by the same libraries from Linux (x86_64-linux-clang; `internal/qnn` now builds on amd64 too). But HNRD 2.41 refuses those contexts: "Can't read future blob. Newest blob version supported: 3.3.x. Current blob version: 4.0.x". An SDK whose context blob HNRD reads (one of HNRD's version, about QAIRT 2.41) is needed, and then the v81 round trip checked first
- Every QAIRT on the Software Center, tried 2026-12-05 (2.32 to 2.52; the zip's files taken alone by HTTP Range, about 80 MB of 1.1 to 1.5 GB; the builds `2.32.0.250228`, `2.33.0.250327`, `2.34.0.250424`, `2.35.0.250530`, `2.36.0.250627`, `2.37.0.250724`, `2.38.0.250901`, `2.39.0.250926`, `2.40.0.251030`, `2.41.0.251128`, `2.42.0.251225`, `2.43.0.260128`, `2.44.0.260225`, `2.45.0.260326`, `2.46.0.260424`, `2.47.0.260601`, `2.48.0.260626`, `2.49.0.260730`, `2.50.0.260828`, `2.51.0.260929`, `2.52.0.261104`; a wrong build is a 404). The x86-64 `QnnHtp.dll` and `HtpPrepare.dll` compiled offlineGraph for v81 and v73 (different bytes), read back by QnnSystem and run by HNRD 2.41 (V81):

  | QAIRT | blob | HNRD 2.41 |
  |---|---|---|
  | 2.32 | 3.2.2 | runs (v81 and v73) |
  | 2.33 | 3.2.2 | runs |
  | 2.34 to 2.36 | 3.2.3 | runs |
  | 2.37 to 2.41 | 3.3.3 | runs |
  | 2.42 to 2.47 | 3.3.4 | refused (the Skel: "Skel failed to process context binary", err 5005) |
  | 2.48, 2.49 | 4.0.4 | refused |
  | 2.50 | 4.0.5 | refused |
  | 2.51, 2.52 | 4.0.6 | refused |

  - HNRD 2.41 reads blobs up to the one it writes, 3.3.3, and older ones; the patch counts (3.3.4 is refused), so a package's blob is to be told by its whole version, not major.minor. The packages for HNRD 2.41 are made with QAIRT 2.37 to 2.41
  - A context for v73 runs on the V81 too (the same output as v81's). Whether a Snapdragon X's driver reads it is not checked
  - `QnnHtpDevice_CustomConfig_t`'s union lies at 8 when it holds a pointer, else at 4, by the HTP API version (not QAIRT's: 2.42's is 5.41): at 8 for 5.34, 5.47, 5.48 and from 5.50 (`qnn.customConfigUnionAt`). Written at 8 for 2.41, the arch was read as none ("Unsupported HTP Arch") and every arch gave its default's bytes, which HNRD took and ran wrong (relative error 0.84); a SoC was read as 0 (`INVALID_CONFIG`)
  - A model compiled offline (2026-12-05, `qnnlower`'s `TestOfflinePrebuild`: QAIRT 2.41 x86-64 under Prism, v81, opt 3): PLaMo 3 Translate 0.8B's 20 int8 programs in 1 min 47 s. Put in place of the contexts of its `qnn-v81` package (with their `.qnn.json`: the tensor ids are the build's), it translated word for word as the package HNRD compiled, with no request to the network. The VTCM is to be given (`qnnlower.VTCMMB`): HNRD takes the device's 8 MB, an offline compile a smaller default of its own. 132 tokens of prompt and 119 generated, 3 runs each: offline as it is 44 to 68 tokens/s (prompt 0.5 to 0.6 s), with 8 MB of VTCM 75 to 96 (0.3 to 0.4 s), with DLBC weights too 95 to 99; HNRD's 100 to 109 (0.3 s). About a tenth slower still; the SLC allocator (optimization 7) did not finish compiling
  - The arm64 `QnnHtpPrepare.dll` (`aarch64-windows-msvc`) does not prepare on the host: with or without the Stubs, the arm64 `QnnHtp.dll` tries the Skel, then takes HNRD, which compiles for its own HTP. Offline compiles run in an amd64 process (Windows, or Linux with `x86_64-linux-clang`'s `libHtpPrepare.so`)
- The packages are compiled offline from 2026-12-06, for v73 and v81 on one Windows machine (`bonsaiai-dev models package MODEL/qnn`; [distribution.md](distribution.md), Qualcomm packages): model-recipes.yaml's `qualcomm.prebuild` gives each architecture QAIRT's version (2.41.0.251128 for both: blob 3.3.3), the VTCM (8 MB) and the SoC (none: the architecture's default). `internal/qnn/qairt` takes the pinned x86-64 `QnnHtp.dll` and `HtpPrepare.dll` out of the SDK's zip by ranges (about 70 MB, 80 s), `internal/qnn/qnnprep` compiles every program: in the process on windows/amd64, else through the helper `internal/qnn/qnnprep/qnnc` built from the checkout with `GOARCH=amd64` and run under Prism (or `BONSAIAI_QNN_COMPILER`). The packages' key holds `prebuild` (`qnnPrebuiltVersion` 2), and every model's `qualcomm.version` went up by one. The compile on a Snapdragon by its driver that was written back (`qnnbackend.Prebuild`) is removed; a user's machine whose driver refuses a package still converts and compiles the model with its own driver

## 11. Image models (Anima-Turbo, 2026-12-03)

Anima converts on the machine's first run as on Intel's NPU: Core ML packages (`anima.Convert`'s backend `qnn`) of the values of model-recipes.yaml's `qualcomm.convert` (int8 weights for the text and the DiT, 4 blocks a program, 512 queries an attention scores at a time, the VAE's ten stages as two programs: `vae_split: [5]`, the DiT over fixed rows: `dit_rows: [1024, 4096]`), the DiT's attention with the heads together (`QChunkAttention`), every aspect ratio of `aspect.All` in one export.

### Every aspect ratio (`dit_rows`)

The HTP cannot share a weight between graphs (section 2), so a DiT a size would hold its 2.3 GB and compile for 45 minutes eight times. The DiT's blocks, its time and its final layer work row by row but for the self-attention, and the positions are only in the RoPE's tables: written over fixed rows with the tables and a mask of the keys as inputs (`mil.BlocksRows`, `FinalRows`), one set of programs runs every size whose patches it holds. The host fills the rows past the patches with zeros, gives the size's tables (`RopeValues`, zeros past them) and -10000 for their keys, and takes the patches' rows of the output (`progEngine.rowsInputs`).

| Size | Patches | DiT rows |
|---|---|---|
| 1:1 (1024²) | 4096 | 4096 |
| 2:3, 3:2 (832 × 1248) | 4056 | 4096 |
| 3:4, 4:3 (880 × 1168) | 4015 | 4096 |
| 9:16, 16:9 (752 × 1360) | 3995 | 4096 |
| 1:1s (512²) | 1024 | 1024 |

- The mask costs nothing: the attention of 16 heads over 4096 keys took 17.18 ms without it, 17.19 with it (optimization 3; it fuses into the Softmax). Of 880 × 1168's 4015 patches in 4096 rows a group of blocks differs from the size's own program by 1.5e-4 to 2.1e-4 (fp16's rounding)
- The VAE (its convolutions and its middle attention over every pixel) is a size's own: two programs each (`vae_split`), about 0.25 GB of fp16 a size. The manifest's `Sizes` give each size its rows (`Rows`), the DiT's programs of those rows and its VAE
- A size's VAE and the DiT of 1024 rows compile when that size is first drawn (each stage about 3 min at optimization 0), not when the model is prepared
- A new size of the same rows takes the programs open over (`anima.Reopen`: the text, the time, the DiT's groups, the final layer): 1024² → 832 × 1248 loaded in 1.1 s, not 6. A model whose export holds the rows opens at the size of its first picture (512² loaded the DiT of 4096 rows for nothing before: 18.3 → 11.0 s a picture) What differs on this NPU is in `internal/imagegen/anima/backends.go`, which the Core AI versions do not hash.

Against the Ryzen AI 9 365's baseline (seed 1, the same prompt, 1024 × 1024, 8 steps, a daemon started for each picture):

| | Ryzen AI 9 365 | Snapdragon X2 Plus, optimization 3 | optimization 0 |
|---|---|---|---|
| A picture | 32.2 s | 36.0 s | 38.9 s |
| Loading | 0.5 s | 5.9 s | 6.1 s |
| A DiT step (from the 2nd) | 3.27 s | 3.2 s | 3.6–3.7 s |
| A DiT block | 113 ms | 112 ms | 133 ms |
| VAE | 4.17 s | 2.8 s | 2.5 s |
| Peak memory | 1.31 GiB | 5.0 GB (the engine's working set; 3.2 private) | |
| First run (convert and compile) | | 49 min 46 s | 19 min |

- The gap left is the loading: the driver makes a context in about 1.1 s whatever is done (section 2), all twelve programs in about 6 s however they are ordered; Ryzen's runtime reads its weights as they are used
- A DiT block (no vote, optimization 0) as written was 527 ms. What took it down: elementwise operations over many rows in four dimensions (527 → 215), the copy of the residual input in that form too (174 → 131 with a vote), burst while Anima is open (159 → 133), optimization 3 (133 → 112). The GELU fused into the linear, the norms without their division (158 → 156), linears as 1 × 1 Conv2d (no change in the block; int8 weights at fp16's speed)
- A block's parts at 131 ms (optimization 0, burst), each left out: self-attention 62 ms (its attention 18: Ryzen's 58.5), cross-attention 21, MLP 32, norms, modulations and residuals 5. The linears are at the HTP's fp16 limit (about 8.6 TFLOP/s; Ryzen's bfp16 12–18)
- The loading: 23 s when every program loaded and was checked first. The check of the compile cache once (`.qnn.valid`), the DiT's groups in the background three at a time, the VAE's stages not opened at the start, the programs freed in the background
- The VAE: its runs are 0.1–0.5 s a stage, its loads and frees 1–2.5 s. Each stage loaded ahead and freed behind (two held at most: three ran out of the HTP's memory) 15 → 5.6 s; two programs of five stages each 2.5 s
- Memory: fp16 8.9 GB (the text 1.1 GB, a DiT group 0.66 GB × 7, a VAE stage of 1024 × 1024 1.2 GB × 2); int8 and the text freed after the prompt 5.0 GB
- Not taken: DiT groups of 7 or 14 blocks (the loads 8.1 → 6.7 / 6.3 s, the compile 2 → 3.5 / 8 min a group), the cross-attention's 512 keys in one call, GELU in the tanh form, the queries in chunks other than 512, holding the VAE's ten stages (6.9 GB)
- Later (2026-12-03): the VAE's two programs load behind the steps once the first is through and stay (the VAE 2.9 → 0.9 s; the step beside the loads about 0.6 s longer: the driver's making of a context works on the NPU too), a head norm's weight in its RmsNorm's gamma and the RoPE's turn as one 1 × 1 Conv2d (`findHeadRules`: a block 134.7 → 131.2 ms at optimization 0), the DiT in groups of 7 blocks (four contexts: loads 5.5–6.3 → 5.0–5.7 s; a picture of about a megapixel 34 → 32–34 s, 512² 8.6 → 9.2 s). At optimization 3: 1:1 33–34 s, 3:4 32 s, 512² 9.2 s (Ryzen 32.2 and 9.9), 485–517 J a picture of the system rail
- A8W8 tried and dropped: the linears' inputs reach ±557 and their outputs ±694 (a calibration of four pictures of 8 steps at 512², every linear's input and output through a graph that outputs them), and HNRD takes an 8 bit input with an 8 bit output only (with a 16 bit output `MEM_ALLOC`). With a range for the whole tensor in 8 bits the picture was noise, 0.6–0.7 s a step at 512² against int8's 0.7. Moving the outliers into the weights (SmoothQuant) and keeping the sensitive linears in fp16 would leave a gain of 1–2 s a picture
- Not done: Anima-Aesthetic on the HTP, a prebuilt package (`qnn-ARCH`) for the first run

## 12. Audio models (bonsaiai-audio, 2026-12-05)

`bonsaiai-audio`'s models run on the HTP as Intel's NPU runs them: Core ML packages converted on the machine's first run (`llm.GraphFormat`: the Neural Engine's lookup tables become fp16, a recipe's int8 stays; `llm.ProgramDir`: the programs in `Dir/qnn`), lowered as they load. `ai/sound/engine` (music, sound effects, pitch, notes) takes the format `qnn` beside Core AI's and Intel's. SwiftF0 and Basic Pitch run on the HTP by default on a Snapdragon (models.yaml `device: {qualcomm: npu}`, which `chat.ConvertedDevice` takes for Qualcomm alone; `bonsaiai-image`'s converted models followed: section 13).

| Model | Programs | Result (Snapdragon X2 Plus) | First run |
|---|---|---|---|
| Whisper large-v3-turbo | fp16 | an 8.4 s clip right ("Room 12"), 1.1 s (7.7× real time) | 14 min (the encoder's compile) |
| Cohere Transcribe 2 nano / 2B (2026-12-08) | int8 (the weights alone, fp16 activations) | of the 28 FLEURS clips, 27 / 25 the same text as transformers (fp16: 28 / 25); 24.7 s in 0.55 / 1.02 s; half fp16's memory (a working set of 0.60 / 2.30 GB) | 15 min / 12 min 42 s (fp16: 3 min 24 s / 34 min; the 2B's encoder in 2 parts, 2.7 and 2.6 GB spilled to DDR) |
| LFM3-Audio-2B-TTS | text int8 (calibrated), depthformer and codec fp16 | English and Japanese right (Whisper reads them back), 1.3× real time (the text model 26 ms a frame) | 15 min |
| Magenta RT2 small | fp16 | 10 s of music in 5.3 s (1.9× real time; the decoder 2.8 s of it), style 0.3 s | 2 min |
| SwiftF0 | fp16 | 3.5 s in 0.07 s; against the CPU interpreter 0.09 cent at most, the voicing the same | 18 s |
| Basic Pitch | fp16 | the 7 notes of the CPU's, their times within 11 ms | 4 s |
| MOSS-SoundEffect v2.0 | text and DiT fp16 | 5 s of a dog barking (100 steps) in 10 min 52 s: 6.5 s a step, all on the NPU; against the CPU interpreter the text encoder's first part 0.47 %, a DiT group 0.08 %, the DAC's stages 0.10–0.17 % | about 1 h 30 min (the DiT's 7 programs about 10 min each, the text 3 min, the DAC 16 min) |
| Supertonic 3 | fp16 | English and Japanese right (Whisper reads them back word for word), 10–13× real time | 3 min |

- Whisper: the encoder (32 layers over 1500 frames) compiles for about 13 min; `qnn.opt` or int8 not tried
- TTS: the text programs (lfm3 with `hidden-out`) in int8 took 63 ms a frame without ranges (the HTP's int8 weights with fp16 activations); measured as the chat models' (`chat.Program.Tokenizer` gives `ConvertProgram` the tokenizer, and `calibrateQNN` the ranges: 154 linears over 3 texts in 2 min 19 s on the CPU) 26 ms
- Magenta: SpectroStream's decoder needed `elu` (max(x, 0) + α(exp(max(min(x, 0), -30)) − 1): the HTP's exp is NaN for about -1e4 and below), `clip`, `conv_transpose` (QNN's `TransposeConv2d`, what the output shape adds its output padding) and convolutions over a batch of 2 (`nhwc` took a batch of 1 alone). Against the CPU interpreter on the same programs (`internal/music` `TestSpectroStreamQNNAgainstCPU`, `TestMusicCoCaQNNAgainstCPU`): the decoder's samples 1.07 % off (the Neural Engine's 0.68 % against the reference), the encoder's first codes 248 of 250 the same, MusicCoCa's embeddings at cosine 0.999998 and more (the codes of "disco funk" differ from the third, as Core AI's and Core ML's do: docs/design/audio-models.md)
- `findConvTaps` (LFM3's) took MOSS's DiT's modulation `mul(layer_norm, slice(mod))` for a tap and failed on its input that is no constant (`maybeConst`)
- MOSS's DAC decoder: its stages over the Neural Engine's frames (1026 to 7992 a call) compiled for hours (stage 0 still in "VTCM Allocation" after 55 min at optimization 3; 10 min 37 s at 1). The compile grows faster than the frames and not steadily (stage 1: 207 frames 2 min 37 s, 405 59 s, 801 over 25 min), while a frame costs the same over any of them; so the HTP's stages take fewer frames a call (`sfx.DACStagesFor`, `dacFrames` filled by `internal/sfx/backends.go`: 261, 405, 999, 2250, 3996; the decoder reads a stage's frames from its program), 1 to 5 min each. Intel's layout of the DAC (convolutions along the width, dilated as they are) compiled as slowly and ran slower (stage 0 1.70 against 1.22 s)
- MOSS's DiT is right but slow: a group of 5 blocks over 1500 rows runs in 642 ms (128 ms a block; Anima's, tuned, 112 ms over 4096 rows). Not tuned yet: int8 (A16W8), the rows' layout of its elementwise operations, fewer steps
- Supertonic needed 1 D convolutions (as 2 D over (N, C, 1, T)), `erf` (QNN has none: tanh((2/√π)(x + 0.0894 x³)), the tanh form of the exact GELU, 0.057 % against the CPU), `softplus` (max(x, 0) + log(1 + exp(−|x|))) and `pad` of mode replicate (QNN's edge scheme gave NaN on the HTP: the edge slice tiled and concatenated). Its flow then crashed the HTP (`QnnGraph_execute` 1003) at its style attention: a matmul of a constant y of 2 batches and 2 heads ((2, 2, 128, 50), a set of keys for the guided and one for the unguided half) gives wrong values as one MatMul (`TestBatchedConstMatMul`: relative error 1; (2, 1, …), (1, 2, …) and the TTS depthformer's (12, 1024, 2017) are right), and is now a MatMul a batch, joined. A compile cache made before such a change of the lowering keeps the old context (the key holds the package and the lowering's version, not each rule): this session's Supertonic flows were removed by hand

### Speed (2026-12-05, after the first pass)

Against the other NPUs' figures (docs/design/audio-models.md), a Snapdragon X2 Plus:

| | before | now | M3 (Core AI) | Ryzen AI 9 365 |
|---|---|---|---|---|
| Whisper, a window's encoder and cross | 835–885 ms | 352–381 ms | 530–560 ms | 840 ms |
| Whisper, decoding | 130–170 tokens/s | 199–207 | 244–258 | 78 |
| Whisper, 6.8 s / 27.7 s of English | 1.13 / 1.46 s | 0.53 / 0.83 s (12.8× / 33×) | 5.6 s in 0.70 s | |
| LFM3-Audio TTS | 1.3× real time | 2.9–3.2× | 1.6–1.7× | 0.43× |
| Magenta RT2 | 1.9× real time | 2.7× | 2.1× | 0.3× |
| MOSS-SoundEffect, a step | 6.5 s | 2.5 s | 1.8 s (lut8) | 2.8 s |
| MOSS-SoundEffect, a step over the 60 s window | | 4.2 s (45 s of sound in 3 min 30 s, 50 steps) | 4.5 s (lut8) | 30 s at most |
| Supertonic 3 | 10–13× | 19.9× | | 6.2× |

- The audio models open the HTP at its highest clocks (`llm.AudioOptions`: the performance policy, burst, as Anima's). The default vote polls the RPC and leaves the clocks to the driver, which kept them low over these compute bound graphs: Whisper's encoder 870 → 375 ms, a group of MOSS's DiT 328 → 171 ms. The vote is the strongest of the devices open, so a chat beside an audio model runs at burst too while it is open
- The TTS text model without its head (lfm3's `hidden-out` 2, `speech.hiddenOnly`, programs `…-h`): 128000 × 2048 int8 read a frame for logits the speech output does not read; 24.5 → 20 ms a frame at the default vote
- MOSS's DiT: the attention's scale in the queries' norm weight (`sfx.scaledQueries`; the multiply of 12 × 1500 × 1500 scores was 31 of the self-attention's 39 ms), the feed-forward's GELU exact (`sfx.exactGELU`; the HTP's `Gelu` fuses into the linear, the tanh form's six operations were 22 of 51 ms), the norms' guard `max(x, −x)` unscaled as `abs` (`findAbsScaled`), the DiT in int8 (`qualcomm.convert` `dit_format`: a block 0.52 % off fp16's, about the Neural Engine's lut8). `TestDiTScaledQueries` checks the block against Core ML's on the CPU (0.000136; it caught a first try whose scale cancelled out, 0.238)
- MOSS's sounds of up to 60 s (2026-12-06, after Core AI's PR #520): the HTP has no weights shared between graphs, so the 60 s window (3000 frames) is a program of its own for each group of the DiT (`windowPrograms`, `bonsaiai-dit-blocks-N-f3000-r1-int8`, 224 MB each beside the 30 s window's), compiled at its first load. A group of 5 blocks over 3000 frames compiles in 2 min 17 s (the 6 about 14 min) and runs in 362 ms against 171 ms over 1500, 0.00105 off the CPU interpreter (`TestWriteDiTGroup`, then qnnlower's `TestProgramParts`). 45 s of waves on a beach: 4.2 s a step, 3 min 30 s in 50 steps, sound all through (−31 to −34 dB a second)
- Not taken: 16 bit integer activations (A16W8) for MOSS's DiT (370 against 342 ms: the linears are compute bound over 1500 rows), weight-only int8 for Whisper's decoder (22 against 12 ms a step: the HTP unpacks the weights), 1536 rows in place of 1500 (the feed-forward 51 → 40 ms with the tanh GELU, no gain with `Gelu`). fp16 linears top out at about 3.2–3.5 TFLOPS (`TestFFNRows`). Whisper's decoder on the integer path would need its linears' ranges measured over real speech (its cross attention reads an encoded clip), which a machine does not have when it prepares the model
- The clips of section 9 and of this section's first table were spoken by Windows' default voice, Microsoft Haruka (Japanese): Whisper detected their language as Japanese and LFM3-Audio heard "room twelve" as "11". With Microsoft Zira (en-US) Whisper detects English and writes "room 12"

## 13. Picture models (bonsaiai-image's recognition, 2026-12-06)

`bonsaiai-image`'s models other than the image generators run on the HTP from Core ML packages lowered as they load, as the audio models do (section 12): the ONNX models bonsaiai converts (RTMDet, RTMO, PP-OCR, YuNet, EfficientSAM's encoder) from the packages the CPU's executor runs, DA3 and MoGe-2 from an export of their own (`NAME-vN.qnn`, `depth.ownFormats`), SigLIP 2 too (`siglip.ownFormats`: an export of Format coreml opens Apple's Neural Engine). `chat.ConvertedNPU` says which NPU runs a model's converted programs: Apple's, Intel's, and the Hexagon NPU for the models models.yaml says were checked on it (`device: {…, qualcomm: npu}`: all of these now) or a command's `--device npu`.

| Model | Result (Snapdragon X2 Plus, against the CPU) | A picture | First run |
|---|---|---|---|
| RTMDet-tiny / s / m | the CPU's objects and scores within 0.02 (s: one suitcase at 0.31, the threshold, dropped) | 21 / 30 / 50 ms (the CPU 300 / – / 1000) | 17–43 s |
| RTMO-s | the CPU's keypoints within 4 px | 30 ms (378) | 4 s |
| PP-OCRv6 small | the CPU's lines and texts, scores within 1e-6 | detector 48 ms at 1280 × 736 (526), recognizer 186 ms in 2 calls (828) | each size 30 s – 1 min at its first picture |
| YuNet | the CPU's faces, boxes within 0.1 px | 4.2 ms at 640 × 480 (8.2) | 3 s |
| EfficientSAM-Ti / S | the CPU's mask (Ti 42014 against 42017 pixels, S 44059 against 44058) | encoder 0.43 s (13.4 s, bonsaiai's executor); the decoder stays on the CPU (0.26 s) | 70 s |
| DA3 SMALL / BASE / MONO-LARGE / METRIC-LARGE | SMALL's vit 0.24 %, head 0.11 % off the CPU interpreter (random inputs) | 0.18 + 0.03 / 0.23 + 0.06 / 0.62 + 0.12 / 0.62 + 0.13 s at 504 × 504 | 50 s – 5 min |
| moge-2 vits / vitb / vitl | vits's vit 0.61 %, dense 0.024 % | 0.17 + 0.77 / 0.52 + 0.78 / 1.70 + 0.83 s at 700 × 700 | 3 / 10 / 35 min |
| SigLIP 2 base / large | the CPU's labels in order, scores within 4 % | 22 / 51 ms (352 / 1439) | 20 s / 2 min |

What the HTP needed:

- `max_pool` (`PoolMax2d`: RTMDet's and RTMO's SPPF, PP-OCR's stem) and `pixel_shuffle` (`DepthToSpace` of mode CRD: DA3's and MoGe-2's heads, PP-OCR's detector)
- A `reduce_mean` over many values an axis at a time: PP-OCR's squeeze-and-excitation over 240 × 240 pixels gave Inf where the mean was 4 (its sum past fp16's 65504)
- `x / (1 + exp(z))` that is not a SiLU (SigLIP 2's tanh GELU written with exp, PP-OCR's binarization `1 / (1 + exp(-50 x))`, ONNX's Sigmoid): the HTP's exp of a large z is Inf and its divide by 1 + Inf gave NaN, not 0, every SigLIP embedding with it. They are x sigmoid(−z) (`expSigmoid`), a constant x in the sigmoid's tanh form (precise; Basic Pitch's and SwiftF0's packages as close to the CPU as before). Taking z at most 8 before the exp left it Inf on the HTP (a fusion), and the exp form was 30 % off besides
- The HTP's Sigmoid, which its driver says has no high precision form, took RTMDet's scores off: random inputs gave rtmdet-m 44.6 %, s 38.8 %, tiny 9.7 % off the CPU interpreter, and tiny found no person in a picture of one. `PreciseActivations` (0.5 + 0.5 tanh(x / 2), section 12's) for `rtmdet`: 0.50, 0.96, 0.44 %, a call 37 → 60 ms for m. MoGe-2's ViT took the same for its exact GELUs (3.7 → 0.61 %, 139 → 193 ms), its export naming it (`moge.vitArch`, `moge-vit` in the ViT's metadata on the Hexagon NPU alone). DA3's ViT gains nothing from it (0.24 % both, 170 → 307 ms) and RTMO writes its sigmoids as `sigmoid`, which the rule leaves (0.86 %)
- Tools: `TestProgramParts` compares every output now; `TestProgramIntermediates` runs a program with every value an output against the CPU interpreter rounding to fp16 (the NaN's first value); `TestProgramCuts` compares the last value of the program cut after every few operations, the graph fused as it runs (RTMDet's error grew with the layers, not at one operation: with every value an output nothing fuses and nothing was off)
- Not done: EfficientSAM's decoder on the HTP (Intel's program holds it, `llm.HoldsParts`), MoGe-2's dense head (0.77 s, 3 GB spilled a call), the compile of the first picture of each PP-OCR size
- From Hugging Face's packages alone (2026-12-10): the Hexagon NPU's programs of these models are the CPU's Core ML packages (the sources' `coreml`), which hold what a run reads beside the program in part files (`.onnxpart`: EfficientSAM's decoder, PP-OCR's dictionary and thresholds, Supertonic's tables, YuNet's shapes in the metadata). `llm.HoldsParts` was true for `coreml` and `coreai` alone, so a Snapdragon with an empty cache and no source of its own downloaded the ONNX files from the models' own repositories beside those packages (YuNet 0.2 MB, EfficientSAM-Ti 41 MB, PP-OCR 31 MB with `inference.yml`, Supertonic 400 MB), read of them YuNet's file (parsed at each load for nothing: the packages' metadata has its shapes), EfficientSAM's decoder and PP-OCR's `inference.yml`, and asked RTMDet's and RTMO's repositories for their ONNX file's size. It is true for `qnn` now (`GraphNPU.Parts`, in `internal/llm/backends.go`, which no export's version hashes), and the plans ask a repository for a file's size only where the file is among the parts. Checked with every HTTP/2 request logged (`GODEBUG=http2debug=1`): YuNet, EfficientSAM-Ti, PP-OCRv6 small, Supertonic 3, RTMDet-tiny, RTMO-s, SwiftF0 and Basic Pitch prepare and run with requests to `huggingface.co/bonsaiai/…` alone, their results the same as before. PP-OCR's settings from the part file take 1.5–3 ms (mapped, the dictionary's 18,710 entries as JSON) against 12–20 ms from `inference.yml`: next to a program's load (0.1 s and more) neither is worth a binary format of its own
- Magenta RealTime 2 was not from Hugging Face at all: its Hexagon programs (`Dir/qnn`, fp16) are not the `coreml` packages (the same weights, another `model.mlmodel`; the language model's are lut8 there), no source held them, and a Snapdragon converted them from the checkpoint it downloaded from `google/magenta-realtime-2` (2.1 GB with MusicCoCa's TensorFlow Lite files), even one that is no builder. It goes in the sources as a package compiled for the HTP now, as the chat models do (`qnn-v73`, `qnn-v81`: [distribution.md](distribution.md), Qualcomm packages, music models); until those are on Hugging Face with their commits pinned in models.yaml, a Snapdragon without a source that holds them converts as before

### Speed against the other NPUs (2026-12-06, after the first pass)

A call of the network (the host's resize and decoding apart), a Snapdragon X2 Plus against the figures of docs/design/vision-models.md:

| | before | now | Apple | Ryzen AI 9 365 |
|---|---|---|---|---|
| RTMDet-m | 50 ms | 23.5 ms | M1 18 ms, M3 10 ms | 330 ms |
| PP-OCR detector (1280 × 736) | 48 ms | 23 ms | M1 13 ms | CPU |
| PP-OCR recognizer (8 × 320) | 69 ms a call | 38 ms (64 in the app's two calls) | M3 4–5 ms | CPU |
| EfficientSAM-Ti encoder | 430 ms | 80 ms | M3 150–190 ms | 340 ms |
| DA3-BASE (504²) vit + head | 0.23 + 0.06 s | 0.06 + 0.04 s | M3 0.106 + 0.016 s | 0.43 s |
| moge-2-vits vit | 0.17 s | 0.15 s | 0.3–0.5 s the whole | 2.7 s the whole |

- PP-OCR's recognizer: ONNX's AveragePool (3 × 2 of stride (3, 2), a depthwise convolution of weights 1/6 as `internal/onnx` writes it) took 32 of its 69 ms as `DepthWiseConv2d` (`PoolAvg2d` 75 ms); its windows do not overlap, so it is a `ReduceMean` of (N C Ho, kh, Wo, kw) over kh and kw, in NCHW
- EfficientSAM's ViT: the exact GELU's erf (its tanh form, six operations) over (1, 4096, 768) in three dimensions took 28 of a block's 33 ms: erf and clip join the rows' form (section 11). The scores' scale goes on the queries (`findScaledScores`, `softmax(matmul(q, kᵀ) c)`: 430 → 407 ms alone)
- DA3's 1297 tokens (36 × 36 and the class token) is prime: no rows' form of a and b from 8 each, every elementwise operation in three dimensions. (1, 1, R, C) is as fast (the ViT 196 → 115 ms in the test, 60 ms in the app at burst; 0.31 → 0.68 % off the CPU), (1, R, 1, C) slower (539 ms)
- `PreciseActivations`' SiLU as h (1 + tanh(h)), h = x / 2, four operations for five (RTMDet-m 60 → 54 ms). h + h tanh(h), the same in exact arithmetic, gave rtmdet-m 50 % off on the HTP (a fusion), tiny right
- Not taken: the convolutions' NCHW tensors kept in NHWC between them (the elementwise operations on the NHWC forms, each NCHW form made when read: RTMDet-m's Transposes 260 → 60): the HTP compiled in 6 s for 35 and ran slower, RTMDet-m 55 → 76 ms, the recognizer 38 → 54 ms; the HTP's compiler already folds those Transposes. Still behind Apple: the CNNs (RTMDet, PP-OCR) at 2–8 times; EfficientSAM's decoder on the CPU (0.26 s; on the HTP as Intel's program holds it), MoGe-2's heads at 400² and 800² (0.8 s)
- `ImageRulesVersion` 3: the image models' contexts compiled before are built again (Anima's too, once)

## 14. FLUX.2 klein 4B (2026-12-06)

As Anima, converted on the machine at its first run (`flux2klein.ConvertQNN`, model-recipes.yaml `qualcomm.convert`): Core ML packages lowered as they load, the text encoder and the DiT int8 (A16W8 without ranges), the text encoder 9 layers a program (3), the DiT 2 double blocks and 4 single blocks a program (8), the VAE fp16. What differs from Core AI is in `internal/imagegen/flux2klein/qnn.go`, `mil/ranges.go` and `fluxvae/ranges.go`, which the Core AI versions do not hash (the shared files only took hooks that leave Core AI's export as it was: the DiT's Core AI programs written with the old and the new code were the same bytes but for `metadata.json`'s date).

### Every aspect ratio, every edit (`dit_rows`)

The HTP's graphs cannot share a weight (section 2): Core AI's functions a size and edit would hold the DiT's 3.7 GB (int8) again for each. As Anima's, the DiT's image rows are fixed (`mil.Dit` `Fixed`): the patches and the references' patches, zeros past them, their keys masked out (input `mask`; the attention with the heads together, 512 queries at a time: `QChunkAttention`). The last group gives all the fixed rows and the host takes the picture's. A loader wraps the programs (`rowsProgram`): it gives the first group the patches and the RoPE tables with zeros past the rows, and passes the residual streams between groups over the fixed rows as they are.

| set | draws | weights |
|---|---|---|
| 4096 rows | the eight sizes of `npu.qualcomm.sizes` (3995 to 4096 patches; 512² too) | 3.68 GB |
| 8192 rows | every edit the rows hold (`QNNEdits`): at a megapixel one reference of the picture's size or up to four of half, at 512² up to four (none of half where a side's patches are odd, 880 x 1168) | 3.69 GB |

- The export is 13.0 GB: text 2.73 GB, the DiT's two sets 7.37 GB, the VAE's decoder 8 sizes x 2 programs 0.80 GB, its encoder (a reference size each) 0.89 GB
- The 8192 set alone would be 9.3 GB with a step about twice as long; the user kept the two (2026-12-06)
- On the CPU interpreter the programs over fixed rows are 3e-4 off diffusers' (as those without the padding: `TestDitFixedRows`)

### Speed (Snapdragon X2 Plus, compiled)

| | time |
|---|---|
| a picture at 1024 x 1024 (a daemon just started) | 45 s: text 17 s, 4 steps 27 s (4.9 s a step), VAE 17 s |
| two together | 37 s a picture |
| 512 x 512 | 4.9 s a step (on the 4096 set) |
| an edit from one reference (1024 x 1024) | 12.8 s a step |
| first run | converting 3 min, the text's compile about 10 min, the 4096 DiT about 35 min, the 8192 about 2.5 h (a single blocks' group 20 to 24 min), each size's VAE 1 to 20 min |

- Loading was the cost: a context takes a second or more to make, and 41 of the first 66 s were loads. Now (`heldLoader`) the DiT's groups and the VAE's first program start loading in the background as the prompt's first program loads, and are held between pictures; for an edit, the set of its rows by the references encoded before. The DiT and the VAE's second program do not fit the HTP together (`QnnContext_createFromBinary` MEM_ALLOC): opening a stage of the VAE closes the DiT (in the background), which the next prompt loads again
- The VAE at optimization 1 (`vae_opt`, the program's metadata `com.github.shibukawa.bonsaiai.qnn.opt`, `qnnlower.MetaOptimization`): at 3 the first five stages at 1024² took 22 min and the last five had not compiled after 40; at 1, 3 and 6.5 min, running 2.7 s against 2.2
- "Failed to prepare graph … Error 6020" and "Failed to map buffer" appear while compiling; read back, the contexts run (section 2)

### Core ML packages the same bytes (2026-12-06)

The compile cache is keyed by the package's digest, and `Manifest.json`'s identifiers were random: the same program converted again missed the cache (3 hours of compiling again for FLUX.2 klein). The identifiers are now made from `model.mlmodel`'s bytes and its maps (the metadata) written in order (`mlpackage`'s `write`): every model's packages are the same bytes for the same program from their next build on (`TestPackageSameBytes`). Packages and caches of before still work

### Not yet

- Edits other than one reference at 1024² (half-size references, other sizes) not drawn
- 512² on a set of 1024 rows: a quarter of the 4.9 s step, for another 3.7 GB of DiT
- 45 s against AMD's 29 s at 1024²; the text encoder's three programs are loaded again each prompt (whether its 3.6 GB fits beside the DiT is not checked)
- `qnn-ARCH` packages

## 15. Ming-Image-0.2-Design (2026-12-07)

As FLUX.2 klein, converted on the machine at its first run (`ming.ConvertQNN`, model-recipes.yaml `qualcomm.convert`). The export is laid out as Apple's (`ling/`, `text/`, `image/` and their manifests), each function of Apple's programs a program of its own here (`NAME_FN.mlpackage`). The names stay Apple's (`NAME.mlpackage#FN`), and the runtime (`NEPipeline.open`) maps them by `image/qnn.json`. Ling's experts run on the CPU as on Apple's (the derived MXFP4), its other parts a program a row bucket (512, 1088). What differs is in `internal/imagegen/ming/qnn.go` (which the Core AI versions do not hash) and in the runtime's files (never hashed); the converter only took hooks that leave Core AI's export as it was (`mil/dit.go` `Fixed`, `QChunk`; `text.go`'s path for what is not Core AI: the DiT's first and last groups and the caption's Core AI programs written with the old and the new code were the same bytes but for `metadata.json`'s date).

- The DiT (6.15B) takes fixed image rows (`mil.Dit` `Fixed`): 4096 rows (a caption of 512) for the eight sizes' text to image, 8192 (a caption of 1024) for every size's edit (one reference of the picture's size). The keys of the rows past the frames and of the caption's pads are masked out (the noise refiner's over the frames alone), the attention with the heads together, 512 queries at a time; `qnnDitProgram` lays out the rows. On the CPU interpreter the groups over fixed rows are 1.6e-7 off those without the padding (`TestDitFixedRows`)
- The sizes are Apple's eight (the DiT's patches a multiple of 32: AMD's 880 x 1168 and the like do not pass)
- The export: the text (Ling's other parts, two buckets), the DiT's two sets (about 6 GB each at int8), the connector, the vision tower, the VAE (its stages as 3 programs: 0 to 4, 5 to 8, the 4-channel head; optimization 1)

### What the HTP needed

- **The caption's program gave NaN**: the Neural Engine's form (a head at a time, its softmax of exp, max and divide) meets the HTP's exp of about -1e4 (the pads' mask), which is NaN. On QNN the caption's attention keeps the heads together too (QNN's Softmax; `TestDitCapHeadsTogether`: 2.4e-7)
- **The DiT's attention output projection overflowed fp16**: in the first noise refiner block its input was at most 410 and its output past 65504 in 4096 values, then NaN everywhere (found with a run's inputs through `TestPartsAgainstCPU`'s `_INPUTS` and the values inside through `_EXTRA`). It goes into a norm the scale does not change (`attention_norm2`), so with the heads together the projection gives 1/64 of it (`HeadsOutScale`; the feed-forward's down projection too: at 1/16 it reached 17808). The first group is 0.92 % off the CPU
- **An edit's reference through the VAE's encoder gave NaN**: in the encoder's last stage (the mid block) the activations reached 394, and its channel norm's squares (`chanNorm`: the mean of the squares) went past fp16 (Anima's decoder stays under 8). On the HTP x is divided by 64 before the squares (`mil.NormScaled`; the same norm). The last stage is 0.15 % off the CPU
- **The DiT's 11 groups do not all fit**: with 8 held (about 0.55 GB each at int8) the ninth's context failed (`QnnContext_createFromBinary` MEM_ALLOC). For a picture's steps the first 7 are held and the others loaded each step (`QNNHeldGroups`; about 1.6 s a group). An edit's groups over 8192 rows failed at the fifth with four held: 3 there (`QNNHeldEditGroups`)

### Speed (Snapdragon X2 Plus, compiled)

| | time |
|---|---|
| a picture at 1024 x 1024 | 3 min 30–45 s: the prompt 25–27 s (Ling 17–19 s, the connector 8 s), 11 steps (16–17.5 s a step, about 5 s of it loading the last four groups), the VAE 10 s |
| 512 x 512 | 3 min 33 s (on the 4096 set) |
| an edit from one reference (1024 x 1024) | 14 min 26 s: the image and the prompt (625 rows) 2 min 39 s, a step 60–130 s (8192 rows: 3 groups held, the other 8 loaded each step), the VAE 24 s |
| first run | converting 9.5 min (Ling's experts to MXFP4 among it), Ling's programs about 2 min, the connector 2 min, the 4096 DiT about 1 h (5–7.5 min a group), each size's VAE 2–5 min, an edit's 8192 DiT about 11 h (at optimization 3, 14 min to 2 h 16 min a group, the later ones the longer in their VTCM allocation; optimization 1 would be shorter, kept at 3 by the user's choice), the vision tower 15 min |

An M1 takes about 3 min at 1024², AMD about 2.

### Not yet

- Most of an edit's step is loading 8 groups (5–7 s each): smaller groups over 8192 rows to hold more, or the next group loaded in the background
- The last groups loaded each step, about 5 s: larger groups (fewer contexts), or the next group loaded in the background
- The connector at int8 is 3.7 % off the CPU on the HTP (random inputs); the pictures are fine, fp16 not compared

## 16. FLUX.3 klein (2026-12-08)

As FLUX.2 klein, converted on the machine at its first run (`flux3klein.ConvertQNN`, model-recipes.yaml `qualcomm.convert`); text to image only, as on the other chips. What differs is in `internal/imagegen/flux3klein/qnn.go` (which the Core AI versions do not hash); the shared files (`mil/config.go`, `mil/dit.go`, `pipeline.go`) only took hooks that leave Core AI's export as it was (the DiT's text and image mode blocks and its first and last single groups written as Core AI programs with the old and the new code were the same bytes but for `metadata.json`'s date).

- Core AI has a function a text length (80, 160) and a size, which on the HTP would each hold their weights. The programs take fixed rows instead: the text's longest, 160 (`QNNTextRows`: Qwen3-VL, context_embedder, the text's mode blocks, the single blocks), and the image's 4096 (`dit_rows`, `mil.Dit` `Fixed`). A prompt of 80 rows masks the text's keys from row 80 on and the image's past the picture's patches (`QChunk`'s input `mask`); Qwen3-VL is causal and its pads see the prompt alone, so it is the computation of the 80-row function. `qnnProgram` lays the rows out; the manifest has every size and text length, their programs the same files
- On the CPU interpreter the programs over fixed rows are 3.3e-4 off diffusers' (as those without the padding: `TestDitFixedRows`)
- The export is 9.3 GB (34 programs): Qwen3-VL (int8, 8 programs of 4 layers), the DiT (int8: the text and image mode blocks, 7 programs of 4 single blocks), the VAE (FLUX.2's: 2 programs a size, optimization 1)
- The fp16 overflows of FLUX.2 klein and Ming (the attention's projection, a norm's squares) did not appear: FLUX.3's projections give 1/32 already (`DitScale`)

### Speed (Snapdragon X2 Plus, compiled)

| | time |
|---|---|
| a picture at 1024 x 1024 | 4 min 10 s: text 18 s, 16 steps 3 min 46 s (14.2 s a step), VAE 23 s |
| first run | converting 40 s, Qwen3-VL about 5 min, the DiT about 40 min (3–7 min a program), the VAE at 1024² 10 min |

AMD takes about 1 min 45 s at 1024², an M3 about 2 min.

### Not yet

- 6 of the DiT's 9 programs held, the others loaded each step (`QNNHeldGroups`): fewer loads a step
- Edits (on no chip yet), `qnn-ARCH` packages

## 17. Qwen4-35B-A3B (2026-12-09)

The programs split at the attention and at the experts (`qwen4`'s `paged.go`, [llm-qwen.md](llm-qwen.md)) run on the HTP, the experts on the CPU (`internal/lowbit`'s 2 and 3 bits, models.yaml's `experts`), the attention and the indexer on the host. The parts are int8 with 16 bit activations (model-recipes.yaml `qualcomm.convert`). A program of 1 token and a prompt program of 128, 51 parts each.

### Fixed for the HTP

- **The decay's exp gave Inf**: the Gated DeltaNet's decay exp(G), G of layer 1 down to -112.9 on a token, came out Inf in a head instead of 0; the state Inf and NaN, the answer a run of unrelated tokens. Section 3's `exp`, well before -1e4. Qwen4 is in `qnnlower.ExpFloor` now; after it the 51 parts of the 1-token program are within 1.6 % of the CPU (`TestPartsAgainstCPU`, `step_valid` 1)
- **The prompt program crashed the compile**: a block's output added to the 4 streams with their weights (4 copies of it concatenated, (1, s, 4, d), times the weights (1, s, 4, 1)) after a linear crashes HNRD 2.41's `QnnGraph_finalize` at 128 rows (an access violation; not at 1 row). Built as a broadcast instead, (1, s, 1, d) times (1, s, 4, 1), no copies (`qnnlower.StreamsBroadcast`, `findStreamCopies`). `TestStreamsInject`: copies, rows (the streams as rows) and tile crash, broadcast alone compiles
- **RMS norms of small heads**: an RMS norm after a transpose is wrong for heads of 4 and 32 over several rows (relative errors 0.7 to 30), right for 128 (this model's 32 of 128) at 1 to 32 rows (`TestHeadNormAfterTranspose`). The small synthetic model is checked with heads of 128 (`qwen4.TestQNNPaged`: 0.9 % up to the dense context, within 10 % past it where the indexer's groups change, every next token the same)
- Two fp16 programs do not load together (the weights not mapped, the driver's compiler crashing); int8 ones do

### Calibration

- The calibration on the CPU (`calib.MeasureRouted`) passes a part's named outputs (`hc_res_N`...) to the later parts and adds the n-gram rows to a token's row
- The interpreter keeps a run part's weights as float32: 21 GB of the process for the 51 parts, more than a 32 GB machine has beside the experts. A model whose weights as float32 are over a quarter of the memory has each part opened for its run and closed (`cpuProgramReopened`): 8.9 GB, 7 min 22 s, the same values
- The experts are placed by the memory as a run's (not wired, Windows read the 17 GB a page fault at a time, over and over)

### Speed and precision (Snapdragon X2 Plus 32 GB, warm)

| parts, experts | KL against fp16 (English / Go / Japanese) | top-1 | prompt | generation |
|---|---|---|---|---|
| fp16, 3 bit (the 1-token program alone) | — | — | 1.3 tokens/s | 4.7 tokens/s |
| **int8 (calibrated), 3 bit** | 0.029 / 0.005 / 0.027 | 94–97 % | 80 tokens/s (1457 tokens in 18.3 s; 128 rows. 68 tokens/s with the 32 rows of now) | 6.3–7.7 tokens/s |
| int8, 2 bit, KV int4 (the 16 GB setting, on the 32 GB machine) | not measured | — | — | 6.8 tokens/s |
| int8, MXFP4 (`--memory 48`) | — | — | — | 4.2 tokens/s |
| int4 (a scale a row, not calibrated), 3 bit | 2.64 / 0.37 / 2.62 | 44–85 % | 68 tokens/s | 10.0–10.7 tokens/s |

- KL by `chain`'s `TestQNNKL` (3 texts of 128 tokens, with the n-gram rows). int4 is not usable; int8 is taken
- A step of 136 ms (int8, 3 bit; `BONSAIAI_PROFILE`, `BONSAIAI_DEV=timing,moe.time`): the 51 parts on the NPU about 73 ms (a Gated DeltaNet layer's 1.4 to 2.5 ms, its state of 1 MB in and out; an attention layer's 0.5 to 1 ms, the head 4.8 ms), the experts of 40 layers about 53 ms (1.32 ms a layer), the host's attention of 10 layers about 15 ms
- MXFP4 experts take 2.85 ms a layer, slower than 3 bits: 32 GB stays on 3 bits, as models.yaml has it
- The first compile is about 32 min for the two programs (29 of them the 128-row one; 5 min with 32 rows, about 8 in all); compiled, they load in 20 to 30 s
- The same model: 5.8 to 7 tokens/s on AMD, 9.1 on an M1

### 16 GB (16 GB locked on the 32 GB machine, 2026-12-09)

A process holding 16 GB with `VirtualLock` beside the run, the experts placed as on a machine of 15.6 GB (`BONSAIAI_DEV=moe.physical=15.6`, `BONSAIAI_MEMORY=16`); the other applications and Windows at about 5.7 GB.

| programs | result |
|---|---|
| two (1 token and 128 tokens a call) | 0.2 to 0.3 GB left free while the second loaded (twice with 16 GB locked, once with 14: there the second took 5 min 55 s to load). The machine went down after each, but its lid's action had gone back to sleep, and the move to sleep may be why (bug check 0x19C is the power transitions' watchdog). No run reached an answer |
| one (the one that generates reads the prompts) | runs: warm, 3.6 tokens/s, a prompt of 31 tokens in 8.7 s; just after a restart 1.6 to 2.5 tokens/s. 0.5 GB free at the least |

- 16 GB has no room for the second: the recipe's `prefill_from: 24` gives machines under 24 GB one program unless told (`chat.PrefillFor`)
- Of a step's 257 ms the experts take 4.33 ms a layer (1.3 on 32 GB): 3.8 GB wired (75 % of the runs), the others not fitting the page cache and read from the disk
- Prompts a token a call, so long ones are slow (about 5 min for 1000 tokens). Not yet: one program of 8 tokens a call (PLaMo 3 Translate 8B's form), the two programs sharing their weights

### What the programs hold (2026-12-09)

What the HTP holds is no process's (the driver's shared memory): measured as the system's commit charge (nothing locked, the experts not wired, `moe.wire=0`).

| loaded | compiled size | commit charge grew by |
|---|---|---|
| the 1-token program (51 parts) | 2.30 GiB | about 3.4 GB |
| the prompt program (51 parts; its head the 1-token one's) | 1.92 GiB | about 6.6 GB (the same at 128 rows and at 32) |
| both | | 10.3 GB: every process's private bytes 1.0 GB of it, the nonpaged pool 2.2 GB |

- A part (a context) takes about 33 MiB besides what it holds (`TestPartsMemory`: 49 MiB for a binary of 17.5, 81 for 47, 107 for 71): about 3.6 GiB for the 102 parts and the attention programs
- The other 3 GB or so come with the second program taking a second process domain (PD) of the HTP. Parts loaded and kept in one test process (`TestPartsMemory`'s `_KEEP`): the prompt program's 50 parts alone +4.1 GiB, the 1-token program's 50 alone +3.1, both, 100 parts, +9.2. The first 50 go into PD 0; then PD 0 turns parts away 45 times (err 1002 and 5005), they go into the next PD, and from there each part adds about 85 MiB. Not the shared memory (the same with `qnn.shared=0`) nor the room held for the KV (the same with `qnn.reserve=0`)
- The prompt's rows do not matter: 32 rows hold the same. They read 1457 tokens in 21 to 22 s (128 rows: 18.3 s) and compile first in 5 min (128: 29 min): the recipe's `prompt_rows: 32` now
- Not yet: several graphs in a context (less of the fixed part), the prompt program's other 2.5 GB

### Faster generation (2026-12-09, from the ideas of [amd-flm.md](amd-flm.md))

| change | one program (the 16 GB form) | two programs | energy a token |
|---|---|---|---|
| before | 8 to 10 tokens/s (12 on some runs) | 6 to 9 | |
| **the attention programs loaded before the parts** (`chain`'s `loadAttnSet`, the HTP alone; `BONSAIAI_DEV=chain.attnfirst=off` for the order before) | **12.1 to 13.6** | 8.5 to 9.8 | 1.22 to 1.29 J (system) |
| also the experts' CPU workers kept awake (`mxfp4.spin=300,mxfp4.workers=4`) | 16.1 to 16.3 | 11.7 to 11.9 | 2.07 to 2.10 J, the CPU about 15 W |
| **`bonsaiai-chat --boost`** (the setting `boost: on`): the NPU in burst (`PowerPerformance`), the workers waiting 300 µs (`chat.Config.Boost`, `mxfp4.SetSpin`) | **18.4 to 18.5** | | 1.85 to 1.96 J (1.32 J by default) |

- Why: the HTP puts a context in the first of its process domains with room. The attention programs loaded after the 51 parts (generation calls the 512-key `attn512-single2` 10 times a token) went into the next one, and each call crossed into it and back: 2.4 to 4.8 ms a call (0.2 in the same domain). Which domain they took went by the room at the load: runs split into 8 and 12 tokens/s
- Kept awake, the workers take a layer's experts in 0.26 ms, not 0.88, and the whole step shrinks (the CPU's work between the NPU's calls too). 100 µs of waiting does as well as 5 ms; the energy is 65 % more a token. Not the default: `--boost` chooses it. The default vote already polls the RPC (section 6)
- The CPU's kernels are not slow: a 3-bit 1024 × 2048 product 76 µs on a thread, MXFP4 47 (`internal/lowbit`'s `BenchmarkRows`). Generation's 1.3 ms a layer was mostly the workers waking (median 0.52 ms, mean 1.48, p90 4.3). MXFP4's experts were slower (`--memory 48`) because 17 GB did not all wire
- The prompt's experts already run several chunks together on the CPU (`decode`'s waves, `chain`'s `runMany`, `moe.pipe`): 0.17 ms a token a layer, the same with `moe.pipe` 4 and 16; about 10 s of the CPU's for 1457 tokens, but behind the NPU's (`moe.pipe`)
- A kernel of many rows for the low-bit formats: the rows decoded once into int8 (k times the level) and a scale a block of 32 (`lowbit`'s `DecodeI8`, NEON), multiplied with 8 vectors at a time by SMMLA (`mxfp4.RowsI8`, `mmI8NEON`), where a layer's expert takes 6 vectors or more (`experts`' `runJobsI8`; `BONSAIAI_DEV=moe.i8mm=off` for `Rows4` as before). 16 vectors: Q3 585 → 250 µs, Q2 523 → 230 (`BenchmarkRows16`). Qwen4's prompts are not faster for it: 1457 tokens 20.7 → 19.7 s. The NPU's parts bound them (265 of a 32-row step's 280 ms, about 13 s over 46 steps), the experts running behind them. It counts where the experts come forward (a prompt program of 128 rows, faster NPU parts)
- The prompt's NPU time (10.9 s for 1457 tokens) is about 9 s of Gated DeltaNet layers' parts, 30 layers × 46 calls × about 6.5 ms. The delta rule over one chunk of 32 rows, its triangular system solved by doubling (9 products in turn, not 28), took a part of the real shape 5.37 → 4.98 ms (−7 %, about 0.5 s in all): not taken, the time spread over some 210 operations and the state's 1 MB in and out. Programs of more rows do more: 128 rows read 1457 tokens in 18.3 s (32 rows 21), holding the same memory. 32 rows are for the first compile on the machine (29 min against 5); a package compiled offline by QAIRT does better with 128
- The prompt's CPU side (2026-12-09): the 21 s of 1457 tokens were about 12.6 s of NPU steps and about 8.5 s of the CPU's not overlapping them. The engine's CPU profile (`BONSAIAI_DEV=engine.pprof=FILE`) showed two things:
  - the n-gram rows were computed a token after another (`chat`'s `rows`): 16 rows a token read at random from the 10.9 GB table, each disk read waited for in turn (8.8 s that looked like `mxfp4.Dequantize`). Now 32 tokens at once (`ctxRowsAtOnce`; `llm.ContextRows` may run in several goroutines)
  - the SMMLA path (`runJobsI8`) ran only when every expert of a call had 6 vectors or more: now expert by expert
  - 21 → 14.6 to 15.6 s (about 95 tokens/s); 14.8 s with `moe.pipe=16`, 17.7 without SMMLA. What is left is nearly all the NPU's steps
- MTP drafts not yet: Go's Qwen4 has no MTP layer, and the derived checkpoint drops `mtp.`. On AMD 5.8 → 6.9 tokens/s

### Not yet

- A measurement on a real 16 GB machine (above: 16 GB locked on the 32 GB one)
- `qnn-ARCH` packages (no version), the rest of a step (the experts' 1.3 ms a layer, the Gated DeltaNet layers' parts)
- The download ahead takes no bf16 release (117 GB) for a model converted from a derived checkpoint (`chat.FetchConvertInputs`)

## 18. FrogNano-4B (2026-12-12/13)

Qwen3.5-4B's structure (`qwen35`: 24 Gated DeltaNet layers and 8 of full attention) on the HTP's integer path (model-recipes.yaml `qualcomm.convert`: int8, 633 linears calibrated in 11 min), split at its attention, with the multi-token prediction layer's drafts. `qnnlower.ExpFloor` takes `qwen35` (the decay's exp, as Qwen4's).

### What made it faster (Snapdragon X2 Plus 32 GB, an answer of 600 tokens)

| change | tokens/s |
|---|---|
| first run: programs of 8 rows, the MTP layer in fp16 with its output layer of 248320 rows on the HTP | 10.1–12.9 |
| the MTP layer's output layer left to the CPU, its hidden state scored by `DraftScan` as on a Mac (`chat.mtpHostHead`): a draft 31 → 11 ms | 11.8 |
| the host's replay of the Gated DeltaNet's state (`qwen35.ReplayState`) in NEON (`vecops.DecaySub`, `AddScaled`), every layer's at once (`decode.replay`): 12 → 5 CPU seconds a minute | 12.5 |
| programs of 4 rows a call (`draft: 4`; the layer gives 2 drafts at most): a step's 9 parts 92 → 65 ms; 3 rows were slower | 15.4–15.7 |
| the tables' file prefetched a page at a time and locked in the working set (`safetensors` on Windows): the working set was trimmed every few seconds and each token's row was a page fault, 4.7 s of 2 minutes | 18.6–19.6 |
| packaged (qnn-v81), the machine idle | code 20.3–23.3, prose 17.5–18.7 |
| the prompt program's delta rule in chunks of 64 (`qwen35.deltaRuleWide`, after Qualcomm AI Hub's Qwen3.5: the chunks in the batch axis, (I + N)^-1 solved once by a banded seed and products, one product with the state a chunk; `llm.GraphNPU.DeltaChunk`), packages A/B, 4 runs each, power mode at best performance | a prompt of 2512 tokens 7.75 → 6.4 s (a part 25–29 → 18–26 ms); generation the same, 22–26 tokens/s |

A step of 4 rows: 9 parts of 4.9–5.4 ms and the head 10.3 ms, 8 attention calls of 0.8 ms, 2 drafts of 10.7 ms (the MTP layer's 3 programs), the host about a fifth of the time. A prompt of 2508 tokens: 5.9–6.0 s (128 rows a call, a call's 9 parts 32–36 ms).

### Memory

The system's commit charge: 15.3 GB with the two programs (the one that reads prompts beside it), 9.2 with the one that generates alone (it then reads prompts 4 tokens a call: 443 tokens in 7.7 s). The recipe's `prefill_from: 24` gives machines under 24 GB the one program, as Qwen4's. The second program's parts go into a second process domain of the HTP (section 17).

### Tried, not taken

- Programs of 3 rows (15.3 tokens/s against 15.7), the MTP layer in int8 uncalibrated (part1 2.3 → 5.3 ms), fewer clusters of `DraftScan` (drafts accepted 298 → 244 of about 600)
- A prompt program of 256 rows: its graph memory was not set up (`Failed to map buffer`, PD 0 full) and its compile went past an hour
- Other forms of the delta rule's chunks: its triangular system by plain doubling lost the values even in fp32 (the powers of N cancel; the band of Qualcomm's seed is what keeps it); the system for every chunk at once as one block diagonal matrix made a part 33 → 50 ms (8 times the products); chunks of 16 with the series in turn, no faster than 8. The wide form in the 4-row generating program made it slower (21.6 → 13.9 tokens/s): it keeps the chunks of 8. In fp16 the chunks of 64 with the banded solve are 0.21 % off (8 rows: 0.17 %), 0.32 % on a token repeated (0.31)
- The cut graphs (`TestCutTimes`) put a part's time in its delta rule's chain, but they compile without the run's power vote: 73 ms against 33 in a run, so they do not say what the int8 part spends. The driver gives no time by operation (section 2)

### Not yet

- The prompt: about 390 tokens/s here (6.4 s for 2512 tokens), about 540 on an M2, about 1650 on AMD's NPU (FastFlowLM's kernels), 2122 for Qualcomm's own Qwen3.5-4B on a Snapdragon X2 Elite through llama.cpp's `ggml-hexagon` (GenieX, hand written HVX/HMX kernels). A time by operation (QNN's detailed profile, optrace) would say where a part's time goes; a backend on `ggml-hexagon` is the large step
- Measurements wander: a restart with the power mode at best performance gave 22–26 tokens/s where the same package gave 13–14 hours after earlier force-stopped engines (and 20–23 before them). Restart before a series, and interleave A and B
- The two programs sharing their weights (one context of several graphs), which would let 16 GB read prompts 128 rows a call
- agentbench on the Snapdragon; the `qnn-v73` package run on a Snapdragon X
