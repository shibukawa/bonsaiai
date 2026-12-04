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
| Saving and reading back contexts | Work (context blob 3.3.3); checked with `QnnContext_validateBinary` as read, compiled again when refused |

- A context run right after its compile may fail to allocate a later graph's weights ("Could not allocate persistent weights buffer", then `GRAPH_DOES_NOT_EXIST`): a compiled context is read back from its binary before it runs. `Failed to map buffer` still shows in the log while a model compiles (it runs once read back)

## 3. Numerical traps

- The HTP's `exp` is 5 % off above e^7, and Qwen3-0.6B went NaN within 4 layers: `blocks.SiLU` is lowered as x · `Sigmoid(x)`
- MIL's RMSNorm (a mean of squares) was 1 % off where a head norm's mean (6e-6) is below fp16's normal numbers: lowered to QNN's `RmsNorm`
- The integer path (16 bit activations) is weak against wide activations: Qwen3-0.6B has a 6388 and falls (KL 0.12 / 0.61), so it stays fp16. Only LFM3's family is int8 (model-recipes.yaml `qualcomm.convert`)
- LFM3-1.7B does not hold 4 bit weights: its MLP in int4 by row KL 1.99, g128 0.68, one layer alone 0.08. Its weights are already near Gaussian and a Hadamard rotation does not help. The output layer alone in int4: KL 0.015 → 0.035 and no faster
- One layer's error is 2e-4 in fp16 and 3.5e-4 in int8 and int4: the HTP's arithmetic, not the encoding

- gpt-oss-20b's residual reaches 41540 (layer 6's experts' output on a prompt's first token). Two of the HTP's fp16 operations then fail, found by comparing each part with the CPU interpreter (`TestPartsAgainstCPU`: `BONSAIAI_TEST_QNN_PARTS_OUTLIER`, `_QK`, `_CAUSAL`, `_EXTRA` for values inside):
  - The norms' guard x / (max|x| + c): the HTP divides 128 rows by a reciprocal, 1/41536 is under fp16's normal range, and the row became NaN (from about 20000; one row of a program of 1 token held). Lowered as x · rsqrt(d) · rsqrt(d)
  - The attention's exp of scores masked by -1e4: Inf once q and k were large (spreads of 4 and 20), so l and o NaN. Lowered as exp(max(x, -64)), the same in fp16
  - Both for gpt-oss alone (`qnnlower.RootDivide`, by the programs' metadata or, for the attention and mass programs, which have none, their description's title), so that no other model's compiled programs change; its compile cache key takes it (`rootdivide`)
  - Before them, a prompt read in one call wrote NaN into the caches and the answer was tokens repeated; a program of 1 token a call was right ("The capital of Japan is" → " Tokyo.")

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

- Quantized weights with fp16 activations pay only at the compiler's optimization level 3. The integer path gains from it too (LFM3-1.7B's short answer 36.4 → 42.9–44.1 tokens/s)
- Programs over short chunks beat one program reading a large chunk: the shortest is 512 (`GraphNPU.ShortestChunk`: 8192 alone 11.1, from 512 15.3 tokens/s; 256 the same)

### A mixture of experts: the chosen expert's weights (2026-12-03)

The host picks a token's experts (llm.Routed), so the HTP must read weights it learns of at run time. With the stock HTP of HNRD 2.41 (no DSP code of our own) none of the ways reads them at the speed of weights held in a graph. LFM2-8B-A1B's shape: an expert is a SwiGLU of 2048 × 1792 (11 MB in int8), 4 of 32 a token; one row (a generated token), optimization 3, RPC polling (`internal/qnn` `TestDynamicExperts`, `TestSwitchedExperts`).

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
| CPU, MXFP4 (`experts.Host`, NEON, 8+ cores) | 0.29–0.40 ms | | 22 layers 6.3–8.9 ms a token; 128 rows a layer 10.5–11.9 ms with I8MM (SMMLA), 21–27 without (`TestHostTimeLFM2`) |

One expert picked from E held in the graph: the candidates' outputs chosen by `ElementWiseEqual` on the expert's number (an input) and `ElementWiseSelect`.

| Graph option | E 8 | E 32 |
|---|---|---|
| One expert alone (the floor) | 0.33 ms | 0.35 ms |
| Every expert summed (all read) | 1.76 ms | 6.14 ms |
| `ENABLE_PREDICATION` (19) | 0.82 ms | 2.01 ms |
| Neither, or `ENABLE_SWITCHED_OPS` (23) alone | `MEM_ALLOC` at finalize | |

A prompt's rows (2026-12-03, `TestDynamicExperts` QV_HIK, QV_ROWS): every expert held in the graph, static int8.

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

- A change of the lowering raises `qnnlower.FormatVersion` (in the compile cache's and the packages' keys); a change of what a package holds raises `models.NAME.qualcomm.version` too (`TestQualcommVersions` checks)

## 6. Runtime settings

| Setting | Default | To change | Lesson |
|---|---|---|---|
| Performance vote | Poll the RPC up to 4 ms, clocks left to the driver (`qnn.PerfPoll`, `PollMicros`); `PowerPerformance` takes burst | `BONSAIAI_DEV=qnn.perf=burst\|poll\|burst-nopoll`, `qnn.poll=US` | Most of burst's gain is the polling (the clocks alone: 21.3 → 23.4). Polling spins a CPU core (3–4 W) but a token's energy stays within the noise |
| Compiler optimization level | 3 (`qnnbackend.OptLevel`, `DefaultOpt`), the same for compiles on the machine and `Prebuild` | `BONSAIAI_DEV=qnn.opt=N` (0: the driver's own) | The first compile is longer (1m37s for two programs) |
| Shared memory | Inputs and outputs shared with the HTP (`qnn.Shared`: the driver's `libcdsprpc.dll` `rpcmem_alloc` (heap 25, flags 1) and `rpcmem_to_fd`, registered as ION by `QnnMem_register`), in every context of a graph that uses them (`Shared.Register`) | `BONSAIAI_DEV=qnn.shared=0` copies | Copies were cheap; the attention's chunks read uncopied by both the generating and the prompt programs: a 128 row attention 60 → 52 ms |
| Compile cache | Context binaries (`.qnn`, `.qnn.json`), keyed by `bonsaiai-qnn-v1`, `FormatVersion`, the program's digest (with `qnn-ranges.json`), the front end's build id, HNRD, the HTP's architecture and the optimization level | | LFM3-1.7B starts in 12 s instead of 1m06s |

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
| `internal/qnn`'s tests (`BONSAIAI_TEST_NPU=1`) | `TestWeightBandwidth`, `TestQuantBandwidth`, `TestQuantVariants` (`QV_ROWS`, `QV_OPT`, `QV_PERF`, `QV_ONLY`), `TestA16Weights`, `TestMLPPaths`, `TestAttentionParts`, `TestElementwiseShapes`, `TestShared`, `TestMatMulHNRD` |
| `internal/qnn/qnnlower`'s tests | `TestA16KL`, `TestQuantKL` (KL against the HTP's fp16), `TestGatedMLPSame`, `TestAttentionSpeed`, `TestOpList` |

## 9. Where it stands (LFM3-1.7B, 2026-12-02)

| | Snapdragon X2 Plus | M1 (Core AI) |
|---|---|---|
| Short answer | 46.1–46.7 tokens/s | 36.7 |
| After 5.5K tokens | 51.5 tokens/s | 41.6 |
| Prompt of 5508 tokens | 5.0–5.2 s | 4.2 s |
| KL against fp16 | 0.015 | |

int8 weights with 16 bit activations, `paged.Single`, optimization 3, polling.

LFM2-8B-A1B (a mixture of experts, its experts on the CPU: [moe.md](moe.md)): short answers 42.7–48.1 tokens/s, 32.7–35.3 after a prompt of 5753 tokens read in 17.5–17.9 s, the parts in int8 with 16 bit activations (2026-12-03).

## 10. Not taken, not done

Details in [performance.md](performance.md), "Not yet verified", Qualcomm.

- 8192 keys as two chunks of 4096: the merge's log-sum-exp is dear (section 4)
- The output layer in int4, logits' top-k on the HTP, one `Quantize` for one input: no faster, or the host's time is small already
- Short chunks' attention on the CPU: inside bonsaiaid the CPU's clocks drop while the NPU runs, 1.5–3.6 ms a call
- Every elementwise value as `[1, rows, 1, n]`: the parts were no faster
- Not done: contexts past 32K, sharing the two programs' weights, Snapdragon X (V73), Linux, Snapdragon X2 Elite's efficiency cores
