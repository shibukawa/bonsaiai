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
| `internal/qnn/qnnlower`'s tests | `TestA16KL`, `TestQuantKL` (KL against the HTP's fp16), `TestGatedMLPSame`, `TestAttentionSpeed`, `TestOpList` |
| `internal/qnn/qnnlower`'s tests of the image models | `TestImageOps`, `TestProgramParts` (`BONSAIAI_TEST_QNN_PARTS`: any program on the HTP against the CPU interpreter, timed), `TestGeluSpeed`, `TestImageAttention`, `TestImageHeads`, `TestLayerNormRange`, `TestLoadBinaryTime`, `TestImageRulesLeaveOthers` |

## 9. Where it stands (LFM3-1.7B, 2026-12-02)

| | Snapdragon X2 Plus | M1 (Core AI) |
|---|---|---|
| Short answer | 46.1–46.7 tokens/s | 36.7 |
| After 5.5K tokens | 51.5 tokens/s | 41.6 |
| Prompt of 5508 tokens | 5.0–5.2 s | 4.2 s |
| KL against fp16 | 0.015 | |

int8 weights with 16 bit activations, `paged.Single`, optimization 3, polling.

## 10. Not taken, not done

Details in [performance.md](performance.md), "Not yet verified", Qualcomm.

- 8192 keys as two chunks of 4096: the merge's log-sum-exp is dear (section 4)
- The output layer in int4, logits' top-k on the HTP, one `Quantize` for one input: no faster, or the host's time is small already
- Short chunks' attention on the CPU: inside bonsaiaid the CPU's clocks drop while the NPU runs, 1.5–3.6 ms a call
- Every elementwise value as `[1, rows, 1, n]`: the parts were no faster
- Not done: contexts past 32K, sharing the two programs' weights, Snapdragon X (V73), Linux, Snapdragon X2 Elite's efficiency cores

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
