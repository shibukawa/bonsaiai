# Qualcomm: the Hexagon backend (GenieX / llama.cpp)

[日本語](qualcomm-hexagon.ja.md)

Plan for running some models on llama.cpp's ggml-hexagon backend with the Microsoft-signed DSP bundle from Qualcomm's GenieX, alongside QNN ([Qualcomm](qualcomm.md)). Written 2026-12-13. "Hexagon backend" below means this path.

## Goal and principles

- **Reach Qualcomm's own speed first.** Qualcomm's Qwen3.5-4B on GenieX gets 2122 tok/s prefill and 30.6 tok/s generation on the Snapdragon X2 Elite. BonsaiAI's FrogNano-4B on QNN gets 390 and 22–26. Quality checks (KL, agentbench) come after the speed is reached.
- **Nothing extra for users to install.** Everything ships in BonsaiAI, except `libcdsprpc.dll`, which is in the NPU driver.
- **QNN stays.** The runtime is chosen per model in model-recipes.yaml, the same as AMD's IRON vs FastFlowLM. QNN is the fallback whenever the Hexagon backend can't be used.
- **No switch without measurements.** Each model moves only after an A/B against QNN.

## Why a signed bundle

Windows loads DSP code only through a Microsoft-signed catalog (Code Integrity, checked through FastRPC). QNN needs none of this, because its DSP code is in the signed NPU driver and QNN contexts are data. Our own DSP kernels would need Hardware Dev Center attestation signing with an EV certificate. SignPath and Artifact Signing don't cover it. So BonsaiAI takes GenieX's signed files unchanged. Linux needs no signing (unsigned PD).

## Layers

```
BonsaiAI's engine (Go)
  └ model graph builder for ggml (new: ports of the existing per-architecture code)
      └ ggml + ggml-hexagon host DLLs (built by us from the llama.cpp commit GenieX pins, called via purego)
          └ libcdsprpc.dll (FastRPC, in the user's NPU driver)
              └ the 6 DSP files: libggml-htp-v73/75/79/81/85.so + libggml-htp.cat (unchanged from GenieX's signed bundle)
model: GGUF, one package for all NPU generations (BonsaiAI's own conversions, on the NAS/HF)
```

## Phases

### P0: feasibility

1. Extract the GenieX v0.13.0 SDK zip into a new, empty folder. Confirm the signed bundle loads without test-signing. Then confirm that a tampered `.so` is refused, which shows where the check happens.
2. Reproduce Qualcomm's number with a public Qwen3.5-4B GGUF and GenieX's own tools on this machine (v81).
3. Convert FrogNano-4B to GGUF Q4_0 ourselves and measure prefill and generation against QNN (6.4 s and 22–26 tok/s), plus memory. Also measure Q8_0.
4. Check which ops run on the DSP. As far as we know, the matrix kernels take Q4_0, Q8_0 and MXFP4 (plus F16/F32), and other types fall back to the CPU. FrogNano's delta-rule layers and the MTP head must not fall back to the CPU either, or the prefill gain is lost.
5. Licenses: GenieX (BSD-3), llama.cpp (MIT), the Hexagon SDK needed to build the host side (conditions for its generated stubs and headers), NOTICE contents.

**Go if:** the bundle loads without test-signing, and FrogNano is at least 2× faster at prefill or at least 20 % faster at generation than on QNN. Quality is measured later, before any model ships.

### P1: runtime integration

- Path ② (our own ggml graphs) keeps BonsaiAI's MTP drafting, prompt store and long-context handling. Path ① (llama.cpp's high-level API) ships sooner but replaces them. One middle path: FrogNano on ① first, then ②. To be decided after P0.
- Build the host DLLs (windows/arm64) in CI, pinned to the GenieX release's llama.cpp SHA.
- **Shipping the native files (decided 2026-12-13):** release binaries carry a zip appended after the image (the PE overlay or the ELF tail, never mapped into memory). It holds the host DLLs, the 6 DSP files unchanged, and possibly QnnHtp.dll in place of the bao translation. GitHub Actions appends it before Authenticode signing; the reader finds the zip's end from the PE certificate table, since the signature comes after it. At first use the files are extracted by SHA-256 to `%LOCALAPPDATA%\bonsaiai\native\<sha256>\` (temporary file, then rename), the DLLs are loaded with purego, and the folder becomes `ADSP_LIBRARY_PATH`.
- **Shipped (2026-12-16):** the release workflow appends the zip to bonsaiaid.exe of the windows/arm64 archive only, the binary that runs the models (8 MB: `go run ./tools/ggml/bundle -append`).
  - It holds GenieX v0.14.0's prebuilt host DLLs, not ones CI builds: ggml-base, ggml, and the ggml-cpu, ggml-hexagon and ggml-opencl that ggml.dll links. It also holds the DSP side (`libggml-htp-v73`…`v85.so` and the signed `libggml-htp.cat`, unchanged), and GenieX's (BSD-3-Clause) and llama.cpp's (MIT) licenses, which are also in `internal/ggml` for the archive's `licenses/`.
  - The SDK zip is pinned by SHA-256 in the tool.
  - The zip's comment marks it. Its offsets are the file's, so `archive/zip` reads it from the binary as it is.
  - `ggml.Load("")` takes `BONSAIAI_GGML_LIB`, else the zip after its own executable, else after the bonsaiaid beside it. The folder is `native/<key>` under the cache root (`%LOCALAPPDATA%onsaiai` unless `BONSAIAI_CACHE`), the key being SHA-256 over the entries' names, sizes and CRC-32s. Files are extracted into a temporary folder that is then renamed, and a second process reuses the folder.
  - `ADSP_LIBRARY_PATH` is not needed: ggml-hexagon opens the `.so` by the absolute path of its own folder.
  - The releases are not Authenticode-signed yet. When they are, the zip must go before the signature, with the reader taking its end from the certificate table.
  - `chat.GGMLHere` loads the libraries once a process. If they do not load, it falls back to QNN. They need the Visual C++ runtime (MSVCP140.dll), the NPU driver's libcdsprpc.dll and OpenCL.dll. They are unsigned, so Smart App Control in enforce mode may block them.
- **Development:** go gettable is no longer a requirement: it mattered only before GitHub Actions built the releases. `go run ./tools/ggml/bundle -dir DIR` extracts the same files out of the SDK zip (SHA-256 checked) into a folder for `BONSAIAI_GGML_LIB`.
- Not for macOS: codesign refuses Mach-O files with data after them. Unsigned DLLs may be blocked by Smart App Control in enforce mode, so CI signs the host DLLs it builds.
- Go bindings (purego), NPU generation detection (choosing v73…v85), buffer management, CPU fallback for missing ops.

#### P1 steps for FrogNano (path ②, decided 2026-12-13)

Where it plugs in (origin/main 3dae1a1f): the chat loop (`internal/chat`, `Engine.Generate`, `prefill`, `step`, `speculate`) only needs full-vocabulary logits from a session. The model is `chat.flmSession` over `flmdec.F35` (AMD FastFlowLM, `internal/chat/flm35.go`), which implements `session` + `tokenSession` + `rowSource` (`internal/chat/session.go`, `store.go`). Its state: KV rows by position; a mark is the position plus every Gated DeltaNet conv window and recurrent state; `Commit(n)` after a draft check keeps n rows and rebuilds the recurrent state. `markTurns = true` (the recurrent state only goes back to marks). The existing MTP drafter (`chat/mtp.go`) requires a `*decode.Session`, so drafts come from the session itself, as `ironSession.mtpDraft` does.

The graph is llama.cpp's own `qwen35` graph at the pinned commit (`src/models/qwen35.cpp`, `delta-net-base.cpp`), ported to Go op for op. Its ops all run on the HTP (`splits = 1` in P0): `get_rows`, `rms_norm` + `mul`, `mul_mat`, views and reshapes, `concat`, `ssm_conv`, `silu`, `sigmoid`, `softplus`, `gated_delta_net_ext`, `rope_multi` (interleaved M-RoPE, positions laid out `[p, p, p, 0]` section-major), `flash_attn_ext` (f16 K and V, f32 accumulation), `swiglu_split`, `set_rows`/`cpy` into the caches. The l2 norm of q and k is `scale(rms_norm(x, eps/n), 1/sqrt(n))`. `gated_delta_net_ext` with pending rows and `keep` replays a kept prefix of the recurrent state after a draft check (llama.cpp's `rs_replay`).

| Step | What | Done when |
|---|---|---|
| M0 | `internal/ggml`: purego bindings, Q4_0 matmul on HTP0 | done (aaace62d): error 0.5–1.2 %, 58.8 GB/s weight reads |
| M1a | the ops above in `internal/ggml`, `ggml_tensor` fields (ne, nb at offsets 16 and 48) | done: each op on HTP0 against the CPU device, relative error 0 to 0.4 % (`TestOpsHexagon`) |
| M1b | `internal/llm/ggmldec.Q35`: the GGUF (converted without the merges) into HTP buffers (token embedding on the host buffer), f16 KV cache and conv/recurrent state tensors, the graph for N rows, logits of the last row or of every row (draft checks) | done: FrogNano on HTP0 from our own graphs, prompts in micro-batches of 1024 (2048 rows fail `htp_kparams_solve` in ggml-hexagon), a warm-up at load (the first 1024-row graph takes 2.4 s) |
| M1c | numerics | greedy tokens equal to llama.cpp b13041's on the CPU (24 of 24); HTP0 against the CPU device (the same graph, 75 rows): mean KL 0.040 (0.023 before the scheduler's fusions), top-1 72/75; still to do: KL against `qwen35`'s fp64 reference |
| M1d | speed and power | decode 32.1–32.3 tok/s (GenieX 34.7 the same hour), 112–116 mJ a token on the NPU rail, 740 mJ the machine (GenieX's 734): graphs through `ggml_backend_sched` (Hexagon's graph_optimize: repacking, fusions) and the last graph reused (the attention padded to 256 rows, the KV buffer zeroed). Prefill 3450–3900 tok/s at 2048 (GenieX 4793): on HTP0 244 ms of a 1024-row graph, matmuls 133 ms, `ssm_conv` 34 ms (1.4 ms a layer), the Gated DeltaNet 24 ms; GenieX's own profile does not print, the gap is not found |
| M2a | `chat.hexSession` (session, tokenSession, rowSource), a `chat.Load` branch like `loadFLM35`, the recipe's choice of runtime for Qualcomm | done for development: `BONSAIAI_DEV=ggml=DIR` (a folder of model.gguf and tokenizer.json) on a Snapdragon loads it in place of the QNN programs; `ggmldec.Q35` is an `flmLM`, run by FastFlowLM's `flmSession`. bonsaiai-chat: 34.1 tok/s without drafts (QNN with MTP drafts 25.0), ready in 8.4 s. Still to do: the recipe's choice and the package (P2) |
| M2b | marks (position + conv/recurrent state), `Save`/`Resume`, the prompt store | a resumed prompt gives the same tokens |
| M2c | MTP drafts from the session (`graph_mtp`), checks of 4 rows, the state replay | checks of 4 rows done (`Q35.Check`/`Commit`: the states copied aside on the device; a partial keep puts them back and reads the kept rows again); with the prompt's drafts a code edit 49.4 tok/s against 33.2 without, 328 of 369 accepted, the same output. A partial keep replays the kept rows' recurrences from the check's saved inputs (a graph of the Gated DeltaNet ops alone): the code edit 53.7 tok/s. The multi-token prediction layer (`graph_mtp`, its own cache, fed every call) guesses well (greedy, code: the first draft right 90 %, 2.18 accepted a step) but does not pay yet: on HTP0 a call of 2 rows costs 41 ms, of 4 rows 53 ms, of 8 rows 59 ms against 29 for 1 (matmuls of up to 4 rows on HVX), a draft 5.4 ms (the 521 MB output layer each); chat 28.5–33.4 tok/s with it against 33.5 without, so off by default (`ggml.mtp=1`). GenieX's own MTP on the same file: 34.8 → 38.9 tok/s with 2 drafts (acceptance 85 %). To do: a check without the layer's feed inside it, a head over a draft vocabulary, a gate that takes 1 draft |
| M2d | A/B against QNN on speed, power and quality (KL, agentbench) | speed and power done (2026-12-13, bonsaiai-chat through one bonsaiaid a backend, two rounds interleaved, energy from differences of runs: a 300-token answer less a 1-token one, a 2460-token prompt less a 33-token one). Decode: ggml 33.8–33.9 tok/s, 109–110 mJ a token on the NPU rail, 777–786 on the machine; QNN (MTP drafts) 24.9–25.6 tok/s, 58–60 and 712–716. Prefill: ggml 1895 tok/s, 2.0 and 8.5 mJ a token; QNN 328–347 tok/s, 4.6–4.7 and 48–49. Quality (2026-12-14): agentbench's 22 Go problems of the dev split, `check`: ggml 19 solved in 30.4 min (83 s an exercise; 2.24 kJ an exercise on the machine, the whole run with its load), QNN 20 in 38.4 min (105 s; 2.05 kJ), no false claims on either; they differ on go/word-count alone (ggml: 31 rounds, its check still failing), both fail go/pov and go/simple-linked-list (AMD FastFlowLM: 19). KL against the BF16 GGUF (llama.cpp's `llama-perplexity --kl-divergence` on the CPU, 8 chunks of 512 of these notes, Go and Japanese): Q4_0 0.079 (median 0.054, 99 % 0.41), perplexity +6.3 %; HTP0 against the CPU device on top 0.040. Then the recipe switched |

### P2: packaging

- `bonsaiai-dev models package MODEL/ggml-hexagon`: HF checkpoint → GGUF (llama.cpp's `convert_hf_to_gguf.py` at the pinned commit, Qwen3.5's merges off) → `llama-quantize` (b13041) → `converted/MODEL/ggml-hexagon/chat/vN` (model.gguf, tokenizer) → NAS → HF (`bonsaiai/MODEL` hub key `ggml-hexagon`). Run on a developer's machine, as AMD's `flm_prepare.py` is; users download the package. A Go GGUF writer can replace the Python later.
- One package serves all NPU generations, with no QAIRT and no per-architecture compile.
- The quantization is the recipe's (type, per-tensor types, importance matrix): a quality change is a recipe edit, a version bump and one conversion again; the rest of P2 stays.
- Steps (decided 2026-12-14, the user: switch first, quality after):
  1. Names: the target `ggml-hexagon` (`cache`, `npuspec`, `chat.HubTarget`; not `qnn-*`, which prefix matching takes for QNN architectures).
  2. Recipe: `models.MODEL.qualcomm.ggml` (version, converter commit, quantization), read on Qualcomm at run time; its fingerprint and version file.
  3. Build: `models package MODEL/ggml-hexagon` (the converter's Python found like `ironPython`, the pinned llama.cpp source and `llama-quantize` fetched by SHA-256), the entry's key and `entry.json`, writeback to the NAS.
  4. Publish: `bonsaiai-dev models hf` rows, card, sizes; the hub pin in models.yaml.
  5. Run: `prepareEngine` on Qualcomm takes the package when the recipe picks ggml (here, else from the sources and the hub), the QNN hook skipped; models.yaml's Qualcomm memory and bytes the package's.
  6. Native files: the zip appended to the release's bonsaiaid.exe (host DLLs, DSP files, licenses), `tools/ggml/bundle` for development (done 2026-12-16).

### P3: moving models in waves

Each wave: A/B against QNN (speed, memory, then quality), then switch the recipe.

| Wave | Models | Notes |
|---|---|---|
| 1 | FrogNano-4B, LFM3-1.7B, Gemma 4 E2B, PLaMo 3 Translate (0.8B / 2B / 8B), d1-2B | llama.cpp knows the architectures and the kernels cover their ops |
| 2 | gpt-oss-20b, PLaMo-Embedding-1B, SigLIP2, Whisper | check attention sinks (gpt-oss) and bidirectional attention (embedding) |
| 3 | encoders of LFM3-VL / Audio / Omni and d1-Omni, Cohere Transcribe, RTMDet/RTMO, PP-OCR, image DiTs, depth models | missing ops (transposed convolution, GroupNorm, SIN/COS, HARDSWISH) need decomposing or the CPU |
| 3 (2026-12-15) | Qwen4-35B-A3B on 32 GB and more (Q3_K experts, 6 layers on the CPU: the HTP session maps 16 GiB) | own graphs (ggmldec.Qwen4); below 32 GB QNN |
| none for now | YuNet / swift-f0 / basic-pitch (too small to gain), bekko (CPU) | stay on QNN or the CPU |

### P4: operation

- Follow GenieX releases: update the SDK zip pin and the host DLLs to the same commit, then rerun the regression set (speed and quality of the models on the Hexagon backend).
- Never update to a release whose bundle isn't Microsoft-signed (GenieX marks those `-selfsigned`).
- Linux later: no signing is needed there, so the same bundle can be used freely.

## Risks

- **Version lock:** the host side has to match the signed DSP library's llama.cpp commit, and the message format between them is internal to llama.cpp.
- **We can't change the kernels** without our own Microsoft signing.
- **v73 (Snapdragon X) isn't checked:** there's no such machine here, and none of the current `qnn-v73` packages have been run either.
- **Building the host needs the Hexagon SDK:** its terms are checked in P0.
- **Benchmark noise on this machine:** restart, best-performance power mode, A/B interleaved.

## The HTP session's room (hard limits)

Measured on a Snapdragon X2 Plus of 31.6 GB (v81, GenieX b13041), 2026-12-17, with gpt-oss-20b (`TestGptOssLongContext`, `GPTOSS_CTX`; `GPTOSS_RINGS=0` for the cache without rings).

- **A process's HTP session maps about 16 GiB in all, whatever the machine's memory.** That covers the weights as the HTP repacks them, the KV caches and the graphs' compute buffers. Past it, `fastrpc_mmap` fails with 0x200 and ggml-hexagon logs `buffer mapping failed ... possibly out of IOVA space`. Qwen4's 22.7 GB hit it first (P0, and its budget `Qwen4HTPBytes`).
- **One session only:** two virtual sessions (`GGML_HEXAGON_DEVICES=2`) failed HTP1's `dspqueue_write` (Qwen4, wave 3), so the room can't be doubled that way.
- **What fails is the mapping, not the memory.** The system's commit charge peaked at 30–33 GB, with 13 GB of other processes, and the failing runs still had room. The cache itself is allocated and mapped. What fails is the compute buffer the scheduler maps for the first graph (`warmUp`), which grows with the cache: 807 MB at 98304 positions, 992 MB at 131072.

### gpt-oss-20b's cache

10.9 GiB of gpt-oss-20b's weights are on HTP0. Each of its 24 layers keeps f16 keys and values, 1 KB a position each.

- **Sliding window layers in rings** (`shape.SWARing`, since 2026-12-17): the 12 sliding window layers keep a ring of 1280 rows, not a row a position (`ringRows`: a call's 1024 rows and the 127 before its first, in steps of 256).
  - A position goes to row `pos mod 1280` (`inIdxS`). The attention reads the whole ring, each row masked by the position it holds (`ringMask`).
  - A check's rows that `Commit` drops stay in the ring. They're taken for positions 1280 earlier, past every window, until they're written over.
  - The rings' last 127 rows are part of the state (`State`, `SetState`), as the convolutions' windows are. The prompt store and going back to a mark keep them; `ExportRows` has the 12 full attention layers alone. The store's key has the rows' size, so the entries kept before the rings are not read.
  - The cache is 24 KB a position, not 48.
- **Checks** (`TestGptOssRing`: rings against a row a position, the same tokens; `TestRingMask`: a ring followed through calls, checks and going back):
  - On the CPU device, 600 tokens (no wrap): mean KL 0.018. Reading the whole cache through the old views, which is the same model, differs by 0.016. The decode step's attention sums its rows in another order (the CPU's f16 sums of the values, skipping masked rows), and a router's top 4 flips now and then.
  - On HTP0, 3944 tokens (the ring wraps): mean KL 0.065, against 0.102 for the whole cache. Reading again after a mark gives the same logits (KL 0) with both.
- **How long a cache loads** (rings: a test's process; bonsaiaid's engine since Enumerate lets QNN's backend go):

  | cache (positions) | a row a position | rings |
  |---|---|---|
  | 65536 | yes | yes |
  | 81920 | yes | yes |
  | 98304 | no: a buffer of 807 MB not mapped | yes, 80007 tokens read |
  | 114688 | no: 992 MB not mapped | yes |
  | 131072 | no: 992 MB not mapped | yes, 126771 tokens read (126161 in the engine, 460 s) |
  | 163840 | – | yes |
  | 196608 | – | no: 807 MB not mapped |

- **QNN's backends take the DSP's room too.** QNN's `Enumerate` made the HTP backend and kept it, and every process that looked for devices did: bonsaiai-dev, bonsaiaid serve and the engine (each has `QnnHtpV81StubDrv.dll` and `HtpUsrDrv.dll` loaded). With a cache of 131072, the engine ended the DSP's session (`dspqueue_read` 0xd, three times out of three) in its first graph's computation, after the graph was allocated. A test's process, with QNN's backends held as the dev daemon's processes hold them (2026-12-17):

  | QNN's backend in ggml's process | in other processes | 131072 |
  |---|---|---|
  | no | 0 | loads |
  | yes | 0 | loads |
  | yes | 1 | loads |
  | yes | 2 | the DSP's session ends (0xd), twice out of twice |
  | no | 3 or 4 | loads |

  The engine's process alone, or other processes alone, did not end it. Neither did the engine's code run in one process (`BONSAIAI_DAEMON=off`), a new process group, or output through a pipe. Since 2026-12-17, `Enumerate` finds the devices once and closes the backend unless a device or a graph holds it (`BONSAIAI_DEV=qnn.enumfree=off` keeps it, as before); a device's `Open` makes it again. bonsaiaid's engine then loaded 131072 three times out of three and read 126161 tokens.
- **What may still end it:** a QNN model running in the engine beside gpt-oss-20b, while QNN models run in two other processes. That is the row above that ended it. 98304 loaded in the engine with QNN's backends held in it and in two other processes.
- **LFM3-Omni-2B's cache is 98304 positions** (2026-12-20, an X2 Plus of 32 GB; 128000 before): an engine holding it beside the speech model (LFM3-Audio-2B-TTS) lost its DSP session at the first chat answer at 128000 (`dspqueue_read` 0xd; bonsaiai-server `-m LFM3-Omni-2B,LFM3-Audio-2B-TTS`, 3 of 3 on main too).
  - Omni alone runs at 128000. Beside the speech model 65536, 81920, 98304 and 114688 ran. LFM3-Audio-2B and LFM3-VL-2B, with one encoder each, ran beside it at 128000. Omni's two QNN encoders are the likely reason the room runs out (the use was not measured).
  - At 98304 the server's spoken answers ran (with a picture, a clip and a prompt of 58507 tokens too), and so did 8 rounds of loading LFM3-Audio-2B and Omni in turn with speech (at 128000 the engine ended once or twice in 4 rounds, `0xc00000aa` or `0xc0000409`).
- **The system's commit charge over the rest** (the model and a prompt read):

  | cache | a row a position | rings |
  |---|---|---|
  | 32768 | 14.9 GB | 14.1–14.5 GB |
  | 65536 | 16.6–16.8 GB | 15.3 GB |
  | 98304 | – | 16.1 GB |
  | 131072 | – | 17.2 GB |

- **Setting** (2026-12-18, the 16 GB package below came later): 24 GB: 65536 positions (variant 24, 15.3 GB); from 32 GB: 131072, the model's own (variant 32, 17.2 GB); both through `settings: {ggml-context: {qualcomm: "N"}}` and `chat.Config.GGMLContext`. The recipe's 32768 is left for a machine without a variant. A longer cache costs memory alone: the speed goes by the prompt actually read (below).
- **Speed** (HTP0, greedy). Rings against a row a position, in turn on the same machine (28467 tokens, 32768 positions, twice each): prompt 557–559 against 550–552 tok/s, the answer after it 14.3–14.4 against 13.1–13.4 tok/s. At depth, with rings:

  | prompt | read at | the answer after it |
  |---|---|---|
  | 7140 | 811 tok/s | 26.1 tok/s |
  | 28467 | 557 tok/s | 13.3–14.4 tok/s |
  | 60936 | 397 tok/s | 7.7 tok/s |
  | 80007 | 348 tok/s | 6.4 tok/s |
  | 126771 | 275 tok/s | 4.2 tok/s |

  These are later in the day than the first measurements without rings (7140: 1073 tok/s, 60936: 505), when the whole machine ran slower; the turn above compares them.
- **Quality at depth is the model's, not the HTP's.** We hid a line ("the secret code word is …") in docs/design's text and asked for it with low reasoning:
  - Found: at token 3.5K of 7K, at 14K of 28K, and at 34K of 45K.
  - At 63K of 126K: found through bonsaiaid's engine (temperature 0.6). With greedy decoding in the test, the model saw it but didn't settle on it within 200 tokens, as at 1.3K of 45K.
  - Not found: at 28.7K of 60.9K, or at 37.5K of 80K. Both times the model took the line at token 51816 for the text's first.
  - The CPU device, over the same graph and the same 60936 tokens, gave the same answer. Reading the prompt there took 53 minutes, at 19 tok/s.
- **The prompt store with rings** (bonsaiaid's engine, 98304 positions, before `Enumerate` let QNN's backend go): a prompt of 79699 tokens read again came back from the store, 0 tokens read again, in 1.3 s.

### gpt-oss-20b on 16 GB: the experts in Q2_K (2026-12-18)

The MXFP4 package takes 14.1–14.5 GB of commit at 32768 positions, so 16 GB machines were left out. Since 2026-12-18 they get a package of their own, `chat-q2k`, with every expert in Q2_K.

- **What the HTP keeps of each type** (one layer's `ffn_*_exps`, 32 × 2880 × 2880, rows padded to 3072 for the K-quants' 256 blocks; `ggml_pad` is on the HTP):

  | type | on HTP0 |
  |---|---|
  | MXFP4 | 142 MB |
  | Q3_K | 142.5 MB: repacked to the MXFP4 size, nothing saved |
  | Q2_K | 93 MB: kept as it is |

  `MUL_MAT_ID` on the HTP takes MXFP4, Q4_0, IQ4_NL, Q4_K, Q3_K and Q2_K. Only Q2_K makes the model smaller there.
- **Experts kept on the CPU, mapped from the file, do not help.** It cut the commit (8 layers' experts on the host: 10.5 GB; 24: 3.6 GB), but with 16 GB held (a process locking the rest of a 32 GB machine) the pages thrash: 8 layers 55 / 5.5 tok/s (prompt / answer), 12 layers 38 / 4.3. The whole MXFP4 package on HTP0 ran in the same 16 GB at 713 / 22.5 tok/s (loading 79 s), holding 14 GB. Also: reading the HTP's `argsort_top_k` (I32) view on the CPU device breaks a call of many rows (KL 4.55); the router's top 4 must be computed where the experts are.
- **The package** (`model-recipes.yaml`'s `qualcomm.ggml.requant.q2k`, `ggmlPlaceFor`, `makeGGMLRequant`): made from the MXFP4 package (MXFP4 → f32 → Q2_K, `WriteGptOssSmall`), with an importance matrix measured on HTP0 over `tools/ggml/calib` (Japanese and English docs, Go source; the mean square of each expert's inputs over the tokens routed to it). 8.65 GB, against 12.11. Its fingerprint is the base package's, the recipe's and the calibration texts'; it is at `ggml-hexagon/gpt-oss-20b/chat-q2k/vN`.
- **Which machine takes it:** `requant.q2k.below: 24`: a machine of less than 24 GB (`MachineMemory`, `BONSAIAI_MEMORY` for tests) loads `chat-q2k`, others `chat`. models.yaml's variants must be above `machine`, so this choice is the recipe's. models.yaml: `machine: {qualcomm: 16}`, memory 10.7 GB.
- **Quality** (mean KL against the MXFP4 package, 300 tokens of a Japanese doc; HTP against CPU over the same file is 0.027):

  | experts in Q2_K | importance matrix | KL | top-1 |
  |---|---|---|---|
  | all | no | 0.61 | 170/300 |
  | gate, up | no | 0.46 | – |
  | down | no | 0.36 | – |
  | all | yes | 0.43 | 195/300 |
  | gate, up | yes | 0.35 | 223/300 |
  | layers 0–11 | yes | 0.23 | 233/300 |
  | layers 12–23 | yes | 0.27 | 208/300 |

  agentbench (22 Go tasks, check mode, 32768 positions): MXFP4 14 solved (2 claimed wrongly, 99 s a task), all in Q2_K 12 (1, 113 s), layers 0–11 in Q2_K 11 (0, 106 s). 13 tasks went differently between runs, so 12 against 14 is within the noise.
- **Speed and memory** (all in Q2_K, 16384 positions, a prompt of 7140 tokens): commit 10.3 GB (MXFP4: 14.1), prompt 656 tok/s, answer 27–33 tok/s. It found the hidden line; greedy decoding went round in a loop on one question.

## Results

### P0 (2026-12-13, Snapdragon X2 Plus, v81, GenieX v0.13.0 = llama.cpp 56354d9 / b13041)

- **Signing:** with test-signing off, the bundle's `libggml-htp.cat` (signer: Microsoft Windows Hardware Compatibility Publisher) let the driver's `libcdsprpc.dll` open a v81 session from `libggml-htp-v81.so`, from a plain user folder (no catalog install). The `.so` files carry no signature of their own. The host DLLs (`ggml*.dll`, `llama.dll`) are unsigned.
- **Speed** (`geniex-bench`, `--device npu`, burst, random prompt of 2048 tokens, 128 generated, 3 runs; prompts over `n_batch` = 2048 end silently in this bench):

| Model | Prefill | Decode |
|---|---|---|
| Qwen3.5-4B Q4_0 (unsloth) | 4753–4807 tok/s | 33.5–33.8 tok/s |
| FrogNano-4B Q4_0, converted at 56354d9 | 3627–3687 tok/s | 33.6–33.9 tok/s |
| FrogNano-4B Q4_0, converted without the merges (below) | **4793 tok/s** | **33.7 tok/s** |
| Qualcomm's figure (Qwen3.5-4B, X2 Elite) | 2122 tok/s | 30.6 tok/s |
| FrogNano-4B on QNN (2512 tokens) | about 390 tok/s | 22–26 tok/s |

- The whole graph is on HTP0 (`splits = 1`) for every file. FrogNano's MTP layer (`blk.32.nextn`) is in the file but not computed.
- **The converter's merges cost 24 % of prefill.** At 56354d9, `convert_hf_to_gguf.py` writes Qwen3.5's `attn_qkv` + `attn_gate` as one `attn_qkv_gate` and `ssm_beta` + `ssm_alpha` as one `ssm_beta_alpha` (`_SHARED_INPUT_MERGES` in `conversion/qwen.py`). The loader still takes the separate tensors, and they are faster on the HTP. Setting `_SHARED_INPUT_MERGES = ()` before `main()` gives the separate form. Tensor types (Q8_0 `ssm_alpha`/`ssm_beta`, Q5_K `ssm_out`, Q6_K `token_embd`) made no difference.
- Converting needs torch, which has no windows/arm64 wheel: an x64 Python (3.12) under emulation works.
- Go criterion met: prefill about 12× and decode about 1.4× QNN's. Quality is not measured yet.

### P3 wave 1: LFM3-1.7B (2026-12-14, Snapdragon X2 Plus)

- **The graph:** `ggmldec.LFM3` ports llama.cpp's `lfm3` graph (`src/models/lfm3.cpp`, `lfm-base.cpp`): 13 short convolution layers (`in_proj` to b, c, x; the window of b·x by `ssm_conv`, 7 taps; c·; `out_proj`), 6 full attention layers and 5 sliding window ones (256 positions), q and k normed by head, NeoX rope (the full layers' partial rotation as `rope_freqs`, base 1e6; the sliding ones' base 1e4), each head gated by a sigmoid of the layer's input, sandwich norms, SwiGLU. The new op is `ggml_rope_ext`. Everything runs on HTP0 (`splits = 1`, 866 nodes).
- **State:** f16 keys and values of every position for every attention layer (22.5 KB a position, 0.7 GiB at 32768). The sliding window layers read only the last rows their window needs, a view fixed per graph (`LFM3.swaRows`), so reading at 32K costs them no more than at 512. The recurrent state is each convolution layer's window of 6 rows (0.6 MB); a check of drafts keeps its inputs, so `Commit(n)` only copies the window before row n, with no replay.
- **chat:** `loadGGML` picks the graph by the GGUF's `general.architecture` (`qwen35`, `lfm3`) and the chat format by it. The rest (flmSession, the prompt's drafts, marks, the prompt store) is FrogNano's.
- **GenieX's own numbers on the same Q4_0 file** (`geniex-bench`, 2048 + 128, 3 runs): prefill 11146 tok/s, decode 73.9 tok/s. Ours on Q4_0: prefill 7500–9900 tok/s, decode 70–74 tok/s.
- **ggml-hexagon flushes small activations in decode.** Its matrix products of up to 4 rows (HVX, every decode step and every check of drafts) quantize the activations to Q8_0 with an fp16 scale, and a scale below fp16's normal range (a block whose largest value is under about 8e-3) becomes 0. Random activations ×1e-3 into a Q4_0 2048 × 2048 matrix: 1 row gives relative error 1.0 against the CPU device, 8 rows (HMX) 0.014. LFM3's inputs to `out_proj` have an RMS of 0.001–0.01, those of `attn_output` and `ffn_down` are near the limit too. Reading 320 tokens of text a token a call gave a mean KL of 0.61 against the BF16 GGUF where reading it whole gave 0.24 (Q4_0), and 0.25 against 0.009 in Q8_0; a no-think chat thought anyway. The DSP kernels are signed, so the fix is in the graph: those three inputs are multiplied by 64 and the sandwich norm after each takes ε·64², which is exact (`inScale`, as the Neural Engine's post-scale). After it, stepping gives 0.25 (Q4_0) and 0.002 (Q8_0), the same as the CPU device.
- **Quantization (KL against the BF16 GGUF, 320 tokens decoded on HTP0):** Q4_0 0.250 (top-1 285/320); Q4_0 with the mixers in Q8_0 0.160; with `ffn_down` in Q8_0 0.174; with the embedding and head in Q8_0 0.220; Q8_0 with `ffn_up`/`ffn_gate` in Q4_0 0.064 (301/320); Q8_0 0.002 (312/320). The error is spread over the model, as Intel's int4 found (docs/intel-npu-models.md). Decode: Q4_0 70–73 tok/s, the mix about 55, Q8_0 45–47. **The package is the mix** (the user's pick, 2026-12-14): 1.47 GB, on the NAS (`converted/LFM3-1.7B/ggml-hexagon/chat/v1`). Liquid AI's QAD Q4_0 GGUF (trained for Q4_0) is not tried yet.
- The prompt's matrix products (HMX, W8A8 by default) are not where LFM3 loses: whole reads match the CPU device (Q4_0 0.245 against 0.243). FP16 HMX (`GGML_HEXAGON_MM_SELECT=2`) is closer still but halves FrogNano's prefill.
- **A/B against QNN** (2026-12-14, one bonsaiaid a backend, bonsaiai-chat, 2 rounds interleaved, no other load on HTP0; energy as the runs' differences, as FrogNano's): decode on ggml 57.6–59.3 tok/s for a 300 token answer (the prompt's drafts), the machine 359–401 mJ a token, the NPU rail 51–54; QNN (qnn-v81, version 3) 36.1–36.2 tok/s, 479–490 and 54–55 mJ. A prompt of 2375 tokens: ggml 0.8 s, 4.7 mJ a token (the NPU 0.8–0.9); QNN 3.1 s, 10.6–11.3 (1.8). The system's commit charge at its peak over that prompt and its answer: 3.3 GB on ggml (a cache of 32768 positions), 7.9 GB on QNN. Download 1.49 GB against 8.1.
- **agentbench** (dev's 22 Go problems, `check`, one bonsaiaid a backend, 2026-12-14): ggml 14 solved in 34.6 min (92 s a problem, the machine 2.06 kJ a problem with the loading), QNN 15 in 54.1 min (144 s, 2.41 kJ); no false completion on either. Five differ: ggml alone solved hamming and nucleotide-count, QNN alone clock, list-ops and scrabble-score; five fail on both (anagram, word-count, twelve-days, pov, simple-linked-list).

### P3 wave 1: PLaMo 3 Translate 0.8B / 2B / 8B (2026-12-14, Snapdragon X2 Plus)

- **The graph:** `ggmldec.PLaMo3` ports llama.cpp's `plamo3` graph (`src/models/plamo3.cpp`): the fused `attn_qkv`, q and k normed by head, NeoX rope (the full attention layers' YaRN: base 1e6, factor 256 over 4096 positions, ext_factor 1; the sliding window layers' base 1e4 unscaled; llama.cpp does not read `yarn_truncate`), sliding window layers of 2048 with every 8th layer full, sandwich norms, the SwiGLU of the fused up and gate (`ggml_swiglu`). LFM3's machinery is now `ggmldec.decoder` (the KV cache and the sliding windows' views, the graphs, the state, the checks), each architecture its graph alone.
- **The packages** hold PLaMo's `tokenizer.jsonl` and `tokenizer_config.json` where a checkpoint has no `tokenizer.json`.
- **NaN on HTP0 from `inScale` on the MLP:** PLaMo 3's SwiGLU outputs are large, and multiplied by 64 they overflowed fp16 in ggml-hexagon: every logit NaN on HTP0, the CPU device right. `ffn_down`'s inputs are left unscaled (`plamoFFNScale`); the attention's keep the factor. Stepping 60 tokens then matches the CPU device (KL 0.015).
- **NaN on HTP0 from `inScale` on the attention** (2027-01-02): on a translation's prompt the 0.8B's attention outputs reach about a thousand, and multiplied by 64 they overflowed fp16 in the HMX products of prompts (every logit NaN at the prompt's end: "the model's state was lost at position 25"; right at 32). `attn_output`'s inputs are multiplied by 64 only in calls of up to 4 rows (HVX, the reason for `inScale`) and by 8 in longer ones (`plamoAttnScale`). The logits of a prompt stay as they were with 64 (320 rows, mean KL against the CPU device: 0.8B 0.0213, 2B 0.0157 with either; 1 gave 0.0234 and 0.0177); the steps are unchanged.
- **Quantization** (KL against the BF16 GGUF, 320 tokens decoded on HTP0): 0.8B Q8_0 0.004 (top-1 316/320), Q4_0 0.38; 2B Q8_0 0.004 (318/320), Q4_0 0.27. The 8B: Q8_0 0.027 on the CPU device, but ggml-hexagon does not take its `ffn_down` in Q8_0 (rows of 4 × the hidden size): the 9.07 GB file ran in 65 parts, the down projections on the CPU, 4.0 tok/s. Q4_0 1.15 (18.5 tok/s), the MLP's up and down in Q4_0 0.68, `ffn_up` alone 0.78, **`ffn_down` alone 0.12** (12.1 tok/s, 8.0 GB, whole on HTP0). The packages: 0.8B and 2B Q8_0, the 8B Q8_0 with `ffn_down` Q4_0, on the NAS (`converted/plamo-3-translate-*/ggml-hexagon/chat/v1`).
- **A/B against QNN** (2026-12-14, one bonsaiaid a backend, bonsaiai-chat, 2 rounds interleaved; a translation of 77 tokens, a text of about 1660 tokens read): 0.8B 105–109 against 88–89 tok/s (the machine 227–255 against 285–296 mJ a token), the text 0.3 against 2.6 s, the commit charge at its peak 2.0 against 3.2 GB (a cache of 8192 positions, the recipe's `qualcomm.ggml.context`, as AMD's and Apple's; 32768 held 1.2 GB more for the 2B); 2B 33.4–33.8 against 27.3–28.3 tok/s (756–788 against 653–686 mJ: Q8_0 reads more bytes than QNN's int8), 0.8 against 4.9 s, 4.8 against 8.4 GB; 8B 12.4–12.6 against 5.7–5.9 tok/s (1.66–1.72 against 2.6–3.2 J), 1.2 against 39 s (13–14 against about 300 mJ a token), 10.5 against 11.3 GB. Downloads 0.95, 3.07 and 8.00 GB against 1.83, 5.86 and 9.05.

### P3 wave 1: Gemma 4 E2B (2026-12-14, Snapdragon X2 Plus)

- **The graph:** `ggmldec.Gemma4` ports llama.cpp's `gemma4` graph (`src/models/gemma4.cpp`, its dense layers): 35 layers, the sliding ones (window 512) of heads of 256, the full ones of 512, one key and value head; q and k normed by head with weights, v without; NeoX rope (the full layers' proportional rotation as `rope_freqs`, base 1e6; the sliding ones' base 1e4); the scores unscaled; GeGLU; a scalar on each layer's output; the logits soft-capped at 30 (tanh).
- **Shared keys and values:** the last 20 layers read the cache of the last layer of their kind with its own (llama.cpp's `kv_source`) and write none (`shape.KVFrom`): a reading layer takes the writing layer's `set_rows` result of the same graph. Their key and value projections are not loaded. Past layer 14, a call computes only the rows whose logits it returns (llama.cpp's `prune_shared`): a prompt's last row.
- **Per-layer embeddings:** the table (262144 × 35 × 256, 2.3 GB in Q8_0) stays in the file: each call reads its tokens' rows on the host (`rowInputs`), projected and normed in the graph (`project_per_layer_inputs`).
- **GenieX on the same Q8_0 file:** prefill 13692 tok/s, decode 37.2. Ours: 5500–6600 tok/s (a prompt of 2048: compute 233 ms in two graphs of 1024, the host's rows of both tables 127 ms), decode 34.9–36.5; the whole graph on HTP0 (`splits = 1`), stepping 60 tokens against the CPU device KL 0.013 (top-1 60/60).
- **Quantization** (KL against the BF16 GGUF, 320 tokens decoded on HTP0): Q8_0 0.006 (317/320, 35 tok/s), the MLP's up and gate in Q4_0 0.10 (43), Q4_0 0.46 (55); QNN's int8 is 0.049 against its fp16 programs (32.9 tok/s). The package is Q8_0, the only one closer to BF16 than QNN.
- **A/B against QNN** (2026-12-14, one bonsaiaid a backend, bonsaiai-chat, 2 rounds interleaved): decode 35.3–35.8 against 33.3–33.4 tok/s, but the machine 675–740 against 615–638 mJ a token (the NPU rail 71 against 48: Q8_0 reads more than QNN's int8); a prompt of 2630 tokens 1.1–1.2 against 2.6 s (6–8 against 8.2 mJ a token); the commit charge at its peak 4.6 against 8.5 GB; downloads 4.99 against 6.08 GB. So Gemma 4 gains in quality, memory and prompts, little in decode, and spends a little more a generated token.

### P3 wave 3: Gemma 4 E4B, its quantization-aware release in Q4_0 (2026-12-26, Snapdragon X2 Plus)

- **The graph:** E2B's (`ggmldec.Gemma4`), unchanged: 42 layers, 2 key and value heads, the last 18 reading the caches of others. The checkpoint is Google's quantization-aware release (`google/gemma-4-E4B-it-qat-q4_0-unquantized`, models.yaml's).
- **Its weights are on q4_0's grid**, every one of them, the token table, the per-layer table and its projection too: blocks of 32, each value q × d with q in −8..7. But in about 4 blocks of 10 the value of largest magnitude is +7d, and llama-quantize's Q4_0 takes d = largest / −8 always, which puts those blocks on another grid (its KL against the BF16 GGUF 0.063, top-1 302/320). `qat: q4_0` in the recipe (`recipe.QualcommGGML.QAT`) quantizes the Q4_0 tensors again after llama-quantize from the BF16 GGUF (`chat.refitQ4_0Grid`, `ggml.QuantizeQ4_0Grid`): each block takes d = largest / −8 or largest / 7, rounded to fp16, whichever is nearer. The squared error is 3.5e−6 of the values' (fp16's rounding of d).
- **Quantization** (KL against the BF16 GGUF, 320 tokens stepped on HTP0, and 128 tokens generated after a prompt of 2048):

  | | KL | top-1 | tokens/s | prompt of 2048 | file |
  |---|---|---|---|---|---|
  | Q8_0 | 0.0111 | 314/320 | 18.8 | 0.61 s | 7.97 GB |
  | llama-quantize's Q4_0 (token tables Q6_K) | 0.070 | 301/320 | 29.8 | 0.55 s | 5.15 GB |
  | Q4_0 on the grid, token tables Q8_0 | 0.0032 | 317/320 | 27.9 | 0.58 s | 6.00 GB |
  | **Q4_0 on the grid, all of it (the package)** | **0.0048** | 315/320 | **30.3** | 0.54 s | **4.26 GB** |

  The token table in Q6_K is far off on the HTP (stepping against the CPU device: KL 0.17, 54/60), so the package keeps every table in Q4_0. Against the CPU device it is 0.018 (57/60). Reading all 320 rows' logits at once is 0.14 from BF16: the output layer of 320 rows on the HTP's W8A8 kernels. A prompt's call takes the last row's logits alone, which go through the kernels of one row (prompt's last row KL 0.037, `TestGemma4RowKL`).
- **The decoder's buffers are reserved at its warm-up** (`decoder.reserve`, as `Qwen4.warmUp`): in a chat a prompt of 3304 tokens took 3.4 to 8 s, against 0.9 s in `TestGemma4Speed`. A micro-batch of 1024 rows took 0.25 s, but 2.5 s each time it read further into the cache than any before, because the scheduler's buffers grew (the mask is 1024 × the cache's rows). They are now sized at load for a micro-batch at the cache's end (`TestGemma4Reserve`). That is 64 MiB more on the HTP and 64 MiB on the host at 32768 positions (312 and 120 MiB), and for LFM3-Omni-2B at 98304 191 MiB each (309 and 203). LFM3-Omni opened and read 2048 tokens at 98304 and 131072. This is every `decoder` model's: LFM3, PLaMo 3 and Gemma 4. E2B's 2630 tokens in 1.1–1.2 s in a chat were probably the same stall.
- **In bonsaiai-chat** (2 rounds, a context of 32768, the prompt's drafts on): a Go program of 300 tokens at 31.4 / 31.7 tokens/s, a Japanese answer at 31.0 / 30.3, a summary of a document of 3310 tokens at 29.4 / 29.9 after its prompt read in 1.2 / 1.1 s (before the reservation: 3.4 to 8 s). The system's commit charge grew 6.05–6.06 GB over the chat. The package is 4.28 GB with the tokenizer. Not on Hugging Face yet (the NAS only), so no `hub` pin: a machine that only reads the sources cannot take it.

### P3 wave 1: d1-2B (System One, 2026-12-14, Snapdragon X2 Plus)

- **The graph:** d1 is LFM3 (the GGUF's `lfm3`, `attention.causal` false), so `ggmldec.LFM3` runs it with `Decide`: one call reads the question's rows from position 0 (the token embeddings, an image's rows among them), the full attention layers both ways (`decMask`, llama.cpp's `LLAMA_NON_CAUSAL_TYPE_DENSE_ONLY`), the sliding window and short convolution layers causally, and returns the final hidden state (normed) of the last row; `internal/systemone` multiplies it by the output layer's rows of the answers' labels as before (`TokenRow`, `HeadRow`: the GGUF's rows). A question is at most `UBatch` (1024) tokens.
- **The vision encoder stays on QNN:** `systemone.LoadGGML` runs the text model there and the encoder as before; the engine takes the encoder and the tokenizer from the model's QNN package (`chat.QNNPackageFiles`; `aroundQNN` leaves a model its recipe runs on ggml's graphs to its role's Prepare), else prepares them as QNN's are. The code that writes d1's Apple and QNN programs is unchanged (their versions stay). The decide role's records are refused when the text model is no longer where the recipe runs it (`decideUsable`). The ggml-hexagon package of a decision model holds `config.json` and `calibration.json` too.
- **Quality:** against the BF16 GGUF on the CPU device, 4 prompts of 44–62 tokens: the hidden state's relative error 0.035–0.040, the next token's KL 0.0005 at most, the same top token. The answers of a request (choice, score, 2 noul) and of an image's (the encoder's rows spliced in) match QNN's within 0.01.
- **A/B against QNN** (2 rounds of 5 requests of 4 questions, 258 tokens): the model's time 0.1 against 2.1–2.2 s a request (the whole request 0.32–0.35 against 2.35–2.40 s), the machine 4.7–8.2 against 22–35 J a request (the NPU rail 0.17–0.67 against 3.6–3.7 J); the commit charge at its peak 2.9 against 2.2 GB. Its download is the ggml-hexagon package (1.86 GB) and the QNN package (2.43 GB) for the encoder: a package of the encoder alone would save the text programs' 2 GB.

### P3 wave 2: Whisper large-v3-turbo (2026-12-14, Snapdragon X2 Plus)

- **The GGUF is written in Go:** llama.cpp's converter takes no Whisper (nor SigLIP2 or PLaMo-Embedding), so `ggmldec.WriteWhisperGGUF` writes the checkpoint itself (`internal/gguf`'s new `Writer`, `ggml.QuantizeQ8_0`): the tensors keep the checkpoint's names, the linear layers' weights and the token embeddings (the output layer too) in Q8_0, the convolutions' kernels in F16, the rest in F32, `config.json` its metadata. `models package` writes it for a Whisper checkpoint in place of llama.cpp's tools (no Python), with `config.json`, `generation_config.json` and `tokenizer.json` beside it: 0.88 GB against QNN's 1.79.
- **The graphs** (`ggmldec.Whisper`): the encoder's (`ggml_conv_1d` twice with GELU, the second of stride 2, the position embeddings, 32 pre-norm layers of bidirectional attention and a GELU MLP, a final LayerNorm) also writes each decoder layer's cross attention keys and values into f16 caches; the decoder's reads a token a call (self attention over its f16 cache, cross attention, the tied output layer), its graph rebuilt every 64 positions. Both whole on HTP0 (`splits = 1`); a silent window and a step at loading take the first graphs' 1.9 s. `transcribe.LoadGGML` runs them behind the transcriber's `programs`; the transcribe role takes the package where the recipe says (`qualcomm.ggml`), its records moved by `chat.GGMLRecordUsable` (QNN packages' records now carry their model's name for it).
- **Quality:** against the CPU device's graphs over the same file, a 2.8 s question's 9 steps KL 0.0002 (9/9), a 53.2 s clip's 49 steps 0.0005 (48/49); the transcripts the same as QNN's fp16 programs'.
- **A/B against QNN** (2 rounds of 3 runs a clip, the whole command): a 2.8 s question 0.36–0.39 against 1.00–1.03 s, 53.2 s of speech 0.80–0.82 against 2.14–2.19 s (66 against 24 times real time); the machine 8.8–12.0 against 14.0–15.6 J and 24.0–26.0 against 31.9–35.7 J; the commit charge 1.4 against 2.4 GB. In the test, a window's encoder 268 ms against QNN's 352–381, decoding 376 against 199–207 tokens/s.

### P3 wave 2: SigLIP 2 base and large (2026-12-14, Snapdragon X2 Plus)

- **The GGUF is written in Go** (`ggmldec.WriteSiglipGGUF`), as Whisper's: the tensors keep the checkpoint's names but for the patch embedding (the convolution's kernel as a matrix of a patch's values, channel, row, column, so the host's patch rows go through one matrix product) and the pooling head (torch's `in_proj` split into `k_proj` and `v_proj`, the probe through the query projection computed once as `query`); `logit_scale` and `logit_bias` are metadata. Matrices in Q8_0 (the text tower's token table too, read on the host), the rest in F32. Packages of 0.43 and 0.97 GB against QNN's 0.78 and 1.80.
- **The graphs** (`ggmldec.Siglip`): the vision tower (the patch rows' product, the position embeddings, pre-norm layers of attention and a GELU (tanh) MLP, the post norm, then the pooling head's attention of its query, `out_proj` and its residual MLP) and the text tower of 8 texts a call (64 tokens each, no mask, each text's last row through the final norm and the head). Attention is `ggml_flash_attn_ext` with f16 keys and values. Both whole on HTP0 (`splits = 1`); a blank picture and an empty text at loading take the first calls' 0.3 s. `siglip.GGML` runs them behind `siglip.Model`'s `Image` and `Texts` (its own token ids: no `embed.bin`), its cached texts kept apart from the other backends'. The label role takes the package where the recipe says.
- **Records made before their role named the model** (QNN's label, transcribe and decide records of before) are checked with the record's model now (`ai.Store.find`): they were accepted as they were, so a model moved to ggml kept running on QNN. The label role counts an export of QNN's format as QNN's package (`usableLabel`).
- **Quality:** against the CPU device's graphs over the same file, the picture's embedding cosine 0.9990 (base) and 0.9995 (large), the 444 default labels' sentences 0.9983 and 0.9945 at worst. The top 5 labels of a test picture are QNN's, in QNN's order, for both.
- **A/B against QNN** (3 runs of each a round, 2 rounds, `bonsaiai-image label`, energy as the runs' NPU rail): embedding the 444 default labels, base 1.46–1.48 against 2.1–5.0 s (the NPU 3.5–3.8 against 4.0–4.5 J), large 3.76–3.79 against 6.6–7.7 s (9.7–10.1 against 12.9–14.3 J); a picture (the mean of 20 after the first), base 14.6–15.4 against 21–26 ms, large 33.8–34.5 against 57–78 ms. The commit charge 0.8–1.0 against 1.0 GB (base) and 1.0 against 1.9 GB (large). QNN's large took 129 s to load the first time (its programs lowered on the device); ggml's loads in under a second.

### P3 wave 2: PLaMo-Embedding-1B (2026-12-14, Snapdragon X2 Plus)

- **The GGUF is written in Go** (`ggmldec.WritePlamoEmbedGGUF`; llama.cpp's converter takes no `PlamoBiModel`): the checkpoint's names, the matrices in Q8_0 (the token table too, read on the host), the norms' weights (the heads' `q_weight` and `k_weight` too) in F32, the config's sizes as metadata. A package of 1.12 GB against QNN's 4.04.
- **The graph** (`ggmldec.PlamoEmbed`): 16 pre-norm layers, the fused `qkv_proj` viewed as queries, the one key head and the one value head, each head RMS-normed (ε 1e-6) times its weight, NeoX RoPE (base 1e4), attention both ways over the text's rows (`ggml_flash_attn_ext`, the padding masked), the SwiGLU of `gate_up_proj`, the final norm. A text is padded to a bucket of 32 to 4096 rows; the graph is built for the call's bucket and kept while the bucket stays. Graphs allocated again after another's keep their tensors' old places, which the scheduler then takes as fixed (`pre-allocated tensor … cannot run the operation`), so only the current bucket's graph is kept. Whole on HTP0 (`splits = 1`). `chat.LoadEmbedderGGML` runs it behind `chat.Embedder` (the host's pooling unchanged); it reads texts of up to 4096 tokens, QNN's programs 1024.
- **No head scale is needed:** the Neural Engine's programs divide the last layer's stream by 64 (its MLP reaches 5e4, past fp16); ggml's activations are F32.
- **Quality:** against QNN's fp16 programs, each text's embedding cosine 0.9988–0.9991 (texts of 9 to 682 tokens), the same as against the CPU device's graph over the same file (0.9988–0.9992: the HTP's W8A8 matrix products). Searching 200 documents with 10 queries, the top hit is QNN's for all 10, the top 5 the same 43 of 50 (near ties swapped).
- **A/B against QNN** (`bonsaiai-chat search` of 200 documents of docs/design's Japanese, 19.6K characters, and 10 queries; 3 runs a round, 2 rounds): 5.5–5.8 against 26.4–26.5 s (QNN reads every text over 128 tokens with its program of 1024), the machine 174–188 against 542–565 J, the NPU rail 22.7–22.9 against 51.8–55.0 J; the commit charge 1.2 against 4.1 GB. A text alone: 25–40 against 41–46 ms (9 to 29 tokens), 115 against 218 ms (682 tokens).

### P3 wave 2: gpt-oss-20b (2026-12-14, Snapdragon X2 Plus)

- **P0:** GenieX's bench loaded ggml-org's MXFP4 GGUF (12.1 GB) whole on HTP0 (a model buffer of 10.9 GiB, the token table on the host): prefill 1295 tok/s at 512 tokens and 1650 at 2048, decode 29.1–30.8 tok/s. Qwen4's 22.7 GB had not loaded (`fastrpc_mmap` 0x200); 12 GB does. gpt-oss had no Qualcomm form (no QNN packages); AMD's NPU runs it at 14.4–19.4 tok/s.
- **The graph** (`ggmldec.GptOss`, llama.cpp's `openai-moe`): attention with biases, NeoX YaRN rope (factor 32 over 4096, base 150000), a learned sink a head (`ggml_flash_attn_ext_set_sinks`), the even layers a sliding window of 128; the mixture of experts as llama.cpp's `build_moe_ffn`: the router's top 4 of 32 (`ggml_argsort_top_k`), the softmax of their logits as weights, `ggml_mul_mat_id` over the MXFP4 experts with their biases (`ggml_add_id`), `ggml_swiglu_oai` (α 1.702, limit 7). The new ops are bound in `internal/ggml`; MXFP4 is in `internal/gguf`. Whole on HTP0 (`splits = 1`, 1347 nodes).
- **The package** is llama.cpp's converter's (it repacks the checkpoint's MXFP4 experts as they are) quantized by `llama-quantize MXFP4_MOE` (the rest Q8_0): 12.11 GB, the same as ggml-org's file. Converting needs torch (`BONSAIAI_GGUF_PYTHON`).
- **Speed** (the test, 2048 + 128): prefill 1567 tok/s, decode 28.9 tok/s (the machine 0.77 J a token, the NPU 0.10), GenieX's numbers. Through bonsaiai-chat: 28.7 tok/s for a 300 token answer (0.87 J a token), a prompt of 2313 tokens in 3.2 s, loading 43 s, the system's commit charge 15.0 GB with a cache of 32768 positions (48 KB a position).
- **Quality** against the CPU device's graph over the same file (160 tokens): read a token a step, mean KL 0.027 (top-1 150/160); read whole, 0.184 (136/160): the HTP's W8A8 matrix products of the prompt. With FP16 HMX (`GGML_HEXAGON_MM_SELECT=2`) the whole read's KL is 0.035 (149/160) and prefill 1112 tok/s, decode the same; the setting is the process's, every model's, so it is left to a decision of its own (the default kept, as FrogNano's).
- **Context** (2026-12-18): 65536 positions on 24 GB and 131072, the model's own, from 32 GB, the sliding window layers' caches in rings (see "The HTP session's room"). Machines of less than 24 GB take the package with every expert in Q2_K (see "gpt-oss-20b on 16 GB").

### P3 wave 3: LFM3-VL-2B, its text model on ggml (2026-12-14, Snapdragon X2 Plus)

- **The text model on ggml's graphs, the encoders on QNN:** LFM3-VL / Audio / Omni's text model is LFM3's (llama.cpp's converter writes it from their checkpoints, the encoders' tensors left out; it needs transformers 5 for their tokenizer config), so `ggmldec.LFM3` runs it, with LFM3-1.7B's quantization. The encoders stay QNN's programs, taken from the model's QNN package (`chat.QNNEncoders`, nothing converted), as d1's vision. `loadGGML` loads them beside the graphs, and the decoder reads an image's or a clip's rows for their negative ids from the engine (`SetRowSource`), the token table's for the rest.
- **Records:** a chat record made of QNN's packages where the recipe runs the model on ggml's graphs (for want of its ggml-hexagon package) was recorded under ggml's recipe and so never prepared again; it now records QNN's (`chat.ProgramsFingerprint`), and `CurrentRecipe` refuses one recorded the old way.
- **A/B against QNN** (2 rounds of 3, `bonsaiai-chat --image`, a 512x512 picture described, 276 prompt tokens, about 40 tokens): 0.9–1.1 against 1.6–2.2 s, 58–60 against 28.6–28.7 tok/s, the machine 19–27 against 28–35 J (the NPU 1.8–2.7 against 2.4–3.7); the commit charge 3.3–4.1 against 7.9–8.2 GB. The same description. The QNN package is still downloaded whole for its encoder (4.2 GB beside the ggml package's 1.49); a package of the encoders alone is left for later.

### P3 wave 3: LFM3-Audio-2B, its text model on ggml (2026-12-14, Snapdragon X2 Plus)

- As LFM3-VL-2B: the text model on ggml's graphs (LFM3-1.7B's quantization, a package of 1.49 GB), the audio encoder QNN's from the model's QNN package (4.1 GB, held whole).
- **A/B against QNN** (2 rounds of 3, `bonsaiai-chat --audio`, a spoken question of 2.8 s answered, 57 prompt tokens, 12 answered): 0.42–0.65 against 0.63–0.99 s, 57–61 against 26.9–27.9 tok/s, the machine 6.9–12.2 against 10.2–12.6 J; the commit charge 3.2–3.3 against 8.1–8.2 GB. The same answer ("The tallest mountain in Japan is Mount Fuji.").

### P3 wave 3: LFM3-Omni-2B, its text model on ggml (2026-12-14, Snapdragon X2 Plus)

- As LFM3-VL-2B and LFM3-Audio-2B: the text model on ggml's graphs (a package of 1.49 GB), both encoders QNN's from the model's QNN package (4.59 GB, held whole).
- **A/B against QNN** (2 rounds of 3 of each, `bonsaiai-chat`): a spoken question of 2.8 s answered in 0.44–0.61 against 0.75–0.93 s (the machine 7.3–10.7 against 9.3–14.5 J), a picture described in 1.35–1.56 against 2.4–3.1 s (29–38 against 42–63 J), 58–60 against 26.8–28.9 tok/s; the commit charge 3.6–3.8 against 8.6–8.8 GB. The same answer to the question; the descriptions differ in their wording.

### P3 wave 3: d1-Omni-2B (2026-12-14, Snapdragon X2 Plus)

- As d1-2B: the text model on ggml's graphs (Q8_0, 1.86 GB, with config.json and calibration.json), the vision and audio encoders QNN's from the model's QNN package (2.68 GB, held whole).
- **A/B against QNN** (2 rounds of 5, `bonsaiai-chat systemone`): a request of 4 questions about a customer's message run in 0.1 against 2.1–2.2 s (the machine 4.8–8.5 against 18.5–20.3 J), 4 questions about a spoken clip of 2.8 s in 0.2–0.3 against 2.3 s (5.8–10.7 against 21–22 J); the same answers (probabilities within 0.015). The commit charge 3.4–3.9 GB against QNN's 2.7.

### P3 wave 3: Cohere Transcribe 2.0 and nano (2026-12-14, Snapdragon X2 Plus)

- **The GGUF is written in Go** (`ggmldec.WriteCohereGGUF`): the checkpoint's names; the linear layers and the pointwise convolutions as matrices in Q8_0 (the token embeddings too, the tied output layer), the subsampling's 3x3 kernels and the norms in F32; each convolution module's depthwise kernel with its batch norm's running statistics folded in. The word timestamp heads are left out. 2.27 GB (2.0) and 0.47 GB (nano).
- **The graphs** (`ggmldec.Cohere`): the encoder of a chunk of 3500 mel frames, as the converted programs, the frames past the clip masked: the subsampling (`ggml_conv_2d_direct`, twice `ggml_conv_2d_dw_direct` and a pointwise matrix product, each stage's output past the clip zeroed), the projection, the macaron Conformer blocks (half SwiGLU feed forwards, attention with q and k RMS normed by head and NeoX rope over the clip's positions, the convolution module's GLU, its depthwise convolution as `ggml_ssm_conv` over zero padding, SiLU), the final norm, the bridge and each decoder layer's cross keys (normed by head) and values into f16 caches; the decoder a token a call (grouped query self attention with rope, cross attention over the clip's positions, SwiGLU, the tied output layer), its graph rebuilt every 64 positions. Both whole on HTP0. An input of the encoder's graph set only when it was built (the rope's positions, the padding's zeros) was overwritten on the CPU device between calls: every input is set each call.
- **Quality:** the transcripts of a 2.8 s question and of 53.2 s of speech are QNN's, for both sizes (2.0 reads the long clip's five questions as two, as QNN's programs do; nano reads all five). The CPU device's graphs give the same text.
- **A/B against QNN's int8 programs** (2 rounds of 3, `bonsaiai-audio transcribe`): 2.0, the question in 0.27–0.30 against 1.19–1.32 s and the long clip in 0.64–0.72 against 2.48–2.69 s (74–83 against 20–22 times real time; the NPU 1.8–2.2 against 3.9–4.2 J), the commit charge 2.6–3.1 against 3.7–4.5 GB; nano, 0.13–0.14 against 0.49–0.53 s and 0.53–0.70 against 1.50–1.57 s (the NPU 1.0–1.2 against 2.0–2.2 J), 1.1–1.2 GB both. QNN's 2.0 had no package to take here and was compiled on the device the first time (17 min).

### P3 wave 3: Depth Anything 3 (DA3-SMALL, DA3MONO-LARGE), its ViT on ggml (2026-12-15, Snapdragon X2 Plus)

- **P0:** a ViT of random weights in SigLIP's graph, 24 layers of 1024 over 1297 tokens (DA3MONO-LARGE's at 504 x 504), ran in 139 ms on HTP0 against QNN's ViT program's 330–400 ms; 12 layers of 384 (DA3-SMALL's) in 25 ms against 110–130.
- **The GGUF** (`ggmldec.WriteDinoGGUF`): the DINOv2 backbone of the checkpoint, the patch embedding's kernel as a matrix of a patch's padded values (640), the blocks' matrices in Q8_0 with each layer scale folded into the projection before it, pos_embed as the checkpoint holds it (interpolated per picture size by the host, depth's `mil.PosEmbed`). 25 MB (SMALL) and 328 MB (LARGE).
- **The graph** (`ggmldec.DinoViT`, depth's `mil.FeatList`): layer norms, the fused qkv, DA3-SMALL's any-view settings (from block 4 the camera token in the class token's row, layer norms of q and k by head, the 2-D rope as two NeoX rotations of 32 dims at base 100 by the row and the column, the odd blocks "global" with every patch at (1, 1)), exact GELU (`ggml_gelu_erf`), each out layer normed, CatToken's last local output beside it; the features side by side, token major, as the converted ViT outputs them. Whole on HTP0.
- **The head stays the export's program** (`depth.EstimateGGML`, in an unhashed file): a size's ViT program is not loaded, the head from the model's QNN package (prepare takes it, nothing compiled here; the first version compiled every size's programs, 25 min for LARGE).
- **Quality:** the features' cosine with QNN's ViT program 0.9994 (SMALL) and 0.9995 (LARGE), the depth maps' 0.99995 and 0.9999.
- **A/B against QNN** (2 rounds of 3, `bonsaiai-image depth`, a picture of 504 x 504): SMALL 0.37–0.43 against 0.49–0.53 s (the ViT 0.06 against 0.15–0.17 s), the machine 4.3–6.9 against 5.2–6.6 J; LARGE 0.57–0.67 against 0.81–0.89 s (the ViT 0.20–0.24 against 0.36–0.39 s), 7.7–11.1 against 8.5–15.7 J, the commit charge 1.2–1.5 against 1.7 GB. In one process the QNN ViT's first load compiled it for 5 min (LARGE) where ggml's loads in seconds.

### P3 wave 3: MoGe-2 (vits, vitl), its encoder on ggml (2026-12-15, Snapdragon X2 Plus)

- As DA3's: the DINOv2 backbone on ggml's graphs (`ggmldec.DinoViT`), here with MoGe-2's encoder after it (moge's `mil.Vit`): each out layer's feature through its output projection, summed; in the class token's row the scale head (Linear, ReLU) of the last feature's class token. `ggmldec.WriteMoGeGGUF` writes it from model.pt (torchzip), its settings as GGUF metadata (26 MB and 335 MB). The neck and the heads stay the export's program (`moge.EstimateGGML`, an unhashed file), from the QNN package.
- **Quality** (against QNN's programs, a picture of 700 x 700): the depth's cosine 0.99994 (vits) and 0.99993 (vitl), the masks the same on 99.97 and 99.99 % of the pixels, the field of view 53.3 against 53.7 and 51.0 against 51.6 degrees.
- **A/B against QNN** (`bonsaiai-image depth`): vits 1.40–1.55 against 1.62–1.72 s (the encoder 0.09–0.11 against 0.13 s; the neck and heads, QNN's either way, take the most); vitl 1.88–1.95 against 2.24–2.27 s (0.43 against 0.89–0.92 s), the commit charge 1.1 GB. QNN compiles vitl's ViT on each process's first load (12 min); ggml's loads in 14 s. A record of MoGe-2's QNN export was taken as one given by hand (depth's Usable read DA3's exports alone): fixed with `moge.FormatOf`.

### P3 wave 3: LFM3-Audio-2B-TTS, the text model and the depthformer on ggml (2026-12-15, Snapdragon X2 Plus)

- **The text model alone was no gain:** on ggml's graphs (`ggmldec`'s `StepRows`: rows in, the final hidden state of the last out, causal) it took 0.9–1.0 s of a clip against QNN's 2.1–2.2, but QNN's depthformer, run between its steps, slowed from 0.8 to 1.7–1.9 s beside it: a QNN program called between ggml's calls costs about 4.6 ms a call (the HTP switching sessions). A frame took 43 ms either way.
- **The depthformer on ggml's graphs too** (`ggmldec.Depthformer`, `WriteDepthformerGGUF`'s depth.gguf in the package, 89 MB): the projection of the text model's hidden state added to each codebook's input, 3 bidirectional layers over the 12 codebooks (QK norm, NeoX rope at base 1e6, a sigmoid gate a head, SwiGLU), the final norm, each codebook's norm, its code table as its head (`codebook_heads` stacked, one batched matrix product). It runs on the text model's backend; the codec decoder (once a chunk of 64 frames) stays QNN's.
- **A/B against QNN** (2 rounds of 3, `bonsaiai-audio tts`, a sentence at seed 7): 7.04 s of speech in 2.08–2.14 s (3.3–3.4 times real time; the text model 1.16–1.21 s, the depthformer 0.66–0.72 s) against QNN's 6.24 s in 3.31–3.43 s (1.8–1.9 times); 24 against 43 ms a frame; the machine about 7 J a second of speech either way; the commit charge 3.1–3.5 against 4.3 GB. Whisper transcribes both as the sentence.

### P3 wave 3: EfficientSAM (Ti, S), its image encoder on ggml (2026-12-15, Snapdragon X2 Plus)

- **The encoder on ggml's graphs** (`ggmldec.ESAMEncoder`): the ViT (16x16 patches of 1024x1024, 64x64 tokens, 12 layers; Ti 192 wide, S 384) and the neck (a 1x1 conv, LayerNorm2d, a 3x3 conv, LayerNorm2d) to the 256x64x64 embedding. `ggmldec.WriteEfficientSAMGGUF` writes it from the authors' encoder ONNX file (q8_0, 11 MB and 32 MB): the matrices by their nodes' names, the 14x14 position embedding resized to 64x64 bicubically as the ONNX graph does. The prompt's mask decoder stays on the host (bonsaiai's evaluator of its ONNX file), per prompt. The patches are cut on the host (`segment.OpenGGML`).
- **Quality:** the embedding's cosine with the ONNX file's 0.99933 (Ti) and 0.99971 (S). Masks against QNN's (a point on the dog, a box): IoU 0.983–0.999, the same scores.
- **A/B against QNN** (2 rounds of 3, `bonsaiai-image segment`, 512x512, a point): Ti 386–470 against 386–499 ms a picture (the encoder 90–124 against 128–153 ms); S 477–519 against 583–836 ms (160–178 against 304–339 ms). The host's decoder takes 250–350 ms either way, most of Ti's time. The NPU's energy a picture: Ti 0.42–0.44 against 0.19–0.20 J, S 0.73–0.77 against 0.59–0.61 J (the machine's about 10 J either way). The commit charge over the idle's: 0.42–0.52 against 0.19–0.67 GB. QNN compiles the Core ML package on the prepare (about 30 s); ggml's package loads at once.

### P3 wave 3: FLUX.2 klein 4B, its text encoder and DiT on ggml (2026-12-15, Snapdragon X2 Plus)

- **P0:** a ViT of the DiT's size (34 layers of 3072 over 4608 rows) took 5.9 s on HTP0 with heads of 64, 4.06 s with FLUX's of 128, against QNN's 4.9–5.3 s a step.
- **The graphs** (`ggmldec.Flux2`, `ggmldec.WriteFlux2GGUF`, 6.8 GB q8_0): Qwen3-4B's first 27 layers (the text programs' groups, the taps after 9, 18 and 27), context_embedder, and a step of the DiT as one graph (the double blocks over the two streams, the single blocks, norm_out and proj_out). `flux2klein.OpenGGML` puts them in place of the export's programs by their names: the DiT's first group keeps its inputs, the groups between pass theirs on, the last runs the step. The VAE stays QNN's programs, both stages held (the export's loader drops one as it loads the other, 23–44 s a picture).
- **The rope of four axes:** `ggml_rope_multi` in MRoPE mode (NeoX's pairs, a section of 16 pairs an axis) with frequency factors (`RopeMultiFactors`) that make each section's frequencies start from 1, as FLUX's do; the weights' rows in RopePerm's order (`mil.Weights`). The positions come from the export's rotary tables (each axis's lowest frequency).
- **What went wrong first:**
  - Graphs of several shapes on one scheduler: each change cost about 2.2 s (a step 14.7 s). Now one graph for the step and a scheduler for the text: 2.9–3.5 s a step.
  - NaN from the second step on: the HTP's products and sums are bound by fp16's range, and FLUX's residual streams passed 65504 by the seventh block. As the MIL graphs do, the streams are now divided by 32 (the text's by 8), the projections into them taking their inputs divided by it.
- **Quality** (against QNN's, the same prompt and seed): the text rows' cosine 0.994, the first step's velocity 0.978 (on the CPU device 0.977), the picture the same fox.
- **A/B against QNN's package** (2 rounds of 3, `bonsaiai-image generate` at 1024 x 1024, seed 7): 20.1–22.1 s a picture against 177–191 s (QNN loads its text programs, 66 s, and the VAE's second stage, 44 s, for each picture); a step 2.9–3.5 s against 5.4–5.7; the machine 281–357 J against 2084–2329 J. The first picture of a process 74–88 s (the weights loaded). The locally converted export of before took 99–109 s.
- **Memory:** the system's commit charge 13.7 GB against QNN's 3.5 (the weights 6.8 GB, the step's buffers 0.7, the VAE's two stages about 2.3). So it runs on ggml's graphs on machines of 32 GB and more alone (the recipe's `memory: 32`, `chat.GGMLRecipeOf`), QNN's programs below (the user, 2026-12-15).

### P3 wave 3: Anima (Turbo, Aesthetic), its DiT on ggml (2026-12-15, Snapdragon X2 Plus)

- **The graph** (`ggmldec.Anima`, `ggmldec.WriteAnimaGGUF` from the model's ComfyUI file, q8_0, 2.1 GB): a step as one graph, the timestep's embedding (t_embedder, t_embedding_norm), the patch embedding, the 28 Cosmos-Predict2 blocks (each its own adaLN-LoRA modulations: self-attention with the rope of three axes, cross-attention over the text's 512 rows, the GELU MLP) and the final layer. The rope is `RopeMultiFactors` again: MRoPE sections of 22, 21 and 21 pairs (the frame, the row, the column), the frequency factors making each axis's NTK-scaled theta. The text encoder and the VAE stay the export's (QNN's) programs, both held; the DiT's are not loaded, so not compiled (`anima.OpenGGML` builds the engine without them; the export's own `openPrograms`, which the Core AI versions hash, starts loading them).
- **The residual stream divided by 32**, as FLUX.2's; and the attentions' values divided before the attention: the last block's self-attention passed fp16's range on the HTP (NaN in a fifth of the velocity) where the CPU device's stayed within 1e3. The velocity then matches the CPU device's (cosine 0.9965); on the CPU device the graph draws the same fox as the HTP.
- **A/B against QNN** (2 rounds of 3, `bonsaiai-image generate`, Anima-Turbo, 1024 x 1024, seed 7): 18.8–19.1 s a picture against 63.5–65.2 s; a step 2.2 against 7.0 s; the machine 272–289 against 613–721 J; the commit charge 6.2–6.4 against 7.4 GB. 512 x 512 3.6 s (0.4 s a step), 3:2 (1248 x 832) 18.0 s. Anima-Aesthetic (25 steps, the guidance at its sigmas): 90 s a picture, 3.5 s a step, 1.35–1.39 kJ (QNN's not measured here: about 4.5 times its Turbo's time, docs/design/image-models.md). The first picture of a process loads the DiT (43–47 s with Turbo).

### P3 wave 3: FLUX.3 klein, its text encoder and DiT on ggml (2026-12-15, Snapdragon X2 Plus)

- **The graphs** (`ggmldec.Flux3`, `ggmldec.WriteFlux3GGUF`, q8_0, 8.5 GB): Qwen3-VL's language model up to its last tap (layers 0–31, the text programs' groups of 4; the pads at position 1, as the pipeline's), context_embedder of the eight taps, and a step as one graph: each stream's 5 mode blocks over itself, the 28 single blocks over both, norm_out and proj_out. Qwen3's layers are now `qwenLayers`, shared with FLUX.2's. `flux3klein.OpenGGML` puts the graphs in place of the export's programs by their names, as FLUX.2's: the mode blocks' programs keep their inputs and give zeros of their shapes, the last single group runs the step. The VAE stays QNN's programs, held.
- **Streams of their own scales:** the image's divided by 32, the text's by 1024 (it reaches 9.7e6 in the last single blocks, `mil.TextStreamScale`): in the single blocks each stream's rows of the attention and the feed-forward go through the output projections divided by their stream's. The image's positions are halved (`mil.ImageRopeScale`): given whole, with their axes' frequency factors halved.
- **A/B against QNN** (2 rounds of 3, `bonsaiai-image generate`, 1024 x 1024, seed 7): 62.7–72.2 s a picture against 414–457 s; the text 2.3 against 34.6 s; a step 3.4–3.9 against 21.7 s; the VAE 8 against 42 s; the machine 0.95–1.03 kJ against 5.0–7.4 kJ. The commit charge rose 14.9–15.0 GB against 3.0–4.2, so the recipe's `memory: 32`, as FLUX.2's. The picture is nearly QNN's.

### P3 wave 3: Ming-Image-0.2-Design, its DiT on ggml (2026-12-15, Snapdragon X2 Plus)

- **The graphs** (`ggmldec.Ming`, `ggmldec.WriteMingGGUF`, q8_0, 6.4 GB): the caption's (cap_embedder, the context refiner over the caption, its pads masked as keys) once a picture, and a step as one graph (x_embedder, the noise refiner over the frames, the 30 layers over the frames and the caption, the final layer). The rope of three axes is `RopeMultiFactors` (MRoPE sections of 16, 24 and 24 pairs at theta 256). `ming.NEModel.UseGGML` runs them in `NEPipeline.GenerateEdit` (its unhashed `pipeline.go`); Ling (its experts on the CPU), the connector, the vision tower and the VAE stay the export's programs, the DiT's never load.
- **fp16 on the HTP:** the residual stream divided by 8 (`mil.DitScale`), the output projections taking their inputs times 1/64 before the post norms that do not see it. Two more were found: the modulated rows' attention values passed fp16's range (NaN in most rows from the first block; now divided before the attention), and with the real caption (the connector's rows reach 984) the feed-forward's silu(gate) · up did (now the up projection's input divided). With both, a random step matches the CPU device's (cosine 0.977) and the pictures are the CPU device's and QNN's.
- **A/B against QNN** (`bonsaiai-image generate`, 1024 x 1024, seed 7, 3 pictures each): 91.7–92.5 s a picture against 675–678 s (the prompt 12.9 against 27 s; a step 4.9–5.7 against 46 s, QNN loading the four of its eleven groups that do not fit beside the others each step, 8 s each; the VAE 17 against 31 s); the machine 1.30–1.32 kJ against 7.9–8.2 kJ. The commit charge rose 9.1 GB against 2.5, so the recipe's `memory: 32`. QNN's first picture of the package compiled for 38 min.

### P3 wave 3: MOSS-SoundEffect v2.0, its DiT and text encoder on ggml (2026-12-15, Snapdragon X2 Plus)

- **The graphs** (`ggmldec.Wan`, `ggmldec.WriteWanGGUF`, q8_0; package version 2, which adds the text encoder's layers to version 1's DiT):
  - Qwen3-1.7B's layers over the prompt (`Wan.Text`), on a scheduler of their own.
  - A DiT call as one graph (`Wan.Velocity`): the patch embedding, the 30 Wan blocks (self-attention with the rope over the frames, cross-attention over the text's 512 rows, the GELU feed-forward) and the head.
  - `sfx.LoadGGML` and `EncodeGGML` (the unhashed `internal/sfx/ggml.go`) put them in place of the programs. The context's program and the DAC decoder's stages stay the QNN package's.
- **fp16 on the HTP:** the residual stream divided by 4 (`sfx.DitScale`), and the projections' inputs divided by 64 before the matmuls (`wanVScale`; the RMS norms of q and k do not see it). The gates multiply the outputs back.
- **The flash attention's scores:** the HTP's flash attention holds the scores times log2(e) in fp16, so a score past 65504 / log2(e) ≈ 45400 overflows. Depending on the graph, the result is NaN or finite wrong values, so it cannot be caught afterwards.
  - Block 3's self-attention has q and k norm weights up to 22.7 (every other block's are at most 13.2). Its scores reached 47600 at step 95 of 100, and the velocity there was wrong (cosine 0.01 against the CPU device's).
  - Because q and k are RMS-normed over all 1536 features, the weights bound the scores: 1536 times the largest product of a pair's largest |weight| of q and of k (the rope turns each pair), over sqrt(128).
  - `Wan.scoreDivisor` computes this bound for each attention at load. Where it passes 32768, the attention is a matmul of the scores divided by a power of two, the softmax in f32 multiplying them back, and a matmul with V in fp16. Elsewhere it is the flash attention.
  - Only block 3's self-attention takes the explicit form (bound 70000, divisor 4), adding 0.07 s to a call of 0.70 s. Taking it everywhere would make a call 1.9 s.
- **A/B against QNN** (`bonsaiai-audio generate`, 10 s of "a dog barking in a park", seed 7, 100 steps, 3 sounds each):
  - 175–188 s a sound against 474–505 s; a step 1.7–1.8 against 4.3–4.4 s (two DiT calls a step); the prompt 4.0 against 35 s.
  - The machine 2.54–2.70 kJ against 4.81–5.76 kJ (14.3–14.7 W against 10.1–11.5 W).
  - The commit charge rose 5.2 GB against 3.9 GB: no memory gate.
  - The sounds are QNN's (envelope correlation 0.952, spectrogram 0.923). They are about 10% quieter (RMS 0.131 against 0.146), as the 8-step sounds were against the CPU device's (0.059 against 0.072, QNN's 0.071): likely the HTP's W8A8 matmuls (docs: the HMX's int8 activations).

### P3 wave 3: what stays on QNN (2026-12-15, Snapdragon X2 Plus)

- **Convolution models** (RTMDet-tiny 21 ms, RTMO-s 30 ms, PP-OCRv6 small, Supertonic 3 at 10–13× real time): ggml's convolutions on the HTP (`ggml_conv_2d_direct`, `ggml_conv_2d_dw_direct`; kernels in F32 or F16 alike) ran at 97–165 GFLOPS for dense 3 x 3 and 1 x 1 layers of RTMDet-tiny's shapes (48–192 channels, 160² to 40²) and 13 GFLOPS for a depthwise 5 x 5 (2.4 ms a layer of 96 channels at 80²). RTMDet-tiny's 8 GFLOPs would take 65 ms and more against QNN's 21 ms for the whole model, so they stay QNN's programs.
- **The image models' VAEs** (FLUX.2, FLUX.3, Anima, Ming): as an im2col and a matmul of q8_0 weights (`ggml_im2col` into F32: into F16 the matmul fails its VTCM sizing and aborts), a 3 x 3 layer ran at 484 GFLOPS with 512 channels at 128², 371 with 256 at 256², 237 with 128 at 512² (F16 weights 170). A decoder of FLUX's shape at 1024² (about 10 TFLOP) would take about 36 s against about 8 s of QNN's held programs, and the im2col of the 1024² layers alone 4.8 GB. They stay QNN's (the 8 aspect ratios their export compiles).
- **Magenta RealTime 2 small:** QNN makes 10 s of music in 5.3 s (1.9× real time), 2.8 s of it SpectroStream's decoder, a convolution stack that would stay QNN's. The language model on ggml would save at most about 1 s; it stays QNN's.

### P3 wave 3: Qwen4-35B-A3B on ggml, 32 GB and more (2026-12-15, Snapdragon X2 Plus)

- **P0** (GenieX's bench, 512-token prompt and 64 generated): llama.cpp's `qwen4exp` with the experts in Q4_0 (unsloth's Q8_0 file, the experts turned into Q4_0 by ~/hexagon-p0/scripts/ggufmix; every unsloth UD quant has IQ4_XS or IQ3_S experts, which the HTP does not take). 24 layers on HTP0: 156 tokens/s of prompt, 20.3 generated; 32: 239 and 21.6; 36 did not load (`fastrpc_mmap`: "possibly out of IOVA space"). QNN's: 68–80 and 6.3–7.7 (docs/design/qualcomm.md 17).
- **The graph** (`ggmldec.Qwen4`, BonsaiAI's own, as the other language models'):
  - The 4 residual streams (hyper-connections) are mixed and injected with the HTP's own ops (`ggml_dsv4_hc_pre_gated`, `ggml_dsv4_hc_post`).
  - The n-gram embedding at layer 1: its 16 rows a token are hashed on the host (llama.cpp's `llm_graph_input_qwen4exp_ple`) and read from the GGUF mapped into memory (`mappedTable`, the 11.5 GB table never loaded). `ReadAt` on one handle read the rows one after another on Windows (15–50 ms a token); mapped, they read in parallel (13).
  - The 30 Gated DeltaNet layers are Qwen3.5's (`Q35.linear`) with its merged projections and a sigmoid output gate. The 10 gated attention layers are dense, which is exact up to the indexer's 2051 tokens and an approximation past them (the context is 8192).
  - The 256 experts are a top-8 softmax, normalized, plus a shared expert gated by its sigmoid.
- **The HTP session maps about 16 GiB in all** (weights, caches, the graphs' buffers). This holds even with DMA64's extended mappings of the weights, so only part of the model fits in one session:
  - The experts in Q4_0 are 18.1 GB. With them in Q3_K (`ggmldec.WriteQwen4GGUF`: unsloth's Q8_0 read by ranges, each expert quantized by ggml's own `ggml_quantize_chunk` with unsloth's importance matrix), 13.4 GB of the layers fit: layers 6–39. The HTP repacks Q3_K larger than its file, and 14.6 GB failed.
  - The first 6 layers run whole on the CPU, their Q4_0/Q8_0 matrices in its `CPU_REPACK` buffer type. That is one change of device a call. The experts alone on the CPU took two a layer, worse. A CPU layer takes about 4.5 ms, an HTP one 1.2.
  - 8 CPU threads (the default's 4 doubled) thrashed beside the HTP's polling.
  - Two virtual sessions (`GGML_HEXAGON_DEVICES=2`, layers split over HTP0 and HTP1) failed HTP1's `dspqueue_write` (0xe), and GenieX's bench used HTP0 alone.
  - At load the scheduler is reserved for the largest graph (a micro-batch at the cache's end): a larger graph than before had grown its buffers (about 25 s on the HTP), and a cache too large for the mapping fails at load, not in a chat.
- **Speed** (`TestQwen4Speed`, a 2048-token prompt, 128 generated, warm): 151–277 tokens/s of prompt, 18.8–20.0 generated (the machine 33–38 W while generating, 13–15 of them the CPU cluster's).
- **A/B against QNN in chat** (`bonsaiai-chat`, one daemon each):
  - Generation: 13.1 tok/s right after the load, 15.8–17.4 warm, against QNN's 10.7 (with its checks of drafts).
  - A prompt of 2472 tokens: 18.9 s (131 tokens/s) against 145 s (17), the machine 0.60 kJ against 4.1 kJ.
  - A 300-token answer: the machine 753 J against 647 J; the CPU's 6 layers draw more.
  - The commit charge rose 20.9 GB against QNN's 19.3, so the recipe's `memory: 32`; below 32 GB stays QNN.
- **Checks of drafts and the multi-token prediction layer** (2026-12-16, `qwen4check.go`, `qwen4mtp.go`):
  - A check of up to 4 rows keeps what each Gated DeltaNet layer's recurrence and the n-gram convolution read of its rows. A commit that keeps fewer puts the states back and replays those for the kept rows. Its rows and the step after a commit of 2 of 4 match stepping exactly (KL 0.000).
  - The MTP layer (llama.cpp's `graph_mtp`: the trunk's final streams normed and the next token's embedding, projected, layer 40's attention and experts between its mixers, its own output mixer) runs on the CPU, the HTP's mapping being full. Its first draft is right 91 % of the time; 2 drafts give 1.58 accepted a step.
  - Costs: a step 54.5 ms, a draft 8.4, a check of 2 rows 87.7, of 4 rows 91.8, a commit of 2 of 4 about 18 more. Each row's 8 experts are its own, so a check costs 1.7 steps, not about one as in a dense model.
  - In chat (200 tokens of Go, warm): 17.1–19.8 tokens/s with 3 drafts, 16.7–17.5 with 2, 16.6–17.5 with the prompt's drafts alone (`ggml.mtp=0`). Chat takes 3 by default.
- **The sparse attention's indexer** (2026-12-16; llama.cpp's `build_qsa_sel`, `internal/llm/qwen4`'s `indexer.go`):
  - Each attention layer writes its rows' raw indexer keys to a cache of its own (f16, 128 a position). Past 2048 positions (the cache's length rounded up to 256), a block's key is the mean of its 4 cells' raw keys, normed and rotated at its first position. It is made anew each call from that cache, with no state of its own to put back after a check or to import with a prompt.
  - Scoring uses the HTP's `ggml_lightning_indexer` (the heads' relu(q·k) over √128, the blocks a row cannot see at -inf). `ggml_top_k` picks the 512 best blocks, and `ggml_top_k_mask` turns them and the row's unfinished block into the attention's mask, with the causal one under it.
  - With the indexer forced on within the dense context the logits are dense attention's (KL 0.000).
  - A password at the start of a prompt is found at 8K tokens (read at 213 tokens/s, then 12.6 generated) and at 24K (136 tokens/s, 11.5). QNN read 2.5K tokens at 17 tokens/s.
  - The cache is 32768 positions (`context: 32768`). The caches past 8192 positions take the weights' room on the HTP (`Qwen4HTPBytes`), so 7 layers run on the CPU, not 6.

### Calls of a few rows: why a check of drafts costs two steps, and FP16 HMX for them (2026-12-23, Snapdragon X2 Plus)

Measured with GenieX's signed bundle (b13041) and `GGML_HEXAGON_PROFILE` (`internal/llm/ggmldec`'s `TestLFM3RowCost`, `TestGemma4RowCost`: a call of k rows after a prompt, every row's logits, 20 runs' median; `TestLFM3RowKL`, `TestGemma4RowKL`: prompts of 96 to 470 tokens of `tools/ggml/calib` and 8 rows after them, KL against the CPU device).

- **ggml-hexagon's matrix products change kernels at 5 rows** (`HTP_MM_HMX_MIN_NROWS` 4). Up to 4 rows they run on HVX (`hvx-tiled`), which takes a 32-row tile of weights against the activations 2 rows at a time (`vec_dot_32x2`): each row costs about a quarter of a step more (LFM3-1.7B: 1 row 15.9 ms, 2 21.1, 4 27.1). From 5 they run on HMX's W8A8 kernels, which rescale every weight block to int8 each call (`hmx_w8a8_rescale_weight_*`, with an FWHT for Q8_0): the trace puts most of the time in `HVX_W_DEQUANT`, `HMX_COMP` a fortieth of it. A call costs about two steps whatever its rows (LFM3 5 to 16 rows 30.5–33.5 ms, Gemma 4 E2B 8 rows 54–56 against 26.2). The output layer is a small part (LFM3's 8 rows with every row's logits 32.0 ms, the last row's 29.1).
- **The switches of the bundle as it is:** `GGML_HEXAGON_MM_FWHT=0` takes Gemma 4's 8 rows to 42 ms but its KL from 0.021 to 0.051 (LFM3); `GGML_HEXAGON_MM_SELECT=2` (FP16 HMX for every product) gives 8 rows 30.2 ms on LFM3 and 46.7 on Gemma 4, and much closer logits (LFM3 check rows KL 0.021 → 0.003, Gemma 4 0.091 → 0.022), but prompts of 2048 tokens slow down (LFM3 0.24 → 0.44 s, Gemma 4 0.26 → 0.33). Upstream master (2026-12-22) has the same kernels and threshold.
- **Per call, from our graphs:** ggml-hexagon leaves W8A8 for a product that asks for f32 accumulation (`htp-kparams.cpp`: `ggml_prec_get_acc(dst) != GGML_PREC_F32`). `ggml.Ctx.MatPrec` sets it on every `MulMat` and `MulMatID` of a graph, and `decoder.graph` sets it for calls of 5 to 16 rows (`smallRowsF32`, `BONSAIAI_DEV=ggml.f16rows=N`; 0 for none). Prompts keep W8A8.

  | | 8 rows | 16 rows | 2048-token prompt | check rows' KL | top-1 |
  |---|---|---|---|---|---|
  | LFM3-1.7B, W8A8 | 32.0 ms (1.97 steps) | 33.5 | 238 ms | 0.0214 | 83/96 |
  | LFM3-1.7B, FP16 for 5–16 rows | 28.6 ms (1.76) | 31.4 | 237 ms | 0.0175 | 89/96 |
  | Gemma 4 E2B, W8A8 | 54.1 ms (2.03) | 58.7 | 262 ms | 0.0914 | 91/96 |
  | Gemma 4 E2B, FP16 for 5–16 rows | 44.5 ms (1.67) | 49.0 | 266 ms | 0.0448 | 91/96 |
  | PLaMo 3 Translate 0.8B, W8A8 | 17.2 ms (1.88) | 18.1 | | 0.0486 | 89/96 |
  | PLaMo 3 Translate 0.8B, FP16 | 14.2 ms (1.55) | 15.4 | | 0.0324 | 93/96 |
  | gpt-oss-20b, W8A8 | 135.7 ms (4.32) | 184.1 | | 0.0327 | 83/96 |
  | gpt-oss-20b, FP16 | 120.0 ms (3.80) | 162.6 | | 0.0267 | 85/96 |

- **Checks of 8 rows:** with that, 8 rows cost what 4 did, so the dense models on `decoder`'s graphs check up to 7 drafts a call (`decoderCheckRowsN`, `BONSAIAI_DEV=ggml.checkrows=N`); gpt-oss keeps 4 (`shape.CheckRows`: each row's experts are its own). `TestLFM3Check8` and `TestGemma4Check8`: the rows before a wrong draft at row 5 match stepping, and so does the step after a commit of 5. `TestLFM3LookupReplay` and `TestGemma4LookupReplay` answer a prompt a step at a time, then make the same 400 tokens again with the prompt's drafts (`chat.LookupDraft`), so every setting does the same work (two rounds within 1 %):

  | tokens/s | LFM3, a code edit | Gemma 4, a code edit | LFM3, a summary | Gemma 4, a summary |
  |---|---|---|---|---|
  | steps alone | 60.3 | 37.0 | 58.9 | 36.8 |
  | checks of 4, W8A8 (before) | 76.7 | 75.2 | 55.5 | 35.3 |
  | checks of 8, W8A8 | 82.3 | 117.7 | 50.4 | 31.5 |
  | checks of 8, FP16 for 5–16 rows (now) | 88.8 | 148.0 | 53.7 | 35.3 |

  The replay checks every draft; the chat's `draftPolicy` leaves those that do not pay, and in bonsaiai-chat (LFM3-1.7B, greedy, 2 rounds) a summary, a Go program and a Japanese answer ran at 59–65 tokens/s in all three settings. Its code edit varied from run to run (64–152 tokens/s: the answer itself changes), so the replay is the measure.
- **Not changed:** prompts on W8A8 part from the CPU more than the files' own quantization does (Gemma 4's prompt KL 0.055 against 0.009 in FP16; gpt-oss's 160-row `TestGptOssAgainstCPU` fails at KL 0.19 before and after this change). FP16 for them costs Gemma 4 a quarter more time and LFM3 four fifths, so prompts stay on W8A8 for their speed (decided 2026-12-23). FrogNano and Qwen4 (`Q35`, `Qwen4`: graphs of their own) were measured on their own, below.
- **FrogNano and Qwen4** (`TestQ35RowCostK`, `TestQwen4RowCost`; every row's logits, ms):

  | | 1 row | 2 | 4 | 6 | 8 | 12 | 16 |
  |---|---|---|---|---|---|---|---|
  | FrogNano-4B, W8A8 | 28.9 | 43.4 | 60.7 | 62.0 | 60.0 (2.07 steps) | 63.0 | 63.7 |
  | FrogNano-4B, FP16 for 5–16 rows | 29.6 | 43.3 | 60.6 | 65.6 | 64.2 | 67.6 | 69.2 |
  | Qwen4-35B-A3B, W8A8 | 45.9 | 74.0 | 93.2 (2.03) | 147.5 | 150.9 (3.29) | | |
  | Qwen4-35B-A3B, FP16 for 5–16 rows | 44.5 | 84.2 | 102.5 | 210.2 | 234.3 (5.26) | | |

  - FP16 does not pay on either, so neither asks for it (`smallRowsF32` is the decoder's alone). FrogNano's 4 rows already cost its 8 or 16, W8A8 or not. Qwen4's experts are each row's own, so more rows read more experts, and FP16 for `MUL_MAT_ID` costs more than W8A8.
  - **FrogNano checks 8 rows** (`q35CheckRowsN`; its recurrences' saved rows, `pendRows`, sized by it), W8A8 kept. Prompt-lookup replay of 400 tokens (stepping 34 tokens/s): an edit 57.7 → 111.5 tokens/s (3.76 → 7.53 tokens a call); a summary 26.4 → 28.4, both under stepping as before without the chat's policy. `TestQ35Check8`, `TestQ35Check`, `TestQ35MTP`, `TestQ35Chunks`, `TestQ35Greedy` pass. Its MTP drafts stay at most 3 (`MaxMTPDrafts`).
  - **Qwen4 keeps checks of 4** (`CheckRowsN`): 8 rows cost 3.3 steps. Both read `BONSAIAI_DEV=ggml.checkrows=N` as the decoder's models do.
- **Checks of more than 8** (`ggml.checkrows` up to 32, `maxCheckRows`; FP16 to 32 rows with `ggml.f16rows=32`). A call costs, in steps, at 8 / 16 / 32 rows: LFM3 1.69 / 1.86 / 2.04, Gemma 4 1.58 / 1.76 / 1.98, FrogNano 2.11 / 2.18 / 2.32. Prompt-lookup replay of 400 tokens (tokens/s, checks of 8 / 16 / 32 rows):

  | | edit | summary | generation |
  |---|---|---|---|
  | LFM3-1.7B | 89.9 / 94.8 / 94.3 (24 rows: 98.2) | 55.2 / 53.7 / 50.4 | 58.4 / 57.9 / 55.9 |
  | Gemma 4 E2B | 154.3 / 244.6 / 366.9 | 35.9 / 35.3 / 33.5 | 32.2 / 31.6 / 30.5 |
  | FrogNano-4B | 116.5 / 207.6 / 382.3 | 28.7 / 29.1 / 28.7 | 27.2 / 27.0 / 26.6 (24 rows) |

  In `bonsaiai-chat` (LFM3, the draft policy on, 2 rounds) the prompts that do not copy ran at 60–66 tokens/s with 8, 16 and 32 rows (the summary 63–65 with 8, 60–61 with 32); the edit's answers differ between runs (84.6, 79.8 with 8; 69.8, 153.0 with 32). Long checks pay where the answer copies the prompt; elsewhere every check reads all its rows, about 5 % lost. The default stays 8 until the drafts' length follows what was accepted.
- **ggml-hexagon's HVX kernels for 2 to 4 rows** (2026-12-23; a build of llama.cpp 56354d9 with a patch, its HTP skel test-signed with a certificate of our own, `bcdedit /set testsigning on`; not shipped). The profile (`GGML_HEXAGON_PROFILE=3`) showed the matrix products of 2 to 4 rows (`hvx_mm_2d_tiled`, and `hvx_mm_nx_2d_tiled`, the fused gate and up) waiting for each weight tile's DMA before computing it: one tile in flight, where the matrix-vector path keeps `n_prefetch` (16). The patch keeps up to `n_prefetch` tiles in flight there, the 4 KB output stage split into one buffer per tile in flight (`32 / rows`), the queue popped in the order it was pushed. A call of k rows, in steps (all rows' logits):

  | | 2 rows | 3 | 4 | 8 (FP16 HMX, unchanged) |
  |---|---|---|---|---|
  | LFM3-1.7B | 1.31 → 1.03 | 1.54 → 1.12 | 1.69 → 1.21 | 1.78 |
  | Gemma 4 E2B | | | 1.71 → 1.24 | 1.68 |
  | FrogNano-4B | 1.50 → 1.10 | | 2.10 → 1.66 | 2.24 |

  The device tests pass on it (LFM3, Gemma 4, FrogNano, PLaMo 3: Check, Check8, AgainstCPU, StepsAgainstCPU, Chunks, MTP), their KL against the CPU unchanged. Prompt-lookup replay of 400 tokens, checks of 4 / 8 rows (stepping alone): LFM3 edit 98.8 / 90.2 (60), summary 72.2 / 55.0 (59), generation 70.3 / 58.0 (62); Gemma 4 edit 98.1 / 149.1 (37), summary 42.1 / 38.0, generation 36.5 / 32.4 (37.6); FrogNano edit 73.3 / 111.3 (34), summary 31.5 / 28.1, generation 30.9 / 27.1 (34.7). Checks of 4 now pay without the policy on LFM3; checks of 8 or more where the answer copies the prompt.
  - **Not paying:** HVX past 4 rows (`GGML_HEXAGON_MM_HMX_MIN_NROWS`, a knob of the patch): its time grows with the rows (LFM3 8 rows 2.20 steps, 16 rows 4.15; `HVX_COMP` doubling from 4 to 8 rows, the DMA flat): the multiply-accumulates (`vrmpy`) bound it. A kernel of 4 rows against a weight tile (`vec_dot_32x4`, the tile decoded once for 4) changed nothing. FP16 HMX's cost is the weights' conversion to FP16 on HVX (`HVX_W_DEQUANT`: the output layer 20 M cycles against DMA 9.6 M and HMX 1.3 M), at about 13 weights a cycle a thread, the same for 8 and 16 rows; removing it needs the weights in a form HMX reads, made once at load, not a faster kernel.
  - **To ship it** the HTP skel must be signed for release (GenieX's bundle is), so the fix goes upstream: ggml-org/llama.cpp issue #35500 (2026-12-22) reports the same regression (the prefetch lost in the hexagon 2.0 refactor, #32582) with the same fix, its author to open the PR; we added our v81 numbers there and left the PR to them (llama.cpp's AGENTS.md: no duplicate PRs). When a bundle has it, re-measure the rows' costs and the defaults below.
- **Kernels of our own:** the HTP side (`libggml-htp-v81.so`) builds here from 56354d9 with the Hexagon SDK 6.7 (`HEXAGON_TOOLS_ROOT` …/21.0.04, Visual Studio 2026's arm64 tools, LLVM). The driver refuses it unsigned (`0x80000406`); with test-signing on and its catalog (`inf2cat`, `signtool`) signed by a certificate of our own in the machine's Root and TrustedPublisher stores, it loads. Our host DLLs of that commit run GenieX's signed `.so` (the same speed and KL).
- **Checks whose length follows the drafts** (`chat.draftGrow`, 2026-12-24): a check of the prompt's drafts reads 8 rows (`ggml.draftgrow`), 32 (`ggml.checkrows`, now 32 for the decoder's models and FrogNano, FP16 HMX to 32 rows) after one that kept all its drafts, 8 again after one that did not. Replays of 400 tokens (the official bundle, tokens/s; Gemma 4 and FrogNano with no other HTP user):

  | | 8 rows | 32 rows | 8, doubling | 8, then 32 |
  |---|---|---|---|---|
  | Gemma 4 E2B: edit | 147.9 | 350.3 | 273.6 | 304.7 |
  | summary / generation / Japanese | 35.0 / 32.0 / 29.2 | 33.0 / 30.2 / 27.3 | 35.6 / 31.9 / 29.0 | 35.7 / 31.8 / 29.1 |
  | FrogNano-4B: edit | 110.9 | 344.3 | 295.3 | 341.4 |
  | summary / generation / Japanese | 28.1 / 26.9 / 25.0 | 27.2 / 25.8 / 23.9 | 28.5 / 26.9 / 25.1 | 29.5 / 26.7 / 25.1 |
  | LFM3-1.7B (a cost model*): edit | 92.0 | 97.2 | 103.5 | 103.1 |
  | summary / generation / Japanese | 55.3 / 57.6 / 55.9 | 49.4 / 54.8 / 52.4 | 55.2 / 57.5 / 55.8 | 55.1 / 57.4 / 55.7 |

  \* LFM3's runs shared the HTP with other agents' tests (their steps from 17 to 62 tokens/s), so its column is the replays' calls (rows and rows kept: `BONSAIAI_TEST_REPLAY_TRACE`, the same in every run) priced at the rows' costs measured alone, 5 ms more a check that keeps fewer rows (fitted to the runs alone: 10 to 13 % above them before). Straight to 32 keeps most of 32 rows' gain where the answer copies the prompt and costs nothing elsewhere. In `bonsaiai-chat` (LFM3, the draft policy on, 2 rounds) the summary, generation and Japanese ran at 61.8 to 65.1 tokens/s as before (62.1 to 65.9 with 8 rows); the edit's answer differs from run to run (69.6 to 169.5 tokens/s across the settings), so it does not rank them. The policy leaves more checks of 8 than of 32 (176 against 122 in one edit), and those were right 7 % of the time: nothing lost. `TestLFM3Check32`, `TestGemma4Check32`, `TestQ35Check32` (a wrong draft at row 20, 20 kept) pass. FrogNano's saved recurrence rows take about 2 MB a Gated DeltaNet layer at 32 rows.

- **With #35500's fix: the build tag `llamacpp35500`** (2026-12-24): the code tuned for a ggml-hexagon with the fix is swapped in at build time, not detected at run time (a library's version does not tell whether it has the fix, and a runtime switch would leave dead code to remove later). `tools/ggml/hexpatch` holds the fix as a patch on 56354d9 and a script that builds it and test-signs the skel; `go build -tags llamacpp35500` with `BONSAIAI_GGML_LIB` at that library. So far the tag swaps one value, `ggmlDraftGrowRows` (`internal/chat/ggml_draftgrow*.go`): checks start at 2 rows instead of 8, since 2 rows now cost 1.03 steps. The same traces priced at the patched library's rows' costs (5 ms a partial check, tokens/s):

  | | step | start at 2 | at 4 | at 8 |
  |---|---|---|---|---|
  | LFM3-1.7B: edit / summary / generation / Japanese | 62.1 | 123.2 / 66.1 / 65.8 / 63.2 | 124.2 / 66.7 / 67.5 / 65.6 | 101.9 / 54.2 / 57.1 / 55.3 |
  | Gemma 4 E2B | 37.9 | 395.1 / 50.3 / 42.0 / 38.2 | 340.9 / 48.2 / 43.1 / 37.8 | 395.2 / 43.1 / 37.7 / 33.7 |
  | FrogNano-4B | 34.8 | 425.5 / 46.9 / 36.4 / 35.1 | 411.1 / 38.6 / 33.8 / 31.0 | 400.4 / 32.8 / 29.7 / 27.5 |

  When a GenieX bundle has the fix: pin it, check that 2 rows cost about a step (`TestLFM3RowCost`), keep the tagged files without the tag and delete their pairs and `tools/ggml/hexpatch` (`grep -rn llamacpp35500`).

### GenieX v0.14.0 = llama.cpp 223a76a1f (2027-01-02, Snapdragon X2 Plus, v81)

The runtime libraries (`tools/ggml/bundle`) moved from v0.13.0 to v0.14.0. The package tools (`internal/llamacpp`, the recipes' `qualcomm.ggml`) stay at b13041, so `GGMLFingerprint` and the packages did not change.

- **Bindings:** the headers from 56354d9 to 223a76a only add things (`ggml_gallocr_new_child`, `ggml_backend_sched_new_child` and their `can_reuse`, the `PTQ1_0` type, `set_compute_type`). `struct ggml_tensor`'s start and the signatures `internal/ggml` binds are the same. The bundle still has the same files (plus `libggml-htp.inf`, not needed), still signed by Microsoft, and no DLL imports libomp.
- **Checks:** `go test ./internal/ggml ./internal/llm/ggmldec` passes (the tiny tests on HTP0 too). Every ggml package of the catalog ran the same requests on v0.13.0 and v0.14.0 through a daemon: the same passes and failures. Chat answers are equivalent and translations identical; transcriptions identical; d1's probability of yes 0.9775 / 0.9772 (2B), 0.9011 / 0.9003 (Omni); depth 48–57 dB PSNR, SAM masks 40–46 dB; FLUX.2 25.2 dB and Ming 28.8 dB (the same picture to the eye); MOSS's waveform correlates 0.9934; the TTS audio is 52 / 60 frames long, and Whisper transcribes both the same. Anima Turbo and Aesthetic (the DiT on HTP0) and FLUX.3 klein (on QNN) made the same pictures byte for byte; Anima's steps 2.9 → 2.1 s (Turbo) and 3.8 → 3.4 s (Aesthetic). PLaMo 3 Translate 0.8B lost its state on both versions (logits not numbers at position 25): an older bug of our graph, fixed with this change (its section above, `plamoAttnScale`).
- **Decode** (tok/s, one request each, with drafts as the chat uses them):

  | Model | v0.13.0 | v0.14.0 |
  |---|---|---|
  | LFM3-1.7B | 57.3 | 69.3 |
  | LFM3-VL-2B | 60.7 | 77.8 |
  | LFM3-Audio-2B | 71.8 | 84.1 |
  | LFM3-Omni-2B | 55.4 | 66.0 |
  | FrogNano-4B | 34.7 | 41.0 |
  | Gemma 4 E2B | 33.0 | 41.6 |
  | Gemma 4 E4B | 28.6 | 37.8 |
  | PLaMo 3 Translate 2B | 35.3 | 42.4 |
  | PLaMo 3 Translate 8B | 12.4 | 16.1 |
  | gpt-oss-20b | 27.3 | 31.6 |
  | Qwen4-35B-A3B | 16.8 | 18.0 |

  The others are about the same: Whisper 10.9 → 11.4× real time, Cohere Transcribe 13.1 → 14.1× and 25.2 → 29.2×, MOSS 1.7 → 1.6 s a step, FLUX.2 3.3 → 3.6 s a step.
- **Calls of a few rows** (`TestLFM3RowCost` and the like; 1 row in ms, then 2 and 4 rows as multiples of it): LFM3 16.1 / 1.33 / 1.72 → 13.0 / 1.37 / 1.95, Gemma 4 E4B 31.6 / 1.44 / 1.94 → 26.0 / 1.47 / 2.31, Qwen4 55 / 1.42 / 1.89 → 48 / 1.63 / 2.07. A step got faster and calls of 2 to 4 rows cost about the same time as before, so v0.14.0 does not have #35500's fix: the `llamacpp35500` tag and the drafts' defaults stay.
