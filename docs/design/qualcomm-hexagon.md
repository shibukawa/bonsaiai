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
  - It holds GenieX v0.13.0's prebuilt host DLLs, not ones CI builds: ggml-base, ggml, and the ggml-cpu, ggml-hexagon and ggml-opencl that ggml.dll links. It also holds the DSP side (`libggml-htp-v73`…`v85.so` and the signed `libggml-htp.cat`, unchanged), and GenieX's (BSD-3-Clause) and llama.cpp's (MIT) licenses, which are also in `internal/ggml` for the archive's `licenses/`.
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
- **Quantization** (KL against the BF16 GGUF, 320 tokens decoded on HTP0): 0.8B Q8_0 0.004 (top-1 316/320), Q4_0 0.38; 2B Q8_0 0.004 (318/320), Q4_0 0.27. The 8B: Q8_0 0.027 on the CPU device, but ggml-hexagon does not take its `ffn_down` in Q8_0 (rows of 4 × the hidden size): the 9.07 GB file ran in 65 parts, the down projections on the CPU, 4.0 tok/s. Q4_0 1.15 (18.5 tok/s), the MLP's up and down in Q4_0 0.68, `ffn_up` alone 0.78, **`ffn_down` alone 0.12** (12.1 tok/s, 8.0 GB, whole on HTP0). The packages: 0.8B and 2B Q8_0, the 8B Q8_0 with `ffn_down` Q4_0, on the NAS (`converted/plamo-3-translate-*/ggml-hexagon/chat/v1`).
- **A/B against QNN** (2026-12-14, one bonsaiaid a backend, bonsaiai-chat, 2 rounds interleaved; a translation of 77 tokens, a text of about 1660 tokens read): 0.8B 105–109 against 88–89 tok/s (the machine 227–255 against 285–296 mJ a token), the text 0.3 against 2.6 s, the commit charge at its peak 2.0 against 3.2 GB (a cache of 8192 positions, the recipe's `qualcomm.ggml.context`, as AMD's and Apple's; 32768 held 1.2 GB more for the 2B); 2B 33.4–33.8 against 27.3–28.3 tok/s (756–788 against 653–686 mJ: Q8_0 reads more bytes than QNN's int8), 0.8 against 4.9 s, 4.8 against 8.4 GB; 8B 12.4–12.6 against 5.7–5.9 tok/s (1.66–1.72 against 2.6–3.2 J), 1.2 against 39 s (13–14 against about 300 mJ a token), 10.5 against 11.3 GB. Downloads 0.95, 3.07 and 8.00 GB against 1.83, 5.86 and 9.05.

### P3 wave 1: Gemma 4 E2B (2026-12-14, Snapdragon X2 Plus)

- **The graph:** `ggmldec.Gemma4` ports llama.cpp's `gemma4` graph (`src/models/gemma4.cpp`, its dense layers): 35 layers, the sliding ones (window 512) of heads of 256, the full ones of 512, one key and value head; q and k normed by head with weights, v without; NeoX rope (the full layers' proportional rotation as `rope_freqs`, base 1e6; the sliding ones' base 1e4); the scores unscaled; GeGLU; a scalar on each layer's output; the logits soft-capped at 30 (tanh).
- **Shared keys and values:** the last 20 layers read the cache of the last layer of their kind with its own (llama.cpp's `kv_source`) and write none (`shape.KVFrom`): a reading layer takes the writing layer's `set_rows` result of the same graph. Their key and value projections are not loaded. Past layer 14, a call computes only the rows whose logits it returns (llama.cpp's `prune_shared`): a prompt's last row.
- **Per-layer embeddings:** the table (262144 × 35 × 256, 2.3 GB in Q8_0) stays in the file: each call reads its tokens' rows on the host (`rowInputs`), projected and normed in the graph (`project_per_layer_inputs`).
- **GenieX on the same Q8_0 file:** prefill 13692 tok/s, decode 37.2. Ours: 5500–6600 tok/s (a prompt of 2048: compute 233 ms in two graphs of 1024, the host's rows of both tables 127 ms), decode 34.9–36.5; the whole graph on HTP0 (`splits = 1`), stepping 60 tokens against the CPU device KL 0.013 (top-1 60/60).
- **Quantization** (KL against the BF16 GGUF, 320 tokens decoded on HTP0): Q8_0 0.006 (317/320, 35 tok/s), the MLP's up and gate in Q4_0 0.10 (43), Q4_0 0.46 (55); QNN's int8 is 0.049 against its fp16 programs (32.9 tok/s). The package is Q8_0, the only one closer to BF16 than QNN.
- **A/B against QNN** (2026-12-14, one bonsaiaid a backend, bonsaiai-chat, 2 rounds interleaved): decode 35.3–35.8 against 33.3–33.4 tok/s, but the machine 675–740 against 615–638 mJ a token (the NPU rail 71 against 48: Q8_0 reads more than QNN's int8); a prompt of 2630 tokens 1.1–1.2 against 2.6 s (6–8 against 8.2 mJ a token); the commit charge at its peak 4.6 against 8.5 GB; downloads 4.99 against 6.08 GB. So Gemma 4 gains in quality, memory and prompts, little in decode, and spends a little more a generated token.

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

### Expert slots on the HTP: P0 (2026-12-21, Snapdragon X2 Plus)

The idea, from MobiInfer-Android (IPADS-SAI, a llama.cpp fork running Qwen4-35B-A3B on 16 GB phones; its license adds terms for commercial use, so the idea only, none of its code): the HTP holds a few slots a layer, not a layer's 256 experts, and the host writes the experts a token lacks into them. The session's 16 GiB would then hold every layer (no layers on the CPU), and 16 and 24 GB machines could run Qwen4 on ggml. P0 measures what that costs with Qwen4's shapes (hidden 2048, 256 experts of 512, top 8, 40 layers) and random Q2_K experts (1.03 MB each), the experts alone, no attention (`internal/ggml/slots_test.go`).

- **The round trip** (`TestExpertSlotsRoundTrip`, 50 tokens):
  - One graph of 40 layers, each choosing its experts on the HTP (as now): 9.1 ms a token, 227 µs a layer.
  - A graph a layer: the residual kept on the HTP in two states, the host reading the layer's top 8 and the probabilities and setting the next layer's slot ids and weights: 19.1 ms a token, 476 µs a layer. That is 250 µs more a layer, about 10 ms a token. Reading and setting take 2 µs; the rest is a graph's launch.
  - Each graph is allocated once on a scheduler of its own (two here, one for each direction of the states).
- **The HTP repacks a weight in place** at the first graph-optimize that uses it (`rt-repack` with `GGML_HEXAGON_VERBOSE=1`), once a tensor: later graphs over it do not repack it again.
  - Bytes written through `ggml_backend_tensor_set` after that are read as repacked ones. The written slot gave NaN, or the DSP's session ended (`dspqueue_read` 0xd), even with the expert's own bytes. Slots not written stayed right.
  - `GGML_HEXAGON_RT_REPACK=0` makes such writes right, but then `MUL_MAT_ID` of Q2_K runs on the CPU (the 40-layer graph had 201 splits, 40 ms a token), so it is no way out.
- **Writing repacked bytes works** (`TestExpertSlotsWrite`):
  - The repacked bytes can be read and written as they are through an I8 tensor placed over the slot (`ggml_get_data` and `ggml_backend_tensor_alloc` at the slot's address).
  - An expert's repacked bytes are the same at any slot of any bank (a bank of 256 and one of 64), so they don't depend on where the expert sits.
  - Repacked experts written after a computation give the full bank's output exactly (relative error 0): 8 slots at once, a slot beside ones never written, and a second graph over them.
  - A write of 1.03 MB takes 35–65 µs (about 16–30 GB/s; Windows' clock is coarse, so 8 writes were timed at a time). 2 misses a layer would cost 2.7–5 ms a token, before reading the expert from the file.
- **A trap seen along the way:** a graph with two banks of experts, allocated again on the same scheduler, ended the DSP's session at its next computation (`dspqueue_read` 0xd), with or without the I8 tensors. A graph with one bank did not. The slots' graphs are allocated once.
- **What this means:**
  - A token would cost about 10 ms of round trips plus the misses' writes and reads.
  - Against that, the 6–7 layers run on the CPU now, at about 4.5 ms against 1.2 ms on the HTP, so about 20–23 ms a token could be saved.
  - The repacked bytes are the bundle's own layout, so a package of repacked experts must be keyed by the GenieX pin (made on the HTP: fill a bank, compute once, read it through the I8 tensors).
- **How often a token's experts are in the slots** (`tools/moeusage/slots.py` over traces of Qwen4's real routing: QNN's package, its experts on the host, `BONSAIAI_DEV=moe.trace=FILE`; a Japanese and an English explanation, 299 generated tokens each, the first 20 not counted; Go code in the note under the table). The share of a token's expert runs that missed, and the misses a token over 40 layers:

  | slots a layer | on the HTP (Q2_K, 40 layers) | LRU | AMD's places' scores |
  |---|---|---|---|
  | 32 | 1.3 GB | 25.3–25.4 %, 81 a token | 30.5–31.4 % |
  | 48 | 2.0 GB | 17.6–17.9 %, 57 | 23.6–23.7 % |
  | 64 | 2.6 GB | 12.6–13.0 %, 40–42 | 17.5–17.9 % |
  | 96 | 4.0 GB | 7.1–7.2 %, 23 | 8.9–9.3 % |
  | 128 | 5.3 GB | 4.1–4.5 %, 13–15 | 4.7–5.1 % |
  | 192 | 7.9 GB | 2.8–3.0 %, 9–10 | 2.8–3.0 % |

  - Go code (299 tokens) misses a little more with LRU: 29.1 / 19.9 / 14.0 / 7.5 / 4.3 / 2.6 % at 32–192 slots (64: 45 a token).
  - The slot used longest ago is a better victim than AMD's scores (+1 a use, ×0.995 a token) at 32–96 slots. At 192 both are at the traces' first uses: 299 tokens are short.
  - AMD's Qwen4 export copies 19.4 % in 48 places (docs/design/llm-qwen.md), between the two. Its next layer's guess (top 8) took that to 14.9 %; on these numbers 64 slots with a guess would be near 9 %.
- **What a token would cost:**
  - At 128 slots (5.3 GB, room for every layer): about 14 misses, each a write of 35–65 µs and a read of 1 MB, from the page cache or the disk, beside the 10 ms of round trips.
  - At 64 slots (2.6 GB, a 16 GB machine's room): about 40 misses, 40 MB a token, about 0.8 GB/s at 20 tokens/s, so the reads must go in parallel and ahead.
- **Not measured yet:**
  - The traces of longer answers. The Go code's run was turned away once by QNN ("Could not allocate persistent weights buffer", after two runs one after another) and ran on its retry.
  - Reads from the file without the page cache (`FILE_FLAG_NO_BUFFERING`) at 16 GB.

### Expert slots in Qwen4's graph (2026-12-21, Snapdragon X2 Plus, 31.6 GB)

`ggmldec.OpenQwen4Slots` (`qwen4slots.go`, `TestQwen4Slots`): every layer on HTP0 with 128 or 160 slots a layer of the package's Q3_K experts, the rest of the model 2.5 GB. A 43-token Japanese prompt, then 128 tokens greedily; against the package with its experts held (`OpenQwen4`: layers 0–5 on the CPU, 3.3 GB, and 6–39 on HTP0, 13.4 GB), whose tokens the slots' model reads.

- **The repacked experts** (`BuildQwen4Slots`): each layer's 256 experts loaded onto HTP0, repacked by one graph, read out through I8 tensors (`ggml.Ctx.Over`). That makes a file of 16.1 GB in 1 min 17 s, with each expert's three tensors together (one read a miss).
  - Q3_K repacks to 1.57 MB an expert (the file's 1.35 MB). A slot is the tensor's allocation over its slots (`ggml.Lib.AllocSize`), not its stride.
  - A layer's bank needs a buffer of its own. A bank of every layer in one buffer (8 GB) became a multi-buffer, and `ggml_backend_tensor_alloc` asserted on the I8 tensors.
- **Two forms, both measured:**

  | form | tokens/s | a token | KL against held | top-1 |
  |---|---|---|---|---|
  | held (now) | 18.7–19.0 | 53 ms | – | – |
  | segments, 128 slots (exact) | 11.0–12.1 | 83–91 ms: compute 67–70, reads 12–13 | 0.060 | 29/32 |
  | one graph, 128 slots | 16.5–16.8 | 59–60 ms: compute 39–40, reads 11–12 | 0.200 | 113/128 |
  | one graph, 160 slots | 17.2–17.5 | 57–58 ms: compute 39–40, reads 8–9 | 0.108 | 114/128 |
  | one graph, 160 slots, reads beside the next token | 20.0–20.2 | 49.5–50 ms: compute 38–39 | 0.19–0.20 | 111–114/128 |

  - **Segments** (a token as 41 graphs: layer s-1's experts from the slots the host set, layer s's mixer and router; the residual streams, the experts' input and the injection kept on the HTP between them; the host reading each layer's top 8 and writing the misses before the next):
    - Exact: KL 0.06 is the held model's 6 CPU layers against the HTP's.
    - Every segment ran in one split, at 1.3–2.0 ms (the head 5.2 ms). Held, an HTP layer takes about 0.8 ms in one graph, so a graph's launch costs about 0.7 ms here, not P0's 250 µs (its graphs had 27 nodes, these 103–163). The 40 launches eat what the CPU's layers cost.
  - **One graph** a token:
    - Each layer's router probabilities are put in the layer's order (`GetRows` by `perm`: the slots' experts first, place j < slots being slot j). The experts not in a slot are masked to -inf, and the top 8 of the rest are slot ids for `MUL_MAT_ID`.
    - An expert of the true top 8 that is not in a slot is left out, the next one in a slot in its place. The true top 8 is an output, and after the call the host writes what it lacked over the slots run longest ago (`slotsAfter`).
    - Compute is 38–40 ms a token against the held model's 53 ms, all on the HTP. It is not exact, and the misses (3.4 % of runs at 160 slots, 4.5 % at 128) cost KL 0.1–0.2 (the exact segments: 0.06).
    - The prompt read exactly (as segments, `QWEN4_SLOTS_EXACT_PROMPT`) gave the same KL (0.196 against 0.192): the loss is the generated tokens' misses.
  - **Reads beside the next token** (`async`):
    - The file's reads run during the next call; their slots are masked until they are written, so a new expert comes a call later. The writes go between calls: `ggml_backend_tensor_set` on a slot during a graph's computation hung the process (no error, 10 minutes).
    - The 8–9 ms of reads leave the token's time: 20.2 tokens/s against held 19.0. But KL rose to 0.19 at 160 slots, against 0.11 when the reads wait.
- **What this means:**
  - On 32 GB the slots are not worth it: the exact form is slower than held, and the fast form costs quality.
  - The slots are for machines where the held package does not fit. Their HTP side is 2.5 GB plus 8.1 GB (128 slots) or 10.1 GB (160), against held's 16.7 GB.
  - On 24 GB (QNN now, 10.5–11.2 tokens/s), the choice would be between:
    - the exact segments, at QNN's speed, with Qwen4's Q3_K experts and fp weights in place of QNN's int8;
    - the one graph at 17–20 tokens/s, with KL 0.1–0.2 lost.
  - The next costs to cut:
    - A segment's launch (0.7 ms × 40). Segments of two layers cannot be made: each layer's choice must reach the host.
    - About 10 ms a token outside the graph (the inputs, 80 of them for the slots' order and mask, and the logits).
- **Not measured yet:**
  - A 24 GB or 16 GB machine (or this one with memory held by another process, as for gpt-oss-20b above). The repacked file's reads then come from the disk, not the page cache.
  - 64 slots.
  - The next layer's guess, which fits the segments: the reads could start during the layer before.
  - A longer generation.


### Why MobiInfer-Android is fast (2026-12-21, read from its repository; Snapdragon X2 Plus for our numbers)

MobiInfer-Android (IPADS-SAI) claims Qwen4-35B-A3B Q2_K at up to 76.7 tokens/s on a 16 GB Snapdragon 8 Elite Gen 5. Read from its README, `docs/` and `src/llama-moe-*` (ideas only: its licence asks for an agreement for commercial use). Their speed is several factors multiplied, and the largest is one we can switch on today.

- **The host spins for the DSP** (`GGML_HEXAGON_OPPOLL=1`, their app's default). Their measurement: decode 9.8 → 13.2 tokens/s. GenieX's `ggml-hexagon.dll` has the same switch (0 blocks, 1 spins; their `2`, spin for decode only, is not in it), and we never set it. Ours, the same binaries and output:

  | | OPPOLL=0 (now) | OPPOLL=1 |
  |---|---|---|
  | held, `TestQwen4Generate` (80 tokens) | 11.7–13.0 tokens/s (compute 78 ms a token) | 19.6–21.6 (50 ms) |
  | held, `TestQwen4Slots` (64 tokens) | 12.0 | 18.6 |
  | one graph, 160 slots, async | 11.0 | 20.1 |
  | segments, 128 slots | – | 11.0 (unchanged: a segment still 1.5 ms) |

  The section above measured held at 19 tokens/s without it; today the blocking wait cost 40 % on AC power, balanced plan. The blocking wait's cost depends on the machine's state; the spin does not. Its cost is a core spinning while the HTP computes (power not measured yet).
- **Fewer bytes a token.** Decode is bound by the HTP's bandwidth (their measure on v81: about 72 GB/s peak). Our package has Q8_0 dense weights (1.91 GB, read every token), a Q8_0 head (0.54 GB) and Q3_K experts (14.2 GB, 0.44 GB a token): about 2.9 GB a token, 41 ms at 70 GB/s, which is what we see. Their Q2_K tier has Q4_0 dense weights, a Q6_K head and imatrix Q2_K experts: about 1.8 GB, 25 ms. They pay for it in quality (wikitext-2 perplexity +17.8 % against F16). Their Q3_K tier (Q4_K_M dense, Q3_K experts, +2.4 %) is 52.6 tokens/s with drafts, not 76.7.
- **Drafts.** All the headline numbers are with DFlash2 (a block-parallel draft model of 284 MB, Q4_0, trained on the Q2_K model's own outputs, 70–80 % accepted). Without drafts their notes say about 30 % less. Our checks of 4 rows cost 1.7 steps (each row's experts its own, matrix products of up to 4 rows on HVX). Their `MUL_MAT_ID` kernels for a few rows are their own.
- **Their own DSP code.** Android runs an unsigned DSP library, so they ship a forked `htp/`:
  - fused ops: `SWIGLU+MUL_MAT_ID`, the router's `SOFT_MAX+TOP_K+GET_ROWS+norm` as one op, `HC_POST+RMS_NORM`, `CONCAT+SSM_CONV`, RoPE with the cache write;
  - "0-spill" HVX dot kernels;
  - a Q3_K layout without the repack's 16 % growth.

  Windows needs signed DSP libraries, so none of this is ours to use.
- **Misses are exact, and cheap where they happen.** A layer's expert ids go to a CPU custom op (`ggml_map_custom`, `llama_moe_slot_runtime::process`). It loads the misses into the window's slots and returns slot ids: a split a layer, as our segments.
  - What makes about 41 splits a token affordable for them:
    - the spin;
    - a host-side cache of prepared graphs per split. Their note: the stock backend kept one, so alternating graphs repaid repack, fusion tagging and parameter solving each time.
  - LES computes the experts already in slots first and loads the rest meanwhile ("phase A/B"). A guess of the next layers starts reads early.
  - The window `W` is 192 of 256 experts at Q2_K on 16 GB, so misses are few. With `W` = 256 (24 GB) the CPU splits go and the token is one graph.
- **Their 16 GB fits for these reasons:**
  - the experts at Q2_K are 10.8 GB, not our Q3_K's 14.2;
  - reads with `O_DIRECT` into the window;
  - the n-gram table mapped.
- **What carries over to us (Windows, the signed bundle):**
  1. `GGML_HEXAGON_OPPOLL=1` for decode: +55–65 % on held and on the one-graph slots, at no change to the output. Its power cost should be measured (the NPU and machine rails, as in M2d) before it becomes the default.
  2. A Q4_0-dense package: about 1.6× fewer bytes a token, for a measured loss of quality.
  3. The per-split graph cache: it is host code, but only in a `ggml-hexagon.dll` built by us, matched to GenieX's DSP library. It may be what our segments' 1.5 ms is. Not verified.
  4. LES's order (hits first, misses read meanwhile) and the next layer's guess, for the exact segments.
  5. Drafts that pay on MoE need cheaper checks of a few rows. Without our own kernels that means fewer experts in a check; not available to us yet.
- **The spin's power** (`TestQwen4Power`: 200 greedy tokens of Go after a short prompt, held, the Energy Meter rails over the tokens alone; OPPOLL 0, 1, 0, 1 in turn, AC power, balanced plan):

  | | tokens/s | NPU | CPU cluster 1 | SoC | system |
  |---|---|---|---|---|---|
  | OPPOLL=0 | 11.7–12.0 | 88–91 mJ a token (1.05 W) | 83–84 (1.0 W) | 295–302 (3.5 W) | 1039–1040 (12.2–12.5 W) |
  | OPPOLL=1 | 19.1–19.6 | 84–85 (1.6 W) | 382–401 (7.3–7.9 W) | 568–585 (10.9–11.5 W) | 1247–1298 (23.9–25.4 W) |

  The spin is 1.6× faster for 20–25 % more energy a token on the machine (twice the power). The NPU's energy a token does not change.
- **The host DLL can be rebuilt** (upstream's `docs/backend/snapdragon/windows.md`):
  - It needs MSVC's arm64 libraries, clang and the Hexagon SDK Community Edition 6.6, for `build_idl(htp_iface.idl)`'s FastRPC stub and the SDK's headers. The SDK is not installed here.
  - Only the DSP `.so` files need the signed catalog.
  - GenieX's `ggml-hexagon.dll` reads the same environment variables as llama.cpp 56354d9's `ggml-hexagon.cpp`, save `GGML_HEXAGON_LIBHTP_DIR` (theirs) and `GGML_HEXAGON_MAX_SESSIONS` (upstream's). Its host side looks close to upstream at that commit.
  - Upstream's backend keeps one prepared graph (`cached_uid`). Our 41 segments, each its own graph, miss it every call, which fits the hypothesis above.
  - Upstream's `GGML_HEXAGON_OPPOLL` above 1 is a budget in ms: spin that long, then block. Our test of 2 was such a budget, not MobiInfer's auto.
- **What else was tried without a DLL of our own** (2026-12-21, held, `TestQwen4Power` and `TestQwen4Compare`, nothing else running):
  - **Why blocking is slow:** a busy thread of our own beside the blocking wait gives the spin's 19.6 tokens/s. A thread busy a third of the time gives 13.8. The cause is the machine's clocks when the CPU idles (the NPU's energy a token is the same, its time longer), not the wait itself. These did not help:
    - a 1 ms timer (`timeBeginPeriod`): 11.6;
    - batches of 8192 or 512 ops (`OPBATCH`): 11.9 and 11.3.
  - Windows' Best performance mode: 13.5–14.2 tokens/s blocking against 12.1, and 7–10 % less energy a token. The X2 Plus has no efficiency cores to put a spinning thread on.
  - Upstream's spin budget (`OPPOLL` > 1 ms): 5 ms 12.3 tokens/s (12.5 W), 15 ms 17.0 (20.4 W), 30 ms 19.3 (24.6 W). Speed and power move together.
  - **Where a token's time goes** (`GGML_HEXAGON_PROFILE=1`, spinning): the HTP's part is one batch of 1867 ops, 29.5 ms:
    - dense Q8_0 matrices 16.4 ms;
    - the experts' `MUL_MAT_ID` 6.4;
    - the Gated DeltaNet 1.1.

    The rest of the 52 ms is the CPU: its 6 layers (4.5 ms each) and the 540 MB head. The head runs on the CPU whenever the first layers do (`m.head = 0`). Moving it to HTP0 made the Q4_0-dense file outgrow the mapping (`Qwen4HTPBytes` counts it), so it stays.
  - **The dense matrices in Q4_0** (`TestQwen4WriteDense`: the package's Q8_0 attention, Gated DeltaNet, shared-expert matrices into Q4_0 by unsloth's importance matrix, the head and the hyper-connections' matrices kept; 28.0 GB; `mixGGUF` now takes a type per tensor):
    - layers 0–3 on the CPU, not 0–5;
    - the HTP's part 25.9 ms;
    - against the package, KL 0.166, top-1 119/129;
    - interleaved, 2 rounds: spinning 18.6–19.2 tokens/s against 18.5–18.6, the machine 1191–1193 mJ a token against 1301–1332; blocking 13.3–14.1 against 11.2–11.8, 955–956 mJ against 1053–1080.
    - The head in Q6_K is slower: the CPU runs it, and Q6_K is slow there.
  - **Experts of 16 layers in Q2_K** (layers 10–25, from unsloth's Q8_0; the rest Q3_K, dense Q4_0, head Q6_K; 26.7 GB): only layer 0 on the CPU, but 16.6 tokens/s against 18.6, KL 0.387, top-1 102/129.
    - Q2_K's `MUL_MAT_ID` costs what Q3_K's does on the HTP (0.10 ms each).
    - The Q6_K head on the CPU ate the gain.
  - **So:** without our own DSP code or DLL, held Qwen4 gets about 19 tokens/s spinning, about 14 blocking with Q4_0 dense. The HTP's own part (26–30 ms a token) is the floor while one session holds at most about 13.5 GB.
- **Our own build of llama.cpp 56354d9** (2026-12-23):
  - Tools: the Hexagon SDK 6.7.0.1 (Hexagon Tools 21.0.04), LLVM 23.1.7 arm64, Visual Studio 18's MSVC 14.52 and ninja.
  - `docs/backend/snapdragon/CMakeUserPresets.json` copied to the root, `arm64-windows-snapdragon-release`, OpenCL off. The script is outside the tree (~/build/scripts).
  - The DSP skels are ExternalProjects (`--target htp-v81`). Without `GGML_HEXAGON_HTP_CERT` they are built unsigned, and no catalog is made.
  - Our `ggml-hexagon.dll` alone in GenieX's set, with GenieX's signed skels: Qwen4's output the same token for token, 19.7 tokens/s against 20.8 (spinning). So host-side changes can be tried without any signing.
  - Our whole set (`ggml-base`, `ggml`, `ggml-cpu` too) is slower: 15.8 tokens/s, and its output differs from the first answer's middle on. Its `ggml-cpu` runs the CPU's layers otherwise than GenieX's; keep GenieX's.
  - Our v81 skel has GenieX's size (1,962,120 bytes) but differs in 7,691 bytes. GenieX's catalog does not cover it, so it needs a catalog signed by us: test-signing on this machine. Shipping it to users would need Microsoft's attestation signing.
- **Our own skels run** (2026-12-23):
  - Our catalog of the 5 skels (`inf2cat /os:10_25H2_ARM64`), signed with a self-signed code-signing certificate (`CN=BonsaiAI.HTP.test`, in LocalMachine Root and TrustedPublisher, test-signing on).
  - With our skels and our `ggml-hexagon.dll`, Qwen4's output is the same token for token (18.9 tokens/s).
  - Before the certificate was trusted, opening the session failed with 0x80000406.
- **Two sessions for more mapping** (`TestHTPSessionsIOVA`, `GGML_HEXAGON_DEVICES=2`, 1 GiB weight buffers, each read by a graph):
  - HTP0 maps up to 14 GiB (20 failed).
  - HTP1 is domain 7. With 14 GiB on HTP0 its first GiB mapped, but its graph never returned; it was stopped after 10 minutes. With 8 GiB on HTP0, HTP1's mapping failed.
  - So a second session gives no more room as it is, and its queue hangs, as the earlier `dspqueue_write` 0xe did. That is DSP-side debugging, now possible with our own skels.
- **HTP1 in one process cannot add room** (2026-12-23):
  - A second session in the process is `FASTRPC_RESERVE_NEW_SESSION` on the same CDSP (session 1, effective domain 7). Alone, it opens and maps, but its first `dspqueue_write` fails with 0xe (AEE_EBADPARM) in the driver's `libcdsprpc`, not in our code.
  - Its mapping also shares the process's limit: with 8 GiB on HTP0, HTP1's failed.
- **Mapping is checked per process, but the DSP's room is shared:**
  - Two processes can each *map* 13 GiB at once, with GenieX's bundle too, while one process alone maps 15 GiB and fails at 16.
  - But past about 17 GiB mapped in all, every session crawls, even when the other process is idle.
  - Measured with a part of Qwen4 (`qwen4Part`, `TestQwen4Split`, removed with the idea): layers 20–39 and the head (8.5 GB) run 23 ms a token alone.
  - Beside an idle `TestHTPSessionsIOVA` peer they ran:

    | Idle peer | Back half's speed |
    | --- | --- |
    | 2, 6 or 8 GiB | 23 ms a token (slow only while the peer maps, reads or unmaps) |
    | 9 or 10 GiB | 0.6–3.4 s a token throughout |
    | the real front half, layers 0–19 (7.9 GB) | 3 s a token; the front itself 18 ms alone, 3.9 s after |
  - Host RAM is not the cause: 6 GiB of ordinary memory held beside the 8 GiB peer (2 GB free) left the 23 ms alone.
  - The whole model split at layer 20 gave the right answer at 0.05 tokens/s. Even layers 0–3 (1.6 GB) in a second process, beside this package's usual process, gave 0.1 tokens/s.
  - So a second process adds no usable room. The idea is dropped.
- **The handoff between processes** (`TestHTPPingPong`, removed with the idea: two processes taking turns on a graph of 100 adds, over local TCP):
  - With GenieX's skels: 27.8 ms a pair against 0.30 ms for one process computing both, about 14 ms a turn.
  - The cause is the skel: after a batch it polls its queue for 10 ms (100 × 100 µs, `DSPQUEUE_POLL_COUNT`) before releasing VTCM and HMX. The other session's request does not cut that short, as both sessions drop their priority by the same 10 after acquiring.
  - Our skel with 2 polls (200 µs): 1.70 ms a pair (0.85 a turn), one process 0.37 ms.
  - So a two-process split would also need our skel, which runs only on test-signed machines.
- With one process the shorter poll window costs nothing: 18.4 and 18.2 tokens/s with our skel against 18.4 and 17.7 with GenieX's, at the same power (`TestQwen4Power`, spinning).
- **Upstream master (962e7fd, 2026-12-24) against 56354d9** (master's `ggml-hexagon.dll` and skels, GenieX's other DLLs, test-signed):
  - Qwen4 decode: 19.7, 20.7 and 20.6 tokens/s against 18.5, 18.6 and 18.5, and about 5 % less energy a token (`TestQwen4Power`, 128 tokens, alternating runs). The greedy answers differ from the fourth sentence on.
  - An idle process holding a large mapping no longer slows the others:
    - `llama-server` holding gpt-oss-20b (11.3 GiB) idle, beside `llama-bench` of the same model: 34.5 tokens/s (35.2 alone).
    - The back half of Qwen4 beside an idle 10 GiB `TestHTPSessionsIOVA` peer: 21 ms a token, slow only while the peer mapped and read.
  - Two processes both decoding with more than about 17 GiB in all are still slow: two `llama-bench` runs of gpt-oss-20b took about 20 minutes, one at 23.8 +- 19.5 tokens/s.
- **The skel's 10 ms poll window costs only when one process waits for the other's result:**
  - Two `llama-bench` decodes of LFM3-1.7B at once get half each (40.2 tokens/s against 80.5 alone), with 100 or 10 polls: the DSP's time is shared, none lost.
  - Turns taken one after the other (`TestHTPPingPong`) on master: 27 ms a pair with 100 polls, 4.4 ms with 10 (1 ms), 1.7 ms with 2.
  - One process: no change with 10 polls (LFM3-1.7B 71.3 against 71.0 tokens/s, Qwen4 21.1 and 21.0 against 20.2 and 21.8); 2 polls is sometimes 1-2 % slower on LFM3, the VTCM released and acquired again between tokens.
  - The skel drops its context's priority by 10 after acquiring, so that another session's request gets a release callback. Holding at 255, or that and the thread's priority set back before release: 37-44 of 200 turns fast, the median still 10 ms.
- **For upstream:** nothing to report now. The poll window matters only to a split across processes, which the shared mapping rules out. The idle-holder slowdown is fixed in master. Two large models decoding at once is likely a limit of the driver or the SMMU. A GenieX bundle on a newer llama.cpp brings the 10 % and the idle-holder fix.
- **MoE expert matmuls on the DSP** (2026-12-24, master's skel built by us, `GGML_HEXAGON_PROFILE=1`, Qwen4 decode, 26.1 ms of HTP ops a token):
  - The largest ops: the attention and shared projections (`MUL_MAT_NX`, 5.3 ms, 128 GB/s), the experts' down projection (`MUL_MAT_ID`, q3_K 512:2048 × 8 experts, 3.3 ms, 37 GB/s), their gate and up (`MUL_MAT_ID_NX`, 3.1 ms, 78 GB/s), the hc mixers (q8_0 8192:260, 2.0 ms, 76 GB/s).
  - The down projection is slow because each expert gets its own input row (8 rows), so it takes `hvx_mm_id_tiled`, which loads one tile ahead and waits for the DMA queue to empty after each tile.
  - Our change: when each expert has at most 32 rows, walk all (expert, tile) pairs as one sequence, keep the reads several tiles ahead, and write the results without waiting. The host asks for 16 tiles ahead when an expert gets at most 4 rows (`htp-kparams.cpp`).
  - Down projection 96 → 46 µs a call (79 GB/s); with no DMA at all it takes 35 µs, so it is now mostly the q3_K decode.
  - HTP ops 26.1 → 24.2 ms a token; Qwen4 21.3, 21.6, 20.8 tokens/s against 20.8, 19.3, 20.1 for master (alternating), less energy in each pair. The greedy answer is the same as master's.
  - `test-backend-ops -o MUL_MAT_ID -b HTP0`: 1467 of 1609 pass, the same 142 failing as with master's skel (q8_0 error 0.0025 > 0.0005, bf16 NaN with a wide range).
  - Upstream has the same problem for dense rows in issue #35500 (2–4 row matmuls lost their prefetch); the MoE case goes there as a follow-up.
