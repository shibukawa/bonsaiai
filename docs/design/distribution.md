# Model distribution and the cache

[日本語](distribution.ja.md)

How BonsaiAI finds, downloads, converts, shares and removes models. This file is the design summary and the decisions. Details live in:

- [../cache-sharing.md](../cache-sharing.md): the user guide and reference (variables, URLs, commands, layouts, per-NPU sharing, internals)
- [../cache-sharing-design.md](../cache-sharing-design.md): the design record (Japanese)
- [../model-table.md](../model-table.md): the models.yaml design; [../../models.yaml](../../models.yaml)'s header documents every field
- [self-contained-exports.md](self-contained-exports.md): the design (partly built) for runs that read `models.yaml` and the export only, never the recipes
- [../prebuilt.md](../prebuilt.md): the design for uploading converted models from a source to Hugging Face (`bonsaiai/<model>`) and reading them back (not built)

## models.yaml

### Files and overrides

- The built-in [models.yaml](../../models.yaml) is embedded in BonsaiAI. Files read over it, in order: the machine's (`/etc/bonsaiai/models.yaml`; macOS `/Library/Application Support/bonsaiai/models.yaml`; Windows `%ProgramData%\bonsaiai\models.yaml`), the user's (`~/.config/bonsaiai/models.yaml`; Windows `%LOCALAPPDATA%\bonsaiai\models.yaml`), `BONSAIAI_MODELS` (comma separated), `--models FILE` (`-models` outside bonsaiai-chat). Loaded by `chat.LoadModels` (`internal/chat/table.go`).
- A later file changes only the fields it writes. A vendor table (`device`, `memory`, `bytes`) changes only the vendors it names. `variants` it names are replaced. `remove: true` drops a model or a use's column. A model override with no `from` or `extends` for an unknown name is skipped with a warning.
- `extends: OTHER` copies another model's fields except `tag` and `sha256` (the files may be of another repository). So an `extends` model must pin its own `sha256`, or it has no recipe key and is never shared (MOSS-SoundEffect-v2.0-lut8 had this).

### Selection

| Way of naming | Picks |
|---|---|
| `-m NAME` | that model |
| `FAMILY:TAG` (`plamo3translate:2b`) | that tag |
| `FAMILY` | the tag of the largest `machine` up to this machine's memory; a memory tag (`image:8g`, `8G`, `8 GB`, or `12g`, not a column) picks as a machine of that memory |
| a use (`chat`, `image`, `depth`, …; `categories:` in models.yaml) | the `picks` column for this machine's memory (`machine: 8/16/24`); a use's steps must match its family's |
| `aliases:` | NAME runs OTHER wherever NAME is picked |
| a Hugging Face repository | that repository (its license is unknown to the policy) |

- `BONSAIAI_MEMORY` treats the machine as that many GB; `bonsaiai memory MODEL GB` stores a per-model choice in `~/.config/bonsaiai/run.json`.
- `not_on: [M1, …]`: a family or a use skips the model on that chip and picks the next; the name still runs it.
- `tier`, `prefill`, `format`, `context`, `paged`: how bonsaiai-chat runs a chat model when the flags do not say (see [llm-engine.md](llm-engine.md)). `format` chooses a conversion; how it is quantized is the recipe's. `variants: {16: {...}}` changes them and `memory` on bigger machines.
- `bonsaiai-chat models list` and `bonsaiai-image models list [image|depth]` print one table (`chat.ListHave`) with this NPU's DOWNLOAD, MEMORY and RUNS FROM.

### Values measured per NPU

- `bytes` (the files preparation downloads, GB = 10⁹), `memory` (the peak of a whole run, NPU and process together), `machine` (least memory the family recommends it for). How to measure: [new-model-checklist.md](new-model-checklist.md).
- `memory` and `bytes` take one number or a vendor table (`memory: {amd: 3.5, apple: 4.1}`); a vendor left out takes the largest value. Apple's chips may be named too (`{amd: 2.2, apple: 3.1, M1: 1.7}`).
- `device: {amd: cpu}`: where a model runs per vendor (`amd`, `apple`, `intel`; `npu` by default). Order: `--device`, `BONSAIAI_DEVICE`, models.yaml (`chat.ChooseDevice`, which returns why). Reason: AMD's NPU loses on small models (YuNet 320×256 on Ryzen AI: CPU 3.96 ms / 10 mJ, NPU 30.5 ms / 137 mJ), but Apple's and Intel's run whole graphs, so one vendor's result is not carried to another. A model with no NPU form for this vendor falls back to the CPU and says so; only an explicit `--device npu` is an error.
- `sha256: {FILE: …}` pins files. A file pinned by another model with the same SHA-256 and already downloaded is hard-linked, not downloaded (Qwen3-1.7B as MOSS-SoundEffect's text encoder).

### Licenses and the model policy

- Every model has `license: {id, url, class, terms, accept}` (`TestBuiltinLicenses`). `class`: `open`, `conditional` (a revenue cap, a registration), `non-commercial` (the weights, even when outputs may be sold). Sources of each license: [../model-provenance.md](../model-provenance.md).
- `content: [nsfw]` only on models that make NSFW pictures unasked (Anima), not on models that can only if asked.
- Policy (`chat.Policy`, `internal/chat/policy.go`): `BONSAIAI_MODEL_ALLOWLIST` (also from `.env`) and `policy: [...]` in a user's file (not in the built-in one). Items: `+license:X`, `-license:X` (X = id or class), `+nsfw`.
  - `-` wins over `+`. Any `+license` turns the licenses into an allow-list: an unmatched or unknown license is refused.
  - `nsfw` models are refused without `+nsfw`. `+nsfw` only allows them; it changes no generation behaviour.
  - A use skips refused models; if none is left for this machine, it adds the allowed model of the same kind and features with the most open class. Refused models and why follow the pick's reason.
  - A model named directly (`-m`, a tag, a repository, an API request) is never swapped: `*chat.PolicyError` with the reason. A repository's license is unknown: `-license` lets it pass, `+license` refuses it.
  - Lists show refused models and why at the end; a column with everything refused shows `-`.
  - The `image` use picks FLUX.2 klein 4B from 8 GB. Anima is not picked by the use even with `+nsfw`; named, it runs with `+nsfw`.
  - Examples (`TestPolicyPicks`): `-license:conditional` → chat 8 GB Qwen3-1.7B (LFM3 has a revenue cap), chat 16 GB gemma-4-E2B-it; `-license:lfm-open-1.0` → speech is an error (no alternative); `+license:open` → translate is an error (PLaMo 3 Translate is conditional).
- License confirmation (`chat.AcceptLicense`): a model with `accept: true` (CircleStone Labs' Anima, for example) asks once on a terminal at first use by name and stores the answer in `~/.config/bonsaiai/licenses.json`. Without a terminal it stops and asks for `--accept-license` or `BONSAIAI_ACCEPT_LICENSE=ID` (this run only). The answer is local and never shared; each machine answers.

## The cache root

- `cache.Root`: `bonsaiai` under the OS's non-roaming cache folder (macOS `~/Library/Caches/bonsaiai`, Linux `$XDG_CACHE_HOME/bonsaiai`, Windows `%LOCALAPPDATA%\bonsaiai`). `BONSAIAI_CACHE` moves it; code uses `modelstore.Options.Root` or `cache.SetRoot`. BonsaiAI writes nowhere else. User settings (`models.yaml`, `licenses.json`, `run.json`) are in the config folder, not the cache.
- `go test` without `BONSAIAI_CACHE` uses a per-process temporary root; chat tests use one root per test (`cacheHere`).
- Layout (full table in [../cache-sharing.md](../cache-sharing.md)): `original/OWNER/NAME/` with `bonsaiai-lock.json` (same as a source), `models/NAME/` (converted programs, Core AI exports `NAME.coreai`, tables), `entries/amd-xdna2/NAME.amd-npu2*` (AMD exports), `KEY.mlmodelc` / `.blob` / `.json` at the top (machine-bound compile results), `work/` (`.part`, queue, packing; on the same file system for rename and reflink), `tools/` (bundled IRON tools), `iron/` (IRON JIT cache, passed as `NPU_CACHE_HOME`), `locks/`, `prompts/`, `history/`.
- `~/models` is a read-only legacy layer for AMD exports (`cache.ExportRoots`); nothing is written there.
- Completion marks are relative paths (`cache.WriteDone`, `ReadDone`), so a copied root still works.
- Locks (`cache.Lock`, flock / `LockFileEx` in `locks/`): per download file, per chat conversion program, per IRON export. The waiter finds what the other process made.

## Sources

### Order of layers

```
0. this machine's cache (cache.Root)      always written, used in place
1. BONSAIAI_MODEL_SOURCE, _1, _2, ...         in number order; a source in error is skipped
2. models bundled with the app            read only, used in place
3. the converted models on Hugging Face   models.yaml's hub (repository and commit by target); BONSAIAI_MODEL_HUB=false skips it
4. Hugging Face                           BONSAIAI_MODEL_HUGGING_FACE=false never contacts it (3 neither)
   none has it -> made on this machine
```

- A source is a URL: `file:///path` (mounted folder), `http(s)://[USER:PASS@]host/path` (WebDAV; read only it needs only GET and HEAD, so any HTTP server), `s3://BUCKET/PREFIX?endpoint=…`. Parameters (`writeback`, `tls_sha256`, `insecure`, `region`, `profile`, `path_style`, `no_sign`): [../cache-sharing.md](../cache-sharing.md). Parsed in `internal/store/source.go`.
- `?writeback=true` puts there both what this machine makes and what it read from a later layer (gated models too). A source found further back is copied into the nearer writable ones, so a NAS in front of S3 works as two levels.
- `.env` and `.env.local` are read from the current directory, the user's config folder, then the machine's (`internal/envfile`, imported blank by `internal/console` and `internal/cache` so they load first). Only `BONSAIAI_`, `HF_`, `AWS_` names, only when not already set. Not read under `go test`. URL passwords are hidden in output.
- Bundled models (`store.SetBundles`, `store.Dir.InPlace`: hard link, else symlink; the lock is trusted): the installer places them in `configdir`'s resource folders (`share/bonsaiai/models`), an app sets `modelstore.Options.Bundle`. No environment variable.
- Every command uses the same lookup, also public as `modelstore` ([api.md](api.md)). Commands have no `--dir`; the root is `BONSAIAI_CACHE`.

### Layout in a source

```
original/OWNER/NAME/FILE              as on Hugging Face
original/OWNER/NAME/bonsaiai-lock.json  commit, and each file's sha256 and size
converted/MODEL/TARGET/EXPORT/VERSION/   a conversion; entry.json written last
```

- A file the lock does not name is not read. A repository copied by hand without a lock (a gated checkpoint on a NAS) is not found, and the fetch goes on to Hugging Face.
- The commit is decided once per repository: the models.yaml pin (`from: hf:OWNER/NAME@REV`), else the first source's lock, else the local lock, else Hugging Face's `main`. Every file comes from that commit whichever layer serves it. Only `bonsaiai-dev sources update` moves a lock (re-downloads changed files only). When a source's lock moves, the local one follows and files with the same sha256 stay (`store.Record`).
- Fast path: when the local lock names the file, its size matches and the commit is the decided one, no network and no source is asked.
- Every original file, from any layer, lands in local `original/OWNER/NAME/FILE` (`chat.RepoDir`); `chat.Fetch(ctx, repo, name, log)` and `chat.FetchWeights` return the path. Parts shared by models (Chroma1's T5-XXL and VAE were, before it was removed) are in each repository's folder, hard-linked by sha256.
- `TARGET`: `amd-xdna2`, `coreai`, `coreai-ARCH` (prebuilt), `qnn-ARCH` (a chat model compiled for a Hexagon HTP, one package), `any` (tables, GPTQ codes). `VERSION`: `vN` when models.yaml has `targets.<target>.version: N` (matched if the recipe without the tools hash is the same), `vN-<8 hex>` with `develop: true`, `v0-<8 hex>` with no version.
- A published version (`vN`) no layer has is taken from `v0-HASH` of the same key (the same bytes, made before the version was written) and written back as `vN` (`chat.fetchFrom`).
- A folder is either whole or not: a conversion is whole when its `entry.json` exists; a repository holds only what its lock names. Readers never see half-written data.

### Keys (computed before any download)

| Kind | Key |
|---|---|
| AMD chat export (`chat.ExportRecipe`, `chat.SharedExport`) | model, checkpoint commit, models.yaml sha256, recipe's arguments (model-recipes.yaml), hash of the bundled IRON tools it reads |
| AMD first-run exports (detect, pose, segment, FLUX.2 klein; `chat.PinnedRecipe`) | models.yaml sha256 of every input, tool name and hash, a Go-side version (`detect.ExportVersion`, …, `AMDExportVersion`) raised by hand when the arguments change. No pins → no key → not shared |
| AMD export made by hand (`iron-import`, `chat.AMDNamed`) | its name (`NAME.amd-npu2`, `NAME-1024.amd-npu2`, `NAME-SIZE.amd-npu2`, `NAME.amd-npu2-q4`) |
| Core AI export (`coreAIRecipe`, `kind: coreai`) | model, repository, sha256 (else the files' commit), repositories read with it, export name (holds version and format), `ailower.FormatVersion` |
| tables (`kind: tables`, `chat.Tables`) | model part, architecture, table name, `tablesVersion` |
| GPTQ codes (`kind: codes`, `converted/MODEL/any/codes-HASH`) | model part and the index.json hash |
| Core AI prebuilt (`coreai.ProgramsDigest`) | each `.aimodel`'s path and `main.hash` sha256, architecture, export name |
| Qualcomm package (`chat.qnnPlace`, `kind: qnn-prebuilt`) | model, repository as models.yaml names it (with its pinned revision), sha256 pins, repositories read with it, the run's settings (format, context, paged, shortest chunk, drafts, MTP, prefill, tier, codes, format-for), HTP architecture, `qnnPrebuiltVersion` (2: compiled offline), `qnnlower.FormatVersion`, optimization level (`qnnbackend.OptLevel`: 3 by default, `BONSAIAI_DEV=qnn.opt`), the architecture's `qualcomm.prebuild` (QAIRT's version, VTCM, SoC), the recipe's fingerprint (`QualcommFingerprint`: `qualcomm.convert`, the calibration and `qualcomm.prebuild`). Not the files' commit (asked of no lock or Hugging Face: the package runs offline) and not the driver (contexts are validated as they are read); the version (`models.NAME.qualcomm.version` of model-recipes.yaml) is raised when what a package holds changes (`TestQualcommVersions` fails on a change under the same version) |

- A model with neither sha256 nor commit known is not shared. Raise a version by hand when what is made changes (`ailower.FormatVersion` 2 changed every Core AI key; all exports had to be remade).
- GPTQ codes are needed only to convert, so they go to the sources too (`chat.putCodes`, `fetchCodes`); without them nobody can remake an export after a key change.

### What goes through the sources

- Originals (checkpoints), with sha256 checked; a mismatch skips that layer.
- AMD exports: chat models, first-run image exports, exports made by hand (fetched by name into `entries/amd-xdna2`, then used locally; a hand-made one without `entry.json` is described and written back on first use, `chat.ShareMadeByHand`). Not fetched on a machine without AMD's NPU.
- Core AI exports (`llm.FetchExport`, `llm.ShareExport`): one `.aimodel` set for every Mac (chip compilation stays in each Mac's Core AI cache). The check runs before the checkpoint download, so a hit downloads no checkpoint. Split-attention models are written back only after all attention programs are added (`shareMade`). depth and MoGe-2 share per size subfolder.
- Tables and GPTQ codes. With exports and tables in a source, a machine that only runs a model downloads no checkpoint (only config, tokenizer, index).
- Not shared: Core ML programs, OpenVINO / Level Zero programs, the IRON JIT cache, compile results bound to a machine, license answers, prompts, history.

### Writing back

- Order: data first, `entry.json` (or the lock entry) last. File writes go to `.put-…` then MOVE (S3 shows an object only when complete).
- Tee: a Hugging Face download is streamed to folder and WebDAV sources as it comes, committed only if size and sha256 match. A source 64 MiB behind (`store.TeeBuffer`), S3, or a resumed `.part` drops out and is queued after.
- Non-packed conversions are put while being made (`store.StartEarly`: files idle 3 s, `EarlySettle`); `PutEntry` puts the rest. Packed ones (AMD, Core AI) are put once whole.
- The queue (`store.PutLater`, `work/queue/`, 4 streams) finishes before exit, resumes at the next start, logs failures to `work/queue.log`, and never fails the command.
- A folder being written carries `.writing-ID` (JSON: machine, process, start, last write), rewritten every 5 minutes, removed at the end (`store.MarkWriting`). Every writing path sets it (tee and early puts too).
- Packing (`store.Packs`, `files.tar.zst` beside `entry.json`): AMD and Core AI exports go as one tar+zstd file. The gain is fewer requests (one PUT+MOVE on WebDAV), size 1–5% for Core AI (LFM3-1.7B 2.62 → 2.59 GB), 16% over 13 AMD chat exports (65.7 → 55.2 GB). Download resumes, sha256 of the pack, then each file checked against `entry.json`; only the unpacked export is kept. Loose exports from older BonsaiAI are still read (the NAS's were packed on 2026-11-21 and the command that did it, `bonsaiai-dev cache repack`, was removed: every put packs).
- A pack is one zstd frame per file (2026-12-10, `store.packTo`): a file's tar record (header, bytes, padding) is a frame of its own, and `entry.json` says where it is (`packed: {offset, size}` on each file). Frames one after another are one zstd stream, so an older BonsaiAI reads the pack whole as before. The size does not change (Anima-Turbo, 213 files, 3.07 GB: 2,898.97 MB against 2,898.77 MB as one frame). The files wanted are then fetched alone by a range (Downloads, below). Not in the digest. A version copied inside a source (the same digest) keeps the places of the version it was copied from.

### Transports

- WebDAV (`internal/store/webdav.go`) uses the standard library only; plain HTTP is the same client without writes. S3 (`store.S3`) uses tinygodriver's `storage/s3`, no AWS SDK or CLI; static keys only (SSO via `aws configure export-credentials --format env`); checked on RustFS 1.0.5 and Cloudflare R2. Details: [../cache-sharing.md](../cache-sharing.md).
- Pitfalls that still apply:
  - A NAS's self-signed certificate (no host name) fails Go's check and the source is skipped: use `tls_sha256=`.
  - Every response body must be read and closed, or Go opens a new connection per request; with mDNS (`.local`) each lookup cost 5.01 s. `cachedDialer` resolves a host once. After the fix, 1.5 GB in 95 files plus 0.51 GB of tables uploaded in 60 s; a 96 MB download went 45 s → 2.3 s (UGREEN NAS, M2).
  - Throughput Wi-Fi ↔ UGREEN NAS: 5 MB/s with one stream, 9 MB/s with four.
- Round trip (Qwen3.5-0.8B, Core AI, empty `BONSAIAI_CACHE`, WebDAV NAS, M2 16 GB): NAS empty 10 min 41 s to ready; NAS full 45 s (2.2 GB of exports plus 12 MB of config, tokenizer, index; no checkpoint). Results from the source are byte-identical to the converting machine's.

## Downloads

- Only the files the converter reads, never the whole repository. Files of one family are downloaded once and shared.
- Before each download `cache.Room` checks space (see below).
- Several files at once: 4 streams (`store.FetchStreams` for converted entries, largest first; `chat.FetchFiles` for originals of image, audio and split chat checkpoints). Every progress bar shows the remaining total of the plan (`chat.Expect`).
- Resume: Hugging Face downloads keep the ETag in `NAME.part.etag` and resume with `If-Range` only on the same version. `X-Repo-Commit` (also on the response before a redirect) is the commit recorded when putting in a source.
- Lookup in sources before Hugging Face: by the models.yaml sha256, else `X-Linked-Etag` from a HEAD (LFS files), else the commit's lock.
- Files that are here already are not downloaded (2026-12-10, `store.prepare`, `internal/store/reuse.go`): before a conversion is fetched, each file of its `entry.json` is looked for here by its SHA-256, in the export of the same name that is being replaced (the version before) and in the folders beside it that have an `entry.json` (the version before under another name, another model's export of the same parts: the text encoder and VAE of Anima-Aesthetic and Anima-Turbo). One found is read and its SHA-256 checked, then hard linked when it is 1 MiB or more (else, and where a link fails, copied; `store.LinkLeast`). A file changed since its `entry.json` is not taken, left as it is, and downloaded.
  - Only the rest is fetched: of a loose conversion, those files; of a packed one whose pack says where its files are, from a source that serves ranges (`store.Ranger`: a folder, WebDAV and plain HTTP, S3, Hugging Face), the frames of those files alone (`store.fetchRuns`). Files next to each other in the pack are one request (up to 256 MiB), four at a time, resumed when cut off. With every file here, reading `entry.json` is all.
  - With nothing here, a pack without places (put before 2026-12-10) or a server that ignores ranges, the whole pack is downloaded as before; the files that are here are still linked and not unpacked. `bonsaiai-dev sources repack N [--model NAME] --apply` writes such packs again inside a source (`store.Repack`: downloaded, written as frames without unpacking, put under a new name, `entry.json` rewritten, the old pack removed; the digest does not change). On the NAS, v5 and v6 of Anima-Turbo hold the same bytes in nearly all of their 3.07 GB and differ in small files only: once written again, such a version costs a few MB.
  - An export whose version was raised is fetched over, not removed first: a run fetches a stale export again (`llm.StaleExport`), and `bonsaiai models update` only removes the mark (`.done`) of a Core AI export or Core ML package whose current version the sources hold (`cachecmd.Refetched`). Either way the unchanged files stay the same files. Programs that did not change (the same `main.hash`) keep Core AI's compiled entries; only those of the programs replaced are removed (`cache.DropCoreAI`).
  - Measured (the export of plamo-3-translate-0.8b, 96 files, 0.74 GB, over HTTP): an empty cache downloads 0.735 GB in one request; the next version with one program's `main.mlirb` changed, that one frame (0.18 GB) in one range request; a version of the same files, 0 bytes.
- A model that already has its conversion locally or in a source checks only small files: e.g. `mtpArch` reads a split checkpoint's `model.safetensors.index.json` (`weight_map`) instead of downloading the weights.

### Gated repositories (`internal/chat/hfauth.go`)

- Token order: `HF_TOKEN`; the huggingface_hub token file (`HF_TOKEN_PATH`, `$HF_HOME/token`, `~/.cache/huggingface/token`, read only); a sign-in made in this process.
- On 401, if the API (`/api/models/OWNER/NAME`, no token) says `gated` and a terminal is present, sign in with OAuth 2.0 device flow (RFC 8628): BonsaiAI's public OAuth app (`hfClientID`, no secret; `BONSAIAI_HF_CLIENT_ID` replaces it), scopes `openid` and `gated-repos` only (reads public gated repositories the account accepted; no private repositories, no profile). The user enters the code at https://hf.co/oauth/device. Works over SSH and on machines without a browser.
- Tokens are kept in process memory only. The access token lives 15 minutes; the refresh token (also memory only) renews it silently on 401; if that fails, sign in again.
- 403 (account has not accepted): show the repository page, retry on Enter.
- No terminal (`bonsaiai-server`, scripts): an error with the page and how to make `HF_TOKEN`.
- A 401 the API does not call gated (unknown or private name) is a plain error, no sign-in.
- `HF_TOKEN` is recommended only for CI.

## Core AI prebuilt (per chip)

Details and Apple specifics: [apple-coreai.md](apple-coreai.md), [../cache-sharing.md](../cache-sharing.md).

- What: `coreai-build` output (`X.ARCH.aimodelc`) per chip, without the weights. `coreai.Pack` maps `resources.bin` (99% of the size) to `resources.bin.map.json` against the blobs of `main.mlirb` (a 231 MB part → 2.97 MB, rebuilt byte for byte). `coreai.Bundle` makes `prebuilt.tar.zst` per chip (one chip only is fetched, so not one archive for all).
- Fetch: when `Compile` loads a part with no Core AI cache entry and no local prebuilt, once per export per process, `coreai.FetchPrebuilt` asks the sources and stores in `EXPORT.prebuilt/ARCH/`. `coreai.Assemble` rebuilds in a temporary folder (small files hard-linked, weights read from `main.mlirb`, size and sha256 checked; never from a different bytecode), Core AI opens it, the folder is removed. `BONSAIAI_COREAI_PREBUILT=off` skips it.
- Put: `bonsaiai-dev models package EXPORT/coreai-ARCH` (`--packed` packs without putting, `--no-push` leaves the programs whole beside their sources). Build, pack and drop each part's full `.aimodelc` one at a time (Sana's 27 parts × 12 chips whole would be 50 GB). Build one chip at a time: 12 at once put none. Watch disk: `$TMPDIR/com.apple.MetalPerformanceShadersGraphHost` kept 12 GB after `coreai-build`.
- The `.aimodel` export is needed even where a prebuilt exists (the weights come from it).
- Which models get one: only where it pays.

| Model | Native first run | With prebuilt | Machine |
|---|---|---|---|
| FLUX.2 klein 4B 1024² | 52 min 16 s | 16 min 55 s | M2 16 GB |
| FLUX.2 klein 4B 1024² | 40 min 08 s | 7 min 48 s | M1 16 GB |
| Anima-Turbo 1024² | 45 min 01 s | 37 min 50 s | M2 16 GB |
| Chroma1-Flash 1024² DiT, one 4-block part | 219 s | 66 s | M2 16 GB |
| LFM3-1.7B (chat) | 2 min 17 s | 8 min 12 s | M2 16 GB |
| plamo-3-translate-8b (chat) | 1 min 13 s | 7 min 08 s | M2 16 GB |

  - Image models with many slow parts win (FLUX.2 klein, Chroma1-Flash, Anima: put with `--arch all`). Chat models lose: the first prebuilt part of a process costs a fixed 3–6 minutes in `ANELargeModelCompilerService`; Qwen3.5-4B loaded but did not answer for 1 h 40 min. Chat models have no prebuilt.
  - Steps per second are the same. FLUX.2 klein's picture differs slightly with prebuilt (PSNR 28.9 dB); Chroma and Anima match byte for byte.
- Constraints:
  - Only 12 chips work (h13g, h14c/g, h15c/g, h16c/g/s, h17c/d/g/s). On M1 Pro / Max / Ultra, M2 Pro / Ultra, M3 Pro / Ultra, h15m and A18 `coreai-build` crashes in `ANEHostCompiler` (SIGSEGV, any program). M6 (h18g) fails with `redefinition of symbol named 'bonsaiai_N'` and falls to GPU. Reported to Apple.
  - ANE code only with `--preferred-compute neural-engine`.
  - Device-side compiled results (aned's `/Library/Caches/com.apple.aned`, inside SIP) cannot be exported, so only `coreai-build` output is distributable.
  - Low disk breaks the first run: with 12–22 GB free, macOS's `deleted` purged freshly finished programs, aned reported `Model load failed … isPreCompiledModel=1`, and Core AI silently compiled on the device (first step 5–15 min). Keep 25 GB or more free when measuring a first run.
  - Image exports hold every aspect ratio in one export, so the prebuilt covers all sizes at once and must end with `0 failed` ([new-model-checklist.md](new-model-checklist.md)).

## Qualcomm packages (per HTP)

- What: a chat model compiled for an architecture of the Hexagon NPU's HTP (`qnn-v73`: Snapdragon X, `qnn-v81`: Snapdragon X2), as one package that runs it alone: every program's QNN context binary (`NAME.qnn`) with its description (`NAME.qnn.json`, `qnnlower.Meta`), the manifests (`*.parts.json`) naming them, the tables, `config.json`, the tokenizer's binary file (and the files read beside it) and `package.json` (what `chat.Prepare` returns, relative to it). In a source it is `converted/MODEL/qnn-ARCH/EXPORT/VERSION/files.tar.zst` (`store.Packs`); here `MODELDIR/qnn-ARCH/EXPORT/`. EXPORT is `chat`, followed by the settings that differ from a run's defaults (`chat-format-int8-draft-1`); VERSION is `vN` from model-recipes.yaml's `models.NAME.qualcomm.version` (every HTP's package of the model; `targets.qnn`), else `v0-HASH`.
- Why whole: QNN lays the weights out for the HTP inside the context (no 64-byte run of `weight.bin` is found in it; LFM3-1.7B's part 7 is 755 MB as a package, 758 MB as a context), so they cannot be left out and mapped from the programs as Core AI's prebuilt are. A context is the program's size, so the package replaces the programs instead of coming beside them.
- Key: the run's settings, not the programs' names, which need `config.json` (in the package). After unpacking, the programs' names must begin with the architecture's name and revision now (`a.Name + a.Rev()`), else the package is stale and the model is converted here.
- Fetch: `chat.Prepare` on the `qnn` backend asks first, before `config.json` (`qnnPrebuilt`): here (its `entry.json` taken), else the first source. The smallest context is checked with `QnnContext_validateBinary` (`qnnbackend.ValidateContext`); one the driver refuses, or `BONSAIAI_QNN_PREBUILT=off`, converts and compiles here as before. The backend's `Compile` reads a `.qnn` as it is (validated, not through the compile cache).
- Which drivers read a package: the version of its contexts' blob. HNRD 2.41 writes blob 3.3.3 and reads it and older ones (QAIRT 2.37 to 2.41 write 3.3.3; 2.42's 3.3.4 and 2.52's 4.0 it refuses), so a package made with a newer driver or SDK is refused by an older driver, and that machine converts and compiles the model itself (above). Make the packages with what the oldest driver of the users reads. The key holds neither the driver nor the blob's version, so packages for older and newer drivers cannot sit side by side yet ([qualcomm.md](qualcomm.md) 10)
- Put (from 2026-12-06): `bonsaiai-dev models package MODEL/qnn` on one Windows machine (every architecture of model-recipes.yaml's `qualcomm.prebuild`; `MODEL/qnn-ARCH` for one); no Snapdragon needed. The model is prepared as the app does (`chat.WithQNNPackage(ctx, arch)`), each program compiled offline by QAIRT's x86-64 compiler (`internal/qnn/qnnprep`: `internal/qnn/qairt` takes `prebuild`'s version of QAIRT out of Qualcomm's SDK zip by ranges, checks its SHA-256 and keeps it in the cache's `tools/qairt`; Windows on Arm builds an x86-64 helper with `GOARCH=amd64` and runs it under emulation), the package made and put in the sources written back to (the NAS). Without one it stays here, described. `bonsaiai-dev hf` puts the sources' `qnn-v73` and `qnn-v81` on Hugging Face. Before, a Snapdragon of that HTP compiled them with its driver (HNRD) and wrote them back (`qnnbackend.Prebuild`, removed).
- Encoders (2026-12-05): a multimodal model's image and audio encoders go in its package, each compiled (`NAME.qnn`) with a manifest of its one part that carries the program's metadata (`Manifest.Meta`: its architecture, image size or frames, which `vision.Load` and `audio.Load` check through `runner.Open`), the files they read beside `config.json` (`processor_config.json`), and `vision` / `audio` in `package.json`. Such a model's key takes `encoders` (`vision`, `audio`, `vision+audio`, from its definition's features), so that a bonsaiai reading no encoders from a package does not take one; the keys of the others stay. LFM3-VL-2B, LFM3-Audio-2B and LFM3-Omni-2B (version 1).
- Mixtures of experts (2026-12-10): a model whose experts run on the CPU (`internal/lowbit`) is packaged with its experts' pack (`ExpertsPack`, 2 or 3 bits by the form's memory) and, for a model with an n-gram embedding, the context tables (`PrepareContextTables`); the manifests keep their experts and drop the host checkpoint (`manifest_retarget.go`). A form's prompt program follows the memory it is made for (`PrefillFor` with `catalog.Model.RunsOn`), so the 16 GB form carries none. Qwen4-35B-A3B (version 2: the prompt program of 32 rows; 128 rows, version 1, overflowed the HTP's process domains and loaded in 11 minutes).
- Music models (2026-12-10): a model that is no chat model is packaged the same way (`chat.QNNPack`, `internal/chat/qnnpack.go`): its programs' contexts, each behind a manifest of its one part (`NAME.parts.json`, what a run opens in place of the program), and what its own package adds. Magenta RealTime 2 (`internal/music/qnn.go`, EXPORT `music`, version 1): the six programs (the language model's two, SpectroStream's decoder and encoder, MusicCoCa's text and music sides) and what the host reads of the repository, as the export for AMD's NPU holds it (`writeAMDBundle`: `host.safetensors`, the mapper, the quantizer and the audio preprocessor as part files, `spm.model`, the text's table, the music's patches), with `package.json` naming the manifests. `prepareMusic` takes it before anything of the repository (`music.TakeQNN`); `bonsaiai-dev models package magenta-realtime-2-small/qnn` makes it (the role's prepare under `chat.WithQNNPackage`, then `music.PackQNN`). On a Snapdragon X2 Plus: the six programs compile offline in 2 min 21 s (the decoder 1 min 22 s), the package is 1.2 GB packed (0.9 GB of contexts); an empty cache whose only source holds it is ready in 8 s with no request to Hugging Face (before: 2.1 GB of the repository downloaded, converted here, compiled in about 1 min 30 s at the first load), and 6 s of music are the same samples as from the programs the driver compiled (correlation 1.0000), a clip continued and a style from audio too. The `qnn-v73` package compiles the same way; not run on a Snapdragon X
- Every other model (2026-12-10; `internal/chat/qnnfiles.go`): a model whose recipe gives its packages a version (`models.NAME.qualcomm.version`) and that is neither a chat model nor a music model is packaged as what its role's prepare made, with no code of its own. Every role prepares through `airole.Around` (`Role.Make`: a plan's run and `bonsaiai-dev models package`): on the Hexagon NPU the package compiled for this machine's HTP is taken, here or from a source, in place of the role's prepare (no file of the repository downloaded, nothing converted, nothing compiled), and under `chat.WithQNNPackage` the role prepares as before and its files are packed. EXPORT is the role's name (`label`, `depth`, `transcribe`, …; with a hash of the settings for an app's model of other settings than the definitions'). Of the role's files (`airole.Files`): a program (`NAME.mlpackage`) is compiled into a context behind a manifest of its one part (`programs/NAME.parts.json`), a manifest of several parts is retargeted to its parts' contexts (`llm.RetargetManifest`), an export's folder is kept as it is laid out with each program in it compiled where it sits (`folders/EXPORT/…/vit.parts.json` with `vit.qnn`; its loader builds `vit.mlpackage` and `llm.ReadManifest` takes the manifest beside where there is no such package, `llm.CompiledProgram`; the marks `NAME.done` are kept empty, as they name the folder they were written for), and a file is kept (`files/NAME`), one of the model's repository in that repository's folder with the small files beside it (48 MB and less: the configurations a run reads by their names, never the weights). `package.json` gives the role its files back by their names. A context has no metadata of its own: its manifest carries the program's (`llm.ReadMeta`). SigLIP 2 base on a Snapdragon X2 Plus: 2 programs compiled offline in 16 s, 0.76 GB packed; an empty cache whose source holds it is ready in 50 s (the download) with no request to Hugging Face, the labels of a picture as before (before: 1.5 GB of the checkpoint downloaded, then refused on a machine that is no builder)
- The packages made so far (2026-12-10, on a Snapdragon X2 Plus, both HTPs, put on the NAS; each `qnn-v81` one then run from an empty cache whose only source is the NAS, every request to Hugging Face logged: none was sent):

  | Model | Programs | Offline compile (v81) | Package | Ready from the source | Run |
  |---|---|---|---|---|---|
  | Magenta RealTime 2 small | 6 | 2 min 21 s | 1.26 GB | 8 s (a local source) | 6 s of music the same samples as before, a clip continued, a style from audio |
  | SigLIP 2 base / large | 2 | 16 s / 1 min 54 s | 0.76 / 1.78 GB | 50 s / 3 min 24 s | a picture's labels |
  | DA3 SMALL / MONO-LARGE | 18 (9 sizes) | 5 min 22 s / 21 min 8 s | 0.47 / 6.09 GB | 64 s / 11 min 48 s | a depth map at 504 × 504 |
  | MoGe-2 vits | 18 (9 sizes) | 23 min 21 s | 1.08 GB | 69 s | metric depth (2.18 m at the centre) |
  | Cohere Transcribe 2 nano / 2B | 3 / 4 (the 2B's encoder in 2 parts) | 2 min 56 s / 16 min 23 s | 0.49 / 2.22 GB | 37 s / 2 min 32 s | a clip's text right |
  | Whisper large-v3-turbo | 3 | 14 min | 1.76 GB | 2 min | a clip's text right |
  | plamo-embedding-1b | 2 | 10 min 19 s | 4.01 GB | 4 min | a search's order right |
  | d1-2B / d1-Omni-2B | 2 / 3 | 7 min 50 s / 9 min 33 s | 2.35 / 2.60 GB | 2 min 33 s / 4 min 3 s | a choice answered (0.999 / 0.971) |
  | LFM3-Audio-2B-TTS | 4 | 5 min 31 s | 3.86 GB | 5 min 4 s | 2.24 s of speech at 2.8 times real time |
  | MoGe-2 vitl | 18 (9 sizes) | 2 h 46 min (four of its ViTs about an hour each) | 6.75 GB | 6 min 27 s | metric depth |
  | MOSS-SoundEffect v2.0 / lut8 | 22 | 26 / 53 min | 6.55 / 6.56 GB | 6 min 34 s / the download 7 min 25 s (the whole not noted) | 3 s of sound, 2.2 s a step |
  | FLUX.2 klein 4B | 49 | 2 h 46 min | 14.04 GB | 13 min 46 s | 1024²: 47 s a picture, 5.09 GB; 512²: 37 s, 4.88 GB |
  | FLUX.3 klein | 34 | 1 h 22 min | 10.54 GB | 12 min 25 s | 1024²: 4 min 21 s, 4.89 GB; 512²: 4 min 6 s, 4.90 GB |
  | Ming-Image-0.2-Design | 136 | 3 h 23 min (2 compilers) | 25.71 GB | 27 min 41 s | 1024²: 3 min 30 s, 6.38 GB; 512²: 3 min 21 s, 6.40 GB |
  | Anima-Turbo / Aesthetic | 28 | 1 h 10 min each | 5.62 GB each | 8 min 15 s / 5 min 1 s | 1024²: 29 s / 2 min 19 s; 512²: 6.2 s / 24 s; 3.9–4.3 GB |

  Every one of the 24 models has its packages for both HTPs on the NAS (2026-12-12); the `qnn-v73` ones are not run anywhere (no Snapdragon X here). A model of two roles (the image models: `image`, `image-edit`) has the files of both in one package, the roles in its key (`run:roles`; FLUX.2 klein's version 2, its version 1 held the first role's alone and a prepare of its edits downloaded the checkpoint). Packages of models that share a repository's directory (Anima-Turbo and Anima-Aesthetic: `models/Anima`) are kept here by the model's name (`qnn-ARCH/MODEL/EXPORT`). `bonsaiai-dev models package` compiles with 2 helpers at once (`BONSAIAI_QNN_COMPILERS`; 3 ran out of memory on Ming-Image's DiT over 8192 rows and MoGe-2 vitl's v73 ViT on 32 GB) and goes on where a run stopped (a restart, a compiler out of memory): the folder a package is made in (`EXPORT.new`) is kept with its key (`.bonsaiai-pack-key`), and the contexts compiled there are taken again

  The time to be ready is the download (about 16 MB/s from the NAS); nothing is converted and the first load compiles nothing (Whisper's encoder compiled for about 14 minutes on the machine before, PP-OCR-like first runs for minutes). A tokenizer a role names by the file it was made from, of which only the binary file is here (`tokenizers/OWNER/NAME/tokenizer/tokenizer.json` with `tokenizer.tok` alone), is packed as that binary file under the same name. Anima's packaging needs the model policy to allow it (`BONSAIAI_MODEL_ALLOWLIST=+nsfw`). Two `bonsaiai-dev models package` of one model at once write one `EXPORT.new` folder and fail each other: one at a time
- Not yet: models with an MTP layer are refused when packaging; running the `qnn-v73` packages on a Snapdragon X, the offline compile's generation about a tenth slower than HNRD's ([qualcomm.md](qualcomm.md) 10), building on Linux (`x86_64-linux-clang`'s `libHtpPrepare.so`), the plan's download size (models.yaml `bytes` is the checkpoint's).
- LFM3-1.7B (fp16, p8192, the 32 GB form; X2 Plus, HNRD 2.41): the package is 7.1 GB (two programs of 7 parts with their own weights, the 0.5 GB tables). From an empty cache holding only the package: `bonsaiai models prepare` ready in 25 s (no `original/`, no tokenizer download), `bonsaiai-chat` answers at 21.6 tokens/s. With no source and `BONSAIAI_MODEL_HUGGING_FACE=false` as well: ready in 28 s, 28.1 tokens/s. Through a WebDAV NAS (Wi-Fi): put 7.53 GB packed into 7.43 GB in 20 min 38 s (6.1 MB/s); an empty cache with only the NAS and `BONSAIAI_MODEL_HUGGING_FACE=false` was ready in 10 min 49 s (download about 11 MB/s, 19 s loading) and answered at 33.2 tokens/s.

## Sharing identical files on disk

Compression does not help (bf16 checkpoints: lz4 100%, zstd −3 77%; lut6 weights: zstd 87–90%; and mapped files need an unpacked copy anyway). The waste is duplicates: identical `weight.bin` in Q=8 and Q=64 programs, the `.mlmodelc` copy of the package's weights, the same banks in several AMD exports. Fix: share blocks with copy-on-write clones, which stay ordinary files.

| OS | `cache.Clone` uses | Shares on | No-op on |
|---|---|---|---|
| macOS | `clonefile(2)` | APFS | — |
| Linux | ioctl `FICLONE` (plain `syscall`, no x/sys) | Btrfs, XFS with reflink, bcachefs, ZFS with block cloning | ext4, tmpfs |
| Windows (`clone_windows.go`) | `FSCTL_DUPLICATE_EXTENTS_TO_FILE` | ReFS, Dev Drive | NTFS |

- Clone first, then compare the clone with dst: a file system that refuses costs no reads, and writes to src during the compare cannot leak into dst. dst keeps its mode and mtime.
- `cache.ClonePrefix`: shares the common leading blocks of same-named files of different size (FICLONERANGE on Linux, same call on Windows; nothing on macOS). Example: a text-only Gemma 4 bank (1.67 GiB) is the prefix of the multimodal bank (2.64 GiB). Common parts under 1 MiB are left.
- Already shared? Linux: `sharedPrefix` compares FIEMAP extents (0.5 ms per export; never over-reports). macOS and Windows have no cheap query: compare once, then a mark.
- Where it runs:
  - conversion: `llm.convertPart` clones identical program weights in the same folder;
  - compile: `coreml` clones the `.mlmodelc` weights from the package;
  - existing files: `llm.ShareWeights` once per model folder in `chat.Prepare` (mark `.weights-shared`);
  - AMD exports: `iron.ShareExport` / `cache.ShareFiles` before loading in bonsaiai-chat, bonsaiai-agent `-iron` and bonsaiai-image: files ≥ 1 MiB that match a sibling export (has `manifest.json` or `.amd-npu` in its name) or an earlier file. Only the folder being loaded is changed. Mark `.files-shared`; newer files trigger a re-check. Symlinks are not followed.
  - originals: a file pinned by sha256 in another repository is hard-linked.
  - conversions fetched: a file of the same SHA-256 in an export beside it is hard-linked (Downloads, above), which shares it on file systems without reflinks too (ext4, NTFS); `cache.Clone` sees one file and does nothing.
- Measured: M3, model folders' 24.6 GiB of weights fully shared; weights on disk ~49.6 → ~20 GiB. Btrfs, two Gemma 4 E2B AMD exports (7.0 + 8.2 GB): 15.2 → 8.2 GiB, 4 s; outputs unchanged.
- Pitfall: the first load after replacing existing files with clones took 20–50 s per program (the Neural Engine's system cache sees a new file and recompiles); later loads ~2 s. New conversions are shared from the start, so this happens once.
- Sizes count hard links once (dev/ino). `df` is useless for these comparisons on macOS (swap and system caches move it by tens of GB); APFS `ATTR_CMNEXT_PRIVATESIZE` gives the unshared size.

## Local cache size and cleaning

- `cache.Room(need, path, log)` runs before every fetch from a source (`store.FetchOriginal`), every converted fetch (`store.materialize`) and every Hugging Face download (`chat.fetchHF`, by Content-Length).
  - `BONSAIAI_CACHE_MIN_FREE` (default 10 GB; `0` off; a percentage allowed): refuse to start below it.
  - `BONSAIAI_CACHE_MAX_SIZE` (default none): when over it, or short of free space, remove least recently used units.
  - Not enough → `ErrNoRoom`; `chat.fetch` stops and does not fall through to Hugging Face.
  - Why no default maximum: some units (AMD exports) take long to remake, so automatic removal happens only when the user sets a limit. The free-space floor is on by default so the disk never fills.
- Units: an original repository, `models/NAME`, `converted/.../vN`, `entries/TARGET/NAME`, `iron/KEY`, a root compile result per key, a `prebuilt` unit (`EXPORT.coreai.prebuilt`, not counted as model size). Last use = folder mtime advanced by `cache.Touch` (atime is not trusted), called by the fast path of `chat.fetch`, `chat.ModelDir` and `cache.FindExport`; listing (`Downloaded`) does not touch.
- Never removed: used in the last hour (`cache.KeepRecent`), used by this process, waiting in the write-back queue (`cache.SetBusy`). The scan runs once per process.
- Short of space with prebuilt available, Core AI cache entries of parts that have a prebuilt (`coreai-cache/<OS>/bonsaiai*/<hash>`, a copy of the weights) go first: they rebuild in seconds. The prebuilt itself stays.
- The machine-bound compile cache (`cache.Prune`, called after a chat load): entries whose source package (`<key>.src`) is gone, entries unused for 30 days, temporary folders older than a day.
- Commands: `bonsaiai cache [ls|prune|clear|clean]` for users, `bonsaiai-dev models …` for whoever runs a source (source 0 is the local cache). Flags: [../cache-sharing.md](../cache-sharing.md).
- `modelstore` exposes the same (`Options.Limits`, `Usage`, `PlanPrune`, `Prune`, `Remove`, `PlanClean`, `Clean`, `ErrNoRoom`).

### Cleaning a source (`bonsaiai cache clean [-n] [-y]`, `store.PlanClean`)

- `converted/…/VERSION` without `entry.json`: everything may go. With it: only `.put-` leftovers go.
- `original/OWNER/NAME`: files the lock does not name (old commits, `.put-`) may go; no lock → everything.
- Outside `converted/` and `original/` (a NAS's `.DS_Store`): untouched.
- A folder is "being written", and kept, if it has a `.writing-ID` mark whose last write is within an hour (`store.WritingStale`), or any file time (WebDAV `getlastmodified`, mtime, S3 LastModified) within an hour. A mark alone was not enough: an older BonsaiAI without marks started writing between plan and apply. Each folder is re-checked just before removal; the mark goes last.
- S3 multipart uploads never completed or aborted (billed, not listed) under `converted/` and `original/` older than `WritingStale` are aborted (`ListMultipartUploads`, tinygodriver v1.3.10).

## Open

- Hugging Face distribution of converted models (organization `bonsaiai`, one repository per model, uploaded by hand from a source with `bonsaiai-dev models hf push`, read as a layer before the original repository): the layer, models.yaml's `hub` pins and `bonsaiai-dev models hf plan / push / check` are built; nothing is uploaded yet. Left: a device flow to write, splitting exports over 20 GB, stopping when a gated repository refuses ([../prebuilt.md](../prebuilt.md)). Today sharing goes through the user's sources.
- Local layout: move `models/NAME` programs and `entries/` to `converted/MODEL/TARGET/EXPORT/vN/` with `entry.json` as the only completion mark (now `NAME.done`, `NAME.ext.done` and `entry.json` coexist); migrate `~/models` once and stop reading it; `modelstore` API to make conversions (`Make`); use bundled conversions in place (now copied).
- Entries for Core ML and OpenVINO programs; machine-bound (`host`) entries in sources; AMD / Intel NPU generations in the target name.
- Hand-made image exports whose tool arguments Go does not own (Anima): only by name today.
- `bonsaiai-dev models push` does not know the first-run FLUX.2 klein export.
- Not checked on hardware: AWS S3, Synology WebDAV, Windows locks and ReFS / Dev Drive cloning, bcachefs, ZFS, NFS cloning; disk-space reads on Windows and macOS during a real download.
- Core AI chat exports of the 8 GB column (LFM3-1.7B, Qwen3.5-0.8B, Qwen3-1.7B) not yet remade and put after `FormatVersion` 2. Anima-Turbo's 1024² Core AI export not yet in the sources. Qwen2.5-Coder-7B's GPTQ codes must be regenerated (`tools/ref/qwen2_gptq.py`) and converted once.
- The fixed first-part cost of prebuilt finishing, the 9 crashing chips, M6's name clash and FLUX's numeric difference wait on Apple (a new Metal Toolchain is needed to rebuild).
- Storing the HF refresh token (OS credential store) and exchanging Actions tokens (Trusted Publishers, RFC 8693).
- Checkpoints are kept open at run time for embedding tables; writing only the tables at conversion would shrink LFM3 3.5 → 0.27 GB and Gemma 4 10.2 → ~5.5 GB (needs re-download to reconvert).

## Not adopted

- Compressing checkpoints or weights on disk: lz4 ~100%, zstd 71–90%, and mapped files need an unpacked copy.
- Sources in models.yaml (`sources`, `search`, `cache.layers`, `from: SOURCE:NAME`), `BONSAIAI_CACHE_LAYERS`, `BONSAIAI_CACHE_WRITE`: replaced by source URLs in the environment; a file that still writes them gets an error with how to move.
- Content-addressed layout (`blobs/sha256/…`, `upstream/`, `entries/KIND/KEY.json`) and its dedup: unreadable for people and not servable by a plain HTTP server. Old data was moved by hard links (`bonsaiai-dev models migrate`, removed on 2026-11-22 once the NAS was moved).
- `BONSAIAI_OFFLINE` (use `BONSAIAI_MODEL_HUGGING_FACE=false`) and `BONSAIAI_PREBUILT` (a prebuilt is used if a source has it).
- Saving the Hugging Face token to disk: memory only.
- Fetching the ONNX Runtime library automatically: native library distribution is the user's choice (`BONSAIAI_ONNXRUNTIME` or the system's).
- A default cache size limit: remaking some units takes long.
- Fetching prebuilt as one archive for all chips (36.98 → 1.33 MB with zstd −19 --long): each Mac needs only its own.
- Prebuilt for chat models: slower first load, and Qwen3.5-4B hung.
- Exporting device-compiled Core AI results: inside SIP, per signing identity.
- Sana (every model) and Qwen-Image-2.1 (Turbo and base, with the Qwen Research license prompt): removed from models.yaml. Qwen-Image has too many parameters for the NPU; Sana went with it, and its Core AI prebuilt did not reach the ANE for most parts anyway ([sana.md](../not-adopted/sana.md), [qwen-image.md](../not-adopted/qwen-image.md)).
- MinIO as a tested S3 server: no longer maintained.
- Writing into `~/models`: read-only legacy layer.
- Large models in Cloudflare R2's free tier: it holds 10 GB, so only small ones go there.
