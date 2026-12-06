# Self-contained exports (design, partly built)

[日本語](self-contained-exports.ja.md)

A run needs two things: the model definitions (`models.yaml`) to choose a model and fetch its export, and the export itself to run it. It does not read the recipes (`model-recipes.yaml`). How weights were quantized, how programs were split and which chips take prebuilt programs are written into the export when it is made (`build.json`). Recipes are read only by whatever makes an export: `bonsaiai-dev models package`, a prebuild, or a conversion on this machine when no pinned export exists. How the recipes are written is in [../model-recipes.md](../model-recipes.md), and how exports are distributed is in [distribution.md](distribution.md).

Built so far: Core AI exports and Core ML packages made here write `build.json`, a run decides whether to take prebuilt programs from it, and pins by slot work for YuNet and Supertonic (Core ML). The rest is in "Moving there".

## Why

- **Portable.** An export runs wherever it ends up: fetched from a source or from Hugging Face, copied by hand, passed with `-m DIR`, or used by an app through `modelstore`. A binary whose embedded recipes do not know the model, or know another version of it, still runs the export.
- **Stable across versions.** Making a recipe more specific (a new `format_for` rule, a new `group`, a new rewrite) only makes new exports. A binary already released keeps running the export it pinned, and a newer binary keeps running older exports for as long as it reads their `build.json` version. Whether an export runs no longer depends on the recipe and the export both coming from the same commit.
- **One source of truth for each fact.** Before this, a run recomputed the export's name from the recipe (`format` in the name) and read recipe values to load what it fetched (`group`, `qchunk`, `prebuilt`, `archs`). The recipe and the bytes can disagree: a recipe changed after the export was made, a user's `recipe:` override, or an export made by hand with flags. The export records what it actually is.

## Who holds what

| | Holds | Read by |
|---|---|---|
| `models.yaml` | Choosing: `kind`, `family`/`tag`, `machine`, `memory`, `bytes`, `disk`, `variants`, `not_on`, `license`, `content`. Fetching: `from`, `sha256`, `exports` (pins, by slot for Core AI and Core ML), `hub`, `targets` (version). User settings for a run: `context`, `prefill`, `tier`, `paged`, and `format` as a choice between exports | Runs and builds |
| `model-recipes.yaml` | Making: `convert` (`format`, `quant`, `format_for`, `mtp_format`, `group`, `qchunk`, …), `amd` script and args, `finish`, `archs`, `prebuilt`, device rules (`do: device`), rewrites, `jobs`, tool versions | Builds only |
| The export (`build.json`, its manifests and `entry.json`) | What it is: its slot, the values it was converted with, the formats of its parts, the chips its prebuilt programs are for and the programs each leaves to the device, the rewrites built into it, and the version of the record | Runs (and builds, to check) |

"8 GB, so this model" stays in `models.yaml`: `machine`, `memory` and `variants` pick the model and its settings for a machine. Once picked, the model's export says everything else. Quantization belongs to the export, not to the choice. When two quantizations of one checkpoint are offered (lut8 for 16 GB, lut4 for 8 GB), they are two slots (`chat/16g`, `chat/8g`) or two models in `models.yaml`, each with its own `memory` and `bytes`. The run reads the format from the export it fetched. It does not take it from a recipe.

## Slots

A model has several exports for one target: its parts, the forms of chips and of machines with more memory, the sizes of pictures. A run used to tell them apart by their names, which a build computes from the recipe. Now each export has a **slot**, which a run computes from the definitions and the machine alone: `PART[/CHIP][/FORM][/SIZE]`, for example `chat/M1/16g`, `vit/504x504`, `640x480`, `text`.

- `models.yaml`'s `exports.coreai` (and `exports.coreml`) pins each slot: `SLOT: EXPORT/vN sha256:DIGEST` (`catalog.Pin.Export`, `Model.Slots`). The pin is also kept by the export's name (`Pins`), so that what looks up by name finds it.
- Each kind registers how its slots map to the names a build gives (`chat.RegisterSlots`). A run computes the slot keys with the same function, without the recipe. `chat.CheckSlots` refuses two slots for one name, or one export under two names.
- A run takes the export's name from the pin (`chat.PinnedExport`, `ExportName`, `CoreAIStem`). With no pin (a model in development, a format no pin covers) it builds: it computes the name from the recipe as before, and the export records its slot (`build.json`'s `slot`, and the `entry.json` put in a source).
- `bonsaiai-dev models pin MODEL/coreai` (or `/coreml`) pins the entries of the current version by their slots ([../prebuilt.md](../prebuilt.md) 5.3).

## What a run does

1. Choose the model from `models.yaml` (the machine's memory, chip and vendor).
2. Compute the slots it needs and take each export by its pin (folder and digest), from this machine's cache, a source or the `hub` commit. A pin is matched by its digest, so the name in the pin is only where to look.
3. Read the export's `build.json`, check that its version is one this binary reads (`llm.ReadBuild`), and load the parts in the formats it gives. No `recipe.Get` on this path.
4. Prebuilt programs: take those for this chip if `build.json`'s `prebuilt.archs` has the chip. Programs listed under `prebuilt.device` for the chip are compiled here.

When no pinned export exists, the run turns into a build: it reads the recipe embedded in the binary (with the user's `recipe:` merged over it), converts, and writes `build.json` with what it used. The result is kept in this machine's cache, and that run and later ones load it by its `build.json`, just as they would load a fetched one. The same happens when the user's `format` (`models.yaml`'s `format`, `settings.format`, `--format`) names a format no pinned export has: the run converts in that format and keeps it in the cache. A build is the only place a recipe value turns into bytes.

## What the export records

`build.json` (`llm.Build`) sits in the export's folder (`NAME.coreai`, or `NAME.mlpackage` for a model whose Macs run Core ML packages), or in a folder of it that the sources hold on its own (DA3's sizes). A reader takes the nearest one above a program (`llm.ReadBuildOf`), so an export whose parts are made and replaced one at a time (Ming-Image, MOSS) has one per part, each describing that part only.

```json
{
  "version": 1,
  "slot": "chat/16g",
  "convert": {"format": "lut6", "quant": "kmeans-minmax", "format_for": ["lm_head=lut6r"]},
  "parts": {"dit": {"format": "lut8"}, "vae": {"format": "fp16"}},
  "prebuilt": {"archs": ["h14g", "h15g"], "device": {"h14g": ["vae_decoder"]}},
  "rewrites": {"sin": "series"}
}
```

- How it is written: a conversion records what only it knows (its parts' formats, the rewrites, values the code chose) with `llm.AddBuild` before the export is marked whole. When the mark is written (`cache.WriteDone`), `llm.BuildOf` (`chat.buildOf`) fills what it left out: the slot, the prebuilt programs from the recipe's `apple.prebuilt`, `archs` and device rules, and the recipe's `convert` values as merged with the user's. An export taken from a source (it has `entry.json`) is left as it came.
- `convert` is the values the conversion used, under the recipe's names, together with the values the code chose when the recipe gave none. A run reads only what it needs to build the graph: each part's format (some host code depends on it, such as the tables and the experts' rows), the split (`group`, the program list), lengths (`qchunk`, `seqs`, `cache`) and the rewrites. `quant` and the `format_for` rules are not read at run time. They are kept so that the export can be inspected, compared and rebuilt.
- A part's format is its own (`parts`), else `convert.format`, else fp16 (`Build.PartFormat`). Parts that have no choice of format (multimodal encoders, VAEs, the TTS's depthformer and codec, MOSS's DAC) do not write one.
- `prebuilt` is decided when the export is made. A chip for which the recipe says not to trust prebuilt programs is left out of `archs`. No `prebuilt` means none is taken. `BONSAIAI_COREAI_PREBUILT=any` still overrides this.
- `entry.json` keeps recording where the export came from (its source, the files' SHA-256, version, lowering) and the slot. The digest of the files covers `build.json`, so a pin fixes it too.
- An export made before `build.json` existed (`llm.ErrNoBuild`) is read as before: its name and the recipe. The fallback is only for exports already in sources. Once they are re-pinned with `build.json`, it is removed.

## Version tolerance

- A run reads two versions: the record's (`build.json`'s `version`, and the existing `AttnVersion`, `lowering` and `AMDExportFormat`) and the model's `targets` version, through the pin. A new binary reads every version it knows. A version it does not know means "make or fetch another", never "guess".
- Changing a recipe does not change running exports. The rule "change the recipe, bump the version" ([../model-recipes.md](../model-recipes.md)) stays, because it decides whether a build makes a new export. It no longer decides whether a run can read an existing one.
- Code that only runs exports must read a value from `build.json` instead of recomputing it. When run-time code adds a requirement (a new program, a new input), the record's version goes up and older exports are made again. This replaces the hidden dependency "the export was made with the recipe that is embedded today".

## Moving there

The run-time reads of the recipe, and what replaces each:

| Before | Replacement | State |
|---|---|---|
| `prebuiltTaken` (`apple.prebuilt`, `archs`, `Left`) | `build.json`'s `prebuilt` | Built (the recipe only for an export with no `build.json`) |
| Export names computed from the recipe, YuNet and Supertonic (Core ML) | Slots and pins | Built |
| `chat.RecipeValue(…, "format")` to name the export (`chat/model.go`, `embed.go`, `speech`, `transcribe`, `systemone`, `sfx`, `music`, `ai/speech/engine`, `ai/sound/engine`) | Slots and pins; the format from `build.json`. Only the build computes the name | Not yet |
| `chat.RecipeInt` / `RecipeInts` for the shape of the programs: the TTS's `cache`, `seqs` and `codec_frames`, d1's `seqs`, MOSS's `dit_group` | `build.json`'s `convert`. AMD already reads MOSS's `group` from the export's `model.json` | Not yet |
| `quant`, `format_for`, `mtp_format` in the same functions | Only on the build path (convert when missing) | Not yet |
| `FromRecipe` for images (`flux2klein`, `flux3klein`, `anima`, `ming`, `ai/imagegen/engine/anima.go`): `group`, `qchunk`, per-part formats | `build.json`. `FromRecipe` is called only when converting | Not yet |
| `prep/coreai.go` (sfx: the recipe's rewrites by chip) | A slot per chip's form, and `build.json`'s `rewrites` | Not yet |
| AMD's exports (`iron.Manifest`, the AMD scripts' `model.json`) | A `build.json` beside them; AMD pins are by export name today | Not yet |
| `sharedexport.go` `sourceKey`, `qnnprebuilt.go` recipe fingerprint in the key | Keys are for building and sharing what was built. They may read the recipe. A run that has a pin never builds them | Stays |

Order: the rest of the Core AI kinds one at a time (a `RegisterSlots` each, then their pins in `models.yaml`), then AMD, and last the test below.

### Readers read no recipes (2026-12-04)

On a machine that writes back to no source (a reader: it converts nothing) whose NPU is AMD's or Apple's, reading models.yaml does not read `model-recipes.yaml` (`chat.runsRecipes`). A run is decided by the pins and the exports alone. A machine with a source written back to (a builder), an NPU whose exports are not pinned yet (Intel, Qualcomm), `bonsaiai-dev` (`chat.AlwaysRecipes`) and `BONSAIAI_DEV=recipes` read them as before.

- What a run needs moved to models.yaml: the Mac chips' limits (`chips`, the recipes' `apple.chips` before). A build gets them from `chat` (`recipe.ModelsChips`), and the fingerprints hold the same values
- `BONSAIAI_DEV=norecipe` tells a parse of the built-in recipes (`recipe.Builtin`) too: none in a run of an AMD reader

### AMD (implemented 2026-12-03)

AMD's NPU finds and fetches a pinned export by its name and pin (folder and digest) alone, and reads no recipe. Its exports already describe themselves in `manifest.json` and `model.json` (the graphs, the formats, MOSS's `group`, the embedding's `seqs`), so no `build` section is added yet (adding one changes the `tools/amd` hash, and every version and pin would be raised again).

- `chat.AMDPinned` / `AMDPinnedParts`: the model's pin of that name, here (of the pinned digest), else from the pinned folder of a source. Every kind's `PrepareAMD` and its prepare plan (parts) call it before they build a key or a version from the recipe. The recipe is read only when no source has it (built on this machine)
- Staleness (`cache.ExportStale`): an AMD export with a pin is stale only when its digest differs. The recipe's version and key (`sourceKey`) are not consulted. `TestPinsOfVersion` keeps pins and versions together at build time
- A chat model's export name comes from its pins, not from the recipe's arguments (`-q4`, `-p16` of `AMDExport`): `chat.AMDRunName`. A model that pins several for a target says which one runs in models.yaml's `export` (the model's and each variant's: LFM2-8B-A1B, gpt-oss-20b, Qwen3.6-35B-A3B). `TestAMDRunNames` checks it is the name the recipe makes
- Checked: on an AMD machine with the built-in recipes emptied, prepared and run from the NAS alone (chat, VL, Audio, Omni, translation, embedding, Whisper, TTS, Supertonic, d1, vision, DA3, MoGe, MOSS, magenta, Anima, FLUX.2, FLUX.3; LFM2-8B-A1B took -q8 or -q8-p16 by the memory). `TestAMDPinnedWithoutRecipe` fetches a pin with an empty recipe too
- The Core ML packages of the models that run on the CPU on an AMD machine (swift-f0, basic-pitch, PP-OCR, YuNet) and of magenta's CPU parts are pinned by their `coreml` slots too (2026-12-03: the NAS's v5 made from the version before with `bonsaiai-dev sources rebrand`, magenta's with `bonsaiai-dev models package magenta-realtime-2-small/coreml`, and the versions before removed). MusicCoCa's packages taken from a source get the files the host reads beside them (`.table`, `.patches`) written from the TensorFlow Lite models. All of them run from the NAS alone reading the recipe 0 times. Merging the recipes into the definitions when models.yaml is read (`applyRecipe`) stays (Apple uses it)

Test: `TestRunDoesNotReadRecipes` builds the run-time packages with an empty embedded recipe file and loads a pinned export of each kind from `testdata`. A static check (as `TestAppleCodeNamesNoOtherNPU` does) keeps `recipe.Get`, `RecipeValue` and `FromRecipe` out of the run-time files.

What is in place on Apple (2026-12-03), until then: `recipe.Reads` counts the reads of the recipes, and each kind's test of its pinned path wraps it in `recipetest.NoReads` (sound, vision, image generation's whole `Prepare`, chat's `takePinned`). `BONSAIAI_DEV=norecipe` tells every read with its call stack, and `tools/coreai/norecipe-check.sh` makes the lightest model of each use but image generation anew into a source of its own, pins them by their slots, and prepares and runs them from an empty cache with no weights: none read on an M1. The run-time files still call the recipe readers on their build paths (no pin, a user's format), so the static check is not in place yet.

## Open questions

- The Core AI `CodeHash` excludes run-time-only files. Once runs stop reading recipe values, those files can no longer change an export, and the exclusion list can be simplified.

## Not adopted

- **Embedding a copy of the recipe file in the export and reading it at run time.** The run would interpret the recipe's structure (models, generations, `variants`, rules by chip), which changes with the code. `build.json` holds only the values that one export was made with, already resolved for it, under a version of its own.
- **Putting the record in each manifest (`llm.Manifest`, the image and audio manifests).** There are as many manifest formats as kinds of model, and some exports have none. One file per export (or per part) is read the same way for every kind.
- **Putting quantization in `models.yaml`.** It would make `models.yaml` a second recipe and bring back the mismatch between what was chosen and what was made. `models.yaml` chooses between exports, and each export says what it is.
- **Dropping the pins once exports carry `build.json`.** The pin says which export a release takes and trusts; `build.json` says what an export in hand is. Without pins, a run would compute names from the recipe again, or pick among exports with the same `build.json` (made by other tool versions, or rebuilt) and switch silently to bytes nobody tested when a new one appears; the digest is also what keeps a rewritten `vN` folder out, which `build.json`, being inside the export, cannot. `memory`, `bytes` and `disk` are measured on the pinned export. What `build.json` does remove: computing names at run time, and reading `targets` at run time (it stays for builds). The pin's folder becomes a hint; the digest decides. Unpinned exports remain for `develop: true` models and this machine's own conversions.
