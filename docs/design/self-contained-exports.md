# Self-contained exports (design, not implemented)

[日本語](self-contained-exports.ja.md)

A run needs two things: the model definitions (`models.yaml`) to choose a model and fetch its export, and the export itself to run it. It does not read the recipes (`model-recipes.yaml`). How weights were quantized, how programs were split and which chips take prebuilt programs are written into the export when it is made. Recipes are read only by whatever makes an export: `bonsaiai-dev models package`, a prebuild, or a conversion on this machine when no export can be fetched. How the recipes are written is in [../model-recipes.md](../model-recipes.md), and how exports are distributed is in [distribution.md](distribution.md).

## Why

- **Portable.** An export runs wherever it ends up: fetched from a source or from Hugging Face, copied by hand, passed with `-m DIR`, or used by an app through `modelstore`. A binary whose embedded recipes do not know the model, or know another version of it, still runs the export.
- **Stable across versions.** Making a recipe more specific (a new `format_for` rule, a new `group`, a new rewrite) only makes new exports. A binary already released keeps running the export it pinned, and a newer binary keeps running older exports for as long as it reads their manifest format. Whether an export runs no longer depends on the recipe and the export both coming from the same commit.
- **One source of truth for each fact.** Today a run recomputes the export's name from the recipe (`format` in the name) and reads recipe values to load what it fetched (`group`, `qchunk`, `prebuilt`, `archs`). The recipe and the bytes can disagree: a recipe changed after the export was made, a user's `recipe:` override, or an export made by hand with flags. The export records what it actually is.

## Who holds what

| | Holds | Read by |
|---|---|---|
| `models.yaml` | Choosing: `kind`, `family`/`tag`, `machine`, `memory`, `bytes`, `disk`, `variants`, `not_on`, `license`, `content`. Fetching: `from`, `sha256`, `exports` (pins), `hub`, `targets` (version). User settings for a run: `context`, `prefill`, `tier`, `paged`, and `format` as a choice between exports | Runs and builds |
| `model-recipes.yaml` | Making: `convert` (`format`, `quant`, `format_for`, `mtp_format`, `group`, `qchunk`, …), `amd` script and args, `finish`, `archs`, `prebuilt`, device rules (`do: device`), rewrites, `jobs`, tool versions | Builds only |
| The export (manifest and `entry.json`) | What it is: the formats of its parts, how they were quantized, the per-tensor rules, its programs and their split, chunk sizes, the rewrites built into it, the chips its prebuilt programs are for and which programs are left to the device, and the version of its manifest format | Runs (and builds, to check) |

"8 GB, so this model" stays in `models.yaml`: `machine`, `memory` and `variants` pick the model and its settings for a machine. Once picked, the model's export says everything else. Quantization belongs to the export, not to the choice. When two quantizations of one checkpoint are offered (lut8 for 16 GB, lut4 for 8 GB), they are two models in `models.yaml` (or a variant whose `format` names one of two pinned exports), each with its own `memory` and `bytes`. The run reads the format from the export it fetched. It does not take it from a recipe.

## What a run does

1. Choose the model from `models.yaml` (the machine's memory, chip and vendor).
2. Find the export by the model's pin for this target (`exports`: folder and digest, [../prebuilt.md](../prebuilt.md) 5.3), else by the `hub` commit, else by a cache entry this machine made (below). A pin is matched by its digest, so the export's name need not be computed.
3. Read the export's manifest, check that its format version is one this binary reads, and load the parts it lists in the formats it gives. No `recipe.Get` on this path.
4. Prebuilt programs: take those for this chip if the export (or its prebuilt entry) lists the chip. Programs the export marks as left to the device are compiled here.

When no export is found, the run turns into a build: it reads the recipe embedded in the binary (with the user's `recipe:` merged over it), converts, and writes the manifest with what it used. The result is kept in this machine's cache, and that run and later ones load it by its manifest, just as they would load a fetched one. The same happens when the user's `format` (`models.yaml`'s `format`, `settings.format`, `--format`) names a format no pinned export has: the run converts in that format and keeps it in the cache. A build is the only place a recipe value turns into bytes.

## What the export records

The manifest (`llm.Manifest` for programs converted from the architectures, the manifest of each image or audio export, `iron.Manifest` for AMD) gets a `build` section, written by whatever converted it. An export with one manifest per part (Ming-Image, MOSS) writes a `build` section in each part's manifest, describing that part only, so that a part can be made again or replaced without touching the others:

```json
"build": {
  "version": 1,
  "convert": {"format": "lut6", "quant": "kmeans-minmax", "format_for": ["lm_head=lut6r"]},
  "parts": {"dit": {"format": "lut8"}, "vae": {"format": "fp16"}},
  "prebuilt": {"archs": ["h14g", "h15g"], "device": ["text_encoder", "vae_decoder"]},
  "rewrites": {"sin": "series"}
}
```

- `convert` is the recipe values that were used, as written (merged with the user's), together with the values the code chose when the recipe gave none. It is a record of what was done. A run reads only what it needs to build the graph: each part's format (some host code depends on it, such as the tables and the experts' rows), the split (`group`, the program list), chunk sizes (`qchunk`) and the rewrites. `quant` and the `format_for` rules are not read at run time. They are kept so that the export can be inspected, compared and rebuilt.
- A part whose `build` gives no format is fp16. Parts that have no choice of format (multimodal encoders, VAEs, the TTS's depthformer and codec, MOSS's DAC) do not write one, and a run reads them as fp16.
- `prebuilt` is decided when the export or its prebuilt entry is made. A chip for which the recipe says not to trust prebuilt programs either has none made, or is left out of `archs`. `BONSAIAI_COREAI_PREBUILT=any` still overrides this.
- `entry.json` keeps recording where the export came from (its source, the files' SHA-256, version, lowering) and does not copy the manifest. The digest of the files covers the manifest, so a pin fixes the `build` section too.
- An export made before the `build` section exists is read as it is read today: its name and the code's defaults. The fallback is only for exports already pinned. Once they are re-pinned, it is removed.

## Version tolerance

- A run reads two versions: the manifest's format (`build.version`, and the existing `AttnVersion`, `lowering` and `AMDExportFormat`) and the model's `targets` version, through the pin. A new binary reads every manifest format it knows. A format it does not know means "make or fetch another", never "guess".
- Changing a recipe does not change running exports. The rule "change the recipe, bump the version" ([../model-recipes.md](../model-recipes.md)) stays, because it decides whether a build makes a new export. It no longer decides whether a run can read an existing one.
- Code that only runs exports must read a field from the manifest instead of recomputing it. When run-time code adds a requirement (a new program, a new input), the manifest format version goes up and older exports are made again. This replaces the hidden dependency "the export was made with the recipe that is embedded today".

## Moving there

Today's run-time reads of the recipe, and what replaces each:

| Today | Replacement |
|---|---|
| `chat.RecipeValue(…, "format")` to name the export (`chat/model.go`, `embed.go`, `speech`, `transcribe`, `systemone`, `sfx`, `music`, `supertonic`, `ai/speech/engine`, `ai/sound/engine`) | The pin finds the export, and the manifest gives the format. Only the build computes the name |
| `chat.RecipeInt` / `RecipeInts` for the shape of the programs: the TTS's `cache`, `seqs` and `codec_frames`, d1's `seqs`, MOSS's `dit_group` | The manifest's `build` (the programs it holds and their lengths). AMD already reads MOSS's `group` from the export's `model.json` |
| `quant`, `format_for`, `mtp_format` in the same functions | Only on the build path (convert when missing) |
| `FromRecipe` for images (`flux2klein`, `flux3klein`, `anima`, `ming`, `ai/imagegen/engine/anima.go`): `group`, `qchunk`, per-part formats | The image manifest's `build`. `FromRecipe` is called only when converting |
| `prebuiltTaken` (`apple.prebuilt`, `archs`, `Left`) | The export's `build.prebuilt` |
| `prep/coreai.go` (sfx: the recipe's rewrites by chip) | Rewrites are in the name and in `build.rewrites`. The run picks this chip's export by its pin |
| `sharedexport.go` `sourceKey`, `qnnprebuilt.go` recipe fingerprint in the key | Keys are for building and sharing what was built. They may read the recipe. A run that has a pin never builds them |

Order: first exports pinned on Apple (`bonsaiai-dev models pin` for Core AI, in progress), then the `build` section in the converters, then the run-time readers one package at a time, and last the test below.

Test: `TestRunDoesNotReadRecipes` builds the run-time packages with an empty embedded recipe file and loads a pinned export of each kind from `testdata`. A static check (as `TestAppleCodeNamesNoOtherNPU` does) keeps `recipe.Get`, `RecipeValue` and `FromRecipe` out of the run-time files.

## Open questions

- The Core AI `CodeHash` excludes run-time-only files. Once runs stop reading recipe values, those files can no longer change an export, and the exclusion list can be simplified.

## Not adopted

- **Embedding a copy of the recipe in the export and reading it at run time.** The run would still interpret recipe keys, and their meaning changes with the code. The manifest records results (formats, splits) in its own versioned format.
- **Putting quantization in `models.yaml`.** It would make `models.yaml` a second recipe and bring back the mismatch between what was chosen and what was made. `models.yaml` chooses between exports, and each export says what it is.
- **Dropping the pins once exports carry `build`.** The pin says which export a release takes and trusts; `build` says what an export in hand is. Without pins, a run would compute names from the recipe again, or pick among exports with the same `build` (made by other tool versions, or rebuilt) and switch silently to bytes nobody tested when a new one appears; the digest is also what keeps a rewritten `vN` folder out, which `build`, being inside the export, cannot. `memory`, `bytes` and `disk` are measured on the pinned export. What `build` does remove: computing names at run time, and reading `targets` at run time (it stays for builds). The pin's folder becomes a hint; the digest decides. Unpinned exports remain for `develop: true` models and this machine's own conversions.
