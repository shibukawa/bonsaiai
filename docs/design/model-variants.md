# Taking in derived models: what is done with each shape

[日本語](model-variants.ja.md)

Status: design (2026-12-10); nothing is built. `inspect → new → verify → build` of
[model-import](model-import.md) takes only a repository with safetensors and config.json. This
file looks at how derived models (fine-tunes, adapters, quantizations, merges) actually lie on
Hugging Face, and decides which shapes are taken, how, and which are not.

## 1. What was looked at (2026-12-09)

For the 15 built-in bases (the four LFM3, d1-2B, gemma-4-E2B-it, gpt-oss-20b, Qwen4-35B-A3B, the
two Qwen3, the three PLaMo, whisper-large-v3-turbo, cohere-transcribe-2.0), the Hub's
`base_model:{finetune,adapter,quantized,merge}:REPO`, up to 100 of each by downloads: 2,520
repositories.

| The weights a repository holds | Count | Most among |
|---|---|---|
| safetensors and config.json | 1,119 | 76 % of finetune, 82 % of merge |
| GGUF alone | 604 | 49 % of quantized |
| a LoRA adapter alone | 454 | 61 % of adapter |
| safetensors in subfolders only | 71 | |
| ONNX, LiteRT, Core ML, RKLLM, npz, `pytorch_model.bin` | about 110 | quantized |
| no weights found | 138 | |

`models inspect` over 595 of those with safetensors and config.json (the first 20 of each base
and relation): a definition is enough 259, the chat template or special tokens differ 59, code is
needed 274, the network failed 3. Why they stopped:

| Reason | Count | What it is |
|---|---|---|
| quantized safetensors | over 100 | MLX (other shapes or names), bitsandbytes (flat, one column), GPTQ, AWQ, compressed-tensors, NVFP4, EXL3 (the linears under other names) |
| another chat template | about 85 | upstream changed it later (Gemma 4: 30; one line of LFM3 and d1: 25), Unsloth's fixed template (gpt-oss: 8), CRLF line ends, a format of its own (few) |
| no tokenizer file | 47 | Qwen4 (`tiktoken.model` and `tokenizer-compat/`), Whisper (`vocab.json` and `merges.txt` only) |
| another structure | about 30 | `qwen3_moe`, InternVL, rerankers: models that use the base as a part |
| a config setting | 27 | 11 are gpt-oss saved again in bf16 (`quant_method ""`) |
| a vocabulary made anew | 11 | Whisper cut to 16,384 or 32,768 tokens, the special tokens' ids moved |
| a part only | a few | the vision encoder alone, the codec alone |

Also found:

- What passes inspect may not convert for AMD. 22 of the 63 read as Gemma 4 were saved without
  `k_proj`, `v_proj` and `k_norm` of the 20 layers that use another layer's keys and values, and
  IRON's loader stops on them (the Go check says 0 missing)
- Built-in bases stop in inspect themselves: `CohereLabs/cohere-transcribe-2.0` (the tokenizer's
  normalizer) and `Qwen/Qwen4-35B-A3B` (no `tokenizer.json`). A run reads them the structure's
  way (`cohereasr/vocab.go`, qwen4's `tokenizer-compat/`). So none of Cohere's 21 and Qwen4's 54
  derived repositories passes
- A machine of AMD's or Apple's NPU with no source written back to does not read the user's
  `models.yaml` (`chat.LoadModelsWith` skips the definition files under the condition that skips
  the recipes)

## 2. Decisions

1. **What a repository holds is what its author released.** A file it lacks is not borrowed
   from the base unasked. Only files the user puts here and names in the definition fill in, and
   the definition and its hashes say which
2. **Compare with what the structure uses in a run, not with the text at the pinned commit.**
   The tokenizer is read the structure's way; the chat template is compared with the set of
   versions checked to be the same format
3. **What passes inspect converts for every target.** A target's loader asks for no tensor
   inspect did not ask for
4. **What is not taken is named.** Not "197 tensors mismatched" but "MLX, 4 bit; the weights it
   was made from: REPO"

## 3. Files laid over a repository (`files`)

```yaml
models:
  security-gemma-4-e2b:
    extends: gemma-4-E2B-it
    from: hf:entrick/Security-SLM-Gemma-4-E2B-it-GGUF@3da5e4f…
    files: ./security-gemma-4-e2b/        # relative to this definition file
    sha256:
      security-gemma-4-e2b-it.Q4_K_M.gguf: …
      config.json: …                       # the files laid over too
      tokenizer.json: …
```

- `files` is a folder. A file in it lies over the repository's file of the same name (path): one
  the repository lacks is added, one it has is replaced
- `from` may be left out: the folder holds the whole checkpoint (trained here). The `from` of
  `extends` is not inherited then
- Every file laid over is in `sha256`; verify and the conversions fail on one whose hash differs.
  A conversion's fingerprint takes, besides the repository's commit, the digest of the files laid
  over (their paths and SHA-256)
- A reader sees one folder: `import/view/NAME-DIGEST/` of the cache, links to the repository's
  files and to those laid over. The Go conversions and AMD's exporter (`{in}`) both read it, so
  no target knows about the layering
- In a source and in `models pack` the folder goes as `original/NAME/files-DIGEST/`: the
  definition and its files travel together
- Nothing is taken from the base by itself. A scaffold is an explicit command:

  ```
  bonsaiai-dev models files init NAME --from gemma-4-E2B-it config.json tokenizer.json tokenizer_config.json chat_template.jinja
  ```

  It copies them from the base's pinned commit, writes `files` and `sha256`, and notes "from
  gemma-4-E2B-it@COMMIT" in the entry
- inspect gets a fourth verdict for a missing file: **files are needed** (exit status 4), with
  the names and the command above

This takes: the config and tokenizer of a repository with a GGUF alone (section 5), a repository
without a tokenizer, a chat template of the user's choice (`chat_template.jinja`; 4.2).

## 4. Comparing as a run reads

### 4.1 The tokenizer

`modelimport.view` reads `tokenizer.json` or `tokenizer.jsonl` only. A structure says where its
files are:

```go
// Files maps the names bonsaiai reads to where a release of the structure has them
// (qwen4: tokenizer.json is tokenizer-compat/tokenizer.json).
Files func(names []string) map[string]string
// Vocabulary reads the token texts when the tokenizer is not one internal/tokenizer loads
// (cohere-asr: decode only).
Vocabulary func(dir string) ([]string, error)
```

- `qwen4` gives the mapping of `qwen4.deriveFiles`. inspect, verify and section 3's folder use
  the same one
- `cohere-asr` only decodes, so "each fixed text comes back" becomes "the vocabulary is the
  base's"
- The old format (`vocab.json` and `merges.txt` alone) is not read: "files are needed", and the
  user lays a `tokenizer.json` over

### 4.2 The chat template

A run writes the structure's format in Go (`chat.TemplateFor`) and never the repository's
template. The comparison is there to tell whether the model was trained on the structure's format.

- Before comparing: line ends to LF, trailing blanks and final empty lines dropped. Comments
  (`{#…#}`) stay (Unsloth's templates differ by more than comments)
- The base model lists the versions checked to be the same format:

  ```yaml
  gemma-4-E2B-it:
    templates:                 # SHA-256 after the normalization; checked to write what the structure's format writes
      - {sha256: …, from: "google/gemma-4-E2B-it@4adf157", note: the pinned commit}
      - {sha256: …, from: "google/gemma-4-E2B-it@NEWER", note: "format_parameters got filter_keys"}
      - {sha256: …, from: "unsloth/gemma-4-E2B-it@d36bdd3"}
  ```

  The same as any of them is "the same". `extends` inherits the list; a user's file may add
- The check is `bonsaiai-dev models template check NAME hf:REPO[@REV]`: `tools/ref`
  (Transformers) renders fixed conversations with that template (with and without a system
  message, several turns, a tool call and its result, thinking on and off) and compares with
  what `chat.TemplateFor` writes. The same: `--write` adds the line above. Python is needed for
  this check only; inspect compares hashes
- None of them: exit status 3 as now, and `new --force` as now. A user who chooses the template
  lays `chat_template.jinja` over and runs `template check` on it

## 5. GGUF

A repository with a GGUF alone is the shape its author chose, so the weights are read as they
are. The config and the tokenizer are the user's, by section 3.

```yaml
    weights: security-gemma-4-e2b-it.Q4_K_M.gguf   # one of the quantizations a repository lists
```

- `Arch.GGUFName` and `GGUFShape` per structure (lfm3 only today), added in order of how many
  derived repositories there are: gemma4, qwen3, gptoss
- `internal/gguf` dequantizes the K formats too: Q4_K, Q5_K, Q3_K, Q2_K (Q6_K is there). A
  Q4_K_M file mixes Q4_K and Q6_K
- inspect reads the GGUF's header alone (a range): the tensors' names and shapes against
  `llm.Inventory`, `general.architecture` against the structure, `tokenizer.ggml.tokens` against
  the vocabulary of the `tokenizer.json` laid over. The last stops a wrong tokenizer
- It is dequantized once into the cache (the derived checkpoint of section 6), which AMD's
  exporter reads
- 4 bits dequantized and quantized again for the NPU lose more than the original did. `new`
  says so in the entry; until `models try` gives the KL against the base, there is no number

## 6. LoRA adapters

### 6.1 What was looked at (2026-12-10)

`adapter_config.json` of the 454 repositories with an adapter alone (440 could be read), and the
header of `adapter_model.safetensors` of 83 (up to 10 a base).

| Looked at | Found |
|---|---|
| `peft_type` | LORA 427, ADALORA 2, kinds of their own 3, none 8 |
| `r` | 16: 171, 32: 131, 64: 63, 8: 47 |
| the scale `lora_alpha / r` | 2: 347, 1: 64 |
| `use_rslora` / `use_dora` / `bias` other than none | 29 / 1 / 1 |
| `rank_pattern` / `alpha_pattern` given | 13 / 7 |
| `target_modules` | mostly a list of last names (`q_proj`), 80 a regular expression, a few lists of whole module paths. `exclude_modules` 14, `layers_to_transform` 4 |
| `target_parameters` (the weights of a MoE's experts themselves) | about 20 (gpt-oss, Qwen4) |
| `modules_to_save` | 13 (routers, gates, classifier heads, `embed_tokens`) |
| `trainable_token_indices` | 6 (the embedding rows of a few tokens trained) |
| `base_model_name_or_path` | the base's repository itself 372, Unsloth's copies 29 (25 of them the 4 bit one), a local path 31, others 8 |
| where they lie | the config in a subfolder 71, several adapters in one repository 85, `checkpoint-N/` 28 |
| files beside them | `tokenizer.json` 236, `chat_template.jinja` 212, `added_tokens.json` 54 |
| size | median 127 MB (0.4 MB to 7.4 GB) |
| tensor names (of 83) | `base_model.model.<module path>.lora_A.weight` and `.lora_B.weight` in 81, without `.weight` in 2. No adapter name (`default`) in them. 94 % F32 |
| tensors other than LoRA's (of 83) | 4: a router's weight and bias, a classifier head, `trainable_tokens_delta` |

So: a plain LoRA (2-D linears, the scale `alpha/r` or `alpha/sqrt(r)`, no bias, no module saved
whole) is about 390 of the 440. A tensor's name without `base_model.model.` and with
`.lora_A.weight` turned into `.weight` is the name the structure reads: no mapping per structure.

### 6.2 The definition

```yaml
models:
  lfm3-1.7b-support:
    extends: LFM3-1.7B
    adapter: hf:acme/lfm3-1.7b-support-lora@COMMIT     # from stays the base's
    sha256: {adapter_model.safetensors: …}
  # a folder of the repository (checkpoint-500/, one of several)
  whisper-ja-lora:
    extends: whisper-large-v3-turbo
    adapter: {from: hf:acme/whisper-ja@COMMIT, folder: checkpoint-500}
```

- `models new` writes this for a repository with `adapter_config.json` and no whole weights,
  the base from `base_model_name_or_path` (and `same_as`, below)
- Several adapters: inspect lists them and stops; `--folder` chooses. None is taken unasked
- Only the adapter is downloaded (127 MB at the median). The base's checkpoint is the base
  model's own

### 6.3 What inspect checks

- `adapter_config.json`: `peft_type` LORA. Read: `r`, `lora_alpha`, `use_rslora`,
  `rank_pattern`, `alpha_pattern`, `fan_in_fan_out`. A setting of "not taken yet" below stops it,
  named
- The base: `base_model_name_or_path` is the base's repository or one of its `same_as`. With a
  local path (31) it looks at the card's `base_model` and goes on only when the user wrote
  `--extends` (the entry notes "the adapter names its base as PATH")
- The header: every pair of `lora_A` and `lora_B` falls on a tensor the structure reads, or one
  known not to be read (a tower that is not converted). `B: [out, r]` and `A: [r, in]` fit its
  `[out, in]`. One name that falls on nothing stops it
- A tokenizer and a chat template in the adapter's repository are compared with the base's as in
  section 4. Added tokens stop it (the embeddings have rows the base lacks)

A base names the repositories of the same weights:

```yaml
gemma-4-E2B-it:
  same_as: [unsloth/gemma-4-E2B-it, unsloth/gemma-4-E2B-it-unsloth-bnb-4bit]
```

Adapters made with Unsloth name the 4 bit base. Adding them to the base at full precision is
what Unsloth and PEFT's `merge_and_unload` do.

### 6.4 The sum

- For each tensor: `W' = W + s·B·A`, `s` being `alpha/r`, or `alpha/sqrt(r)` with `use_rslora`,
  `r` and `alpha` those of the module where `rank_pattern` and `alpha_pattern` give them;
  transposed with `fan_in_fan_out`
- Computed in fp32, written in the type of the base's checkpoint (bf16), in Go
  (`internal/llm/lora`). The product is one `[out, in]` matrix a layer, 6144 × 1536 for the
  largest, Gemma 4's MLP
- The check: a tool in `tools/ref` makes the same with PEFT's `merge_and_unload`, compared
  tensor by tensor (within 1 ulp of bf16). Python is needed for this check only
- What comes out is a derived checkpoint (below) that passes `llm.Inventory`; from there it is a
  fine-tune like any other

### 6.5 In what order

| Step | Taken | Of the 440 |
|---|---|---|
| 1 | a plain LoRA over 2-D linears (rsLoRA and `r` and `alpha` by module included) | about 390 |
| 2 | `modules_to_save` replacing whole tensors, `trainable_token_indices` (the vocabulary not grown) | about 20 |
| not yet | a LoRA over a MoE's experts (`target_parameters`: the experts of gpt-oss and Qwen4 are MXFP4, to be unpacked, added to and packed again), DoRA, AdaLoRA, a LoRA over a convolution's kernel, trained biases, kinds of their own | about 30 |

### 6.6 Not done

- Adding an adapter in a run (one export of the base, adapters switched). An export for an NPU
  has its weights quantized and baked in, so each adapter needs a conversion of its own, the size
  of the base's
- Several adapters added in order (section 11)

### Derived checkpoints

Dequantizing a GGUF and adding an adapter are both one step, "make the safetensors the structure
reads from the files as released". They go on the mechanism of Qwen4's `DeriveMXFP4`
(`bonsaiai_mxfp4` in config.json, `llm.DeriveVersioned`):

- In the cache at `derived/NAME/KIND-DIGEST/` (`KIND`: `gguf`, `lora`), the digest from the
  SHA-256 of the files it is made from and the version of the step
- config.json gets `bonsaiai_derived: {kind, from, files, version}`. A conversion's `build.json`
  copies it, so an export says what it was made from
- The Go conversions could read through a layered `llm.Weights`, but AMD's exporter reads a
  folder, so every target reads this folder (the same weights for all)
- Not put in the sources (made again from the files). It is as large as the base (3.5 to 10 GB),
  so it is removed once this machine's conversions are made, and made again when needed (a new
  version of the recipe, another target). `models verify` makes it, then runs
  `llm.Inventory` on it
- A MoE's derived model saved with its experts in bf16 goes through the same step (`KIND`:
  `mxfp4`): the experts packed in MXFP4 again (what `bonsaiai-dev mxfp4` does for Qwen4). With
  gpt-oss every derived model that rewrites weights (those with the refusals taken out, among
  others) has this shape: besides the 11 that say `quant_method ""`, some keep the MXFP4 config
  over bf16 weights (`ArliAI/gpt-oss-20b-Derestricted`, `wangzhang/gpt-oss-20b-abliterated`: 9
  safetensors, 41.8 GB). Packed expert by expert: one whose bf16 values are those of the base's
  MXFP4 unpacked takes the base's codes and exponents as they are (weights only unpacked go back
  to what they were). Only the others are rounded to 4 bits again, and how many they were is
  written in `bonsaiai_derived` and in the entry. Those are not at the base's accuracy (`models
  try` measures it). Which of the experts a derived model that rewrites weights really changes
  has not been looked at yet (it takes reading the 41.8 GB)

## 7. What is not taken

inspect tells these apart from config.json and the headers, and says what each is and, where
there is one, what to take instead (exit status 2 as now, the kind in the JSON's `reason`).

| Told by | It says |
|---|---|
| config.json's `quantization` (MLX), `quantization_config` (bitsandbytes, GPTQ, AWQ, compressed-tensors), EXL3's tensor names | "quantized with FORMAT, not read; the weights it was made from: `base_model`" |
| most of the structure's tensors missing, one part (vision, audio, codec) whole | "a part of the model only" |
| a vocabulary of another size than the base's | "the vocabulary was made anew; no difference over the base describes it" |
| ONNX, LiteRT, Core ML, RKLLM alone | "a conversion for another runtime; the weights it was made from: `base_model`" |

Quantized safetensors are not dequantized. Unlike a GGUF released alone, each is a form made for
distribution from a repository at full precision, which is there.

## 8. The targets' loaders

- `Model.Tensors` says in one place what a structure reads. A target's loader (IRON's
  `load_state_dict` for AMD) asks for no more
- gemma4: the loader of `tools/amd/iron_gemma4ple.py` fills `k_proj`, `v_proj` and `k_norm` of
  the layers that use another layer's keys and values with zeros when they are missing (IRON
  drops them right after loading). An export from a checkpoint that has them should be the same
  bytes: checked by exporting before and after with the same arguments and comparing the SHA-256
  of every file. `gemma-4-E2B-it`'s ToolsHash changes, so its version goes from 6 to 7: done with
  the next round of pins
- MoE (gptoss, qwen4): inspect looks at the experts' format too. Today it does not count the
  experts' tensors (a model derived from gpt-oss shows as 1.80B) and passes 96 bf16 expert
  tensors as unused, 0 missing. The header tells MXFP4 experts (`_blocks` and `_scales`) from
  bf16 ones; bf16 is "to be packed again" and goes to a derived checkpoint
- A test: per structure, a sparse checkpoint with the tensors of `Model.Tensors` alone (headers
  and zero weights), through the loading of AMD's exporter. It runs where IRON is installed

## 9. Readers and their own definitions

- `chat.LoadModelsWith` reads the machine's file, the user's file, `BONSAIAI_MODELS` and
  `--models` on a machine that reads no recipes too. Only the recipes are skipped
  (`model-recipes.yaml` and a definition's `recipe:`)
- A reader asked for a model that needs converting (no export pinned) says: "this machine
  converts nothing; add a source written back to
  (`bonsaiai config add model-source 'file:///…?writeback=true'`)"
- `models package NAME` with no target makes this machine's NPU's

## 10. Order

By count and size. Each can ship alone.

| | What | For | Size |
|---|---|---|---|
| 1 | section 9: a reader reads its own definitions | every user who adds a definition | small |
| 2 | 4.1: the tokenizer the structure's way | all of Cohere's and Qwen4's derived repositories (75, none passes now) | small |
| 3 | 7: naming what is not taken | how about 140 of the 274 stops are told | small |
| 4 | 4.2: normalized templates against checked versions | most of the about 85 that stop with 3 | medium (the check in `tools/ref`) |
| 5 | 3: `files` | repositories without a tokenizer; needed for GGUF | medium |
| 6 | 8: gemma4's loader | one in three of Gemma 4's | small, with a version and new pins |
| 7 | 6: derived checkpoints and LoRA | the 454 with an adapter alone | large |
| 7' | 6 and 8: inspect tells a MoE's experts' format, bf16 packed in MXFP4 again | gpt-oss's derived models that rewrite weights (every one with the refusals taken out) | medium (Qwen4's `DeriveMXFP4` for gptoss) |
| 8 | 5: GGUF (names for gemma4, qwen3, gptoss; the K formats) | the 604 with a GGUF alone | large |

LoRA comes before GGUF: it is added to the base at full precision, so no question of accuracy
comes with it, and the step can be checked against PEFT.

## 11. Not decided

- How the folder of `files` is shared in a source (`original/NAME/files-DIGEST/`, and how it
  stands beside the repositories' locks)
- Whether a `chat_template.jinja` laid over is used in a run. Not in this design: a run writes
  the structure's format alone, and a fine-tune of another format is in no checked version and
  stops with 3. Running a model trained on another format needs something that reads Jinja in Go
- Who keeps `same_as` (Unsloth has about three copies of each base)
- Several adapters added in order, an adapter over an adapter
