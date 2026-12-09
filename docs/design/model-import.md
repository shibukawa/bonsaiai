# Bringing in a model

[日本語](model-import.ja.md)

A model whose structure bonsaiai already runs (an architecture of `internal/llm/archs`, a
tokenizer it reads, a chat format it knows) is added by a definition alone: `models.yaml` and its
recipe, no code ([model-table](../model-table.md), [model-recipes](../model-recipes.md)). The
`bonsaiai-dev models` commands below run that as one cycle, each step telling the next:

```
inspect ─▶ new ─▶ verify ─▶ build ─▶ try ─▶ pack
no weights  the     the files   each      what was   the definition
downloaded  entry   as they     target's  built, on  and the packed
                    are         export    the NPU    exports, to hand out
   │
   └─ code needed: stop, the port-architecture skill
```

| Step | Command | State |
|---|---|---|
| Whether it runs, and the models like it | `models inspect hf:OWNER/NAME[@REV]` | built |
| The definition's entry | `models new hf:OWNER/NAME --extends NAME\|auto` | built |
| The merged definition and recipe | `models check NAME` | built |
| The tokenizer, the chat format, the checkpoint as they are | `models verify NAME` | built (the run on the CPU not yet) |
| The conversions for this machine's targets | `models build NAME` (`models package`) | `models package` |
| Accuracy, memory and speed on the NPU, written back | `models try NAME [--write]` | not built |
| A folder or a file to hand out | `models pack NAME -o DIR [--archive]`, `models add` | not built |
| Where each model stands | `models status [NAME]` | not built |

The CLI does what is checked and measured, the same way each time; the `add-model` skill (not
written yet) talks with the user (the machine's memory to fit, the error allowed, local or a pull
request) and runs the commands. A model that needs code goes to the port-architecture skill.

The repository is written `hf:OWNER/NAME[@REV]`, or as the URL of its page that a browser shows (`https://huggingface.co/OWNER/NAME`, with `/tree/REV`, `/blob/REV/FILE` or `/resolve/REV/FILE`; `hf.co` and `HF_ENDPOINT`'s host too).

Repositories without safetensors and config.json (GGUF alone, a LoRA alone, quantized) are in
[model-variants](model-variants.md) (design).

Scope: the models config.json describes (chat, embedding, transcription: `llm.Detect`). ONNX
models (vision, sound) are reported as not inspected.

## inspect

Reads no weights: `/api/models/REPO/revision/REV?blobs=true` (the commit, the files with their
sizes and LFS digests, the card's `license` and `base_model`), `config.json`, the tokenizer's
files, `tokenizer_config.json` / `chat_template.jinja`, and the safetensors headers by Range
requests. The files are kept under the cache root's `import/hub/OWNER/NAME/COMMIT`.

| Check | How | When it fails |
|---|---|---|
| Architecture | `llm.Detect` | needs code: port-architecture |
| config | `Arch.LoadConfig` (an unknown setting is an error) | needs code: port-architecture |
| Tensors | the headers against `Model.Tensors` (`llm.Inventory`) | needs code, or another checkpoint layout |
| Tokenizer | `tokenizer.Load` | needs a tokenizer |
| Chat format | the template's text against the model it extends | stops with the difference |
| Special tokens | the added tokens (id, text) against the model it extends | stops with the difference |

The verdict is one of: a definition is enough; code is needed (and which skill); the chat format
or the special tokens differ (shown). The exit status tells them apart (0, 2, 3).

**Models like it**: the models of the definitions of the same architecture (their own config.json,
at the revision they pin), ranked by: the card's `base_model` naming the model's repository, the
same tokenizer (the same ids for the fixed texts), the same chat template, the same width and
layers, the same owner. The first is what `new --extends auto` takes.

**Size**: the parameters the headers hold; memory and bytes estimated from the model it extends,
by the ratio of the parameters.

## new

Writes the model's entry as differences over the model it extends, then reads the definitions
with it (an error puts the file back) and shows `models check NAME`:

```yaml
  lfm3-1.7b-ja-distill:
    # bonsaiai-dev models new, hf:acme/lfm3-1.7b-ja-distill (2026-12-02)
    extends: LFM3-1.7B
    from: hf:acme/lfm3-1.7b-ja-distill@<commit>
    sha256: {model.safetensors: ...}
    about: "acme/lfm3-1.7b-ja-distill (extends LFM3-1.7B)"
```

- Into the user's file (`~/.config/bonsaiai/models.yaml`, made with `version: 1` when missing),
  or `--to FILE`. `--dry-run` prints the entry. A model of that name already there is an error
- A chat template or special tokens not those of the model it extends stop it (exit status 3); `--force` writes it all the same, the differences in a comment: bonsaiai runs it with the chat format of its structure
- No `tag` unless `--tag`: a model with a tag joins its family, and the family's pick without a
  tag could become it. By its name it always runs
- `license` when the card's differs from the model it extends (`class` from the SPDX id when known,
  else left for the user to write); `memory` and `bytes` when the parameters differ by more than
  5%, marked as estimated
- The recipe is the model it extends' (no `recipe:`): its exports are made by it

## verify

On the files as they are, before any conversion: the tokenizer's files and the chat template
(small), then the checkpoint (`chat.FetchWeights`, checked against `sha256`; `--no-weights` skips it).

- Tokenizer: loads; each fixed text (Japanese, English, Chinese, code, emoji, runs of spaces)
  decodes back to itself; the same ids as the tokenizer of the model it extends, else the first
  text and position that differ
- Special tokens and chat template: as inspect
- Checkpoint: `llm.Inventory` on the files downloaded (0 missing, 0 mismatched)
- Not yet: answering a few prompts on the CPU. `bonsaiai-dev check` compares with PyTorch layer by
  layer where it is installed

## build, try, pack (not built)

- **build** is `models package NAME[/TARGET]`: the recipe's exports for the targets this machine
  makes
- **try** runs what was built on this machine's NPU: fixed prompts, next-token agreement and KL
  against the reference (fp16 on the CPU; the limits of model-table 5.4, `--max-kl`), memory,
  tokens/s, the targets not checked here. Short of the limit it prints one change to try (a
  recipe's format). `--write` writes memory and bytes back, with the machine, the day and the
  values in a comment
- **pack** writes a folder in the layout of a source, which works as one
  (`BONSAIAI_MODEL_SOURCE=file:///…`):

  ```
  DIR/NAME/
  ├── models.yaml        the entry, its recipe, the values measured, the exports pinned (as models pin)
  ├── README.md          inspect, verify and try's results, the license, the NPUs checked
  └── converted/NAME/TARGET/EXPORT/vN/{entry.json, files.tar.zst}
  ```

  `--archive` puts it in one `NAME.bonsaiai.tar` (not compressed again: the packs are zstd).
  `models add DIR|FILE|URL` merges the entry into the user's file and adds the folder as a
  source. The same folder goes to a shared source (`models push`) or Hugging Face (`models hf push`)
- **status** reads `import/NAME/` of the cache root, where each step writes what it found: which
  steps are done, for which targets
