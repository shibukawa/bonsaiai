---
title: Model definitions
description: One file of your own — your models.yaml — adds models, changes and removes Bonsai AI Engine's, carries their conversion recipes, and builds on existing models with extends.
sidebar:
  order: 3
---

Which models exist, what each use picks, and how each model is converted are not in the code: they are definitions. **You write one file**, `~/.config/bonsaiai/models.yaml` (Windows `%LOCALAPPDATA%\bonsaiai\models.yaml`), with only what changes: it is laid over Bonsai AI Engine's own definitions, which every command and app reads.

## One file, everything in it

```yaml
# ~/.config/bonsaiai/models.yaml
version: 1
models:
  # a model of your own, built on one Bonsai AI Engine has: its fields, and its recipe with your changes
  gpt-oss-small:
    extends: gpt-oss-20b
    tag: small                    # joins the family: -m gpt-oss:small
    memory: {amd: 6.0}           # what you measured on your machine
    recipe:                       # how it is converted, in the same file
      amd:
        args: [iron_gptoss_lm:GptOss, "{in}", "{out}", --max-seq-len, "4096", --prefill-chunk, "256", --expert-places, "8", --host-route]

  # a fine-tune from Hugging Face (bonsaiai-dev models new writes this for you)
  lfm3-1.7b-ja-distill:
    extends: LFM3-1.7B
    from: hf:acme/lfm3-1.7b-ja-distill@<commit>

  # Bonsai AI Engine's own models: one field changed, or one removed
  LFM3-1.7B:
    memory: 9.5
  Qwen3.6-35B-A3B:
    remove: true                  # no use, family or name picks it here

categories:                       # what a use picks, by the machine's memory
  translate:
    picks:
      - {machine: 8, model: plamo-3-translate-2b}   # replaces the 8 GB column only

aliases:                          # wherever the left is picked, the right runs
  LFM3-1.7B: lfm3-1.7b-ja-distill
```

## extends

`extends: NAME` builds a model on another one, like `extends` in Docker Compose:

- **Its fields** come from the other model: where it is from (unless you give `from`), its kind, family, features, license, memory, how it runs. Its `tag` and its files' hashes (`sha256`) do not: a model joins the family only when you give it a tag, and by its name it always runs.
- **Its recipe** comes too: without a `recipe:` of its own, its conversion is the other model's. With one, yours is laid over it: tables merge key by key, lists (like `args`) are replaced whole, values only when you write them.
- A model can extend a model that extends another; each layer goes over the one below.

What needs code (an architecture Bonsai AI Engine does not have, an unknown tokenizer, an export script it does not have) is an error when the definition is read or the model is made: [Add a model](/bonsaiai/ai-dev/add-a-model/) tells it before anything is written.

## Uses, picks and aliases

- `categories.USE.picks` replaces a use's pick column by column (`machine: 8`, `16`, `24`), and `{machine: N, remove: true}` drops a column.
- An alias swaps a model everywhere it would be picked (a use, a family's tag, `-m`, an API request) without rewriting the uses: a model of your own takes the place of a built-in one in one line.

## Where definitions can come from

Each one is laid over the ones before it:

1. Bonsai AI Engine's own, embedded
2. The machine's: `/etc/bonsaiai/models.yaml` (macOS `/Library/Application Support/bonsaiai/`, Windows `%ProgramData%\bonsaiai\`)
3. The user's: `~/.config/bonsaiai/models.yaml`
4. `BONSAIAI_MODELS` (files separated by `:`), or a command's `--models FILE`
5. An app's own, given in code (`ai.Definition`)

Inside the repository Bonsai AI Engine keeps its definitions in two files, `models.yaml` (what running needs) and `model-recipes.yaml` (what making the conversions needs); they are read as one. Yours need not be split: a model's `recipe:` goes in its definition. (A separate recipe file also works, next to your `models.yaml` or in `BONSAIAI_RECIPES`.)

## See the result

```sh
bonsaiai-dev models check                       # the files read, in order
bonsaiai-dev models check gpt-oss-small         # its definition and recipe, merged, as one models.yaml
```

Like `docker compose config`, it shows what every command will read. `bonsaiai-chat models` and the other commands' `models` show what each name picks on this machine.

Every field is documented at the top of [models.yaml](https://github.com/shibukawa/bonsaiai/blob/main/models.yaml); the design is in [docs/model-table.md](https://github.com/shibukawa/bonsaiai/blob/main/docs/model-table.md) and [docs/model-recipes.md](https://github.com/shibukawa/bonsaiai/blob/main/docs/model-recipes.md) (Japanese), section 8 for your layer.
