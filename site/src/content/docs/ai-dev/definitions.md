---
title: Model definitions
description: models.yaml and model-recipes.yaml — where they are, how the layers combine, extends, a model's own recipe, aliases and picks, and how to see the result.
sidebar:
  order: 3
---

Which models exist, what each use picks, and how each model is converted are not in the code: they are in two YAML files. BonsaiAI embeds its own, and files of yours change them, written as differences only.

| File | What it holds |
|---|---|
| `models.yaml` | the models (where they come from, their license, memory, features), the uses and what they pick by memory, aliases |
| `model-recipes.yaml` | how each model's conversion is made for each NPU (the formats, the export's arguments, the version) |

## The layers

Each layer changes the ones before it:

1. BonsaiAI's own files (embedded)
2. The machine's: `/etc/bonsaiai/` (macOS `/Library/Application Support/bonsaiai/`, Windows `%ProgramData%\bonsaiai\`)
3. The user's: `~/.config/bonsaiai/` (Windows `%LOCALAPPDATA%\bonsaiai\`)
4. `BONSAIAI_MODELS` (and `BONSAIAI_RECIPES`), or a command's `--models FILE`
5. A model's own `recipe:`, written in its definition

A later layer changes only the fields it writes: tables merge key by key, lists are replaced whole. An app can also bring definitions of its own (`ai.Definition`).

## Add or change a model

```yaml
# ~/.config/bonsaiai/models.yaml
version: 1
models:
  my-gptoss:
    extends: gpt-oss-20b        # every field and the recipe, but the tag
    tag: mine                   # joins the family as gpt-oss:mine
    recipe:                     # the same shape as model-recipes.yaml's models.NAME
      amd:
        args: [gptoss, "{in}", "{out}", --max-seq-len, "4096", --prefill-chunk, "256", --expert-places, "16", --host-route]

  LFM3-1.7B:
    memory: 9.5                 # one field of a built-in model

  Qwen3.6-35B-A3B:
    remove: true                # gone: no use, family or name picks it
```

- `extends: NAME` takes the other model's fields (and its recipe). Without a recipe of its own, its conversion is the other model's.
- A recipe written for a built-in model is warned about: the built-in model's pinned conversions were made with the built-in recipe.
- What needs code (an architecture not in `internal/llm/archs`, an unknown tokenizer, an export script `tools/amd` does not have) is an error when it is read or made.

## Uses, picks and aliases

```yaml
categories:
  translate:
    picks:
      - {machine: 8, model: plamo-3-translate-2b}   # replaces the 8 GB column only
      - {machine: 24, remove: true}                 # drops a column
aliases:
  plamo-3-translate-0.8b: my-distilled-translator   # wherever the left is picked, the right runs
```

An alias swaps a model everywhere it would be picked (a use, a family's tag, `-m`, an API request) without rewriting the uses.

## See what they make

```sh
bonsaiai-dev models check                 # the files read, in order
bonsaiai-dev models check my-gptoss       # its definition and recipe, merged, as models.yaml
```

Like `docker compose config`, it shows what every command will read. `bonsaiai-chat models` and the other commands' `models` show what each name picks on this machine.

Every field is documented at the top of [models.yaml](https://github.com/shibukawa/bonsaiai/blob/main/models.yaml); the design is [docs/model-table.md](https://github.com/shibukawa/bonsaiai/blob/main/docs/model-table.md) and [docs/model-recipes.md](https://github.com/shibukawa/bonsaiai/blob/main/docs/model-recipes.md) (Japanese).
