---
title: Add a model
description: Bring a model from Hugging Face into BonsaiAI with a definition alone — inspect, new, verify, build — when its structure is one BonsaiAI already runs.
sidebar:
  order: 2
---

A model whose structure BonsaiAI already runs (a fine-tune, a distillation, a new release of a known architecture) needs no code: a definition is enough. The `bonsaiai-dev models` commands take it from a Hugging Face repository to a model every command and app can name, each step telling the next.

```
inspect ─▶ new ─▶ verify ─▶ package ─▶ run it
no weights  the     the files   the NPU's   bonsaiai-chat -m NAME
downloaded  entry   as they are conversion
   │
   └─ code needed: port the architecture first
```

## A walk through

```sh
# 1. Does it run by a definition alone, and which model is it like? (reads no weights)
bonsaiai-dev models inspect hf:acme/lfm3-1.7b-ja-distill

# 2. Write its entry into your definitions, as differences over the model it is like
bonsaiai-dev models new hf:acme/lfm3-1.7b-ja-distill --extends auto

# 3. See the definition and recipe as every command will read them
bonsaiai-dev models check lfm3-1.7b-ja-distill

# 4. Check the files before converting: tokenizer, chat format, special tokens, tensors
bonsaiai-dev models verify lfm3-1.7b-ja-distill

# 5. Make the conversion for this machine's NPU (or take it from a source that has it)
bonsaiai-dev models package lfm3-1.7b-ja-distill

# 6. Use it like any other model
bonsaiai-chat -m lfm3-1.7b-ja-distill "こんにちは"
```

The repository may be written `hf:OWNER/NAME[@REVISION]` or as the address of its page (`https://huggingface.co/OWNER/NAME`, with `/tree/REV` and the like).

## What each step checks

**inspect** reads only the small files (config, tokenizer, chat template) and the checkpoint's headers, then answers one of three things, also as its exit status:

| Exit status | Verdict | What to do |
|---|---|---|
| 0 | A definition is enough | go on with `new` |
| 2 | Code is needed (an unknown architecture, config setting, tensor layout or tokenizer) | port the architecture ([the port-architecture skill](https://github.com/shibukawa/bonsaiai/tree/main/.claude/skills/port-architecture)) |
| 3 | The chat format or the special tokens differ from the model it is like | look at the difference it shows; `new --force` writes it anyway |

It also ranks the models of the definitions it is like (the card's `base_model`, the same tokenizer, chat template, width and layers, owner) and estimates its memory from theirs.

**new** writes the entry into your file (`~/.config/bonsaiai/models.yaml`, or `--to FILE`; `--dry-run` only prints it) and reads the definitions with it, putting the file back on an error:

```yaml
models:
  lfm3-1.7b-ja-distill:
    # bonsaiai-dev models new, hf:acme/lfm3-1.7b-ja-distill (2026-12-02)
    extends: LFM3-1.7B
    from: hf:acme/lfm3-1.7b-ja-distill@<commit>
    sha256: {model.safetensors: ...}
    about: "acme/lfm3-1.7b-ja-distill (extends LFM3-1.7B)"
```

- It inherits everything else from the model it extends, its recipe included: its conversions are made the same way.
- No `tag` unless `--tag`: a tagged model joins its family and could become the family's pick. By its name it always runs.
- A different license on the card is written in; memory and download size are scaled from the model it extends when the parameters differ, marked as estimated.

**verify** checks the files as they are, before any conversion: the tokenizer loads and each fixed text (Japanese, English, Chinese, code, emoji) comes back as it was, with the same ids as the model it extends; the chat template and special tokens; and every tensor of the checkpoint (`--no-weights` skips the download).

**package** makes the conversion for this machine's NPU with the recipe (inherited, or the model's own), unless one of your sources already has it, and puts it in the sources written back to.

## Not built yet

| Step | What it will do |
|---|---|
| `models try` | run what was built on the NPU: next-token agreement and KL against the reference, memory, speed; `--write` records them |
| `models pack`, `models add` | a folder (or one file) with the definition and the packed conversions, to hand to another machine or team |
| `models status` | where each model being added stands |

Design record: [docs/design/model-import.md](https://github.com/shibukawa/bonsaiai/blob/main/docs/design/model-import.md). How the definitions combine: [Model definitions](/bonsaiai/ai-dev/definitions/).
