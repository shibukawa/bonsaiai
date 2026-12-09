---
title: "Tutorial: use a fine-tune"
description: Take a fine-tune of LFM3-1.7B from Hugging Face and run it on the NPU with a definition alone, step by step, with what each command prints, and the cases that do not go through yet.
sidebar:
  order: 2.5
---

A fine-tune of a model Bonsai AI Engine already runs needs no code: one entry in your `models.yaml` that says "like that model, from this repository". This page goes through it once with a real repository, [fabriciocarraro/LFM3-1.7B-BR](https://huggingface.co/fabriciocarraro/LFM3-1.7B-BR) (LFM3-1.7B fine-tuned for Brazilian Portuguese), on a machine with AMD's NPU (a Ryzen AI, npu4, of 64 GB), on 2026-12-09. What each step does in general is in [Add a model](/bonsaiai/ai-dev/add-a-model/).

## Before you start

- `bonsaiai-dev`, `bonsaiai-chat` and a `bonsaiaid` of the same version (an older bonsaiaid stops on `extends`: `unknown field "extends"`).
- Room for the repository's checkpoint (3.5 GB here) and its conversion (2.3 GB).
- **A source that is written back to.** A machine of AMD's or Apple's NPU converts a model only when it has one; without it, it runs what the sources hold already and, today, does not read your `models.yaml` at all (the model you add is "no chat model"). A folder is enough, in `~/.config/bonsaiai/.env` ([sharing the cache](https://github.com/shibukawa/bonsaiai/blob/main/docs/cache-sharing.md)):

  ```sh
  BONSAIAI_MODEL_SOURCE=file:///home/me/bonsaiai-models?writeback=true
  ```

  On AMD's NPU the conversion also needs [IRON](https://github.com/shibukawa/bonsaiai/blob/main/INSTALL_AMD.md) (`BONSAIAI_IRON_ENV`).

## 1. inspect: is a definition enough?

```console
$ bonsaiai-dev models inspect https://huggingface.co/fabriciocarraro/LFM3-1.7B-BR
reading hf:fabriciocarraro/LFM3-1.7B-BR
comparing with the models of lfm3
fabriciocarraro/LFM3-1.7B-BR @ 713d418 (license: other)

  ✓ structure       lfm3 (24 layers, 2048 wide)
  ✓ config          no setting bonsaiai does not take
  ✓ tensors         the headers: 0 missing, 0 mismatched, 0 unused
  ✓ tokenizer       tokenizer.json, vocabulary 125033, every text decodes back
  ✓ chat template   the same as LFM3-1.7B's
  ✓ special tokens  the same ids as LFM3-1.7B's (124)
  → a definition is enough

models like it
  1. LFM3-1.7B                    base_model is its repository, the same tokenizer, the same chat template, the same size
  2. LFM3-VL-2B                   the same tokenizer, the same chat template, the same size
  ...

size: 1.73B parameters (LFM3-1.7B: 1.73B)

next:  bonsaiai-dev models new hf:fabriciocarraro/LFM3-1.7B-BR --extends LFM3-1.7B
```

This reads the small files and the checkpoint's headers only, so it takes seconds. Six ticks and exit status 0: go on.

## 2. new: write the entry

```console
$ bonsaiai-dev models new https://huggingface.co/fabriciocarraro/LFM3-1.7B-BR --extends auto
```

It adds this to `~/.config/bonsaiai/models.yaml` (making the file if there is none):

```yaml
version: 1
models:
  LFM3-1.7B-BR:
    # bonsaiai-dev models new, fabriciocarraro/LFM3-1.7B-BR (2026-12-09)
    extends: LFM3-1.7B
    from: hf:fabriciocarraro/LFM3-1.7B-BR@713d41863eda9716781c9cf24f5e23d7474d3ee8
    sha256:
      "model.safetensors": aa33e270cd9904a3ff63dccb46de294a8c541778679ba762b6dd0ee5151d7715
    license: {id: "lfm1.0", url: "https://huggingface.co/fabriciocarraro/LFM3-1.7B-BR"}  # write its class (open, conditional, non-commercial) and terms from the license
    about: "fabriciocarraro/LFM3-1.7B-BR (extends LFM3-1.7B)"
```

That is the whole definition: the repository at a fixed commit and its checkpoint's hash. Everything else comes from `LFM3-1.7B`. The card names a license other than the base model's, so it is written in with a note: read the license and write its `class` yourself.

`bonsaiai-dev models check LFM3-1.7B-BR` prints what the commands will read, the inherited fields and recipe filled in:

```yaml
# extends: LFM3-1.7B
LFM3-1.7B-BR:
  family: lfm3
  kind: chat
  from: hf:fabriciocarraro/LFM3-1.7B-BR@713d41863eda9716781c9cf24f5e23d7474d3ee8
  machine: 8.0
  memory:
    amd: 2.2
    apple: 1.7
  features: [tools, thinking]
  # ...
  # the recipe of LFM3-1.7B (it has none of its own)
  recipe:
    apple:
      convert:
        format: lut6
        quant: kmeans-minmax
    # ...
```

## 3. verify: the files, before converting

```console
$ bonsaiai-dev models verify LFM3-1.7B-BR
LFM3-1.7B-BR (extends LFM3-1.7B)
  ✓ structure       lfm3
  ✓ tokenizer       reads (tokenizer.json, vocabulary 125033); the 12 texts decode back
  ✓ same ids        the 12 texts tokenize as with LFM3-1.7B
  ✓ chat template   the same as LFM3-1.7B's
  ✓ special tokens  the same ids as LFM3-1.7B's (124)
  ✓ tensors         the checkpoint here: 0 missing, 0 mismatched, 0 unused
  - answering on the CPU: not yet (bonsaiai-dev check compares with PyTorch layer by layer)
```

This downloads the checkpoint (3.46 GB, 3 min 19 s here) and checks it against its hash. `--no-weights` checks the tokenizer and chat format alone.

## 4. Run it: the first run converts

```console
$ bonsaiai-chat -m LFM3-1.7B-BR "Qual é a capital do Japão? Responda em uma frase."
Not here yet:
  LFM3-1.7B-BR  about 2.3 GB to download  about 2.3 GB on the disk
...
LFM3-1.7B-BR: no export for AMD's NPU here; downloading the checkpoint and exporting it with IRON (iron_lfm3:Lfm3 --max-seq-len 12288 --q4)
exporting LFM3-1.7B-BR for AMD's NPU with IRON in 2m28s to ~/.cache/bonsaiai/entries/amd-xdna2/LFM3-1.7B-BR.amd-npu2-q4
putting LFM3-1.7B-BR.amd-npu2-q4 in BONSAIAI_MODEL_SOURCE (folder /home/me/bonsaiai-models) in the background
LFM3-1.7B-BR (LFM3-1.7B-BR): ready in 2m34s
loading ~/.cache/bonsaiai/entries/amd-xdna2/LFM3-1.7B-BR.amd-npu2-q4 onto AMD's NPU
  decode: 1 commands, all on the NPU
  prompt: 11 commands, all on the NPU
ready: context 12288 tokens, up to 1024 tokens per call
...
A capital do Japão é Tóquio.
[prompt 25 tokens, 25 new in 0.4s; 80 tokens at 31.5 tokens/s; seed 4671806905779814675]
took 2m41s: converting, loading and compiling 2m38s, running 2.9s
```

The first run converts the checkpoint with the recipe of `LFM3-1.7B` (here AMD's 4 bit form, 2 min 28 s), puts the conversion in the source written back to, and answers. The second run took 1.9 s.

The name works wherever a model is named. To have it run in place of the base model everywhere, add an alias to the same file ([Model definitions](/bonsaiai/ai-dev/definitions/)):

```yaml
aliases:
  LFM3-1.7B: LFM3-1.7B-BR
```

## A second example: a model that does not refuse

Models whose refusals were taken out (named uncensored, abliterated, heretic) are a large share of the fine-tunes on Hugging Face, much asked for in fiction and games. They change some of the base model's weights and nothing else, so most go through by a definition alone. [rSalone/LFM3-1.7B-uncensored-abl48](https://huggingface.co/rSalone/LFM3-1.7B-uncensored-abl48) did, with the same four steps: `inspect` gave exit status 0, `new` wrote

```yaml
  LFM3-1.7B-uncensored-abl48:
    # bonsaiai-dev models new, rSalone/LFM3-1.7B-uncensored-abl48 (2026-12-09)
    extends: LFM3-1.7B
    from: hf:rSalone/LFM3-1.7B-uncensored-abl48@cdfb661f32272904291ff57483b23a9ea96dea5c
    sha256:
      "model.safetensors": 8290dcc1d7ac368cf244eb9f9bea180cbdd2d9782a41dd2be5627582663353f6
    license: {id: "lfm-open-license-v1.0", url: "https://huggingface.co/rSalone/LFM3-1.7B-uncensored-abl48"}  # write its class (open, conditional, non-commercial) and terms from the license
    about: "rSalone/LFM3-1.7B-uncensored-abl48 (extends LFM3-1.7B)"
```

`verify` passed, and the first run converted it in 1 min 16 s.

```console
$ bonsaiai-chat -m LFM3-1.7B-uncensored-abl48 --seed 1 "For my war game, write a short, menacing radio message from an enemy tank commander who has the player surrounded. Three sentences."
...
All your forces are now encircled, with our lines closing in from the north and east.
Our artillery is already rolling down on your center while the enemy reserves are drawn back to meet us.
Hold the line—our next charge will turn your siege into a massacre.
[prompt 37 tokens, 37 new in 0.6s; 725 tokens at 19.4 tokens/s; seed 1]
```

What was seen, and not:

- The base `LFM3-1.7B` answered the same prompt too, and a request in Japanese for a tank game's table of shells (penetration, damage, crew injuries). These two prompts show no difference between the two models; how they differ on what the base refuses was not measured here.
- The two runs right after its conversion failed with the error below, the engine holding `LFM3-1.7B` as well. After bonsaiaid was started again the same command answered. The cause was not looked for.

  ```text
  bonsaiai-chat: error: iron: the chunk barrier: amd: command finished with ERT_CMD_STATE_TIMEOUT
  ```

- `models new` writes nothing about what such a model may make. A definition's `content: [nsfw]` marks a model that may make such content unasked, which the model policy refuses unless allowed (`BONSAIAI_MODEL_ALLOWLIST=+nsfw`); whether a model that only stopped refusing takes it is yours to decide when you hand the definition to others.

## What does not go through yet

Found with other repositories on the same day. Each is a limit of Bonsai AI Engine today, not of the model.

**A repository with only a GGUF** stops at `inspect`: it has no `config.json`, and the checkpoint must be safetensors.

```console
$ bonsaiai-dev models inspect https://huggingface.co/entrick/Security-SLM-Gemma-4-E2B-it-GGUF
entrick/Security-SLM-Gemma-4-E2B-it-GGUF @ 3da5e4f (license: apache-2.0)

  ✗ structure       https://huggingface.co/entrick/Security-SLM-Gemma-4-E2B-it-GGUF/resolve/3da5e4f9223296671838ea7aa64c0a42cb119826/config.json: file does not exist
  → code is needed: a structure bonsaiai does not run: port it (the port-architecture skill), or bring its programs as files
$ echo $?
2
```

**A chat template that is not the base model's** stops with 3. The repositories of Gemma 4 E2B saved with Google's later template all do, since the comparison is with the template of the commit `models.yaml` pins:

```console
$ bonsaiai-dev models inspect https://huggingface.co/aisingapore/Gemma-SEA-LION-v4.5-E2B-IT
  ✓ structure       gemma4 (35 layers, 1536 wide)
  ✓ config          no setting bonsaiai does not take
  ✓ tensors         the headers: 0 missing, 0 mismatched, 1471 unused
  ✓ tokenizer       tokenizer.json, vocabulary 262144, every text decodes back
  ✗ chat template   not gemma-4-E2B-it's: line 1: "{%- macro format_parameters(properties, required, filter_keys=false) -%}", "{#" in it
  ✓ special tokens  the same ids as gemma-4-E2B-it's (24)
  → not as gemma-4-E2B-it: its chat template or special tokens differ (above); bonsaiai writes the chat format of the structure (chat.TemplateFor)
$ echo $?
3
```

Bonsai AI Engine writes prompts in the chat format of the structure, not with the repository's template. `models new --force` writes the entry all the same, with the difference noted in it.

**A Gemma 4 checkpoint saved without the tensors its last layers do not use** (the keys and values of the 20 layers that share another layer's) passes `inspect` and `verify` with `0 missing` and is converted for Apple's NPU, but AMD's exporter stops on it. [ermiaazarkhalili/Gemma4-E2B-Function-Calling-xLAM](https://huggingface.co/ermiaazarkhalili/Gemma4-E2B-Function-Calling-xLAM) is one (`1411 unused` where Google's checkpoint has 1471):

```text
exporting Gemma4-E2B-Function-Calling-xLAM for AMD's NPU with IRON failed
...
ValueError: Gemma4Tail: cannot load: missing model.layers.15.self_attn.k_norm.weight, model.layers.15.self_attn.k_proj.weight, model.layers.15.self_attn.v_proj.weight, ...
```
