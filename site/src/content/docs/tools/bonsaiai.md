---
title: bonsaiai
description: The NPU's status, the model cache, the memory a model runs as, settings, the bonsaiaid service and a draft issue for a failed command.
sidebar:
  order: 5
---

The housekeeping command: what the NPU is doing, what the cache holds, how models are run on this machine, and help when something fails.

## Status

```sh
bonsaiai status            # the NPU, its driver, how busy it is and what uses it; the cache
bonsaiai status -w 2s      # again every 2 s until Ctrl-C
```

## The cache

```sh
bonsaiai cache                        # where it is, what it holds, the disk's free space
bonsaiai cache ls                     # by model, least recently used first
bonsaiai cache prune --max-size 100GB # remove the least recently used down to this size
bonsaiai cache prune --older-than 30d -n   # show what would go, remove nothing
bonsaiai cache clear 'Qwen*'          # remove these models (and Core AI's compiled programs of them)
```

## Models

```sh
bonsaiai models list                  # every model of every command, and what each use picks here
bonsaiai models prepare LFM3-1.7B     # download and compile now, so later runs need no network
bonsaiai models outdated              # conversions this BonsaiAI would make again
```

## Memory a model runs as

```sh
bonsaiai memory LFM3-1.7B 8           # run it the 8 GB way in every command, beside other programs
bonsaiai memory LFM3-1.7B             # show it
bonsaiai memory LFM3-1.7B --forget    # back to this machine's memory
```

## Settings

```sh
bonsaiai config list                  # the settings in effect, and where each comes from
bonsaiai config keys                  # every key
bonsaiai config add model-source file:///mnt/nas/bonsaiai
bonsaiai config set cache-max-size 200GB
bonsaiai config add model-allowlist nsfw
```

| Key | |
|---|---|
| `model-source` | Places to look for models before Hugging Face: folders, WebDAV, HTTP, S3 |
| `model-allowlist`, `model-denylist` | Allow NSFW models; refuse licenses (`license:non-commercial`) |
| `cache`, `cache-max-size`, `cache-min-free` | Where the models go and how much they may take |
| `memory` | The memory models are picked by |
| `hf-token` | Hugging Face's token, for gated models |

## The service (bonsaiaid)

The commands run their models in `bonsaiaid`, a small daemon that loads them, shares the NPU between programs and keeps Apple's compiled programs in one cache.

```sh
bonsaiai service install     # a LaunchAgent on the Mac, systemd user units on Linux
bonsaiai service status
bonsaiai service restart
```

## When something fails

```sh
bonsaiai issue               # draft a GitHub issue about the last failed command
bonsaiai issue --print       # write the draft here instead of opening the browser
```

The draft holds the command, its error, the end of its log and this machine's NPU. The home folder, user and machine names, sources' addresses and tokens are hidden, and a prompt is replaced by its length. Nothing is sent until you press the button on GitHub's page.

Design notes: [docs/cache-sharing-design.md](https://github.com/shibukawa/bonsaiai/blob/main/docs/cache-sharing-design.md) (sections 7.7 and 7.8)
