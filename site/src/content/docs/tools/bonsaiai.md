---
title: bonsaiai
description: The NPU's status, the model cache, the memory a model runs as, settings, the bonsaiaid service and a draft issue for a failed command.
sidebar:
  order: 6
---

:::note[Before the first run]
Every Bonsai AI Engine command runs its models in **bonsaiaid**, a per-user service, which a command starts when it needs it. Install the commands first: Homebrew on a Mac and on Linux, the installer (`.msi`) of the [releases](https://github.com/shibukawa/bonsaiai/releases/latest) on Windows, or Go.

```sh
brew install shibukawa/tap/bonsaiai                       # Mac, Linux
go install github.com/shibukawa/bonsaiai/cmd/...@latest   # or with Go
```

The other ways and the NPU's driver: [Install](/bonsaiai/install/).
:::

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
bonsaiai cache clear 'gpt-oss*'       # remove these models (and Core AI's compiled programs of them)
```

## Models

```sh
bonsaiai models list                  # every model of every command, and what each use picks here
bonsaiai models prepare LFM3-1.7B     # download and compile now, so later runs need no network
bonsaiai models outdated              # conversions this Bonsai AI Engine would make again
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
```

| Key | |
|---|---|
| `model-source` | Places to look for models before Hugging Face: folders, WebDAV, HTTP, S3 |
| `model-allowlist`, `model-denylist` | The models allowed and refused, by license (below) |
| `cache`, `cache-max-size`, `cache-min-free` | Where the models go and how much they may take |
| `memory` | The memory models are picked by |
| `hf-token` | Hugging Face's token, for gated models |

### Narrowing the models

By license, with `model-denylist` (a refusal wins over an allowance):

```sh
bonsaiai config add model-denylist license:non-commercial   # no model whose weights are for non-commercial use
bonsaiai config add model-denylist license:conditional      # nor those with conditions (a revenue cap, a registration)
bonsaiai config add model-denylist license:lfm-open-1.0     # one license by its id
```

`model-allowlist` turns it around: with `license:open` there, only models of an open license run. The license of each model is in its row on [Models](/bonsaiai/models/).

A model by name, for example a model too large for the machine, is removed in your own `models.yaml` (`~/.config/bonsaiai/models.yaml`; only what changes is written):

```yaml
version: 1
models:
  Qwen4-35B-A3B:
    remove: true   # takes too much memory here: no use, family or name picks it
```

A use picks its next model when its own is refused or removed; a model named with `-m` is an error that says why. [docs/model-table.md](https://github.com/shibukawa/bonsaiai/blob/main/docs/model-table.md) has the rest of what that file can do.

## The service (bonsaiaid)

The commands run their models in `bonsaiaid`, a small daemon that loads them, shares the NPU between programs and keeps Apple's compiled programs in one cache.

A command that finds none running starts it in the background, and it exits after 5 minutes without a request. `bonsaiai service` looks after it:

```sh
bonsaiai service status      # whether it runs, its settings, the models it holds
bonsaiai service stop        # end it (the next command starts it again)
bonsaiai service restart     # a new executable, the settings as they are now
bonsaiai service start       # start it now, until stopped (--foreground: in this terminal)
bonsaiai service install     # start it with the system: a LaunchAgent on the Mac, systemd user units on Linux, the Run key at login on Windows
```

Its log: `~/Library/Logs/bonsaiaid.log` on the Mac, `~/.local/state/bonsaiai/bonsaiaid.log` on Linux (`journalctl --user -u bonsaiaid` once installed), `%LOCALAPPDATA%\bonsaiai\bonsaiaid.log` on Windows.

## When something fails

```sh
bonsaiai issue               # draft a GitHub issue about the last failed command
bonsaiai issue --print       # write the draft here instead of opening the browser
```

The draft holds the command, its error, the end of its log and this machine's NPU. The home folder, user and machine names, sources' addresses and tokens are hidden, and a prompt is replaced by its length. Nothing is sent until you press the button on GitHub's page.

Design notes: [docs/cache-sharing-design.md](https://github.com/shibukawa/bonsaiai/blob/main/docs/cache-sharing-design.md) (sections 7.7 and 7.8)
