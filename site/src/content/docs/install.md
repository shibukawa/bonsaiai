---
title: Install
description: Set up the NPU of a Mac, an AMD Ryzen AI, an Intel Core Ultra or a Snapdragon X machine for Bonsai AI Engine, and check it.
---

Bonsai AI Engine is Go code you run from a checkout. What differs between machines is the NPU's driver: pick yours below, then check it with the report.

## Every machine

- [Go](https://go.dev/dl/) 1.27 or later. No C compiler: everything builds with `CGO_ENABLED=0`.
- Disk for the models: a few GB for chat, 15–20 GB for image generation (the checkpoint and the converted copy).

```sh
git clone https://github.com/shibukawa/bonsaiai && cd bonsaiai
go install ./cmd/...            # the commands, into ~/go/bin (put it on your PATH)
bonsaiai service install        # macOS and Linux: the bonsaiaid service the commands run their models in
```

On macOS and Linux the commands run their models in `bonsaiaid`, a per-user service that starts when a command connects and exits when idle (a LaunchAgent on the Mac, systemd user units on Linux). Without it they stop and say so; `BONSAIAI_DAEMON=off` runs a command on its own instead. Windows has no service yet (see Snapdragon X below). After `go install` replaces the binaries, the next start runs the new ones.

## Mac (Apple Silicon)

- M1 or later, **macOS 27**. The chat, image and audio commands run on Core AI, which macOS 27 has. Nothing else to install.
- Keep 25 GB or more free on the disk: below that, macOS removes the compiled programs and the next start compiles again.
- Run installed binaries rather than `go run`: the compiled programs are kept per program name.

Details: [INSTALL_APPLE.md](https://github.com/shibukawa/bonsaiai/blob/main/INSTALL_APPLE.md)

## AMD Ryzen AI (Linux)

1. Enable the NPU (IPU) in the BIOS. Use kernel 6.17 or later (the `amdxdna` driver has been in mainline since 6.14).
2. Driver and firmware, from AMD's PPA on Ubuntu:
   ```sh
   sudo add-apt-repository ppa:amd-team/xrt
   sudo apt install libxrt2 libxrt-npu2 libxrt-utils libxrt-utils-npu amdxdna-dkms
   ```
3. Access to the device and to pinned memory, then log in again:
   ```sh
   sudo usermod -aG render $USER
   printf '* soft memlock unlimited\n* hard memlock unlimited\n' | sudo tee /etc/security/limits.d/99-amdxdna.conf
   ```
4. Models come converted from Hugging Face. Only a model with no published conversion is exported on the machine, which needs AMD's IRON (Python, mlir-aie) once: point to its environment with `BONSAIAI_IRON_ENV`. An export made on one machine runs on any other with the same NPU.

Details, Windows (untested) and troubleshooting: [INSTALL_AMD.md](https://github.com/shibukawa/bonsaiai/blob/main/INSTALL_AMD.md)

## Intel Core Ultra (Linux, Windows)

- Linux: Intel's NPU packages (`intel-level-zero-npu`, `intel-driver-compiler-npu`, `intel-fw-npu`, `libze1`) and the `render` group.
- Windows 11: Intel's NPU driver. Nothing more.

Details: [INSTALL_INTEL.md](https://github.com/shibukawa/bonsaiai/blob/main/INSTALL_INTEL.md). Reports from real hardware are the most useful help right now.

## Snapdragon X (Windows on Arm)

- Windows 11 on Arm with the machine's own NPU driver: its Hexagon NPU Runtime Driver is all it needs. Qualcomm's QNN front end is built into the commands (windows/arm64), so there is nothing else to install.
- Build on the machine itself (`go install ./cmd/...`, Go for windows/arm64).
- Windows has no service for `bonsaiaid` yet: run `bonsaiaid serve` in a terminal of its own while you use the commands, or set `BONSAIAI_DAEMON=off`.
- Checked on a Snapdragon X2 Plus (Hexagon V81). The chat models' packages are also made for the first Snapdragon X (V73), which has not been run yet.
- Most models run there: chat, translation, picture and audio reading, image generation, speech, transcription, music and sound effects, and the vision models. The first run of a model compiles it for the HTP (minutes; an hour or more for the image generators), unless a package compiled ahead is in a source.

Details: [docs/design/qualcomm.md](https://github.com/shibukawa/bonsaiai/blob/main/docs/design/qualcomm.md)

## Check it

```sh
bonsaiai-dev report -o report.md   # runs small test models on the NPU
bonsaiai status                     # the NPU and what uses it
```

If a command fails, `bonsaiai issue` drafts a GitHub issue with the error and this machine's NPU, with personal paths and names hidden. Nothing is sent until you press the button on GitHub's page.

## Where the models go

The first run of a model downloads its conversion for your NPU from Bonsai AI Engine's repositories on Hugging Face and keeps it in the user cache (`BONSAIAI_CACHE` moves it). `bonsaiai cache` shows what it holds, and `bonsaiai cache prune` removes what is not used. Machines on one network can share what they download through a cache of their own: S3, a mounted folder (NFS) or WebDAV (`BONSAIAI_MODEL_SOURCE`). [How the data flows](/bonsaiai/architecture/model-data/)
