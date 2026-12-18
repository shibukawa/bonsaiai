---
title: Install
description: Set up the NPU of a Mac, an AMD Ryzen AI, an Intel Core Ultra or a Snapdragon X machine for Bonsai AI Engine, and check it.
---

Bonsai AI Engine's commands come built in the [releases](https://github.com/shibukawa/bonsaiai/releases/latest): Homebrew on a Mac and on Linux, an installer on Windows, a package on Debian, Ubuntu and Fedora. Go builds them too. What differs between machines is the NPU's driver: install the commands, pick your machine below, then check it with the report.

Disk for the models: a few GB for chat, 15–20 GB for image generation (the checkpoint and the converted copy).

## The commands

Pick one way. Each installs the same commands together (`bonsaiai`, `bonsaiai-chat`, `bonsaiai-dev`, `bonsaiaid` and the others): keep them together, they use the `bonsaiaid` beside them.

| Machine | Install | Update |
|---|---|---|
| Mac (Apple Silicon), Linux (x86-64) | Homebrew | `brew upgrade bonsaiai` |
| Windows (x86-64, Arm) | the installer (`.msi`) | the newer `.msi` |
| Linux (x86-64): Debian, Ubuntu, Fedora | the `.deb` or the `.rpm` | the newer package |
| Any | an archive to unpack, or `go install` | the same again |

### Homebrew (Mac, Linux)

```sh
brew install shibukawa/tap/bonsaiai   # brew upgrade bonsaiai updates them
```

Nothing more: Homebrew downloads with curl, so macOS runs the commands with nothing to allow.

### Windows: the installer

Download `bonsaiai_VERSION_windows_x64.msi` (Intel Core Ultra, AMD Ryzen AI) or `bonsaiai_VERSION_windows_arm64.msi` (Snapdragon X) from the [releases](https://github.com/shibukawa/bonsaiai/releases/latest) and run it. It installs the commands for you alone into `%LOCALAPPDATA%\Programs\bonsaiai` (no administrator) and puts them on `PATH`; Settings' Apps removes them. A newer `.msi` installs over it, stopping a `bonsaiaid` that runs first. It is not signed: SmartScreen may ask ("More info", then "Run anyway").

### Linux: the .deb and the .rpm

They install the commands in `/usr/bin`. The NPU's driver and runtime are installed apart, as your machine's section says.

```sh
sudo apt install ./bonsaiai_VERSION_linux_amd64.deb      # Debian, Ubuntu
sudo dnf install ./bonsaiai_VERSION_linux_x86_64.rpm     # Fedora and others
```

After `bonsaiai service install`, run `bonsaiai service uninstall` before removing the package: the user's units are not the package's to remove.

### An archive, or Go

The [releases](https://github.com/shibukawa/bonsaiai/releases/latest) also have the commands as archives (`darwin_arm64.tar.gz`, `linux_amd64.tar.gz`, `windows_amd64.zip`, `windows_arm64.zip`) to unpack anywhere and put on `PATH`. `SHA256SUMS` beside them has their sums. They are not signed. On a Mac, a browser marks what it downloads as quarantined, and macOS then refuses to run the commands ("Apple could not verify ..."): remove the mark from the unpacked folder once, or download with curl, which sets none:

```sh
xattr -dr com.apple.quarantine bonsaiai_VERSION_darwin_arm64
```

With [Go](https://go.dev/dl/) 1.27 or later, no clone and no C compiler (everything builds with `CGO_ENABLED=0`):

```sh
go install github.com/shibukawa/bonsaiai/cmd/...@latest   # the commands, into ~/go/bin (put it on your PATH)
```

### bonsaiaid

The commands run their models in `bonsaiaid`, a per-user service. A command that finds none running starts it in the background, and it exits when it has been idle; nothing needs to be set up. `bonsaiai service install` starts it with the system instead (a LaunchAgent on the Mac and systemd user units on Linux, which start it when a command connects; the Run key at login on Windows).

After an update (`brew upgrade`, the installer, a package, `go install`), a `bonsaiaid` that runs exits once its models are idle and the next command starts the new one; `bonsaiai service stop` ends it at once.

## Mac (Apple Silicon)

- M1 or later, **macOS 27**. The chat, image and audio commands run on Core AI, which macOS 27 has. Nothing else to install.
- Keep 25 GB or more free on the disk: below that, macOS removes the compiled programs and the next start compiles again.
- Run installed binaries rather than `go run`: the compiled programs are kept per program name.

Details: [INSTALL_APPLE.md](https://github.com/shibukawa/bonsaiai/blob/main/INSTALL_APPLE.md)

## AMD Ryzen AI (Linux)

:::caution[XDNA1 (Phoenix, Hawk Point, Ryzen 7040/8040) is untested: please try it and tell us]
Only Strix Point (XDNA2, Ryzen AI 9 365) has been checked. XDNA1 runs programs of another kind on its NPU (no full ELF: an xclbin per operator on 4 columns), and none has run on an XDNA1 machine yet.

- **LFM3-1.7B alone is built ahead for XDNA1 and published.** On an XDNA1 machine the commands see the NPU and download that one. The same kind of export answers correctly on XDNA2, but whether it runs on XDNA1 is not known.
- The other models cannot be made for XDNA1 yet.

If you have an XDNA1 machine, please run the following and tell us the result in a GitHub issue, whether it works or not.

```sh
bonsaiai-dev report -o report.md                                 # checks the NPU
bonsaiai-chat -m LFM3-1.7B "What is the capital of Japan?"       # LFM3-1.7B on the XDNA1 NPU
```

If it fails, `bonsaiai issue` drafts the issue with the error and this machine's NPU.
:::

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

Details and troubleshooting: [INSTALL_AMD.md](https://github.com/shibukawa/bonsaiai/blob/main/INSTALL_AMD.md)

### Windows

:::caution[Untested on Windows]
On Windows, Bonsai AI Engine calls the XRT that AMD's NPU driver installs, through a small C library of its own (xrtshim). The same path is checked on Linux against XRT, but it has never run on Windows. The steps below are the plan, not something verified.
:::

- AMD's Ryzen AI NPU driver. `C:\Windows\System32\AMD\xrt-smi.exe examine` should list the NPU.
- The commands of the releases (the `.msi` or the zip for x64), or built with `GOOS=windows GOARCH=amd64`. xrtshim (`xrtshim.dll`) is not in them: it needs XRT to build, so build it on the machine and put it beside the commands.
- Check that `bonsaiai-dev info` shows the NPU with the backend `xrt`.
Steps: [the Windows section of INSTALL_AMD.md](https://github.com/shibukawa/bonsaiai/blob/main/INSTALL_AMD.md)

## Intel Core Ultra (Linux, Windows)

This is the NPU that Task Manager and Device Manager call Intel AI Boost.

:::caution[Only partly checked on real hardware]
The only real machine so far is a Core Ultra 5 135U (Meteor Lake) on Windows 11, where `bonsaiai-dev report`, chat (LFM3-1.7B), the agent and translation (PLaMo 3 Translate 0.8B) run.
- **Linux on real hardware is untested.** The steps follow the driver's documentation.
- **Lunar Lake, Arrow Lake, Panther Lake and the others are untested.**
- **The other models** (vision, audio, image generation, Gemma 4 and more) are checked only as the same programs on OpenVINO's CPU: whether the NPU compiler accepts them, their speed and their memory are not known.

Reports from real hardware are the most useful help right now.
:::

- Linux: Intel's NPU packages (`intel-level-zero-npu`, `intel-driver-compiler-npu`, `intel-fw-npu`, `libze1`) and the `render` group.
- Windows 11: Intel's NPU driver. Nothing more.

Details: [INSTALL_INTEL.md](https://github.com/shibukawa/bonsaiai/blob/main/INSTALL_INTEL.md)

## Snapdragon X (Windows on Arm)

:::caution[The first Snapdragon X (X Elite, X Plus) is untested: please try it and tell us]
Only the Snapdragon X2 Plus (Hexagon V81) has been checked. Packages compiled ahead for the first Snapdragon X (Hexagon V73) are built and published too, but none has run on a V73 machine, and whether its driver reads them is not known (if it does not, the machine converts and compiles the models itself, which takes a while).

If you have a Snapdragon X machine, please run the following and tell us the result in a GitHub issue, whether it works or not.

```sh
bonsaiai-dev report -o report.md                                 # checks the NPU
bonsaiai-chat -m LFM3-1.7B "What is the capital of Japan?"       # a chat model on the HTP
```

If it fails, `bonsaiai issue` drafts the issue with the error and this machine's NPU.
:::

- Windows 11 on Arm with the machine's own NPU driver: its Hexagon NPU Runtime Driver is all it needs. Qualcomm's QNN front end is built into the commands (windows/arm64), so there is nothing else to install.
- The installer or the zip of the releases (`windows_arm64`), or the `go install` above with Go for windows/arm64. The libraries of ggml for the Hexagon NPU (GenieX's) come with them: the installer puts them in `ggml` beside the commands, the zip's `bonsaiaid.exe` carries them and extracts them at first use.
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
