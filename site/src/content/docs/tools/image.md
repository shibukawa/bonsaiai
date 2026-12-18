---
title: bonsaiai-image
description: Pictures from a prompt and edits from reference pictures, plus depth, faces, objects, poses, OCR, labels and cutouts.
sidebar:
  order: 4
---

:::note[Before the first run]
This command runs its models in **bonsaiaid**, a per-user service shared by every Bonsai AI Engine command, which the command starts when it needs it. Install the commands once: Homebrew on a Mac and on Linux, the installer (`.msi`) of the [releases](https://github.com/shibukawa/bonsaiai/releases/latest) on Windows, or Go.

```sh
brew install shibukawa/tap/bonsaiai                       # Mac, Linux
go install github.com/shibukawa/bonsaiai/cmd/...@latest   # or with Go
```

The other ways and the NPU's driver: [Install](/bonsaiai/install/).
:::

Image generation and editing, and the vision models that read pictures. Each subcommand picks its model by the machine's memory; `bonsaiai-image models` shows them.

## Draw and edit

```sh
bonsaiai-image generate "A red fox sitting in a snowy forest at dawn, soft light"
bonsaiai-image generate --size 16:9 -o fox.png "A red fox at dawn"
bonsaiai-image generate -i fox.png "Change the season to autumn. Keep the fox as it is."
bonsaiai-image generate -i fox.png -i room.png@half "The fox from image 1 sits on the sofa in image 2."
```

The default is FLUX.2 klein 4B (Apache-2.0, 4 steps): about 29 s for 1024 × 1024 on a Ryzen AI 9 365, 41 s on an M1, 45 s on a Snapdragon X2 Plus. `-m flux3-klein` draws with FLUX.3 klein (non-commercial license, asks once to accept it), `-m ming-image` with Ming-Image-0.2-Design (MIT, 11 steps). Anima runs only after opting in with `BONSAIAI_MODEL_ALLOWLIST=+nsfw`. Prompts are expected in English.

| Flag | What it does |
|---|---|
| `-m NAME` | `flux2-klein` (default), `flux3-klein`, `ming-image`, `anima-turbo`, `anima` |
| `-o FILE` | The PNG (default `image.png`, opened in the viewer) |
| `--size RATIO` | `1:1` (1024²), `1:1s` (512²), `2:3`, `3:4`, `9:16`, `3:2`, `4:3`, `16:9` |
| `-i FILE[@half]` | A reference picture, up to 4; `@half` reads it at half size (faster) |
| `--seed N` | Repeat a picture |
| `--steps N`, `--negative TEXT`, `--guidance S` | Anima's steps and guidance (FLUX klein is distilled and takes none) |
| `--batch N` | Draw several prompts together |

## Read pictures

```sh
bonsaiai-image depth photo.jpg                       # photo.depth.png (Depth Anything 3, MoGe-2)
bonsaiai-image face-detect --draw photo.jpg          # faces and 5 landmarks (YuNet)
bonsaiai-image detect --draw --class person,car photo.jpg   # COCO's 80 classes (RTMDet)
bonsaiai-image pose photo.jpg                        # people and 17 keypoints (RTMO)
bonsaiai-image ocr --text scan.png                   # 50 languages (PP-OCRv6)
bonsaiai-image label -l "cat,dog,a red car" photo.jpg      # zero-shot labels (SigLIP 2)
bonsaiai-image embed --compare photo.jpg -t "a cat on a sofa"
bonsaiai-image segment --box 280,40,500,385 photo.jpg      # mask and cutout (EfficientSAM)
```

Most print JSON lines; `--draw` also writes the picture with the results drawn. `--device npu|cpu` chooses where face detection, detection, OCR and segmentation run.

## By NPU

| | Mac (Core AI) | AMD | Snapdragon X | Intel |
|---|---|---|---|---|
| FLUX.2 klein | draw and edit | draw and edit | draw and edit | untested |
| FLUX.3 klein | all 8 sizes (checked: 1:1, 1:1s) | all 8 sizes | all 8 sizes | – |
| Ming-Image | draw and edit | draw and edit | draw and edit | – |
| Depth, labels, cutouts | NPU | NPU | NPU (cutouts' decoder on the CPU) | depth and cutouts (untested) |
| Faces | NPU | CPU (faster there) | NPU | CPU |
| Objects, poses, OCR | NPU | RTMDet-m, poses on the NPU; the rest on the CPU | NPU | NPU (untested) |

On the CPU, [ONNX Runtime](https://github.com/microsoft/onnxruntime/releases) makes them faster when `BONSAIAI_ONNXRUNTIME` points to its library. The first run of an image model compiles it on a Mac and a Snapdragon machine: 40–50 minutes for FLUX.2 or FLUX.3 klein on a Mac; on a Snapdragon X2 Plus about 45 minutes for FLUX.2 klein (its edits about 2.5 hours more) and about an hour for Ming-Image or FLUX.3 klein.

Everything else: [USAGE_IMAGE.md](https://github.com/shibukawa/bonsaiai/blob/main/USAGE_IMAGE.md)
