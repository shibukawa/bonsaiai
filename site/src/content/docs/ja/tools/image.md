---
title: bonsaiai-image
description: プロンプトからの絵と参照画像からの編集、そして深度、顔、物体、姿勢、OCR、ラベル、切り抜き。
sidebar:
  order: 4
---

:::note[最初に動かす前に]
このコマンドは、モデルを **bonsaiaid** の中で動かします。Bonsai AI Engine のすべてのコマンドで共有する、ユーザーごとのサービスで、要るときにコマンドが起動します。コマンドを一度だけ入れてください。Mac と Linux は Homebrew、Windows は [リリース](https://github.com/shibukawa/bonsaiai/releases/latest) のインストーラー (`.msi`)、または Go で:

```sh
brew install shibukawa/tap/bonsaiai                       # Mac、Linux
go install github.com/shibukawa/bonsaiai/cmd/...@latest   # または Go で
```

ほかの入れ方と NPU のドライバーは [インストール](/bonsaiai/ja/install/) に。
:::

画像の生成と編集、それに絵を読むモデル。どのサブコマンドも機械のメモリでモデルを選びます。`bonsaiai-image models` で一覧が出ます。

## 描く、編集する

```sh
bonsaiai-image generate "A red fox sitting in a snowy forest at dawn, soft light"
bonsaiai-image generate --size 16:9 -o fox.png "A red fox at dawn"
bonsaiai-image generate -i fox.png "Change the season to autumn. Keep the fox as it is."
bonsaiai-image generate -i fox.png -i room.png@half "The fox from image 1 sits on the sofa in image 2."
```

既定は FLUX.2 klein 4B (Apache-2.0、4 ステップ) で、1024 × 1024 が Ryzen AI 9 365 で約 29 秒、M1 で 41 秒、Snapdragon X2 Plus で 45 秒。`-m flux3-klein` は FLUX.3 klein (非商用ライセンス。一度だけ同意を聞きます)、`-m ming-image` は Ming-Image-0.2-Design (MIT、11 ステップ)。Anima は `BONSAIAI_MODEL_ALLOWLIST=+nsfw` で選んだときだけ動きます。プロンプトは英語で書きます。

| フラグ | すること |
|---|---|
| `-m NAME` | `flux2-klein` (既定)、`flux3-klein`、`ming-image`、`anima-turbo`、`anima` |
| `-o FILE` | 書く PNG (既定は `image.png`、ビューアーで開く) |
| `--size RATIO` | `1:1` (1024²)、`1:1s` (512²)、`2:3`、`3:4`、`9:16`、`3:2`、`4:3`、`16:9` |
| `-i FILE[@half]` | 参照画像、最大 4 枚。`@half` で半分の大きさで読む (速い) |
| `--seed N` | 同じ絵をもう一度 |
| `--steps N`、`--negative TEXT`、`--guidance S` | Anima のステップとガイダンス (FLUX klein は蒸留済みで受け付けない) |
| `--batch N` | 複数のプロンプトをまとめて描く |

## 絵を読む

```sh
bonsaiai-image depth photo.jpg                       # photo.depth.png (Depth Anything 3、MoGe-2)
bonsaiai-image face-detect --draw photo.jpg          # 顔と 5 点 (YuNet)
bonsaiai-image detect --draw --class person,car photo.jpg   # COCO の 80 クラス (RTMDet)
bonsaiai-image pose photo.jpg                        # 人と 17 の関節点 (RTMO)
bonsaiai-image ocr --text scan.png                   # 50 言語 (PP-OCRv6)
bonsaiai-image label -l "猫,犬,赤い車" photo.jpg        # ゼロショットのラベル (SigLIP 2)
bonsaiai-image embed --compare photo.jpg -t "a cat on a sofa"
bonsaiai-image segment --box 280,40,500,385 photo.jpg      # マスクと切り抜き (EfficientSAM)
```

ほとんどが JSON の行を出します。`--draw` で結果を描いた絵も書きます。顔検出、物体検出、OCR、切り抜きは `--device npu|cpu` で動く場所を選べます。

## NPU ごと

| | Mac (Core AI) | AMD | Snapdragon X | Intel |
|---|---|---|---|---|
| FLUX.2 klein | 描く、編集 | 描く、編集 | 描く、編集 | 未確認 |
| FLUX.3 klein | 8 つの大きさ全部 (確認は 1:1、1:1s) | 8 つの大きさ全部 | 8 つの大きさ全部 | – |
| Ming-Image | 描く、編集 | 描く、編集 | 描く、編集 | – |
| 深度、ラベル、切り抜き | NPU | NPU | NPU (切り抜きのデコーダーは CPU) | 深度と切り抜き (未確認) |
| 顔 | NPU | CPU (その方が速い) | NPU | CPU |
| 物体、姿勢、OCR | NPU | RTMDet-m と姿勢は NPU、ほかは CPU | NPU | NPU (未確認) |

CPU では、`BONSAIAI_ONNXRUNTIME` で [ONNX Runtime](https://github.com/microsoft/onnxruntime/releases) のライブラリを指すと速くなります。画像のモデルは、Mac と Snapdragon では初回にコンパイルします: Mac で FLUX.2 / FLUX.3 klein は 40〜50 分。Snapdragon X2 Plus で FLUX.2 klein は約 45 分 (編集はさらに約 2 時間半)、Ming-Image と FLUX.3 klein は約 1 時間。

ほかのすべて: [USAGE_IMAGE.ja.md](https://github.com/shibukawa/bonsaiai/blob/main/USAGE_IMAGE.ja.md)
