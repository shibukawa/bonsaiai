---
title: AI の開発者へ
description: 新しいモデルを Bonsai AI Engine の NPU に載せる — 構造の移植、変換と量子化、参照との照合、カタログへの登録。
sidebar:
  label: 概要
  order: 0
---

モデルを Bonsai AI Engine に足す人、動かし方を詰める人のための部分です。構造の移植、NPU ごとの重みの形式の選び方、測り方、変換したものの公開を扱います。使う人やアプリの開発者には要りません。

**Bonsai AI Engine がすでに動かせる構造のモデル** (ファインチューン、蒸留、新しい版) はコードが要りません。[モデルを足す](/bonsaiai/ja/ai-dev/add-a-model/) の手順で、Hugging Face から定義だけで取り込めます。下の段階は、それ以上が要るモデルのためのものです。

## モデルが入るまで

| 段階 | すること | 読むもの |
|---|---|---|
| 1. 机上 | 入るか、速いか。重みのバイト数、各 NPU のメモリ、KV キャッシュ | [model-fit.md](https://github.com/shibukawa/bonsaiai/blob/main/docs/model-fit.md) |
| 2. 構造 | 構造を Go に移し、Hugging Face の実装と層ごとに CPU で照らし合わせる | [MODEL_ARCHITECTURE.ja.md](https://github.com/shibukawa/bonsaiai/blob/main/MODEL_ARCHITECTURE.ja.md)、[`bonsaiai-dev`](/bonsaiai/ja/ai-dev/bonsaiai-dev/) の `convert`、`check` |
| 3. NPU ごと | Apple: Go で書く Core AI のプログラム。AMD: IRON で作るカーネル (`tools/amd`)。Intel: Go で書く OpenVINO IR。Qualcomm: 同じプログラムを Go で QNN のグラフに下ろす | [amd-npu-models.md](https://github.com/shibukawa/bonsaiai/blob/main/docs/amd-npu-models.md)、[intel-npu-models.md](https://github.com/shibukawa/bonsaiai/blob/main/docs/intel-npu-models.md) |
| 4. 量子化 | NPU ごとに一番速く読める形式を、重みの誤差ではなく答えの崩れ方で選ぶ | [NPU ごとの注意](/bonsaiai/ja/npus/)、`bonsaiai-dev formats` |
| 5. 測る | メモリ (固定と常駐)、速さ、エネルギー | `bonsaiai-dev probe`、`powerbench`、`BONSAIAI_ENERGY` |
| 6. カタログ | `models.yaml` の項目 (用途、機械、メモリ、ライセンス)、`model-recipes.yaml` のレシピ、変換したものを取得元に置いて固定 | [モデルの定義](/bonsaiai/ja/ai-dev/definitions/) |

順番に意味があります。[新しいモデルのチェックリスト](https://github.com/shibukawa/bonsaiai/blob/main/docs/design/new-model-checklist.ja.md) に、これまでのモデルで遅れて見つかったことを、確かめる順に並べています。

## 決まりごと

- **速さより電力。** CPU に回した方が少し速くても、仕事は NPU に置きます。GPU は使いません。
- **読むバイトを減らす。** 1 トークンのエネルギーの大半は重みを読むこと。ビットを減らす、プログラムを減らす、MoE。
- **参照と比べる。** 変換したものを元のモデルと比べます (`tools/ref` が活性化を保存)。重みだけでなく答えで。

## 記録の場所

- [docs/design/](https://github.com/shibukawa/bonsaiai/tree/main/docs/design): 話題ごとの設計と測定 (Apple の Neural Engine、AMD、量子化、画像のモデル、MoE、メモリと電力)。
- [docs/known-issues.md](https://github.com/shibukawa/bonsaiai/blob/main/docs/known-issues.md): ベンダーの問題の回避と、直ったときにすること。
