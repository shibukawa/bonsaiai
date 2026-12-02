---
title: BonsaiAI のしくみ
description: BonsaiAI の 5 つの層 — アプリ、Go のライブラリ ai、bonsaiaid、モデルの置き場、NPU ごとのバックエンド。
sidebar:
  label: しくみ
  order: 0
---

BonsaiAI は 5 つの層でできています。コマンドもほかと同じアプリで、自分のアプリが使うのと同じ Go のライブラリの上に作られています。

| 層 | 何か |
|---|---|
| **アプリ** | `bonsaiai-chat`、`bonsaiai-image`、`bonsaiai-audio`、`bonsaiai-server`、[サンプル](/bonsaiai/ja/samples/)、そして自分のアプリ。 |
| **Go のライブラリ `ai`** | どのアプリもこの上に作られています。用途 (`chat`、`translate`、`image`) でモデルを指し、この機械のメモリに合わせて計画・準備し、つないで流します ([ライブラリ](/bonsaiai/ja/library/))。実際の仕事は bonsaiaid に渡します。 |
| **bonsaiaid** | ユーザーごとに 1 つの、NPU とモデルを受け持つプロセス。モデルを落として準備し、すべてのアプリのために 1 度だけ読み込み、NPU を呼び出しごとに順に渡します。[詳しく](/bonsaiai/ja/architecture/bonsaiaid/) |
| **モデルの置き場** | ディスクの 1 つのキャッシュ。モデルは Hugging Face の BonsaiAI のリポジトリか、ネットワーク内のキャッシュ (S3、NFS、WebDAV) から、この機械の NPU 向けに変換済みで来ます。[詳しく](/bonsaiai/ja/architecture/model-data/) |
| **NPU ごとのバックエンド** | Apple の Neural Engine は Core AI、AMD の XDNA は `amdxdna` ドライバー、Intel の NPU は Level Zero、Qualcomm の Hexagon は QNN。Go で書かれ cgo を使わず、ベンダーのライブラリは実行時に読み込みます。 |

上の 2 つは各アプリのプロセスの中に、下の 3 つはそのユーザーのすべてのアプリで共有します。

## 守っていること

- **NPU だけ。** 一部が CPU や GPU で動くことになるモデルは、動かす前に断ります。例外ははっきり決めています: AMD の NPU では CPU より遅いごく小さなモデルと、大きな MoE のモデルの専門家。
- **使う人の機械に Python は要らない。** モデルは Hugging Face の BonsaiAI のリポジトリから、NPU ごとに変換済みで来ます。BonsaiAI の変換は Go で書いていて、Python の道具が要るのは、変換済みが公開されていないモデルの AMD のカーネルだけです。
- **メモリで選ぶ。** 用途でプログラムに要るものを言えば、機械のメモリがモデルを選びます ([モデル](/bonsaiai/ja/models/))。
- **先に準備して、オフラインで動く。** ダウンロードは準備のときに済ませ、準備したモデルはネットワークなしで動きます。
- **メモリを先に考える。** 大きなモデルは一部ずつ動かし、使わないものは返します ([トップページ](/bonsaiai/ja/) に 1.9 GB で描く画像のモデルの図)。
