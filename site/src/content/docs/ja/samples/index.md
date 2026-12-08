---
title: サンプル
description: Bonsai AI Engine の ai パッケージで作った小さなアプリ — 音声の通訳、音声アシスタント、奥行きのある絵、Photoshop 用のレイヤー。
sidebar:
  label: 概要
  order: 0
---

いくつかのモデルを、少しの自前のコードでつないだ小さなアプリです。AMD の NPU (Ryzen AI、Linux) と Mac の Neural Engine (macOS 27) で動きます。

| サンプル | すること | モデル | ダウンロード (Apple / AMD) |
|---|---|---|---|
| [interpreter](/bonsaiai/ja/samples/interpreter/) | マイクか録音の音声を、別の言語の音声に通訳する | Cohere Transcribe、PLaMo 3 Translate、LFM3-Audio | 8.1 GB / 8.9 GB |
| [voice-agent](/bonsaiai/ja/samples/voice-agent/) | 名前で呼ぶ日本語の音声アシスタント: 時刻、タイマー、天気、ニュース、Wikipedia | Cohere Transcribe、LFM3-1.7B (ツールつき)、Supertonic 3 | 6.0 GB / – |
| [parallax](/bonsaiai/ja/samples/parallax/) | カメラの前で頭を動かすと、奥行きがあるように回る絵 | Depth Anything 3、YuNet、FLUX.2 klein | 9.9 GB / 18.4 GB |
| [layers](/bonsaiai/ja/samples/layers/) | 絵を深度でレイヤーに分け、隠れていた部分を描き足して PSD に書く | Depth Anything 3、FLUX.2 klein | 9.9 GB / 18.4 GB |

大きさは 16 GB の機械のもので、`models.yaml` の値 (落とす変換済みのもの) です。モデルは一度落とせば、サンプルとコマンドで共有されます。parallax と layers は両方動かしても 1 つ分しか落としません。

## 動かす

```sh
cd samples
go run ./interpreter models            # モデル、必要な量、ネットワーク
go run ./interpreter models prepare    # 先に落として、変換して、コンパイルする
go run ./interpreter run talk.wav -o out.wav
```

- モデルの初回は数分かかります (Mac では FLUX.2 klein の編集のプログラムに最大 1 時間)。2 回目からは数秒で起動します。
- Mac では一度ビルドして (`go build -o bin/ ./...`) バイナリーを動かします。コンパイル済みのプログラムはプログラム名ごとなので、`go run` ではまたコンパイルします。
- カメラとマイクは [hwcamera](https://github.com/shibukawa/hwcamera) (cgo なし)、parallax の窓は [Ebitengine](https://ebitengine.org) です。

## interpreter のつなぎ方

```
mic → vad → transcribe → heard → commands → translate → said → speech → out
```

`transcribe`、`translate`、`speech` が NPU のモデルで、ほかは数行の Go です。話す処理は後ろで動くので、1 文を話しているあいだに次の文の翻訳が進みます。
