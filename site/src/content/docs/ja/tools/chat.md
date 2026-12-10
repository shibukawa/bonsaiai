---
title: bonsaiai-chat
description: NPU で動くチャット、翻訳、絵や音声についての質問、埋め込み検索、型の決まった判断。
sidebar:
  order: 1
---

:::note[最初に動かす前に]
このコマンドは、モデルを **bonsaiaid** の中で動かします。Bonsai AI Engine のすべてのコマンドで共有する、ユーザーごとのサービスです。コマンドとサービスを一度だけ入れてください:

```sh
go install github.com/shibukawa/bonsaiai/cmd/...@latest
bonsaiai service install      # macOS と Linux
```

Windows にはまだサービスがありません: コマンドの横で `bonsaiaid serve` を動かすか、`BONSAIAI_DAEMON=off` でコマンド自身のプロセスで動かします。NPU のドライバーは [インストール](/bonsaiai/ja/install/) に。
:::

ターミナルで言語モデルを使います。話す、翻訳する、絵や音声について聞く、文を埋め込みで検索する。`-m` は用途と機械のメモリでモデルを選びます (`chat`、`translate`、`vision`、`audio`、`embedding`)。コーディングエージェントは別のコマンドです: [bonsaiai-agent](/bonsaiai/ja/tools/agent/)。

## チャット

```sh
bonsaiai-chat                                   # ターミナルで会話
bonsaiai-chat "日本の首都はどこですか？"          # 1 つ答えて終わる
bonsaiai-chat -m translate "The cherry blossoms are in full bloom."   # PLaMo 3 Translate
bonsaiai-chat -m vision --image cat.jpg "何が写っている？"
bonsaiai-chat models                            # モデルと、この機械で各名前が選ぶもの
```

ターミナルでは `/` で始まるコマンドが使えます: `/model` でモデルを切り替え (それぞれに必要なものも出ます)、`/reset` で会話を消す、`/retry` で答え直す、`/think on|off`、`/image FILE`、`/audio FILE.wav`、`/help`。答えは標準出力、それ以外は標準エラーに出るので、`bonsaiai-chat "..." > answer.txt` で答えだけが残ります。

## 検索と判断

```sh
bonsaiai-chat search -m embedding    # 打った行を覚え、"? 質問" で探す
bonsaiai-chat search -m bekko-static-embedding-v1  # CPU で動く静的な埋め込み、40 言語
bonsaiai-chat systemone              # d1 モデルで型の決まった判断 (llama.cpp の System One API)
```

## よく使うフラグ

| フラグ | すること |
|---|---|
| `-m NAME` | モデル、用途 (`chat`、`translate`)、系統 (`gemma4`)、タグ (`chat:24g`、`plamo3translate:2b`) |
| `--system TEXT` | システムメッセージ |
| `--image FILE`、`--audio FILE.wav` | 絵や音声をプロンプトといっしょに送る (読めるモデルで) |
| `--to LANG`、`--from LANG`、`--form polite\|plain` | 翻訳モデルの訳し方 |
| `--think`、`--no-think`、`--think-budget N` | 先に考えるか、どれだけ考えるか |
| `--context N` | プロンプトと答えを合わせたトークン数 (小さいとメモリが減る) |
| `--memory GB` | そのメモリの機械のように動かす (`bonsaiai memory` で残せる) |
| `--idle 5m` | AMD: リクエストがこれだけ来ないと NPU のメモリを返す |
| `--yes-download` | ないモデルを聞かずに落とす |

## NPU ごと

- **Mac**: macOS 27 (Core AI)。初回にモデルを変換してコンパイルします (LFM3-1.7B で数分)。
- **AMD**: 取得元に変換済みのものがなければ、初回に IRON で変換します (`BONSAIAI_IRON_ENV`)。チャットのモデルは 4 ビットです。Qwen4-35B-A3B は 16 GB では各層 256 の専門家のうち 48 をメモリに置き、ほかはディスクから読みます。
- **Intel**: 同じコマンドで、モデルは OpenVINO IR。実機での確認はわずかです。
- **Snapdragon X**: チャット、翻訳、絵や音声を読むモデル (LFM3-VL、LFM3-Audio、LFM3-Omni)、埋め込み、判断のモデルが Hexagon NPU で動きます。重みは int8、活性化は 16 ビット。HTP 向けに先にコンパイルしたパッケージが取得元にあればそれを、なければ初回に変換、較正、コンパイルします。Snapdragon X2 Plus で LFM3-1.7B は毎秒約 46 トークン、Gemma 4 E2B は 31 (Gemma 4 の画像と音声は HTP では動きません)。

ほかのすべて: [CHAT.ja.md](https://github.com/shibukawa/bonsaiai/blob/main/CHAT.ja.md)
