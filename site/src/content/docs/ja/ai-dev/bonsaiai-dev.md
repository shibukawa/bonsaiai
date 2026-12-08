---
title: bonsaiai-dev
description: 開発者向け — インストールのレポート、NPU の測定、モデルの変換と参照との比較。
sidebar:
  order: 1
---

Bonsai AI Engine が動くかを確かめ、NPU を測り、モデルを変換して確かめるためのコマンドです。たいていの人に要るのは `report` だけです。

## 機械を確かめる

```sh
bonsaiai-dev report -o report.md     # 見つかった NPU 全部を、同梱のテスト用モデルで
bonsaiai-dev info                    # Bonsai AI Engine が使える NPU
```

`report` は見つけた NPU ごとに小さなテスト用モデルをコンパイルし、fp32 の参照と比べて時間を測り、issue に貼れる Markdown を書きます。確かめに失敗すると 2、NPU がないと 1 で終わります。

## NPU を測る

```sh
bonsaiai-dev probe                   # LLM の形のモデルで、重みの形式ごとの速さと大きさの上限
bonsaiai-dev powerbench              # Mac: powermetrics で 1 回あたりのエネルギー (sudo を一度聞く)
```

`probe` は Go でモデルを作るのでほかに何も要らず、リポジトリのない機械でも `go run github.com/shibukawa/bonsaiai/cmd/bonsaiai-dev@latest probe` で動きます。これまでの結果: [PROBE.ja.md](https://github.com/shibukawa/bonsaiai/blob/main/PROBE.ja.md)

## モデルを変換して確かめる

```sh
bonsaiai-dev convert -config config.json -weights model.safetensors -o out.mlpackage -seq 32
python tools/ref/ref_logits.py build/lfm3 build/lfm3/ref --seq 32     # Transformers での参照
bonsaiai-dev check -config build/lfm3/config.json -weights build/lfm3/model.safetensors -ref build/lfm3/ref
bonsaiai-dev formats                 # 重みの形式を比べる: 一致、パープレキシティ、時間
```

`convert` は既知のアーキテクチャ (LFM3、Gemma 4、gpt-oss、Qwen4-MoE、PLaMo 3、Cohere Transcribe、Whisper など。`convert -archs` で一覧) のグラフを `config.json` から Go で組み立て、Core ML のパッケージを書きます (`-backend intel` で OpenVINO IR)。`check` はそれを CPU で層ごとに参照と比べるので、最初にずれた層がすぐ分かります。Mac は要りません。

## コマンド

| コマンド | すること |
|---|---|
| `report` | NPU 全部を確かめ、issue 用のレポートを書く |
| `info` | NPU の一覧と、モデルの演算がどこで動くか |
| `probe` | 作ったモデルで NPU を測る |
| `powerbench` | Mac: Core ML のモデルのエネルギー |
| `convert`、`check`、`generate`、`formats` | チェックポイントの変換、確かめ、文の生成、形式の比較 |
| `prebuild` | Mac: Core AI のプログラムを前もってコンパイル |
| `mxfp4`、`lowbit`、`ngram` | MoE のチェックポイント (Qwen4-35B-A3B): 専門家を MXFP4 か 2・3 ビットのパックに、n-gram の埋め込みの表 |
| `agentbench` | コーディングエージェントを、モデルを決めて Exercism の問題で測る |
| `models inspect`、`models new`、`models verify`、`models check` | Hugging Face のモデルを定義だけで足す ([モデルを足す](/bonsaiai/ja/ai-dev/add-a-model/))。合成した定義を見る ([モデルの定義](/bonsaiai/ja/ai-dev/definitions/)) |
| `models fetch`、`models package` | どの機械でも、NPU 向けのモデルの変換を持ってくる・作る |
| `sources list`、`sources ls`、`sources import` | モデルを読み書きする共有の場所 |

ほかのすべて: [USAGE_DEV.ja.md](https://github.com/shibukawa/bonsaiai/blob/main/USAGE_DEV.ja.md)
