---
title: bonsaiai-server
description: NPU のモデルを OpenAI 互換の API で — チャット、responses、埋め込み、書き起こし、音声合成、画像。
sidebar:
  order: 3
---

:::note[最初に動かす前に]
このコマンドは、モデルを **bonsaiaid** の中で動かします。Bonsai AI Engine のすべてのコマンドで共有する、ユーザーごとのサービスで、要るときにコマンドが起動します。コマンドを一度だけ入れてください。Mac と Linux は Homebrew、Windows は [リリース](https://github.com/shibukawa/bonsaiai/releases/latest) のインストーラー (`.msi`)、または Go で:

```sh
brew install shibukawa/tap/bonsaiai                       # Mac、Linux
go install github.com/shibukawa/bonsaiai/cmd/...@latest   # または Go で
```

ほかの入れ方と NPU のドライバーは [インストール](/bonsaiai/ja/install/) に。
:::

NPU のモデルを OpenAI の API で出すので、OpenAI 向けに書かれたプログラムがそのまま動きます。チャット、埋め込み、書き起こし、音声合成、画像のモデルを全部並べ、リクエストで名指しされたものを読み込みます。

```sh
bonsaiai-server                                              # 127.0.0.1:8080
bonsaiai-server -m LFM3-1.7B,plamo-embedding-1b              # 起動時にこれらを読み込む
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"chat","messages":[{"role":"user","content":"日本の首都はどこですか？"}]}'
```

## エンドポイント

| エンドポイント | |
|---|---|
| `GET /v1/models` | 全モデルと、読み込み済みか・準備済みか |
| `POST /v1/chat/completions` | ストリーミング、ツール、推論、メッセージ中の画像と音声 |
| `POST /v1/responses` | Responses API (Codex CLI、OpenAI Agents SDK) |
| `POST /v1/completions` | プロンプトをそのまま続ける |
| `POST /v1/embeddings` | `input_type` (`query`/`document`) と `truncate` も |
| `POST /v1/audio/transcriptions`、`/translations` | Cohere Transcribe 2.0 か Whisper (translations は Whisper)。WAV、MP3、FLAC、Ogg、ブラウザーやスマホの形式 |
| `POST /v1/audio/speech` | MP3、WAV、FLAC の音声 (Opus、AAC は OS のコーデックで) |
| `POST /v1/images/generations`、`/edits` | FLUX.2 klein ほか。最大 4 枚の絵からの編集 |

OpenAI 自身のモデル名 (`whisper-1`、`tts-1`、`gpt-image-1` など) はその種類の既定のモデルに回るので、OpenAI 向けに設定したクライアントがそのまま使えます。

## よく使うフラグ

| フラグ | 既定 | |
|---|---|---|
| `--listen ADDR` | `127.0.0.1:8080` | ほかのアドレスでは `--api-key` (か `--no-api-key`) が要る |
| `--api-key KEY,...` | なし | リクエストが持つべきキー (`Authorization: Bearer`、`x-api-key`) |
| `--cors ORIGINS` | なし | ブラウザーから呼んでよいウェブページ |
| `-m NAME,...` | `LFM3-1.7B` | 起動時に読み込んで持ち続けるモデル |
| `--default NAME,...` | | `model` のないリクエストが行く、種類ごとのモデル |
| `--unload-after 10m` | `10m` | リクエストで読み込んだモデルを、使われないとこれだけで手放す |
| `--think`、`--think-budget N` | モデルの定義 | リクエストが言わないときの考え方 |
| `--idle 5m` | `5m` | AMD: 待っているあいだ NPU のメモリを返す |

リクエストは 1 つずつ動きます。前と同じ始まりのプロンプトは読み直さず、再起動のあとも同じです (`--prompt-cache`)。

ほかのすべて: [SERVER.ja.md](https://github.com/shibukawa/bonsaiai/blob/main/SERVER.ja.md)
