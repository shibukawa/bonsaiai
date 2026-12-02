---
title: bonsaiai
description: NPU の状態、モデルのキャッシュ、モデルを動かすメモリ、設定、bonsaiaid のサービス、失敗したコマンドの issue の下書き。
sidebar:
  order: 5
---

身の回りを整えるコマンドです。NPU が何をしているか、キャッシュに何があるか、この機械でモデルをどう動かすか、失敗したときの手助け。

## 状態

```sh
bonsaiai status            # NPU、ドライバー、どれだけ忙しいか、何が使っているか、キャッシュ
bonsaiai status -w 2s      # Ctrl-C まで 2 秒ごとに出し直す
```

## キャッシュ

```sh
bonsaiai cache                        # 場所、中身、ディスクの空き
bonsaiai cache ls                     # モデルごと、最近使っていない順
bonsaiai cache prune --max-size 100GB # 最近使っていないものから、この大きさまで消す
bonsaiai cache prune --older-than 30d -n   # 消すものを見せるだけ
bonsaiai cache clear 'Qwen*'          # これらのモデルを消す (Core AI のコンパイル済みのものも)
```

## モデル

```sh
bonsaiai models list                  # 全コマンドの全モデルと、ここで各用途が選ぶもの
bonsaiai models prepare LFM3-1.7B     # いま落としてコンパイルし、あとはネットワークなしで動かす
bonsaiai models outdated              # この BonsaiAI なら作り直す変換
```

## モデルを動かすメモリ

```sh
bonsaiai memory LFM3-1.7B 8           # どのコマンドでも 8 GB の形で動かす (ほかのプログラムと並べるとき)
bonsaiai memory LFM3-1.7B             # いまの設定を見る
bonsaiai memory LFM3-1.7B --forget    # この機械のメモリに戻す
```

## 設定

```sh
bonsaiai config list                  # いま効いている設定と、それぞれの出どころ
bonsaiai config keys                  # キーの一覧
bonsaiai config add model-source file:///mnt/nas/bonsaiai
bonsaiai config set cache-max-size 200GB
bonsaiai config add model-allowlist nsfw
```

| キー | |
|---|---|
| `model-source` | Hugging Face より先にモデルを探す場所: フォルダー、WebDAV、HTTP、S3 |
| `model-allowlist`、`model-denylist` | NSFW のモデルを許す、ライセンスで断る (`license:non-commercial`) |
| `cache`、`cache-max-size`、`cache-min-free` | モデルの置き場所と、使ってよい量 |
| `memory` | モデルを選ぶときのメモリ |
| `hf-token` | Hugging Face のトークン (同意が要るモデル用) |

## サービス (bonsaiaid)

モデルは `bonsaiaid` という小さなデーモンの中で動きます。モデルを読み込み、NPU をプログラムどうしで分け合い、Apple のコンパイル済みのプログラムを 1 つのキャッシュにまとめます。

```sh
bonsaiai service install     # Mac は LaunchAgent、Linux は systemd のユーザーユニット
bonsaiai service status
bonsaiai service restart
```

## 失敗したとき

```sh
bonsaiai issue               # 最後に失敗したコマンドの GitHub の issue を下書きする
bonsaiai issue --print       # ブラウザーを開かずに下書きをここに出す
```

下書きには、コマンド、エラー、ログの最後、この機械の NPU が入ります。ホームのフォルダー、ユーザー名や機械の名前、取得元のアドレス、トークンは伏せられ、プロンプトはその長さに置き換わります。GitHub のページでボタンを押すまで何も送られません。

設計のメモ: [docs/cache-sharing.ja.md](https://github.com/shibukawa/bonsaiai/blob/main/docs/cache-sharing.ja.md)
