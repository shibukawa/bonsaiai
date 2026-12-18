---
title: bonsaiai
description: NPU の状態、モデルのキャッシュ、モデルを動かすメモリ、設定、bonsaiaid のサービス、失敗したコマンドの issue の下書き。
sidebar:
  order: 6
---

:::note[最初に動かす前に]
Bonsai AI Engine のすべてのコマンドは、モデルをユーザーごとのサービス **bonsaiaid** の中で動かします。要るときにコマンドが起動します。先にコマンドを入れてください。Mac と Linux は Homebrew、Windows は [リリース](https://github.com/shibukawa/bonsaiai/releases/latest) のインストーラー (`.msi`)、または Go で:

```sh
brew install shibukawa/tap/bonsaiai                       # Mac、Linux
go install github.com/shibukawa/bonsaiai/cmd/...@latest   # または Go で
```

ほかの入れ方と NPU のドライバーは [インストール](/bonsaiai/ja/install/) に。
:::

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
bonsaiai cache clear 'gpt-oss*'       # これらのモデルを消す (Core AI のコンパイル済みのものも)
```

## モデル

```sh
bonsaiai models list                  # 全コマンドの全モデルと、ここで各用途が選ぶもの
bonsaiai models prepare LFM3-1.7B     # いま落としてコンパイルし、あとはネットワークなしで動かす
bonsaiai models outdated              # この Bonsai AI Engine なら作り直す変換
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
```

| キー | |
|---|---|
| `model-source` | Hugging Face より先にモデルを探す場所: フォルダー、WebDAV、HTTP、S3 |
| `model-allowlist`、`model-denylist` | 使ってよいモデルと断るモデルを、ライセンスで (下) |
| `cache`、`cache-max-size`、`cache-min-free` | モデルの置き場所と、使ってよい量 |
| `memory` | モデルを選ぶときのメモリ |
| `hf-token` | Hugging Face のトークン (同意が要るモデル用) |

### モデルを絞る

ライセンスで断るなら `model-denylist` (断る方が許すより強い):

```sh
bonsaiai config add model-denylist license:non-commercial   # 重みが非商用のモデルは使わない
bonsaiai config add model-denylist license:conditional      # 条件つき (年商の上限、登録) も使わない
bonsaiai config add model-denylist license:lfm-open-1.0     # ライセンスを id で 1 つ
```

`model-allowlist` は逆で、`license:open` を入れると open のライセンスのモデルだけが動きます。各モデルのライセンスは [モデル](/bonsaiai/ja/models/) の表にあります。

モデルを名前で外すなら (その機械には大きすぎるモデルなど)、自分の `models.yaml` (`~/.config/bonsaiai/models.yaml`、変えるところだけ書く) で:

```yaml
version: 1
models:
  Qwen4-35B-A3B:
    remove: true   # この機械ではメモリが足りない: 用途、系統、名前のどれでも選ばれない
```

用途は、自分のモデルが断られたり外されたりすると次の候補を選びます。`-m` で名前を指したときは、理由つきのエラーになります。このファイルでできるほかのことは [docs/model-table.md](https://github.com/shibukawa/bonsaiai/blob/main/docs/model-table.md) に。

## サービス (bonsaiaid)

モデルは `bonsaiaid` という小さなデーモンの中で動きます。モデルを読み込み、NPU をプログラムどうしで分け合い、Apple のコンパイル済みのプログラムを 1 つのキャッシュにまとめます。

動いていなければコマンドが裏で起動し、リクエストが 5 分ないと終わります。`bonsaiai service` で扱います:

```sh
bonsaiai service status      # 動いているか、設定、持っているモデル
bonsaiai service stop        # 止める (次のコマンドがまた起動する)
bonsaiai service restart     # 新しい実行ファイルと、今の設定で動かし直す
bonsaiai service start       # 今起動し、止めるまで動かす (--foreground: このターミナルで)
bonsaiai service install     # システムと一緒に起動する: Mac は LaunchAgent、Linux は systemd のユーザーユニット、Windows はログイン時の Run キー
```

ログは Mac が `~/Library/Logs/bonsaiaid.log`、Linux が `~/.local/state/bonsaiai/bonsaiaid.log` (install 後は `journalctl --user -u bonsaiaid`)、Windows が `%LOCALAPPDATA%\bonsaiai\bonsaiaid.log`。

## 失敗したとき

```sh
bonsaiai issue               # 最後に失敗したコマンドの GitHub の issue を下書きする
bonsaiai issue --print       # ブラウザーを開かずに下書きをここに出す
```

下書きには、コマンド、エラー、ログの最後、この機械の NPU が入ります。ホームのフォルダー、ユーザー名や機械の名前、取得元のアドレス、トークンは伏せられ、プロンプトはその長さに置き換わります。GitHub のページでボタンを押すまで何も送られません。

設計のメモ: [docs/cache-sharing.ja.md](https://github.com/shibukawa/bonsaiai/blob/main/docs/cache-sharing.ja.md)
