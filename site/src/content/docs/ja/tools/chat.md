---
title: bonsaiai-chat
description: NPU で動くチャット、翻訳、コーディングエージェント、エディター向けのエージェント、埋め込み検索。
sidebar:
  order: 1
---

ターミナルで言語モデルを使います。話す、翻訳する、小さなコーディングエージェントにフォルダーで作業させる、文を埋め込みで検索する。`-m` は用途と機械のメモリでモデルを選びます (`chat`、`translate`、`vision`、`embedding`)。

## チャット

```sh
bonsaiai-chat                                   # ターミナルで会話
bonsaiai-chat "日本の首都はどこですか？"          # 1 つ答えて終わる
bonsaiai-chat -m translate "The cherry blossoms are in full bloom."   # PLaMo 3 Translate
bonsaiai-chat -m vision --image cat.jpg "何が写っている？"
bonsaiai-chat models                            # モデルと、この機械で各名前が選ぶもの
```

ターミナルでは `/` で始まるコマンドが使えます: `/model` でモデルを切り替え (それぞれに必要なものも出ます)、`/reset` で会話を消す、`/retry` で答え直す、`/think on|off`、`/image FILE`、`/audio FILE.wav`、`/help`。答えは標準出力、それ以外は標準エラーに出るので、`bonsaiai-chat "..." > answer.txt` で答えだけが残ります。

## コーディングエージェント

```sh
bonsaiai-chat agent "main.go の add 関数のバグを直して"
bonsaiai-chat agent -C ~/src/demo --allow "go *,ls*" "mul 関数を足して"
```

道具は 4 つ (read、edit、write、bash) で、システムプロンプトも短いので、1.7B のモデルでも動かせます。コマンドやファイルの変更の前に聞き、書くのはフォルダー (`-C`) の中だけ。Linux ではコマンドを Landlock で閉じ込めます。会話をまたぐメモをフォルダーごとに残します。

## エディターで (ACP)

`bonsaiai-chat acp` は同じエージェントを、Agent Client Protocol を話すエディター向けにしたものです。Zed の `settings.json` に:

```json
{ "agent_servers": { "bonsaiai": { "command": "bonsaiai-chat", "args": ["acp", "-m", "LFM3-1.7B"] } } }
```

`bonsaiai-chat opencode` は、サーバーとその上の [OpenCode](https://opencode.ai) をいっしょに起動します。

## 検索と判断

```sh
bonsaiai-chat search -m embedding    # 打った行を覚え、"? 質問" で探す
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
| `-C DIR`、`-y`、`--allow PATTERNS` | エージェント: 作業フォルダー、聞かずに実行、聞かずに動かすコマンド |

## NPU ごと

- **Mac**: macOS 27 (Core AI)。初回にモデルを変換してコンパイルします (LFM3-1.7B で数分)。
- **AMD**: 取得元に変換済みのものがなければ、初回に IRON で変換します (`BONSAIAI_IRON_ENV`)。チャットのモデルは 4 ビットです。
- **Intel**: 同じコマンドで、モデルは OpenVINO IR。実機での確認はわずかです。
- **Snapdragon**: 試験的。チャットのモデルだけ。

ほかのすべて: [CHAT.ja.md](https://github.com/shibukawa/bonsaiai/blob/main/CHAT.ja.md)
