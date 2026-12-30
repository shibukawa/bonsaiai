---
title: bonsaiai-agent
description: NPU のチャットのモデルで動くコーディングエージェント — ターミナルで、ACP でエディターから、OpenCode で。
sidebar:
  order: 2
---

:::note[最初に動かす前に]
このコマンドは、モデルを **bonsaiaid** の中で動かします。Bonsai AI Engine のすべてのコマンドで共有する、ユーザーごとのサービスで、要るときにコマンドが起動します。コマンドを一度だけ入れてください。Mac と Linux は Homebrew、Windows は [リリース](https://github.com/shibukawa/bonsaiai/releases/latest) のインストーラー (`.msi`)、または Go で:

```sh
brew install shibukawa/tap/bonsaiai                       # Mac、Linux
go install github.com/shibukawa/bonsaiai/cmd/...@latest   # または Go で
```

ほかの入れ方と NPU のドライバーは [インストール](/bonsaiai/ja/install/) に。
:::

道具は 4 つ (read、edit、write、bash) で、システムプロンプトも短いので、1.7B のモデルでも動かせるコーディングエージェントです。OpenCode の最初のリクエストが約 7.4K トークンなのに対して約 630 トークンなので、文脈のほとんどを作業に使えます。bonsaiai-chat と同じエンジンの上で、間に HTTP を挟まずに動きます。

モデルは用途 `agent` で選びます。Apple、AMD、Qualcomm の 16 GB からは FrogNano-4B (Microsoft が Qwen3.5-4B をコーディングエージェント向けに鍛えたもの。英語と Python が中心) で、agentbench の Exercism の 130 問のうち 121 問を解きます。コードを書く速さは M2 で毎秒 21.6〜25.9 トークン、Ryzen AI 9 365 で 21.5〜31.8 (プロンプトからの下書きが効く編集では 62)、Snapdragon X2 Plus で 22〜26。8 GB と Intel では LFM3-1.7B です。`-m` でほかのモデルも選べます。

## ターミナルで

```sh
bonsaiai-agent "main.go の add 関数のバグを直して"         # 1 つの作業をして終わる
bonsaiai-agent -C ~/src/demo --allow "go *,ls*" "mul 関数を足して"
bonsaiai-agent                                            # ターミナルで作業を受け付ける
```

- 作業するのは `-C` (今のディレクトリ) の中で、その外にはファイルを書きません。Linux ではコマンドを Landlock でそのディレクトリに閉じ込めます。
- コマンドやファイルの変更の前に聞きます。`--allow` に合うコマンドは聞かずに動かし、`-y` は何も聞きません。
- ファイルを変えた回のあとに確認のコマンドを動かします (`go.mod` なら `go test ./...`、`cargo test`、`npm test`、pytest、`make test`、または `--check COMMAND`)。失敗したまま終わった作業は終了ステータス 1 です。
- 会話をまたぐメモをフォルダーごとに残します。「テストは make check で動くと覚えておいて」と言えば覚えます (`/memory` で見る、`--no-notes` で止める)。
- `--tools search` で、思い出す代わりに調べる (Wikipedia、Brave、SearXNG) アシスタントになります。

## 大きなプロジェクトでコードを探す

エージェントはプロジェクトのコードの地図を作って、そこからコードを引けます。Go、JavaScript、TypeScript、Python の定義、それを呼ぶ側と呼ぶもの、届くテストです。どう使うかはモデルごとの設定です (models.yaml の `code_search`、または `--code-search`):

- `explore`: 名前のソース、呼ぶ側、テストを 1 回で見せるツール (gpt-oss-20b)
- `hints`: ツールは増やさず、`ls` と `grep` の後に地図の知っていること (ディレクトリの宣言、名前の定義の場所) を添える
- `grep`: どちらもなし (既定)

自前のベンチマーク (Go、JavaScript、Python の約 7,000 行の Web サービスで、バグを直し機能を足す) では、gpt-oss-20b は `explore` でプロンプトのトークンが 15〜30 % 減り、解けたバグの数は同じでした。小さいモデルはもともと `grep` でコードを見つけられていて、新しいツールは効きませんでした (Gemma 4 E4B はかえって悪くなった)。ヒントは少し効きました。

## エディターで (ACP)

`bonsaiai-agent acp` は同じエージェントを、Agent Client Protocol を話すエディター (Zed など) 向けにしたものです。Zed の `settings.json` に:

```json
{ "agent_servers": { "bonsaiai": { "command": "bonsaiai-agent", "args": ["acp", "-m", "LFM3-1.7B"] } } }
```

セッションはエディターのディレクトリで動き、モードはエディターで選びます: `ask` (既定)、`edit` (ファイルは聞かずに変える)、`yes`。変更は差分で見え、エディターで開いているファイルは保存前の内容で読み、エディターが渡す MCP のサーバーは道具になります。セッションは残り、あとで開き直せます。

## OpenCode

```sh
bonsaiai-agent opencode                     # チャットのモデルを出し、その上で OpenCode を動かす
bonsaiai-agent opencode -- run "main.go のバグを直して"
```

## よく使うフラグ

| フラグ | すること |
|---|---|
| `-m NAME` | チャットのモデル (ツールを呼べるもの): `chat`、系統、名前 |
| `-C DIR` | 作業ディレクトリ |
| `-y`、`--allow PATTERNS` | 聞かずに実行、聞かずに動かすコマンド |
| `--check COMMAND`、`--no-check` | 作業を確かめるコマンド |
| `--tools LIST` | 既定は `read,edit,write,bash`。`search`、`fetch`、`check`、`explore` も |
| `--code-search HOW` | `explore`、`hints`、`grep` (既定はモデルの設定) |
| `--steps N`、`-n N` | 1 つの作業の最大の回数 (30)、答えのトークン数 (2048) |
| `--yes-download` | ないモデルを聞かずに落とす |

ほかのすべて: [CHAT.ja.md](https://github.com/shibukawa/bonsaiai/blob/main/CHAT.ja.md) の 6〜8 節
