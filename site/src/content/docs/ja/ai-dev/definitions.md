---
title: モデルの定義
description: 自分のファイル 1 つ (自分の models.yaml) で、モデルを足し、Bonsai AI Engine のモデルを変えたり消したりし、変換のレシピも書き、extends で既存のモデルを広げる。
sidebar:
  order: 3
---

どんなモデルがあり、用途が何を選び、モデルをどう変換するかは、コードではなく定義にあります。**書くのは自分のファイル 1 つ**、`~/.config/bonsaiai/models.yaml` (Windows は `%LOCALAPPDATA%\bonsaiai\models.yaml`) で、変えるところだけを書きます。どのコマンドやアプリも読む Bonsai AI Engine 自身の定義に、その上から重なります。

## 1 つのファイルに全部

```yaml
# ~/.config/bonsaiai/models.yaml
version: 1
models:
  # Bonsai AI Engine にあるモデルの上に作る自分のモデル: 欄とレシピを引き継ぎ、変えるところだけ書く
  gpt-oss-small:
    extends: gpt-oss-20b
    tag: small                    # ファミリーに入る: -m gpt-oss:small
    memory: {amd: 6.0}           # 自分の機械で測った値
    recipe:                       # 変換のしかたも同じファイルに
      amd:
        args: [iron_gptoss_lm:GptOss, "{in}", "{out}", --max-seq-len, "4096", --prefill-chunk, "256", --expert-places, "8", --host-route]

  # Hugging Face のファインチューン (bonsaiai-dev models new が書いてくれる)
  lfm3-1.7b-ja-distill:
    extends: LFM3-1.7B
    from: hf:acme/lfm3-1.7b-ja-distill@<commit>

  # Bonsai AI Engine 自身のモデル: 欄を 1 つ変える、または消す
  LFM3-1.7B:
    memory: 9.5
  Qwen3.6-35B-A3B:
    remove: true                  # この機械では、用途、ファミリー、名前のどれでも選ばれない

categories:                       # 用途が機械のメモリごとに選ぶもの
  translate:
    picks:
      - {machine: 8, model: plamo-3-translate-2b}   # 8 GB の列だけを置き換える

aliases:                          # 左が選ばれるところでは、どこでも右が動く
  LFM3-1.7B: lfm3-1.7b-ja-distill
```

## extends

`extends: NAME` は、ほかのモデルの上にモデルを作ります。Docker Compose の `extends` と同じ考え方です。

- **欄**はそのモデルから: 取得元 (`from` を書かなければ)、種類、ファミリー、機能、ライセンス、メモリ、動かし方。`tag` とファイルのハッシュ (`sha256`) は引き継ぎません: タグを書いたときだけファミリーに入り、名前でならいつでも動きます。
- **レシピ**も引き継ぎます: 自分の `recipe:` がなければ、変換は継承元のものです。書けば継承元のレシピの上に重なります: 表はキーごとに合成、リスト (`args` など) は丸ごと置き換え、値は書いたときだけ。
- 継承したモデルをさらに継承することもでき、層ごとに下の上に重なります。

コードが要るもの (Bonsai AI Engine にないアーキテクチャ、知らないトークナイザ、ない書き出しのスクリプト) は、定義を読むときかモデルを作るときにエラーになります。[モデルを足す](/bonsaiai/ja/ai-dev/add-a-model/) の手順なら、何かを書く前にそれがわかります。

## 用途、picks、エイリアス

- `categories.用途.picks` は、用途の選び方を列 (`machine: 8`、`16`、`24`) ごとに置き換えます。`{machine: N, remove: true}` で列を消します。
- エイリアスは、用途、ファミリーのタグ、`-m`、API のリクエストなど、選ばれるところすべてでモデルを差し替えます。1 行で、組み込みのモデルの代わりに自分のモデルを使えます。

## 定義がどこから来るか

あとのものが前のものの上に重なります。

1. Bonsai AI Engine 自身のもの (組み込み)
2. 機械のもの: `/etc/bonsaiai/models.yaml` (macOS は `/Library/Application Support/bonsaiai/`、Windows は `%ProgramData%\bonsaiai\`)
3. ユーザーのもの: `~/.config/bonsaiai/models.yaml`
4. `BONSAIAI_MODELS` (`:` 区切りのファイル)、またはコマンドの `--models FILE`
5. アプリがコードで渡すもの (`ai.Definition`)

リポジトリの中では、Bonsai AI Engine は定義を 2 つのファイルに分けています: `models.yaml` (動かすときに要るもの) と `model-recipes.yaml` (変換を作るときに要るもの)。読むときは 1 つにまとめます。自分の定義は分けなくてよく、モデルの `recipe:` はその定義の中に書きます (別のレシピのファイルも使えます: 自分の `models.yaml` の隣か `BONSAIAI_RECIPES`)。

## できあがりを見る

```sh
bonsaiai-dev models check                       # 読んだファイルを順に
bonsaiai-dev models check gpt-oss-small         # 定義とレシピを合成したものを、1 つの models.yaml の形で
```

`docker compose config` のように、どのコマンドも読むとおりのものを出します。各名前がこの機械で何を選ぶかは、`bonsaiai-chat models` などの `models` で見られます。

すべての欄の説明は [models.yaml](https://github.com/shibukawa/bonsaiai/blob/main/models.yaml) の先頭に、設計は [docs/model-table.md](https://github.com/shibukawa/bonsaiai/blob/main/docs/model-table.md) と [docs/model-recipes.md](https://github.com/shibukawa/bonsaiai/blob/main/docs/model-recipes.md) (自分の層は 8 節) にあります。
