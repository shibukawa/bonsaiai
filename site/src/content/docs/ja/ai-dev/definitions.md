---
title: モデルの定義
description: models.yaml と model-recipes.yaml — 置き場所、層の重なり方、extends、モデル自身のレシピ、エイリアスと picks、結果の見方。
sidebar:
  order: 3
---

どんなモデルがあり、用途が何を選び、モデルをどう変換するかは、コードではなく 2 つの YAML のファイルにあります。BonsaiAI は自分のものを組み込んでいて、自分のファイルで差分だけを書いて変えられます。

| ファイル | 入っているもの |
|---|---|
| `models.yaml` | モデル (取得元、ライセンス、メモリ、機能)、用途とメモリごとの選び方、エイリアス |
| `model-recipes.yaml` | 各モデルを NPU ごとにどう変換するか (形式、書き出しの引数、版) |

## 層

あとの層が前の層を変えます。

1. BonsaiAI 自身のファイル (組み込み)
2. 機械のもの: `/etc/bonsaiai/` (macOS は `/Library/Application Support/bonsaiai/`、Windows は `%ProgramData%\bonsaiai\`)
3. ユーザーのもの: `~/.config/bonsaiai/` (Windows は `%LOCALAPPDATA%\bonsaiai\`)
4. `BONSAIAI_MODELS` (と `BONSAIAI_RECIPES`)、またはコマンドの `--models FILE`
5. モデルの定義に書いたそのモデル自身の `recipe:`

あとの層は書いた欄だけを変えます: 表はキーごとに合成し、リストは丸ごと置き換えます。アプリが自分の定義を持ち込むこともできます (`ai.Definition`)。

## モデルを足す、変える

```yaml
# ~/.config/bonsaiai/models.yaml
version: 1
models:
  my-gptoss:
    extends: gpt-oss-20b        # tag 以外の欄とレシピを引き継ぐ
    tag: mine                   # gpt-oss:mine としてファミリーに入る
    recipe:                     # model-recipes.yaml の models.NAME と同じ形
      amd:
        args: [gptoss, "{in}", "{out}", --max-seq-len, "4096", --prefill-chunk, "256", --expert-places, "16", --host-route]

  LFM3-1.7B:
    memory: 9.5                 # 組み込みのモデルの欄を 1 つ

  Qwen3.6-35B-A3B:
    remove: true                # 消す: 用途、ファミリー、名前のどれでも選ばれない
```

- `extends: NAME` はほかのモデルの欄 (とレシピ) を引き継ぎます。自分のレシピがなければ、変換も継承元のものです。
- 組み込みのモデルのレシピを書くと警告が出ます。組み込みのモデルの固定した変換は、組み込みのレシピで作ったものだからです。
- コードが要るもの (`internal/llm/archs` にないアーキテクチャ、知らないトークナイザ、`tools/amd` にない書き出しのスクリプト) は、読むときか作るときにエラーになります。

## 用途、picks、エイリアス

```yaml
categories:
  translate:
    picks:
      - {machine: 8, model: plamo-3-translate-2b}   # 8 GB の列だけを置き換える
      - {machine: 24, remove: true}                 # 列を消す
aliases:
  plamo-3-translate-0.8b: my-distilled-translator   # 左が選ばれるところでは、どこでも右が動く
```

エイリアスは、用途、ファミリーのタグ、`-m`、API のリクエストなど、選ばれるところすべてでモデルを差し替えます。用途を書き直さなくて済みます。

## できあがりを見る

```sh
bonsaiai-dev models check                 # 読んだファイルを順に
bonsaiai-dev models check my-gptoss       # 定義とレシピを合成したものを、models.yaml の形で
```

`docker compose config` のように、どのコマンドも読むとおりのものを出します。各名前がこの機械で何を選ぶかは、`bonsaiai-chat models` などの `models` で見られます。

すべての欄の説明は [models.yaml](https://github.com/shibukawa/bonsaiai/blob/main/models.yaml) の先頭に、設計は [docs/model-table.md](https://github.com/shibukawa/bonsaiai/blob/main/docs/model-table.md) と [docs/model-recipes.md](https://github.com/shibukawa/bonsaiai/blob/main/docs/model-recipes.md) にあります。
