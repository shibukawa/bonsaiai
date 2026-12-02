---
title: モデルを足す
description: BonsaiAI がすでに動かせる構造のモデルを、Hugging Face から定義だけで取り込む — inspect、new、verify、変換。
sidebar:
  order: 2
---

BonsaiAI がすでに動かせる構造のモデル (ファインチューン、蒸留、知っているアーキテクチャの新しい版) は、コードを書かずに定義だけで足せます。`bonsaiai-dev models` のコマンドが、Hugging Face のリポジトリから、どのコマンドやアプリからも名前で使えるモデルまでを、1 段ずつ次に渡しながら進めます。

```
inspect ─▶ new ─▶ verify ─▶ package ─▶ 動かす
重みは      定義の   ファイルを   NPU 向けの   bonsaiai-chat -m NAME
落とさない  項目     そのまま確認  変換
   │
   └─ コードが要る: 先にアーキテクチャを移植
```

## 通しての例

```sh
# 1. 定義だけで動くか、どのモデルに近いか (重みは読まない)
bonsaiai-dev models inspect hf:acme/lfm3-1.7b-ja-distill

# 2. 近いモデルとの差分として、自分の定義に項目を書く
bonsaiai-dev models new hf:acme/lfm3-1.7b-ja-distill --extends auto

# 3. どのコマンドも読むとおりの、定義とレシピを見る
bonsaiai-dev models check lfm3-1.7b-ja-distill

# 4. 変換の前にファイルを確かめる: トークナイザ、チャットの形式、特殊トークン、テンソル
bonsaiai-dev models verify lfm3-1.7b-ja-distill

# 5. この機械の NPU 向けに変換する (取得元にあればそれを取る)
bonsaiai-dev models package lfm3-1.7b-ja-distill

# 6. ほかのモデルと同じように使う
bonsaiai-chat -m lfm3-1.7b-ja-distill "こんにちは"
```

リポジトリは `hf:OWNER/NAME[@REVISION]` か、ページのアドレス (`https://huggingface.co/OWNER/NAME`、`/tree/REV` なども) で書けます。

## 各段で確かめること

**inspect** は小さなファイル (config、トークナイザ、チャットのテンプレート) とチェックポイントのヘッダーだけを読み、3 つのどれかを答えます。終了ステータスでも分かります。

| 終了ステータス | 判定 | すること |
|---|---|---|
| 0 | 定義だけでよい | `new` に進む |
| 2 | コードが要る (知らないアーキテクチャ、config の設定、テンソルの並び、トークナイザ) | アーキテクチャを移植する ([port-architecture のスキル](https://github.com/shibukawa/bonsaiai/tree/main/.claude/skills/port-architecture)) |
| 3 | 近いモデルとチャットの形式か特殊トークンが違う | 出てきた違いを見る。`new --force` で書くこともできる |

近いモデルも順位をつけて出します (カードの `base_model`、同じトークナイザ、チャットのテンプレート、幅と層の数、持ち主)。メモリはそのモデルから見積もります。

**new** は、自分のファイル (`~/.config/bonsaiai/models.yaml`、または `--to FILE`。`--dry-run` は出すだけ) に項目を書き、それを入れて定義を読み直します。エラーならファイルを戻します。

```yaml
models:
  lfm3-1.7b-ja-distill:
    # bonsaiai-dev models new, hf:acme/lfm3-1.7b-ja-distill (2026-12-02)
    extends: LFM3-1.7B
    from: hf:acme/lfm3-1.7b-ja-distill@<commit>
    sha256: {model.safetensors: ...}
    about: "acme/lfm3-1.7b-ja-distill (extends LFM3-1.7B)"
```

- ほかの欄はすべて、レシピも含めて継承元から引き継ぎます。変換も継承元と同じ作り方です。
- `--tag` を付けなければ `tag` は書きません。タグを持つとファミリーに入り、ファミリーの既定に選ばれることがあるためです。名前でならいつでも動きます。
- カードのライセンスが違えばそれを書きます。パラメーター数が違えば、メモリとダウンロード量を継承元から比で見積もり、見積もりだと書きます。

**verify** は、変換の前にファイルをそのまま確かめます: トークナイザが読めて、決まった文 (日本語、英語、中国語、コード、絵文字) が元に戻り、継承元と同じ ID になること。チャットのテンプレートと特殊トークン。チェックポイントのすべてのテンソル (`--no-weights` でダウンロードを省く)。

**package** は、この機械の NPU 向けの変換を、レシピ (継承したもの、または自分のもの) で作ります。取得元にすでにあれば作らず、書き戻す取得元に置きます。

## まだできていないこと

| 段 | すること |
|---|---|
| `models try` | 作ったものを NPU で動かす: 参照との次のトークンの一致と KL、メモリ、速さ。`--write` で記録 |
| `models pack`、`models add` | 定義と詰めた変換をまとめたフォルダー (または 1 つのファイル)。ほかの機械やチームに渡す |
| `models status` | 足している途中の各モデルがどこまで進んだか |

設計の記録: [docs/design/model-import.ja.md](https://github.com/shibukawa/bonsaiai/blob/main/docs/design/model-import.ja.md)。定義の重なり方: [モデルの定義](/bonsaiai/ja/ai-dev/definitions/)
