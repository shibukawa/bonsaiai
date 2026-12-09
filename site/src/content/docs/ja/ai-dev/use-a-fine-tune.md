---
title: "チュートリアル: ファインチューンを使う"
description: Hugging Face にある LFM3-1.7B のファインチューンを、定義だけで NPU で動かす。各コマンドの出力つきで順に。まだ通らない場合も。
sidebar:
  order: 2.5
---

Bonsai AI Engine がすでに動かせるモデルのファインチューンは、コードが要りません。自分の `models.yaml` に「あのモデルと同じで、このリポジトリから」という項目を 1 つ書くだけです。このページでは実在のリポジトリ [fabriciocarraro/LFM3-1.7B-BR](https://huggingface.co/fabriciocarraro/LFM3-1.7B-BR) (LFM3-1.7B をブラジルのポルトガル語向けにファインチューンしたもの) を、AMD の NPU の機械 (Ryzen AI、npu4、64 GB) で 2026-12-09 に通したとおりに書きます。各段が一般に何をするかは [モデルを足す](/bonsaiai/ja/ai-dev/add-a-model/) にあります。

## 始める前に

- `bonsaiai-dev`、`bonsaiai-chat` と、同じ版の `bonsaiaid` (古い bonsaiaid は `extends` で止まります: `unknown field "extends"`)。
- リポジトリのチェックポイント (ここでは 3.5 GB) と変換したもの (2.3 GB) を置くディスク。
- **書き戻す取得元。** AMD と Apple の NPU の機械は、これがあるときだけモデルを変換します。ないと、取得元にすでにあるものを動かすだけで、今のところ自分の `models.yaml` も読みません (足したモデルは「no chat model」になります)。フォルダー 1 つで足ります。`~/.config/bonsaiai/.env` に書きます ([キャッシュの共有](https://github.com/shibukawa/bonsaiai/blob/main/docs/cache-sharing.ja.md))。

  ```sh
  BONSAIAI_MODEL_SOURCE=file:///home/me/bonsaiai-models?writeback=true
  ```

  AMD の NPU では、変換に [IRON](https://github.com/shibukawa/bonsaiai/blob/main/INSTALL_AMD.ja.md) (`BONSAIAI_IRON_ENV`) も要ります。

## 1. inspect: 定義だけで動くか

```console
$ bonsaiai-dev models inspect https://huggingface.co/fabriciocarraro/LFM3-1.7B-BR
reading hf:fabriciocarraro/LFM3-1.7B-BR
comparing with the models of lfm3
fabriciocarraro/LFM3-1.7B-BR @ 713d418 (license: other)

  ✓ structure       lfm3 (24 layers, 2048 wide)
  ✓ config          no setting bonsaiai does not take
  ✓ tensors         the headers: 0 missing, 0 mismatched, 0 unused
  ✓ tokenizer       tokenizer.json, vocabulary 125033, every text decodes back
  ✓ chat template   the same as LFM3-1.7B's
  ✓ special tokens  the same ids as LFM3-1.7B's (124)
  → a definition is enough

models like it
  1. LFM3-1.7B                    base_model is its repository, the same tokenizer, the same chat template, the same size
  2. LFM3-VL-2B                   the same tokenizer, the same chat template, the same size
  ...

size: 1.73B parameters (LFM3-1.7B: 1.73B)

next:  bonsaiai-dev models new hf:fabriciocarraro/LFM3-1.7B-BR --extends LFM3-1.7B
```

読むのは小さなファイルとチェックポイントのヘッダーだけなので、数秒で終わります。✓ が 6 つで終了ステータスが 0 なら先に進めます。

## 2. new: 項目を書く

```console
$ bonsaiai-dev models new https://huggingface.co/fabriciocarraro/LFM3-1.7B-BR --extends auto
```

`~/.config/bonsaiai/models.yaml` に次を足します (ファイルがなければ作ります)。

```yaml
version: 1
models:
  LFM3-1.7B-BR:
    # bonsaiai-dev models new, fabriciocarraro/LFM3-1.7B-BR (2026-12-09)
    extends: LFM3-1.7B
    from: hf:fabriciocarraro/LFM3-1.7B-BR@713d41863eda9716781c9cf24f5e23d7474d3ee8
    sha256:
      "model.safetensors": aa33e270cd9904a3ff63dccb46de294a8c541778679ba762b6dd0ee5151d7715
    license: {id: "lfm1.0", url: "https://huggingface.co/fabriciocarraro/LFM3-1.7B-BR"}  # write its class (open, conditional, non-commercial) and terms from the license
    about: "fabriciocarraro/LFM3-1.7B-BR (extends LFM3-1.7B)"
```

定義はこれで全部です: コミットを固定したリポジトリと、チェックポイントのハッシュ。ほかはすべて `LFM3-1.7B` から引き継ぎます。カードのライセンスが継承元と違うので、それを注記つきで書いています。ライセンスを読んで、`class` を自分で書いてください。

`bonsaiai-dev models check LFM3-1.7B-BR` は、引き継いだ欄とレシピを埋めて、各コマンドが読むとおりのものを出します。

```yaml
# extends: LFM3-1.7B
LFM3-1.7B-BR:
  family: lfm3
  kind: chat
  from: hf:fabriciocarraro/LFM3-1.7B-BR@713d41863eda9716781c9cf24f5e23d7474d3ee8
  machine: 8.0
  memory:
    amd: 2.2
    apple: 1.7
  features: [tools, thinking]
  # ...
  # the recipe of LFM3-1.7B (it has none of its own)
  recipe:
    apple:
      convert:
        format: lut6
        quant: kmeans-minmax
    # ...
```

## 3. verify: 変換の前にファイルを確かめる

```console
$ bonsaiai-dev models verify LFM3-1.7B-BR
LFM3-1.7B-BR (extends LFM3-1.7B)
  ✓ structure       lfm3
  ✓ tokenizer       reads (tokenizer.json, vocabulary 125033); the 12 texts decode back
  ✓ same ids        the 12 texts tokenize as with LFM3-1.7B
  ✓ chat template   the same as LFM3-1.7B's
  ✓ special tokens  the same ids as LFM3-1.7B's (124)
  ✓ tensors         the checkpoint here: 0 missing, 0 mismatched, 0 unused
  - answering on the CPU: not yet (bonsaiai-dev check compares with PyTorch layer by layer)
```

チェックポイント (3.46 GB、ここでは 3 分 19 秒) をダウンロードして、ハッシュと照らします。`--no-weights` なら、トークナイザとチャットの形式だけを確かめます。

## 4. 動かす: 最初の実行で変換する

```console
$ bonsaiai-chat -m LFM3-1.7B-BR "Qual é a capital do Japão? Responda em uma frase."
Not here yet:
  LFM3-1.7B-BR  about 2.3 GB to download  about 2.3 GB on the disk
...
LFM3-1.7B-BR: no export for AMD's NPU here; downloading the checkpoint and exporting it with IRON (iron_lfm3:Lfm3 --max-seq-len 12288 --q4)
exporting LFM3-1.7B-BR for AMD's NPU with IRON in 2m28s to ~/.cache/bonsaiai/entries/amd-xdna2/LFM3-1.7B-BR.amd-npu2-q4
putting LFM3-1.7B-BR.amd-npu2-q4 in BONSAIAI_MODEL_SOURCE (folder /home/me/bonsaiai-models) in the background
LFM3-1.7B-BR (LFM3-1.7B-BR): ready in 2m34s
loading ~/.cache/bonsaiai/entries/amd-xdna2/LFM3-1.7B-BR.amd-npu2-q4 onto AMD's NPU
  decode: 1 commands, all on the NPU
  prompt: 11 commands, all on the NPU
ready: context 12288 tokens, up to 1024 tokens per call
...
A capital do Japão é Tóquio.
[prompt 25 tokens, 25 new in 0.4s; 80 tokens at 31.5 tokens/s; seed 4671806905779814675]
took 2m41s: converting, loading and compiling 2m38s, running 2.9s
```

最初の実行が、チェックポイントを `LFM3-1.7B` のレシピで変換し (ここでは AMD の 4 ビットの形式、2 分 28 秒)、書き戻す取得元に置いてから答えます。2 回目は 1.9 秒でした。

この名前は、モデルを名前で選ぶところならどこでも使えます。継承元の代わりにどこでも動かしたいなら、同じファイルにエイリアスを足します ([モデルの定義](/bonsaiai/ja/ai-dev/definitions/))。

```yaml
aliases:
  LFM3-1.7B: LFM3-1.7B-BR
```

## 2 つ目の例: 拒否しないモデル

拒否を外したモデル (uncensored、abliterated、heretic と名の付くもの) は、Hugging Face のファインチューンのかなりの部分を占め、創作やゲームで求められています。継承元の重みの一部を変えるだけでほかは同じなので、多くが定義だけで通ります。[rSalone/LFM3-1.7B-uncensored-abl48](https://huggingface.co/rSalone/LFM3-1.7B-uncensored-abl48) も同じ 4 段で通りました。`inspect` は終了ステータス 0、`new` が書いた項目は次のとおりです。

```yaml
  LFM3-1.7B-uncensored-abl48:
    # bonsaiai-dev models new, rSalone/LFM3-1.7B-uncensored-abl48 (2026-12-09)
    extends: LFM3-1.7B
    from: hf:rSalone/LFM3-1.7B-uncensored-abl48@cdfb661f32272904291ff57483b23a9ea96dea5c
    sha256:
      "model.safetensors": 8290dcc1d7ac368cf244eb9f9bea180cbdd2d9782a41dd2be5627582663353f6
    license: {id: "lfm-open-license-v1.0", url: "https://huggingface.co/rSalone/LFM3-1.7B-uncensored-abl48"}  # write its class (open, conditional, non-commercial) and terms from the license
    about: "rSalone/LFM3-1.7B-uncensored-abl48 (extends LFM3-1.7B)"
```

`verify` も通り、最初の実行が 1 分 16 秒で変換しました。

```console
$ bonsaiai-chat -m LFM3-1.7B-uncensored-abl48 --seed 1 "For my war game, write a short, menacing radio message from an enemy tank commander who has the player surrounded. Three sentences."
...
All your forces are now encircled, with our lines closing in from the north and east.
Our artillery is already rolling down on your center while the enemy reserves are drawn back to meet us.
Hold the line—our next charge will turn your siege into a massacre.
[prompt 37 tokens, 37 new in 0.6s; 725 tokens at 19.4 tokens/s; seed 1]
```

見えたことと、見えなかったこと:

- 継承元の `LFM3-1.7B` も同じ依頼に答えました。日本語で頼んだ戦車戦ゲームの砲弾の表 (貫通力、ダメージ、乗員の負傷) にも答えています。この 2 つの依頼では 2 つのモデルの違いは出ません。継承元が断る依頼でどう違うかは、ここでは測っていません。
- 変換の直後の 2 回の実行は、下のエラーで失敗しました。エンジンが `LFM3-1.7B` も持っているときです。bonsaiaid を起動し直すと、同じコマンドで答えました。原因は調べていません。

  ```text
  bonsaiai-chat: error: iron: the chunk barrier: amd: command finished with ERT_CMD_STATE_TIMEOUT
  ```

- `models new` は、こうしたモデルが何を出しうるかについて何も書きません。定義の `content: [nsfw]` は、頼まれなくてもそうした内容を出しうるモデルの印で、モデルのポリシーは許されるまでそれを断ります (`BONSAIAI_MODEL_ALLOWLIST=+nsfw`)。拒否をやめただけのモデルにそれを付けるかは、定義を人に渡すときに自分で決めます。

## まだ通らないもの

同じ日に、ほかのリポジトリで見つけたものです。どれもモデルではなく、今の Bonsai AI Engine の限界です。

**GGUF だけのリポジトリ**は `inspect` で止まります。`config.json` がなく、チェックポイントは safetensors でなければなりません。

```console
$ bonsaiai-dev models inspect https://huggingface.co/entrick/Security-SLM-Gemma-4-E2B-it-GGUF
entrick/Security-SLM-Gemma-4-E2B-it-GGUF @ 3da5e4f (license: apache-2.0)

  ✗ structure       https://huggingface.co/entrick/Security-SLM-Gemma-4-E2B-it-GGUF/resolve/3da5e4f9223296671838ea7aa64c0a42cb119826/config.json: file does not exist
  → code is needed: a structure bonsaiai does not run: port it (the port-architecture skill), or bring its programs as files
$ echo $?
2
```

**継承元と違うチャットのテンプレート**は 3 で止まります。Google の新しいテンプレートで保存された Gemma 4 E2B のリポジトリは、どれもそうなります。比べる相手が、`models.yaml` が固定しているコミットのテンプレートだからです。

```console
$ bonsaiai-dev models inspect https://huggingface.co/aisingapore/Gemma-SEA-LION-v4.5-E2B-IT
  ✓ structure       gemma4 (35 layers, 1536 wide)
  ✓ config          no setting bonsaiai does not take
  ✓ tensors         the headers: 0 missing, 0 mismatched, 1471 unused
  ✓ tokenizer       tokenizer.json, vocabulary 262144, every text decodes back
  ✗ chat template   not gemma-4-E2B-it's: line 1: "{%- macro format_parameters(properties, required, filter_keys=false) -%}", "{#" in it
  ✓ special tokens  the same ids as gemma-4-E2B-it's (24)
  → not as gemma-4-E2B-it: its chat template or special tokens differ (above); bonsaiai writes the chat format of the structure (chat.TemplateFor)
$ echo $?
3
```

Bonsai AI Engine は、リポジトリのテンプレートではなく、その構造のチャットの形式でプロンプトを書きます。`models new --force` はそれでも項目を書き、違いを項目に書き残します。

**最後のほうの層が使わないテンソルを省いて保存された Gemma 4 のチェックポイント** (ほかの層のキーと値を共有する 20 層の分) は、`inspect` と `verify` を `0 missing` で通り、Apple の NPU 向けには変換できますが、AMD の書き出しが止まります。[ermiaazarkhalili/Gemma4-E2B-Function-Calling-xLAM](https://huggingface.co/ermiaazarkhalili/Gemma4-E2B-Function-Calling-xLAM) がそうです (Google のチェックポイントで 1471 の `unused` が 1411)。

```text
exporting Gemma4-E2B-Function-Calling-xLAM for AMD's NPU with IRON failed
...
ValueError: Gemma4Tail: cannot load: missing model.layers.15.self_attn.k_norm.weight, model.layers.15.self_attn.k_proj.weight, model.layers.15.self_attn.v_proj.weight, ...
```
