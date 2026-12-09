# 派生モデルの取り込み: 形ごとの扱い

[English](model-variants.md)

状態: 設計 (2026-12-10)。実装はまだない。[model-import](model-import.ja.md) の `inspect → new → verify → build` は、safetensors と config.json の揃ったリポジトリだけを受ける。ここは、Hugging Face にある派生モデル (ファインチューン、アダプター、量子化、マージ) が実際にどんな形で置かれているかを調べ、どの形をどう受けるか、どれを受けないかを決める。

## 1. 調べたこと (2026-12-09)

組み込みのベース 15 個 (LFM3 の 4 つ、d1-2B、gemma-4-E2B-it、gpt-oss-20b、Qwen4-35B-A3B、Qwen3 の 2 つ、PLaMo の 3 つ、whisper-large-v3-turbo、cohere-transcribe-2.0) について、Hub の `base_model:{finetune,adapter,quantized,merge}:REPO` をダウンロード数の順に最大 100 件ずつ、2,520 件。

| リポジトリにある重み | 件数 | 多い関係 |
|---|---|---|
| safetensors と config.json | 1,119 | finetune の 76 %、merge の 82 % |
| GGUF だけ | 604 | quantized の 49 % |
| LoRA のアダプターだけ | 454 | adapter の 61 % |
| safetensors がサブフォルダにだけ | 71 | |
| ONNX、LiteRT、Core ML、RKLLM、npz、`pytorch_model.bin` | 約 110 | quantized |
| 重みが見つからない | 138 | |

safetensors と config.json の揃った 595 件 (ベースと関係ごとに上位 20 件) に `models inspect` をかけた: 定義だけでよい 259、会話の型か特別なトークンが違う 59、コードが要る 274、通信の失敗 3。止まった理由:

| 理由 | 件数 | 中身 |
|---|---|---|
| 量子化された safetensors | 100 余り | MLX (形か名前が違う)、bitsandbytes (1 列に平たい)、GPTQ・AWQ・compressed-tensors・NVFP4・EXL3 (線形層の名前が別) |
| 会話の型が違う | 約 85 | 上流が後で型を直した (Gemma 4 で 30、LFM3 と d1 の 1 行で 25)、Unsloth の直した型 (gpt-oss で 8)、改行が CRLF、本当に別の型 (少数) |
| トークナイザのファイルがない | 47 | Qwen4 (`tiktoken.model` と `tokenizer-compat/`)、Whisper (`vocab.json` と `merges.txt` だけ) |
| 構造が別 | 約 30 | `qwen3_moe`、InternVL、リランカーなど、ベースを部品にした別のモデル |
| config の設定 | 27 | gpt-oss を bf16 で保存し直したもの (`quant_method ""`) が 11 |
| 語彙を作り直した | 11 | Whisper の語彙を 16,384 や 32,768 に削り、特別なトークンの id も変えたもの |
| 一部だけ | 数件 | 視覚エンコーダだけ、コーデックだけ |

ほかに見つけたこと:

- inspect を通っても AMD で変換できないものがある。Gemma 4 として読めた 63 件のうち 22 件は、キーと値をほかの層と共有する 20 層の `k_proj`・`v_proj`・`k_norm` を省いて保存してあり、IRON の読み込みが止まる (Go の検査は 0 missing)
- 組み込みのベース自身が inspect で止まる: `CohereLabs/cohere-transcribe-2.0` (トークナイザの normalizer)、`Qwen/Qwen4-35B-A3B` (`tokenizer.json` がない)。実行は構造ごとの読み方 (`cohereasr/vocab.go`、`qwen4` の `tokenizer-compat/`) で読めている。そのため Cohere の派生 21 件と Qwen4 の派生 54 件は 1 つも通らない
- 書き戻す取得元のない AMD と Apple の機械は、利用者の `models.yaml` を読まない (`chat.LoadModelsWith` が、レシピを読まない条件で定義のファイルも読み飛ばす)

## 2. 決めること

1. **リポジトリにあるものが作者の出したもの。** 足りないファイルを継承元から黙って借りない。補うのは利用者が手元に置いて定義に書いたファイルだけで、何を補ったかは定義とハッシュに残る
2. **比べる相手は、固定したコミットの文字列ではなく、その構造が実行で使うもの。** トークナイザは構造の読み方で読み、会話の型は同じ型だと確かめてある版の集まりと比べる
3. **inspect を通ったものは、どの対象でも変換できる。** 対象ごとの読み手は、inspect が要ると言わなかったテンソルを要求しない
4. **受けないものは、何であるかを言って止める。** 「テンソルが 197 個合わない」ではなく「MLX の 4 ビット。元の重みは REPO」

## 3. 手元のファイルを重ねる (`files`)

```yaml
models:
  security-gemma-4-e2b:
    extends: gemma-4-E2B-it
    from: hf:entrick/Security-SLM-Gemma-4-E2B-it-GGUF@3da5e4f…
    files: ./security-gemma-4-e2b/        # この定義のファイルからの相対パス
    sha256:
      security-gemma-4-e2b-it.Q4_K_M.gguf: …
      config.json: …                       # 重ねたファイルも
      tokenizer.json: …
```

- `files` はフォルダ。中のファイルが、リポジトリの同じ名前 (パス) のファイルの上に重なる。ないファイルは足され、あるファイルは置き換わる
- `from` を書かないこともできる: フォルダがチェックポイントの全部を持つ (手元で学習したもの)。`extends` の `from` は引き継がない (model-table の「`from` を書いたら `sha256` を引き継がない」と同じ向き: 重みの出どころは自分で書く)
- 重ねたファイルは 1 つ残らず `sha256` に書く。ハッシュの合わないファイルは verify と変換がエラーにする。変換したものの指紋には、リポジトリのコミットに加えて、重ねたファイルの (パス、SHA-256) を並べたダイジェストが入る
- 読む側は 1 つのフォルダを見る: キャッシュの `import/view/NAME-DIGEST/` に、リポジトリのファイルと重ねたファイルへのリンクを並べる。Go の変換も AMD の書き出し (`{in}`) もこのフォルダを読むので、対象ごとに重ね方を知らなくてよい
- 取得元と `models pack` には、重ねたフォルダを `original/NAME/files-DIGEST/` として置く。定義とフォルダが揃って渡る
- 継承元の同名のファイルを自動では取らない。雛形は明示の操作で作る:

  ```
  bonsaiai-dev models files init NAME --from gemma-4-E2B-it config.json tokenizer.json tokenizer_config.json chat_template.jinja
  ```

  継承元の固定したコミットからフォルダに写し、定義に `files` と `sha256` を書き、項目のコメントに「gemma-4-E2B-it@COMMIT から」と残す
- inspect は、足りないファイルで止まるときに 4 つめの判定を出す: **ファイルが要る** (終了コード 4)。足りない名前と、上のコマンドを出す

これで受けるもの: GGUF だけのリポジトリの config とトークナイザ (5 節)、トークナイザのないリポジトリ、会話の型を自分で決めたいとき (`chat_template.jinja` を置く。4.2 節)。

## 4. 比べ方を実行と揃える

### 4.1 トークナイザ

`modelimport.view` は今 `tokenizer.json` か `tokenizer.jsonl` だけを読む。構造が自分のファイルを言えるようにする:

```go
// Files maps the names bonsaiai reads to where a release of the structure has them
// (qwen4: tokenizer.json is tokenizer-compat/tokenizer.json).
Files func(names []string) map[string]string
// Vocabulary reads the token texts when the tokenizer is not one internal/tokenizer loads
// (cohere-asr: decode only).
Vocabulary func(dir string) ([]string, error)
```

- `qwen4` は `qwen4.deriveFiles` の対応をここに出す。inspect、verify、3 節のフォルダの並べ方が同じ対応を使う
- `cohere-asr` は読めるのがデコードだけなので、「決まった文が元に戻る」を「語彙が継承元と同じ」に替える
- 古い形式 (`vocab.json` と `merges.txt` だけ) は読まない。「ファイルが要る」で止め、利用者が `tokenizer.json` を重ねる

### 4.2 会話の型

実行は構造の型を Go で書く (`chat.TemplateFor`)。リポジトリの型は使わないので、比べるのは「このモデルが、構造の型で学習したものか」を知るためである。

- 比べる前にそろえる: 改行を LF に、行末の空白と末尾の空行を落とす。コメント (`{#…#}`) は落とさない (Unsloth の型はコメントだけの差ではない)
- 継承元のモデルに、同じ型だと確かめた版を並べる:

  ```yaml
  gemma-4-E2B-it:
    templates:                 # そろえた後の SHA-256。構造の型と同じ文字列を出すと確かめたもの
      - {sha256: …, from: "google/gemma-4-E2B-it@4adf157", note: 固定したコミット}
      - {sha256: …, from: "google/gemma-4-E2B-it@NEWER", note: "format_parameters に filter_keys が付いた"}
      - {sha256: …, from: "unsloth/gemma-4-E2B-it@d36bdd3"}
  ```

  どれかと同じなら「同じ」。`extends` で引き継ぐ。利用者の定義でも足せる
- 確かめ方は `bonsaiai-dev models template check NAME hf:REPO[@REV]`: `tools/ref` (Transformers) でその型に決まった会話 (system あり・なし、複数ターン、道具の呼び出しと結果、考える・考えない) を通し、`chat.TemplateFor` の書く文字列と比べる。同じなら `--write` が上の行を足す。Python が要るのはこの確かめだけで、inspect は SHA-256 を見るだけ
- どれとも違えば今のとおり 3 で止まる。`new --force` も今のとおり。利用者が型を決めるなら `chat_template.jinja` を重ね、それを `template check` にかける

## 5. GGUF

リポジトリが GGUF だけなのは作者の選んだ形なので、重みはそのまま読む。config とトークナイザは 3 節で利用者が置く。

```yaml
    weights: security-gemma-4-e2b-it.Q4_K_M.gguf   # 量子化違いが並ぶリポジトリでは 1 つを選ぶ
```

- 構造ごとに `Arch.GGUFName` と `GGUFShape` (今は lfm3 だけ)。足す順は派生の多い順: gemma4、qwen3、gptoss
- `internal/gguf` の展開に K 量子化を足す: Q4_K、Q5_K、Q3_K、Q2_K (Q6_K はある)。Q4_K_M のファイルは Q4_K と Q6_K の混ざり
- inspect は GGUF のヘッダだけを読む (範囲指定): テンソルの名前と形を `llm.Inventory` に、`general.architecture` を構造に、`tokenizer.ggml.tokens` を重ねた `tokenizer.json` の語彙に照らす。最後のものは、違うトークナイザを重ねた誤りを止める
- 変換は 1 回、展開したものをキャッシュに書く (6 節の派生チェックポイント)。AMD の書き出しはそれを読む
- 4 ビットを展開して NPU の形式にもう一度量子化するので、元より落ちる。`new` は項目にそう書き、`models try` が継承元との KL を出すまで、数字は言えない

## 6. LoRA のアダプター

```yaml
models:
  lfm3-1.7b-support:
    extends: LFM3-1.7B
    adapter: hf:acme/lfm3-1.7b-support-lora@COMMIT     # from は継承元のまま
    sha256: {adapter_model.safetensors: …}
```

- inspect が読むもの: `adapter_config.json` と `adapter_model.safetensors` のヘッダ
  - `peft_type` は LORA だけ。`use_dora`、`use_rslora` (倍率が `alpha/sqrt(r)`)、`rank_pattern`、`alpha_pattern` は読む。ほかの種類 (IA3、プロンプト) は「コードが要る」
  - `base_model_name_or_path` が継承元のリポジトリか、その `same_as` (下) であること
  - `lora_A`・`lora_B` の組が、構造の読むテンソルに 1 つずつ当たり、形が合うこと。`modules_to_save` のテンソルは丸ごとの置き換え
  - アダプターのリポジトリにトークナイザがあり、足したトークンがあれば止める (埋め込みの行が増えている)
- 継承元に、同じ重みのリポジトリを書けるようにする: `same_as: [unsloth/gemma-4-E2B-it, unsloth/gemma-4-E2B-it-unsloth-bnb-4bit]`。Unsloth で作ったアダプターは、4 ビットにしたベースの名前を書いている。元の精度のベースに足すのは PEFT の `merge_and_unload` と同じ扱いである
- 足すのは Go で、fp32 で `W + (alpha/r)·B·A` を計算し、bf16 で書く

### 派生チェックポイント

GGUF の展開とアダプターの足し込みは、どちらも「元のファイルから、構造の読む safetensors を作る」1 段である。Qwen4 の `DeriveMXFP4` (config.json に `bonsaiai_mxfp4` を足す、`llm.DeriveVersioned`) と同じ仕組みに載せる:

- 置き場はキャッシュの `derived/NAME/KIND-DIGEST/` (`KIND` は `gguf`、`lora`)。`DIGEST` は元のファイルの SHA-256 と派生の版から
- config.json に `bonsaiai_derived: {kind, from, files, version}` を足す。変換したものの `build.json` がこれを写すので、何から作ったかが書き出しに残る
- Go の変換は `llm.Weights` を重ねて直接読んでもよいが、AMD の書き出しはフォルダを読むので、どの対象もこのフォルダを読むことにする (同じ重みから作ったと言える)
- 取得元には置かない (元のファイルから作り直せる)。`models verify` は派生を作ってから `llm.Inventory` にかける
- gpt-oss を bf16 で保存し直したファインチューン (`quant_method ""`、11 件) も同じ段で受けられる: 専門家を MXFP4 に詰め直す (`bonsaiai-dev mxfp4` が Qwen4 にしていること)。優先は低い

## 7. 受けないもの

inspect は config.json とヘッダから次を見分け、何であるかと、あれば代わりを言う (終了コード 2 のまま、JSON の `reason` に種類)。

| 見分け方 | 言うこと |
|---|---|
| config.json の `quantization` (MLX)、`quantization_config` (bitsandbytes、GPTQ、AWQ、compressed-tensors)、EXL3 のテンソル名 | 「FORMAT で量子化済み。読まない。元の重み: `base_model`」 |
| 構造の読むテンソルの大半がなく、ある一部分 (視覚、音声、コーデック) だけが揃う | 「モデルの一部だけ」 |
| 語彙の大きさが継承元と違う | 「語彙を作り直してある。継承元の差分では書けない」 |
| ONNX、LiteRT、Core ML、RKLLM だけ | 「ほかの実行環境向けの変換。元の重み: `base_model`」 |

量子化済みの safetensors を展開して読むことはしない。GGUF と違い、どれも元の精度のリポジトリから作った配布用の形で、元がある。

## 8. 対象ごとの読み手

- 構造の読むテンソルは `Model.Tensors` が 1 か所で言う。対象ごとの読み手 (AMD の IRON の `load_state_dict`) は、それより多くを要求しない
- gemma4: `tools/amd/iron_gemma4ple.py` の読み込みで、ほかの層のキーと値を使う層の `k_proj`・`v_proj`・`k_norm` がなければ 0 で埋める (IRON は読んだ直後に捨てる)。あるチェックポイントからの書き出しは同じバイトになるはずで、直す前後に同じ引数で書き出し、全ファイルの SHA-256 を比べて確かめる。`gemma-4-E2B-it` の ToolsHash が変わるので版が 6 から 7 になる。次に固定をやり直すときに一緒にする
- 試験: 構造ごとに、`Model.Tensors` にあるテンソルだけを持つ疎なチェックポイント (ヘッダと 0 の重み) を作り、AMD の書き出しの読み込みまでを通す。IRON のある機械だけで動く

## 9. 読む側の機械と自分の定義

- `chat.LoadModelsWith` は、レシピを読まない機械でも、機械のファイル、利用者のファイル、`BONSAIAI_MODELS`、`--models` を読む。読み飛ばすのはレシピ (`model-recipes.yaml` と定義の中の `recipe:`) だけ
- 読む側の機械で、変換の要るモデル (固定した書き出しがない) を選んだら: 「この機械は変換しない。書き戻す取得元を足す (`bonsaiai config add model-source 'file:///…?writeback=true'`)」
- `models package NAME` の対象を書かないときは、この機械の NPU の対象を作る

## 10. 実装の順

件数と大きさから。上から独立に出せる。

| 順 | すること | 効く相手 | 大きさ |
|---|---|---|---|
| 1 | 9 節: 読む側が自分の定義を読む | 定義を足したすべての利用者 | 小 |
| 2 | 4.1 節: トークナイザを構造の読み方で | Cohere と Qwen4 の派生すべて (75 件が 0 件から) | 小 |
| 3 | 7 節: 受けないものを言い分ける | 止まった 274 件のうち 140 件ほどの伝え方 | 小 |
| 4 | 4.2 節: 型をそろえて、確かめた版と比べる | 3 で止まる約 85 件の大半 | 中 (`tools/ref` の確かめ) |
| 5 | 3 節: `files` | トークナイザのないもの、GGUF の前提 | 中 |
| 6 | 8 節: gemma4 の読み込み | Gemma 4 の 3 件に 1 件 | 小、版上げと固定のやり直し |
| 7 | 6 節: 派生チェックポイントと LoRA | アダプターだけの 454 件 | 大 |
| 8 | 5 節: GGUF (gemma4、qwen3、gptoss の名前、K 量子化) | GGUF だけの 604 件 | 大 |

LoRA を GGUF より先にするのは、元の精度のベースに足すので精度の話が要らず、手順が PEFT と照らせるからである。

## 11. 決めていないこと

- `files` のフォルダを取得元でどう共有するか (`original/NAME/files-DIGEST/` でよいか、リポジトリのロックとどう並べるか)
- 重ねた `chat_template.jinja` を実行でも使うか。今の設計では使わない: 実行は構造の型だけで、型の違うファインチューンは「確かめた版」に入らず 3 で止まる。別の型で学習したモデルを動かすには、Go に Jinja を読むものが要る
- `same_as` を誰が保つか (Unsloth の複製はベースごとに 3 つほどある)
- 複数のアダプターを順に足すこと、アダプターの上のアダプター
