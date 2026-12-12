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

### 6.1 調べたこと (2026-12-10)

アダプターだけの 454 件の `adapter_config.json` (読めたのは 440 件) と、ベースごとに 10 件までの 83 件の `adapter_model.safetensors` のヘッダ。

| 見たもの | 結果 |
|---|---|
| `peft_type` | LORA 427、ADALORA 2、独自のもの 3、なし 8 |
| `r` | 16 が 171、32 が 131、64 が 63、8 が 47 |
| 倍率 `lora_alpha / r` | 2 が 347、1 が 64 |
| `use_rslora` / `use_dora` / `bias` が none でない | 29 / 1 / 1 |
| `rank_pattern` / `alpha_pattern` あり | 13 / 7 |
| `target_modules` | 末尾の名前の並び (`q_proj` など) が大半、正規表現の文字列が 80、モジュールの全パスの並びが少数。`exclude_modules` 14、`layers_to_transform` 4 |
| `target_parameters` (MoE の専門家の重みそのもの) | 約 20 (gpt-oss、Qwen4) |
| `modules_to_save` | 13 (ルーター、ゲート、分類の頭、`embed_tokens`) |
| `trainable_token_indices` | 6 (いくつかのトークンの埋め込みの行だけ学習) |
| `base_model_name_or_path` | 継承元のリポジトリそのもの 372、Unsloth の複製 (うち 4 ビット版 25) 29、手元のパス 31、そのほか 8 |
| 置き方 | 設定がサブフォルダに 71、1 つのリポジトリにアダプターが複数 85、`checkpoint-N/` あり 28 |
| 一緒にあるファイル | `tokenizer.json` 236、`chat_template.jinja` 212、`added_tokens.json` 54 |
| 大きさ | 中央値 127 MB (0.4 MB から 7.4 GB) |
| テンソルの名前 (83 件) | `base_model.model.<モジュールのパス>.lora_A.weight` と `.lora_B.weight` が 81 件、`.weight` のないものが 2 件。アダプターの名前 (`default`) は入らない。F32 が 94 % |
| LoRA 以外のテンソル (83 件中) | 4 件: ルーターの重みとバイアス、分類の頭、`trainable_tokens_delta` |

わかったこと: 普通の LoRA (2 次元の線形層に、`alpha/r` か `alpha/sqrt(r)` の倍率、バイアスなし、丸ごと保存するモジュールなし) で 440 件のうち 390 件ほど。テンソルの名前は `base_model.model.` を外して `.lora_A.weight` を `.weight` に替えれば、構造の読む名前になる。構造ごとの対応は要らない。

### 6.2 定義

```yaml
models:
  lfm3-1.7b-support:
    extends: LFM3-1.7B
    adapter: hf:acme/lfm3-1.7b-support-lora@COMMIT     # from は継承元のまま
    sha256: {adapter_model.safetensors: …}
  # リポジトリの中のフォルダ (checkpoint-500/、複数あるうちの 1 つ)
  whisper-ja-lora:
    extends: whisper-large-v3-turbo
    adapter: {from: hf:acme/whisper-ja@COMMIT, folder: checkpoint-500}
```

- `models new` は、リポジトリに `adapter_config.json` があり丸ごとの重みがなければ、この形の項目を書く。継承元は `base_model_name_or_path` から (下の `same_as` も見る)
- アダプターが複数あれば inspect が並べて止まり、`--folder` で選ぶ。黙って 1 つを取らない
- 落とすのはアダプター (中央値 127 MB) だけ。ベースのチェックポイントは継承元のものをそのまま使う

### 6.3 inspect が確かめること

- `adapter_config.json`: `peft_type` が LORA。読む設定は `r`、`lora_alpha`、`use_rslora`、`rank_pattern`、`alpha_pattern`、`fan_in_fan_out`。下の「まだ受けない」に当たる設定があれば、その名前を言って止まる
- 継承元: `base_model_name_or_path` が継承元のリポジトリか、その `same_as`。手元のパス (31 件) のときは Hub のカードの `base_model` を見て、利用者が `--extends` を書いたときだけ進む (項目に「アダプターはベースを PATH と書いている」と残す)
- ヘッダ: `lora_A` と `lora_B` の組がすべて、構造の読むテンソルか、読まないと分かっているテンソル (変換しない塔) に当たる。形が `B: [out, r]`、`A: [r, in]` で、相手の `[out, in]` に合う。当たらない名前が 1 つでもあれば止まる
- トークナイザと会話の型がアダプターのリポジトリにあれば、4 節のとおり継承元と比べる。足したトークンがあれば止まる (埋め込みの行が増えている)

継承元に、同じ重みのリポジトリを書けるようにする:

```yaml
gemma-4-E2B-it:
  same_as: [unsloth/gemma-4-E2B-it, unsloth/gemma-4-E2B-it-unsloth-bnb-4bit]
```

Unsloth で作ったアダプターは、4 ビットにしたベースの名前を書いている。元の精度のベースに足すのは、Unsloth と PEFT の `merge_and_unload` がしていることと同じである。

### 6.4 足し込み

- 当たるテンソルごとに `W' = W + s·B·A`。`s` は `alpha/r`、`use_rslora` なら `alpha/sqrt(r)`、`r` と `alpha` は `rank_pattern` と `alpha_pattern` があればそのモジュールの値。`fan_in_fan_out` なら転置
- 計算は fp32、書くのは継承元のチェックポイントの型 (bf16)。Go で書く (`internal/llm/lora`)。行列の積は層ごとに `[out, in]` 1 枚で、一番大きい Gemma 4 の MLP でも 6144 × 1536
- 確かめ: `tools/ref` に PEFT の `merge_and_unload` で同じものを作る道具を置き、テンソルごとに比べる (bf16 の 1 ulp 以内)。Python が要るのはこの確かめだけ
- できたものは派生チェックポイント (下) で、`llm.Inventory` を通る。そこから先はファインチューンと同じ

### 6.5 受ける順

| 段 | 受けるもの | 440 件のうち |
|---|---|---|
| 1 | 2 次元の線形層の普通の LoRA (rsLoRA、モジュールごとの `r` と `alpha` を含む) | 約 390 |
| 2 | `modules_to_save` の丸ごとの置き換え、`trainable_token_indices` (語彙が増えないもの) | 約 20 |
| まだ受けない | MoE の専門家への LoRA (`target_parameters`。gpt-oss と Qwen4 の専門家は MXFP4 で、展開して足して詰め直すことになる)、DoRA、AdaLoRA、畳み込みの核への LoRA、バイアスの学習、独自の種類 | 約 30 |

### 6.6 やらないこと

- 実行時にアダプターを足すこと (ベースの書き出しを 1 つ持ち、アダプターを切り替える)。NPU の書き出しは重みを量子化して焼き込んでいるので、アダプターごとに変換が 1 つ要る。変換の大きさはベースと同じ
- 複数のアダプターを順に足すこと (11 節)

### 派生チェックポイント

GGUF の展開とアダプターの足し込みは、どちらも「元のファイルから、構造の読む safetensors を作る」1 段である。Qwen4 の `DeriveMXFP4` (config.json に `bonsaiai_mxfp4` を足す、`llm.DeriveVersioned`) と同じ仕組みに載せる:

- 置き場はキャッシュの `derived/NAME/KIND-DIGEST/` (`KIND` は `gguf`、`lora`)。`DIGEST` は元のファイルの SHA-256 と派生の版から
- config.json に `bonsaiai_derived: {kind, from, files, version}` を足す。変換したものの `build.json` がこれを写すので、何から作ったかが書き出しに残る
- Go の変換は `llm.Weights` を重ねて直接読んでもよいが、AMD の書き出しはフォルダを読むので、どの対象もこのフォルダを読むことにする (同じ重みから作ったと言える)
- 取得元には置かない (元のファイルから作り直せる)。ベースと同じ大きさ (3.5 から 10 GB) なので、この機械の対象の変換ができたら消し、次に要るとき (レシピの版が上がった、ほかの対象を作る) に作り直す。`models verify` は派生を作ってから `llm.Inventory` にかける
- 専門家を bf16 で保存し直した MoE の派生も同じ段で受ける (`KIND` は `mxfp4`): 専門家を MXFP4 に詰め直す (`bonsaiai-dev mxfp4` が Qwen4 にしていること)。gpt-oss では、重みを書き換える派生 (拒否を外したものなど) がみなこの形になる: `quant_method ""` と書いた 11 件のほかに、config は MXFP4 のままで中身が bf16 のもの (`ArliAI/gpt-oss-20b-Derestricted`、`wangzhang/gpt-oss-20b-abliterated`: safetensors 9 個で 41.8 GB) がある。詰め直しは専門家ごとに: 継承元の MXFP4 を展開した値と bf16 で一致する専門家は、継承元の符号と指数をそのまま写す (展開しただけの重みは元に戻る)。一致しない専門家だけを 4 ビットに丸め直し、いくつがそうだったかを `bonsaiai_derived` と項目に書く。丸め直した専門家は継承元と同じ精度とは言えない (`models try` で測る)。重みを書き換える派生が実際に専門家のどこを変えているかは、まだ確かめていない (派生の 41.8 GB を読む必要がある)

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
- MoE (gptoss、qwen4): inspect は専門家の形式も見る。今は専門家のテンソルを数えず (gpt-oss の派生が 1.80B と出る)、bf16 の専門家 96 本を「使わない」として 0 missing で通す。専門家が MXFP4 (`_blocks` と `_scales`) か bf16 かをヘッダで見分け、bf16 なら「詰め直しが要る」と言って派生チェックポイントに回す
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
| 7' | 6 節と 8 節: MoE の専門家の形式を inspect で見分け、bf16 を MXFP4 に詰め直す | gpt-oss の重みを書き換えた派生 (拒否を外したものはすべて) | 中 (Qwen4 の `DeriveMXFP4` を gptoss に) |
| 8 | 5 節: GGUF (gemma4、qwen3、gptoss の名前、K 量子化) | GGUF だけの 604 件 | 大 |

LoRA を GGUF より先にするのは、元の精度のベースに足すので精度の話が要らず、手順が PEFT と照らせるからである。

## 11. 決めていないこと

- `files` のフォルダを取得元でどう共有するか (`original/NAME/files-DIGEST/` でよいか、リポジトリのロックとどう並べるか)
- 重ねた `chat_template.jinja` を実行でも使うか。今の設計では使わない: 実行は構造の型だけで、型の違うファインチューンは「確かめた版」に入らず 3 で止まる。別の型で学習したモデルを動かすには、Go に Jinja を読むものが要る
- `same_as` を誰が保つか (Unsloth の複製はベースごとに 3 つほどある)
- 複数のアダプターを順に足すこと、アダプターの上のアダプター
