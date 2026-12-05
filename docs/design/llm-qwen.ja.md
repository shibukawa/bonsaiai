# Qwen のモデル

[English](llm-qwen.md)

密な Qwen のチャットのモデル: Qwen3 (0.6B、1.7B)、Qwen3.5 (0.8B、2B、4B。Gated DeltaNet)、
Qwen2.5-Coder (Qwen2)。MoE の Qwen3.6-35B-A3B は [moe.md](moe.md)。下書き (プロンプトからの推測、
Qwen3.5 の MTP の層) は [llm-decoding.md](llm-decoding.ja.md)。KV キャッシュ、注意で分ける形、段は
[llm-engine.md](llm-engine.ja.md)。AMD の書き出しは [amd-llm.md](amd-llm.ja.md)。

## モデル

| モデル (models.yaml) | アーキテクチャ | Apple の形式 | AMD | machine | メモリ (Apple) | 備考 |
|---|---|---|---|---|---|---|
| Qwen3-0.6B (`qwen3:0.6b`) | `qwen3` | lut8 | 書き出しなし | 8 | 1.6 GB (M1 1.1) | ダウンロードが最小 (1.5 GB)、事実に弱い |
| Qwen3-1.7B (`qwen3`、`qwen3:1.7b`) | `qwen3` | lut8 | 書き出しなし | 8 | 2.1 GB (16 GB 未満)、2.3 GB (16 GB 以上) | 16 GB 未満は `prefill: off` |
| Qwen3.5-0.8B (`qwen3.5:0.8b`) | `qwen35` | lut8 | `--q4 --mlp q6 --head q6 --verify 3` | 8 | 1.5 GB (8 GB では `tier: none`。16 GB 以上の M2 以降は 2.3 GB) | `no_think` |
| Qwen3.5-2B (8 GB では `qwen3.5`) | `qwen35` | lut6 | 0.8B と同じ | 8 | 2.2 GB (AMD 2.4) | `no_think`。コードも書く |
| Qwen3.5-4B (`qwen3.5:4b`) | `qwen35` | lut8 | `--q4` | 24 | 4.2 GB | 大きさのわりにコードに最も強い |
| Qwen2.5-Coder-7B-Instruct | `qwen2` | lut4 + GPTQ の codes (`codes: faace07a`) | 書き出しなし | 16、`not_on: [M1]` | 4.4 GB | 考えない、文脈 32768 |

- Mac の `bonsaiai-chat` は Core AI だけで動く。Core AI ではどのモデルも全部の部品が Neural Engine に
  載る。生成のプログラムとプロンプトを読むプログラムは 1 つの `.aimodel` の 2 つの関数なので、重みは
  1 回分だけ持つ ([Core AI](apple-coreai.ja.md))
- Intel: IR は作れる (`bonsaiai-convert -backend intel`。アーキテクチャの lut8 は int8 になる)。NPU で
  は測っていない
- 事実: ここの小さな Qwen はどれも日本語の事実 (富士山の標高、『こころ』の作者、日本一長い川) を誤る。
  HF の fp32 でも同じように誤るので、移植や量子化ではなくモデルの限界。MODEL.md のチャットのおすすめ
  には入れない

## Qwen3 (`internal/llm/qwen3`)

構造: RMS 正規化、q と k のヘッドごとの正規化の後に RoPE (θ = 1e6)、GQA (16 / 8 ヘッド、head_dim 128)、
SwiGLU。出力の行列は埋め込みと共有 (`tie_word_embeddings`。チェックポイントの `lm_head.weight` は写し
なので読まない)。0.6B と 1.7B は同じコード (1.7B: hidden 2048、28 層、MLP 6144)。

- 断る config: `rope_scaling`、窓、`attention_bias`、`full_attention` 以外の `layer_types`。
  transformers 5 の `rope_parameters.rope_theta` も読む
- fp16: 残差は最大 8141 (0.6B、層 2 から)、14573 (1.7B) になる。正規化は Gemma 4 と同じく入力を 1/64
  にしてから二乗する。**ただし層 0 の入口の正規化は縮めない**: 入力が埋め込み (最大 0.1 程度) で、
  1/64 にすると二乗が fp16 の下に落ちて NaN になる
- 28 層すべてが注意。注意で分けるため、最初の部分は層を持たない (`llm.NoLayers`): 層 0 の正規化と射影
  だけで、`attn_q_0` と K / V を出す
- 分けるかどうか (`llm.Unpaged`、`pagedChunk`):
  - Core AI: 既定で注意で分け、短い塊を使う。文脈 40960 をメモリの 4 分の 1 まで (16 GB で 32768)。
    M2 以降では短い会話用の分けない 1 本を前に置く (`--tier`、Qwen3-0.6B は 1024。
    [llm-engine.md](llm-engine.ja.md))。M3、Qwen3-0.6B lut8: 分けて 36.1 トークン/秒 (分けない 1 本
    19.1)、2149 トークンのプロンプト 1.7 秒 (3.6 秒)
  - ほかのバックエンド: キャッシュを中に持つ分けない 1 本 (`UnpagedContext` 4096)。`--paged N` を
    与えたときだけ分ける (`--paged 1024` で 32768)
  - 落とし穴: 分けない形の 8192 と 16320 のキャッシュは、コンパイルと読み込みは通るが Core ML の予測が
    エラーになる (K/V の入力 56 本、0.94 / 1.9 GB)
- チャット (`chat.Qwen3`、`internal/chat/qwen3.go`): ChatML、Hermes 式の道具 (`<tools>` の JSON、
  `<tool_call>{"name": …, "arguments": {…}}</tool_call>`)、思考は最後の質問より後の回答だけに残す。
  引数は Python の `json.dumps` と同じ (`1e20` → `1e+20`)。`Render` は `<think>\n` まで書き、考えて
  いる途中から流す (Qwen3.5 と同じ)。jinja2 の 9 会話と一字一句一致 (`template_golden.py
  --text-content`: 部品の列の content を先に文字列にする。vLLM も同じ)
- 照合: fp64 の正解と 1e-4 (共有あり・なし)、1 層ずつ、キャッシュつき、分けた形。実物の重み
  (`bonsaiai-dev check`、32 トークン):

  | | fp32 / fp16 | lut8 | lut6 |
  |---|---|---|---|
  | 0.6B | KL 0.0000、32/32 | KL 0.0139、31/32 | 0.2425、23/32 |
  | 1.7B | KL 0.0000、32/32 | KL 0.0181、32/32 | 0.3148、25/32 |

- Qwen3-1.7B は MOSS-SoundEffect v2.0 の `text_encoder/` とバイト単位で同じ。models.yaml にリビジョン
  と 2 つのファイルの `sha256` を書き、`fetch` は同じ SHA-256 のファイルをほかのモデルのディレクトリ
  から探してハードリンク (できなければ写し) にし、確かめる (`sameFile`、`TestSameFile`)。
  [distribution.md](distribution.ja.md)
- 16 GB 未満の Qwen3-1.7B は 1 本 (`prefill: off`)。生成のプログラムが 1 回 8 トークンずつプロンプトを
  読む。`--prefill on` でプロンプトの関数を足す (Core AI で +0.3 GB)
- 速さ (Core AI、M1): Qwen3-0.6B 32 トークン/秒、Qwen3-1.7B 22 トークン/秒

## Qwen2 / Qwen2.5-Coder (`qwen2`、`internal/llm/qwen3` の中)

Qwen3 の層から q と k のヘッドごとの正規化を除き、q、k、v に bias を足したもの。config に `head_dim`
はない (hidden / heads = 128)。`Qwen2Arch`、`ParseQwen2Config`。分ける形、キャッシュ、`LastRow` は
Qwen3 のもの。

- チャット: `chat.Qwen25`。Qwen3 の考えない版に、system がないときの Qwen2.5 の決まった一文。
  `apply_chat_template` の 9 件 (道具、呼び出し、応答) と一字一句一致
- 照合: 合成の Qwen2 (bias、正規化なし、head_dim なし、共有あり・なし) が fp64 と 1.6e-5。bias を外すと
  0.70 で落ちる。実物の 7B の層 0〜2 と出力層を、1 層ずつ float32 で回す参照 (`tools/ref/ref_qwen2.py`。
  7B の float32 は 30 GB で 16 GB に入らない) と比べて、層ごと 7e-5〜6.6e-4、ロジット 4e-7
- Neural Engine の軸の上限 16384 を超える MLP (7B: 18944) は 32 列の倍数で分ける: gate と up は行、
  down は列 (`blocks.Graph.MatrixSlice`。表と索引は行列全体のものなので、値も codes も変わらない)。
  1 本のままだと部品が全部 Neural Engine から外れた (0.1 トークン/秒)。分けた MLP の部品は 2.94 ms
  (125 MiB、44 GB/s)。`Qwen2Arch.Revision` 1。14B の 13824 は分けない

### 重みの形式

アーキテクチャの既定は lut8。models.yaml の 7B は `format: lut4` と GPTQ の codes。CPU で全 28 層を
つなぎ、64 トークンの会話で float32 の参照のロジットとの KL (`TestRealChained`):

| 形式 | KL の平均 | 中央値 | 最上位の一致 | 7B の重み |
|---|---|---|---|---|
| lut4 一様 | 0.90 | 0.41 | 36/64 | 3.5 GB |
| lut4 k-means | 0.47 | 0.20 | 45/64 | 3.5 GB |
| lut4 k-means を入力の E[x²] で重みづけ (`palette.QuantizeWeighted`) | 0.23 | 0.078 | 51/64 | 3.5 GB |
| **lut4 行全体の表 + GPTQ (既定。Neural Engine で使える)** | **0.131** | **0.051** | **54/64** | 3.5 GB |
| 同じく `--format-for down_proj=lut8` | 0.078 | 0.035 | 57/64 | +0.95 GB |
| 同じく注意だけ lut8 | 0.105 | 0.043 | 55/64 | +0.44 GB |
| lut4、32 列ごとの表 + GPTQ (NE では誤る。下) | 0.060 | 0.038 | 62/64 | 4.5 ビット |
| lut6 k-means | 0.18 | 0.078 | 50/64 | 5.3 GB |
| lut8 | 0.0012 | 0.0008 | 63/64 | 7.1 GB |

- 校正: リポジトリの Go、Python、README の英語と日本語を 512 トークンずつ (評価の会話とは別)。入力の
  E[x²] は `ref_qwen2.py --stats`
- GPTQ (`tools/ref/qwen2_gptq.py`): 1 層ずつ、校正の文を量子化した層に通し、層の中は q/k/v → o →
  gate/up → down の順。表は先に重みつきの Lloyd 法で固定し、GPTQ は各重みの表の位置だけを選ぶ。down の
  H (18944²) は float32 で 1.4 GB。M1 で 7B 全体 77 分
- codes は `palette.Codes` (`index.json`、`.idx`、`.tab`。`palette.CodesWriter`) に書く。
  `bonsaiai-chat --codes DIR` で変換に使う。codes のハッシュがプログラムの名前に入るので、変換済みのもの
  は取得元から取れる。変換するには `models/NAME/codes-HASH` か `--codes` が要る
- **Neural Engine は列のブロックごとの表とスケールを黙って誤る** (Core AI、macOS 27.2、M1): どの列にも
  最初の列のブロックの表を使う。int4-g32 / g128、int8-g32 も誤る (コサイン 0.966〜0.984)。行ごとの
  int4 と行全体の lut4 は正確。Core AI の CPU では正しいので、NE へのコンパイルの問題。Core AI の
  プログラムでは列のブロックを変換で断る (`blocks.Graph.rowsOnly`)。Core ML (int8-gN を CPU に置く) と
  Intel はそのまま。[apple-coreai.md](apple-coreai.ja.md)、[quantization.md](quantization.ja.md)

### 実機 (M1 16 GB、Core AI、`qwen2-r1-lut4-gptq-faace07a`)

- 変換 2 分 35 秒 (29 プログラム)、初回の読み込み 1 分 15 秒、2 回目から 0.5 秒。全部 Neural Engine。
  答えは正しい (繰り返しで書いた Go のフィボナッチ、goroutine を 2 文で)
- 0.8〜0.9 トークン/秒: NE の 4.0 GB が M1 の全速で持てる 2.8 GiB を超え、呼び出しのたびに載せ直す。
  それで `not_on: [M1]`。全部を持てる機械では 1 トークン約 0.1 秒の見込み (測っていない)。M2 は
  3.65 GiB まで全速 (Core ML で測った値)
- メモリ: NE 4.0 GB、プロセス 0.35 GB。初回の変換中は 6.3 GB

## Qwen3.5 (`internal/llm/qwen35`)

`modeling_qwen3_5.py` (transformers 5.22) から移した。チェックポイントは画像とテキストのモデル
(`Qwen3_5ForConditionalGeneration`、テンソルは `model.language_model.`)。テキストだけのもの
(`qwen3_5_text`、`model.`) も読む。視覚の塔 (`model.visual.`) は変換しない。分割された safetensors
(`model.safetensors.index.json`) を読む (`llm.OpenWeights`)。

### 構造

- 3 層の Gated DeltaNet (GDN) に 1 層の全注意の繰り返し。4B: 32 層 (GDN 24、注意 8)、hidden 2560。
  0.8B / 2B: 24 層 (注意は 3、7、…、23)。語彙 248320、出力は埋め込みと共有
- RMS 正規化は 0 中心 (`1 + w`)。GDN の最後の正規化 (`Qwen3_5RMSNormGated`) だけは `w` をそのまま
  掛け、`silu(z)` でゲートする。`1 + w` は fp16 に 1 回だけ丸める (w を先に丸めると 3% ほどの要素が
  ずれる)
- 全注意: `q_proj` が各ヘッドの問い合わせと出力ゲートを出す (256 + 256)、QK 正規化、先頭 64 次元だけの
  RoPE (`rotate_half` はその中で)、GQA (4B: 16 ヘッド、KV 4)、出力にチャネルごとに `sigmoid(gate)`。
  テキストでは mrope の 3 つの位置が同じなので普通の RoPE
- GDN: `in_proj_qkv` → 幅 4 の深さ方向の因果的な畳み込み + silu。q と k は L2 正規化 (q はさらに
  1/√128。L2 正規化は eps 1e-6/n の `RMSNormWith` に 1/√n)。鍵ヘッドを値ヘッドで共有
  (`repeat_interleave`。4B 16 → 32、0.8B / 2B 16 = 16)。減衰 `exp(-exp(A_log) · softplus(a + dt_bias))`、
  書き込みの強さ `sigmoid(b)`、値ヘッドごとの状態 S (128 × 128): `S ← S·decay; S ← S + kᵀ((v − kS)·β);
  o = qS`
- MTP の層 (`mtp.`): 下書きに使う。[llm-decoding.md](llm-decoding.ja.md)

### 状態

- **丸ごと置き換える状態 `st_`** (`llm.Cached`): GDN の状態は位置ごとに書けない。プログラムは
  `st_rec_N` (1, ヘッド, 128, 128) を取り `st_rec_N_new` を出し、ホストが入力をそれで置き換える。
  畳み込みの窓は LFM3 と同じ `win_conv_N` (直前の 3 行)
- 詰め物は状態を変えてはいけない: `StepInputs` が `step_valid` (トークン 1、詰め物 0) を渡し、詰め物では
  β と g を 0 にする
- `Mark`、`Rewind`、`Resume`、`Migrate`、`chain.Share` は `st_` を `win_` と同じに扱う
  (`llm.CacheInput`、`llm.HeldInput`)
- ホストは状態を fp16 で持つ。3276 トークンで損失は育たない (位置 2048〜4096 で 3.356 / 3.310。
  PyTorch の fp32 と比べて)
- 下書きを途中まで採るとき: `state-rows` がホストで残す行を進める。なければ `Speculate` が回し直す。
  [llm-decoding.md](llm-decoding.ja.md)

### Gated delta rule を塊の形で

1 行ずつ (`delta=rows` の形、2026-11-26 に削除) では、状態 (4B: 32 × 128 × 128 の fp16 で 1 層 1 MiB) を 1 行に 5 回読み書き
する: 24 層で 1 ステップ約 1.3 GB、重み 4.25 GB の 3 割。`deltaRuleChunks` (flash-linear-attention の
`chunk_gated_delta_rule`、WY 表現) は 8 行の塊で、状態を `k S0` と `q S0` で読み、1 回書く。
G_t = g_1 + … + g_t (減衰の対数)、Γ_t = exp(G_t) として:

- (I + N) U = diag(β)(V − diag(Γ) K S0)、N_tj = β_t exp(G_t − G_j) k_t·k_j (j < t)
- O = diag(Γ) Q S0 + (Q Kᵀ ⊙ exp(G_t − G_j)[j ≤ t]) U
- 対角より上は min(·, 0) の exp を取ってからマスクで消すので溢れない。詰め物の行 (β 0、g 0) は状態を
  変えない

Neural Engine の落とし穴:
- (8 × 8)·(8 × 8) の行列積があると部品全体が NE から外れる (内側 128 の k·kᵀ と (8 × 8)·(8 × 128) は
  載る)。そこで逆行列を作らず、N が冪零なことを使い U = B − N(B − N(B − …)) を (8 × 8)·(8 × 128) の
  積 7 回で解く
- 累積和 G と差 G_t − G_j は、g の行への定数の `linear`
- 小さな試しのプログラム (45 演算) は形によらず CPU に置かれるので、配置は実物の大きさのプログラムの
  中で調べる
- NE は内側の次元が 1 の行列積を誤る (M3)。1 行の塊 (Q=1) は `mul` で書く (`Revision` 2)

結果 (M2、Core AI、4B): GDN の部品 9.51 → 8.23 ms (約 56 GB/s で天井 62 GB/s に近い)、その初回の
コンパイル 15.8 → 7.0 秒、モデルの 1 ステップ (Q=8、9 部品) 96 → 83〜89 ms、128 トークンのプロンプト
511 → 304〜344 ms。部品ごとの誤差は同じ。貪欲法の文は僅差のところで変わることがある (足し算の順)

### Neural Engine の数値

ANE の `silu` と `softplus` が長いプロンプトを壊していた (lut8 の位置ごとの KL が日本語 0.33、英文
0.76。Core ML の CPU では 0.003 前後)。今の `builder` の手当て:

| 問題 | 手当て |
|---|---|
| ANE の `softplus` がある入力で 0 を返す (減衰が 0.003〜0.13 のところで 1.0) | `relu(x) + log(1 + exp(−|x|))` |
| ANE の `silu` が 1.4% ずれ、小さな裾ほどずれる。鍵の L2 正規化がそれを拡大する (大きさ 0.001〜0.01 の行で 30%) | `x / (1 + exp(−x))` (x < −11 では 0)。ゲートと MLP も |
| o = qS の項が 1e-5 前後で fp16 の正規の最小値 (6e-5) を下回る: o が 6%、ゲートつきの正規化で 17% ずれる | q を `oScale` (1024) 倍、正規化の前に別の `mul` で 1/`oNormIn` (64)、eps を (1024/64)² 倍 |

- 割り算は正規化の `inScale` にしない: 重みを 1/64 にして fp16 の非正規数にしてしまう
- `TestNoNeuralEngineActivations` がプログラムに `silu` と `softplus` がないことを見る。
  `internal/milcpu` と `internal/ovlower` に `abs` と `log` を足した
- 直した後 (M3、lut8): 位置ごとの KL 0.0073 (日本語、27/27)、0.0052 (英文、29/31)。3276 トークンの
  損失 3.362 (PyTorch 3.354)。合言葉 3,276、12,895、59,797 トークンで 3/3
- ほかのモデルも `blocks.SiLU` を使う ([apple-neural-engine.ja.md](apple-neural-engine.ja.md))

### 形式

| 大きさ | 既定 | 理由 |
|---|---|---|
| 0.8B | lut8 | lut6 は fp16 との次のトークンの一致 242/283 (lut8 274)、17 × 23 を誤る |
| 2B | lut6 (`Config.Format`、hidden 2048) | lut8 との一致 260/283、perplexity 3.75 対 3.83、12 問の正解が同じ 10。1.32 GiB 対 1.78 |
| 4B | lut8 | lut6 は KL 0.031〜0.135、26〜30 トークン中 21〜24。答えが崩れる |

- 実物の重みと HF / PyTorch の fp32 (`bonsaiai-dev check`): 0.8B の fp32 で各層 0.0002 以下、argmax 32/32、
  KL 0.0000。lut8 は KL 0.0076。4B の 32 層全部 (層を 1 つずつ読む参照 `tools/ref/ref_qwen35_stream.py`。
  活性は最大 121 で fp16 はあふれない): fp16 KL 0.0000〜0.0001、lut8 0.0015〜0.0050
- 2B の fp16 は作れない: 最後の層と出力層で 1.04 GiB になり、1 部分の上限を超える
- lut4 は 0.8B と 2B で同じ句を繰り返すか数を誤る
- MTP の層は `Format` を受け継ぐ (2B では lut6)
- **2B の lut6 の書き出しは回す** (`-rot`、[量子化](quantization.ja.md)): 重みに直交行列 Q を通し、ホストの表は `tables-rot.safetensors` (E Q を fp16 で、1.02 GB。取得元の鍵は `qwen35-rot`)。MTP の層は回さず、その 2 つの入力 (トークンの埋め込みと最後の隠れ状態) をホストで元に戻し (`mtpDrafter.plain`、`llm.Unrotate`)、最後の norm の 1 + w を掛ける。M2、2B lut6、温度 0、MTP ありで 200 トークン: 45.1〜45.4 → **51.4〜52.4 トークン/秒**、通った下書き 95/220 → 108/215。12 問 9 → 10。NE での KL 0.054 → 0.029。変更後の初回は書き出し直しとコンパイルがある (2B で約 5 分)
- 0.8B と 4B (lut8) は回さない: 0.8B は 61.6〜62.1 → 63.6〜64.5 トークン/秒、4B は 22.8 → 22.9〜23.1 で、12 問の答えは同じ
- AMD: 0.8B / 2B は q4 に MLP と出力層を q6 (4 ビットでは長い英文で崩れる)。[amd-llm.md](amd-llm.ja.md)

### 注意で分ける形、文脈、最後の行

- 全注意の層の前後で分ける (`llm.Paged`)。注意はホストが塊ごとに重みなしのプログラムで読む。分け目の
  前の部分は `attn_q_N`、`kv_k_N_new`、`kv_v_N_new` と出力ゲート `attn_gate_N` (1, seq, 16, 256。
  チャネルごと。LFM3 はヘッドごと) を出す。GDN の状態と畳み込みの窓は各部分の入力のまま。4B は 9 部分、
  0.8B / 2B は 7
- 文脈 262144 (`max_position_embeddings`)。KV は 1 トークン 4B 32 KiB (262144 で 8 GiB。16 GB では
  114688)、0.8B / 2B 14 KiB (3.38 GiB)
- `LastRow`: プロンプトを読むプログラムは最後の行だけで出力層を計算する (最後の正規化の前で `last` の
  one-hot を掛ける)。しないと 128 × 248320 の出力が 60.6 MiB になる

### トークナイザーとチャット

- tokenizer.json は NFC と、GPT-4 のものと違う分割の規則 (`[\p{L}\p{M}]+`、数字は 1 つずつ、`\p{M}` は
  記号から外す) を使う。`golang.org/x/text/unicode/norm` を依存に持つ。ID は HF の tokenizers と一致
  (`TestQwen35`、`TestSplitQwen35`)。0.8B / 2B / 4B のトークナイザーは同じ
- `chat.Qwen35` は chat_template.jinja を移したもの: 道具の宣言は Qwen 自身の説明つきで system に、思考は
  最後の質問より後の回答だけに残す。引数はオブジェクトと配列は JSON、ほかは Python の `str()` (True、
  None)。描いた 9 会話と一致。回答の分解は `chat.Parse` (LFM3 と同じ XML)
- 思考: 0.8B と 2B は `enable_thinking` が true のときだけ考える (テンプレートの既定) ので、models.yaml
  に `no_think: true`。考えさせると 0.8B は 4 問とも予算 1024 に届くまで同じ言葉を繰り返した。
  [llm-decoding.md](llm-decoding.ja.md)

### 測った値

| | 機械 | 生成 | プロンプト | Neural Engine | 起動 |
|---|---|---|---|---|---|
| 4B lut8 + MTP | M2 16 GB、Core AI | 20.5〜21.9 トークン/秒 | 2041 トークン 4.0 秒 | 4.05 GiB | 初回 14 分 39 秒 (コンパイル 13 分)、2 回目から 0.7〜0.8 秒 |
| 2B lut6 | M1、Core AI | 20.0〜21.0 トークン/秒 | | 1.67 GiB + プロセス 0.39 GiB | 初回 1 分 20 秒、2 回目から 1.6 秒 |
| 0.8B lut8 | M1、Core AI | 25.3〜27.0 トークン/秒 | | 0.99 GiB + プロセス 0.39 GiB | 初回 5 分 9 秒、2 回目から 2.3 秒 |

- M1 の 4B: lut8 の 3.96 GiB が M1 の NE の全速で持てる 2.86 GiB を超え、約 1 トークン/秒。M1 では 2B
- 初回の変換でプロセスは 2B で 6.0 GiB、0.8B で 3.0 GiB になる。8 GB の機械では変換済みのプログラムを
  取ってくる前提 ([distribution.md](distribution.ja.md))
- Core ML は Qwen3.5 の 128 トークンの GDN の部品のコンパイルがとても遅かった (0.8B で 15〜26 分。
  約 3.5〜4 GiB のキャッシュから追い出されると毎回)。Core AI は残る (2 回目 0.7 秒)

## Qwen4-MoE (`internal/llm/qwen4`)

Qwen4-35B-A3B (`qwen4_moe`) を Qwen3.6-35B-A3B の代わりとして移植中。今あるのは config の読み込み、
ホストでの n-gram 埋め込み、CPU インタプリタで確かめた Core AI のプログラム (`qwen4moe`、登録済み)、
派生チェックポイント、チャットの書式、models.yaml (`develop: true`、メモリは見積もり)、2051 トークンを超えるプログラムの疎な注意の
indexer。まだないもの: AMD、Neural Engine での実行、Core AI のエクスポートへの n-gram 表 (各マシンが
派生させる)。
実物のチェックポイントでの PyTorch との照合 (`bonsaiai-dev check`) はしない (リリースが 114 GB)。
Qwen4 が両方のベンダーで合格するまで、Qwen3.6 は models.yaml に残す。トークンミキサは Qwen3.5 のものを `internal/llm/qwen4` に書き直したもので、
共有しない (`internal/llm/qwen35` は Qwen3.6 のエクスポートのコードハッシュに入っている)。

### 構造 (`modeling_qwen4_moe.py`、transformers 5.26.0)

Qwen3.5-MoE の層 (40 層: Gated DeltaNet 3 つに注意 1 つ。専門家 256 個から 8 個と共有 1 個。ルータと専門家は
Qwen3.6 と同じ) に次が加わる。

- **Gated residual**: 残差の流れは 2048 の流れが `hc_count` (4) 本。各トークンミキサと各 MLP の前で、流れを
  正規化し (流れごとにゼロ中心の RMS norm)、ランク `hc_lowrank` (256) の sigmoid ゲートで 1 本に混ぜる。
  ブロックの出力は、流れごとの重み `2·sigmoid(w·x/4)` を掛けて各流れに足す。最終 norm の前に最後の
  ミキサで 1 本にする。ホストの専門家の切れ目 (`llm.Routed`) を渡る値は 2048 でなく 8192 と重み 4 つになる。
- **n-gram 埋め込み (PLE)**: 層 1 (`ple_layer_ids: [2]` は 1 始まり)。下に書く。
- **疎な注意**: indexer (128 のヘッド 4 つとキー 1 つ、RoPE は 64) が 4 トークンのグループ (キーの平均) に
  点を付け、上位 `indexer_budget` (2048) トークン分のグループと、未完の最後のグループに注意する。2051 トークン
  まではすべてのグループが選ばれ、密な因果的注意と同じになる (`Config.DenseContext`)。その範囲に収まる
  プログラムには indexer を入れない。
- Gated DeltaNet の出力ゲートは `output_gate_type` (sigmoid。Qwen3.5 は silu)。
- `reasoning_effort` (xhigh、high、low、off) はチャットテンプレートだけのもの。system の 1 行と、答えの頭の
  `<think>` か `</think>`。プログラムはどの強さでも同じ。
- 停止トークン: `<|im_end|>` (248046) と `<|endoftext|>` (248044。n-gram の文の区切りでもある)。

### プログラム (Core AI)

Qwen3.6 と同じく、各層の専門家で切る (`llm.PlanRouted`)。1 パートはホストの処理にはさまれた 1 層分。
流れは、次のパートが名前で受け取る 2 つの出力で切れ目を渡る (`internal/llm/chain`。`attn_gate_N` と同じ
仕組み): `hc_res_N` (1, seq, 8192) は MLP の出力を足す先の流れ、`hc_inj_N` (1, seq, 4) はその重み。
`y` は共有専門家の出力で、次のパートがルーティングされた専門家の `moe_o_N` を足してから注入する。
ルータと専門家が読むのは MLP の Gated residual の混合 (`moe_x_N`) で、post-attention norm はない。
n-gram 埋め込みの行は層 1 のパートの入力 `ngram` (1, seq, 2048)。その畳み込みの窓は `win_ple_1`
(8192 の 9 行) で、複数トークンのステップでは `step_window_ple` で選ぶ。

キャッシュとステップの合計が `DenseContext` を超えるプログラムには indexer を入れる (`indexer.go`)。
生のキーを注意と同じくキャッシュ (`kv_idx_N`、1 位置 128) に持ち、毎ステップでグループのキーを作る
(キャッシュのグループは 4 行ずつで、定数の表で回転する。ステップが始まるグループは、キャッシュの最大 3 行と
ステップの行から作り、ホストの `idx_pick`、`idx_align`、`idx_back`、`idx_rope_*` が位置で並べる)。
トークンごとの点 (そのグループの点) から注意のマスクを作る。Neural Engine には top-k がなく、プログラムの
変換 (`internal/coreai/ailower`。全 Core AI エクスポートのコードハッシュに入る) には比較がないので、予算の
しきい値は 20 回の二分探索で求める。θ 以上のトークンを `clip((s - θ)·4096 + 1, 0, 1)` で数えて和を取り、
`budget - 1/2` と比べる。選択は、予算を満たした最後の θ の 1/4096 下以上のトークン (θ のすぐ下のトークンは
一部だけ数えられ、探索がそこで落ち着くことがあるため)。予算の最後と同点のグループはすべて取る
(torch.topk は一部を取る)。小さなモデルのランダムな重みでは、しきい値で複数のグループが 0 点 (全ヘッドの
relu が 0) になり、この規則のない参照とはその行で 2-4 % ずれた。対象のトークン (完成したグループ) と未完の
グループのマスクはホストが位置から作る (`mask_idx_eligible`、`mask_idx_tail`)。同じ同点の規則の float64 の
参照と、小さなモデルの密な範囲 (35) を超えて照合し、一度に 2.3e-5、3 トークンずつと 1 トークンずつで
3.5e-5。わざと 9 通り壊すとどれも失敗する。models.yaml の文脈は 8192 で、キャッシュはプログラムの中。
Neural Engine では (M2 16 GB、`TestFullSizeOnNeuralEngine`: Qwen4-35B-A3B の寸法で 4 層、専門家 8 個、
語彙 4096、lut8、合成の重み)、indexer 入りのキャッシュ 8192 のプログラムの読み込みが 2 分 8 秒 (コンパイル
込み)、2000 トークン後のロジットは indexer なしのキャッシュ 2048 のものと相対 0.0023。2051 トークンを
超えて 1 トークンのステップが 4 層で 13 ms。

テスト (`internal/llm/qwen4/build_test.go`): ホストの専門家をはさんでパートをつないだ結果を、
`modeling_qwen4_moe.py` から書いた float64 の forward と比べ、ロジットの相対誤差 3.1e-5、各層の流れも
1e-4 未満。ホストが持つキャッシュ・窓・状態で 3 トークンずつ (最後はパディング付き) と 1 トークンずつ
進めて 4.9e-5。わざと 8 通り壊すと (注入の重み、n-gram の畳み込み、その dilation、窓の選び方、符号付き
平方根、ゲートの活性化、混合の 1/hc、1 トークン後の窓)、どれも失敗する。

チャットエンジンはトークンの行に `ngram` の行を足す (`llm.ContextInputs`、`internal/llm/context.go`)。
トークンとその前に入力した 2 つから計算するので、巻き戻しや投機的なステップに専用の状態は要らない。
表は config.json と同じディレクトリの `ngram.safetensors` から開く。

### 測った値 (M2 16 GB、macOS 27.2、2026-12-05)

実物のモデル。`bonsaiai-dev models package Qwen4-35B-A3B/coreai` (Hugging Face から HTTP/1.1 で
3-13 MB/s で派生させて 5 時間 18 分)、lut8、キャッシュ 8192 をプログラムの中に、41 パートすべて
Neural Engine (そこに 2.52 GiB。Qwen3.6 は 1.81)。初回の読み込みでコンパイルに 22 分。答えは正しく
(日本語、英語、フランス語、コード。思考と答えは分かれる)、5310 トークンのプロンプト (密な範囲の外) で
筋の通った要約が出た。

| 同じマシン、6 プロンプト × 150 トークン、温まった状態 | 生成 | 約 35 トークンのプロンプト |
|---|---|---|
| Qwen4-35B-A3B | 3.3-3.9 tok/s | 3.1-3.8 s |
| Qwen3.6-35B-A3B | 5.7-6.8 tok/s | 2.0-2.9 s |

5310 トークンのプロンプトは 278 秒。1 トークン (約 278 ms) の内訳: 専門家が約 140 ms (1 層 3.0-3.9 ms。
選ばれた専門家の 16-23 % がメモリになく、ページキャッシュに 17.1 GB 中 2.0-2.7 GB。Qwen3.6 は 1.85 ms、
10 %、4.3 GB)、Neural Engine が約 118 ms (Gated DeltaNet のパート 1.6-1.9 ms、注意のパートはキャッシュ
8192 を読んで 5.7-6.5 ms で 1 回 18.5 MB、出力層 7 ms)。

ホストによる次の層の専門家の推測は、この層の `moe_x` をそのまま次のルータに通す (Qwen4 のルータの前には
norm がない。`HostExperts` が名前を書き、パックが持つ): 実際に走った専門家の 59-65 % が推測の上位 8 個に
入る (Qwen3.6 は 81 %)。上位 8 個 (1 トークンが選ぶ数、既定) を読み込むと、外れた専門家の読み込みが
使っているページを追い出し、3.2-3.5 tok/s。2 個 (models.yaml の `experts_prefetch: 2`、
`experts.Placement.Prefetch`) で 4.4-5.4、なしで 4.5-5.3。

2048 の段 (`Prepare` はホストが専門家を持つモデルの段を外さない。会話が収まる間は indexer のない
プログラム): 注意のパートは 1 トークン 6.0 ms が 1.9 ms になるが、Neural Engine が 2.52 GiB でなく
3.01 GiB を持ち、ほかのアプリがある M2 (圧縮に 4.6 GB) では専門家のページキャッシュがその分減って
4.2-5.3 tok/s。そこで段は models.yaml で 24 GB から (`variants`)。そこでは未計測。

### 注意で分け、indexer はホストで

Core AI では注意の前で分ける (`llm.Paged`)。注意の層の前のパートは、クエリ・キー・値、出力ゲート、
注入の重み (`hc_inja_N`)、indexer のクエリと生のキー (`idx_q_N`、`idx_k_N`) を出力する。ホストは
キャッシュの上でチャンク (1024 から 8192) ごとに注意を取り、次のパートが注意の出力を流れに注入する。
indexer はホストのもの (`llm.Indexed`、`qwen4.hostIndexer`、`decode.Session.indexMasks`): 全位置の
生のキーを持ち、グループのキーは完成した時に作る (`k_layernorm` を通した平均。重みはホストの表が持つ、
`llm.HostTensors`)。`DenseContext` を超えると、クエリごとにグループを点で選び (同点はプログラムと同じ
扱い)、層のチャンクのマスクに絞りを入れる。密な範囲では何もしない。CPU インタプリタでテストがホストに
なって確かめた (`TestPagedSteps`): 小さなモデルの密な範囲を超えて、3 トークンずつと 1 トークンずつで
参照と 3.5e-5。ホストの indexer をわざと 5 通り壊すとどれも失敗する。

M2 16 GB、同じ 6 プロンプト × 150 トークンで 4.4-5.0 tok/s。5310 トークンのプロンプトは 82 秒
(キャッシュをプログラムに持つ形では 278 秒)、その後 indexer が全注意層を絞って 4.3 tok/s。答えは
筋が通る。初回の読み込みのコンパイルは 4 分 35 秒 (前は 22 分)。Neural Engine には 2.11 GiB。

indexer の生のキーはセッションが持つキャッシュ (`kv_idx_N_new`、1 位置 128 値)。プロンプトの保存が
注意のキーと値と一緒に持ち、indexer は `ImportRows` が書いたものからグループのキーを作り直す。indexer が
絞るトークン 1 つのステップでは、選んだ位置のキーと値を、それが収まる一番短い注意プログラムのチャンク
1 つ (予算 2048 には 4096) に集め、列がどれだけ長くても 1 層 1 回で取る (`attendGathered`。
`BONSAIAI_DEV=idx.gather=0` でキャッシュ全体をマスクで読む)。ホストの選択は 31K トークンで 1 層
2.6 ms (`BenchmarkChoose31K`)。

文脈 32768 (models.yaml)、M2 16 GB、10 % の位置に合言葉を埋めた 31413 トークンの文書: 読み込み
617.7 秒 (51 tok/s)。合言葉は新たに読んだ後もプロンプトの保存から戻した後も毎回見つかった。その後の
生成は、読み込み直後は 2.6 tok/s (読み込みが専門家をページキャッシュから追い出した)、プロンプトの保存
から戻して集める方式で 4.2-4.7 tok/s、マスクで 4.3。この長さでは速さを決めるのは専門家で、注意ではない。
ホストのキャッシュは 32K で 0.70 GiB。

### 派生チェックポイントとチャットの書式

`bonsaiai-dev mxfp4 -o DIR hf:Qwen/Qwen4-35B-A3B` (`qwen4.DeriveMXFP4`。`llm.HostDerived` でもある) は、
まず n-gram 表 (`ngram.safetensors`) を書き、次に Qwen3.6 と同じく専門家を MXFP4 にした層ごとのファイルを
書く。画像エンコーダ、MTP 層、indexer、表のシャードは除き、互換のトークナイザ
(`tokenizer-compat/tokenizer.json`) を `tokenizer.json` として置く。読み込みはそれぞれ専用の HTTP/1.1
接続で行う (`qwen4.NewHTTPSource`)。チャットエンジンは表を、config.json と同じディレクトリ、リリースから
派生したチェックポイント (`derived/OWNER/NAME`)、専門家のパックの隣の順に探して開く。

`chat.Qwen4` は `encoding_qwen4.py` (`Qwen4ChatEncoder`) と同じものを書き、その出力
(`testdata/qwen4_template.json`) と照合してある。先頭に system ターン "Reasoning effort is set to E."、
その後ろにツール。過去の答えはどれも思考を詰めた `<think>…</think>` 付き (エンコーダの既定の
preserve_thinking を常に使う。リクエストの値は「指定なし」を表せない)。ツールの結果は役 tool のターン。
答えは `<think>` で始め、off なら `<think></think>`。強さはリクエストの `reasoning_effort`
(`chat.Options.Effort`。none と minimal は off、medium は high)。思考を切ったときは low を求めた場合を
除き off、既定は high。

### ホストでの n-gram 埋め込み

1 トークンにつき、160,003,584 行 × 128 の表 (bf16 で 41 GB) の 16 行 (bigram と trigram に 8 ヘッドずつ)。
トークンとその前の 1 つか 2 つに位置ごとの乗数を掛けて XOR し、ヘッドごとの素数で割った余り
(`NGram.Rows`。最後の `<|endoftext|>` より前のトークンはそのトークンとして扱う)。乗数と素数は config から
計算し、表を書くときはチェックポイントのバッファと、開くときは表のものと照合する。

- **形式** (`ngram.safetensors`、`qwen4.WriteNGramTable`): 行を MXFP4 (`internal/mxfp4` の符号化) で持つ。
  1 行 68 バイト (4 bit の値 64 バイト、続いて e8m0 のスケール 4 つ)、10.88 GB。行はデータの先頭で、16 KB
  境界から始まる。最初から 4 bit で、bf16 とは比べない。
- **読み方** (`NGramTable.Embed`、`EmbedF16`): ファイルを mmap し、`MADV_RANDOM` で、ページフォールトは
  そのページだけを読む。1 トークンで 16 行。何も wire しない。ページキャッシュには文が触れた分だけが残る。
- **書き出し** (`bonsaiai-dev ngram -o FILE hf:Qwen/Qwen4-35B-A3B`): シャードを 16384 行 (4 MB) ずつ、
  12 個同時に、それぞれ専用の HTTP/1.1 接続で読む (HTTP/2 では 1 本の接続に相乗りになり、Hugging Face から
  約 3 MB/s)。MXFP4 にして、ファイルの決まった位置に書く。`FILE.progress` に書き終えたピースの数を残し、
  途中で切れた実行は続きから再開する。測った値 (M2 16 GB、2026-12-04): 読み込み 13.4 MB/s (41 GB で
  約 50 分)、RSS 130-147 MB。

### メモリ量で選ぶ 2・3 ビットの専門家

MXFP4 の専門家は 17.15 GB で、16 GB のマシンには収まらない (トークンが選んだ専門家の約 19 % をディスクから読んでいた)。
ホストは `internal/lowbit` の形式 (llama.cpp の K quants にならったもの) でも専門家を動かし、マシンのメモリ量で選ぶ
(`models.yaml` の `experts`、計画は `model-recipes.yaml` の `apple.experts`): 16 GB は `2bit`、24 GB は `3bit`、
32 GB からは MXFP4。

- **形式** (`internal/lowbit`): 256 値のスーパーブロックに fp16 の `d`、16 値のサブブロックに 4 bit の `k`。各値は
  奇数のレベルに `d·k` を掛けたもの (q2k: ±1, ±3 で 1 値 2.31 bit、q3k: ±1 … ±7 で 3.31 bit)。バイトは NEON 向けに
  並べる: 32 値のブロック 2 つで 16 バイトを共有し、マスク 1 回とシフト 3 回でホストの入力ベクトルの順の 16 個の
  符号が得られる (`at`)。Q3 の上位ビットは、シフト 1 回と `BIT` で差し込める位置に置く。内積は、レベルの TBL、
  ブロックの `k` の TBL、`MUL`、`SDOT` 2 回、ブロックのスケールでの `FMLA`。専門家 1 つの gate と up
  (2048 列 × 1024 行) が M2 の 1 コアで 69 µs (q2k)、84 µs (q3k)。MXFP4 は 49 µs。ベクトル 4 本をまとめる版 (`Rows4`、プロンプトの行) は行を 1 回だけ展開する: 3199 トークンのプロンプトの読み込みが 1 本ずつの 58 秒から 44.5 秒に (MXFP4 は Neural Engine に回す専門家込みで 47.5 秒)。
- **計画** (`experts.ParseLowbitPlan`): `2bit` はこのモデルの Unsloth UD-IQ2_XXS の分け方 (down は gate と up より
  1 段上、後ろの層ほど上) に、層 4-7 の gate と up を q3k、28-31 を q2k にしたもの (`0-3:q2k/q3k,4-7:q3k/q3k,
  8-23:q2k/q3k,24-27:q3k/q3k,28-31:q2k/q3k,32-39:q3k/q3k`)、11.77 GB。`3bit` は全層 q3k、13.3 GB。4 層ずつ gate と up を
  もう一方の形式にして (`bonsaiai-dev lowbit -reuse`: パックの行列をコピーし、1 つの計画が 1 分)、モデル自身の答え
  12 個のパープレキシティを Unsloth の分け方の 2.70 と比べた: q3k に上げると層 0-3 で 2.66、4-7 で 2.63、8-11 で 2.66、
  12-15 で 2.65、16-19 で 2.63、20-23 で 2.64。q2k に下げると 24-27 で 2.74、28-31 で 2.72、32-35 で 2.78、36-39 で 2.80。
  4-7 と 28-31 の入れ替えで 2.66、文書では 11.49 から 11.36 (16-19 と 24-27 の入れ替えを足しても変わらない)。
- **q2i** (`internal/lowbit/q2i.go`、llama.cpp の IQ2_XS にならったもの): ベクトルの順で 8 値を 1 グループとし、
  512 個の表 (このモデルの専門家の行が最もよく丸まる、大きさ 1・3・5 の 8 値の並び、`internal/lowbit/gengrid`) の
  1 つで表す。番号 (9 bit) と 7 つの符号 (8 つ目は負の数が偶数になるように決まる) で 16 bit。16 値のサブブロックに
  4 bit の `k`、256 値に fp16 の `d` で、q2k と同じ 74 バイト。層 5 と 20 の gate と up で、重要度で重み付けた誤差が
  q2k より 14-19 % 少ない (表 1024 個、2.44 bit なら 30 % 少ない。256 個、2.19 bit なら q2k と同じ)。NEON の
  カーネルはグループごとに番号で並びと符号を読む: 専門家 1 つの gate と up が 127 µs (q2k は 69)、ベクトル 4 本を
  まとめて 183 µs (q2k は 150)。`2bit` の q2k を q2i にすると、モデル自身の答えのパープレキシティが 2.61 (q2k は 2.66)、
  文書が 11.08 (q2k は 11.36、MXFP4 は 11.10)。符号化は遅い (層 1 つの gate と up に約 50 秒、q2k は 13 秒)。
  パックは形式を名乗る (メタデータの計画) ので、q2i と q2k を見分けられる。
- **Neural Engine の重み** (試して採らなかったもの): Gated DeltaNet の `in_proj_qkv` と `in_proj_z` を lut6 か lut4 に
  (Unsloth はここを Q4_K)、0.18 GiB と 0.36 GiB 減る。8 トークンずつのプログラムで Neural Engine が 10 % と 16 % 遅くなる
  (1 回 248.5 ms と 262.0 ms、lut8 は 225.9 ms): 小さい表を引く手間が、減ったバイトより高くつく。パートの時間は 1 回
  約 0.2 ms と、重みを 39 GB/s で読む時間 (GDN 46.5 MB で 1.40 ms、注意の前後 24.5 MB で 0.90 ms と 16.9 MB で 0.64 ms)。
  1 トークン 51 回の呼び出しは CPU の専門家をはさむので、まとめられない。
- **重み** (llama.cpp の imatrix): `experts.Stats` が、モデルを動かしながら、専門家ごとに gate と up、down の入力の
  列ごとの二乗和を集める (`Placement.Stats`、`BONSAIAI_DEV=moe.stats=FILE`)。行の誤差はその平均で重みを付け、
  各専門家の分に層の平均を 8 行ぶん足す。文は `experts.CalibTexts` (このプロジェクトの英語と日本語の文書と Go の
  コード、17419 トークン)。
- **作り方** (`chat.makeLowbit`、ビルダー): プログラムの後、MXFP4 のパックで用意したモデルで統計を測り
  (M2 16 GB で約 35 分)、リリースの bf16 の専門家 (`llm.HostLowbit`、`qwen4.ReleaseExperts`: キャッシュにある
  リリースのディレクトリ、なければ Hugging Face) を層ごとに符号化する (`experts.WriteLowbitPack`、約 13 分)。
  どちらもソースのエントリ (`experts-stats`、`experts-lowbit`) で、他のマシンは MXFP4 のパックなしにパックだけを取る。
  手で作るときは `bonsaiai-dev lowbit`。

- **試して採らなかったもの** (M2 16 GB、2026-12-05): サブブロックのスケールを符号に対する最小二乗で詰め、
  `d` も数通りから選ぶ (llama.cpp の make_qkx): 層 5、20、35 の重み付き誤差が 0.2 % 減るだけで、符号化の時間に
  見合わない。重要度を、多様なプロンプトへのモデル自身の答え 12 個 (対話、コード、算数、翻訳、4370 トークン) でも
  測る: 別の答え 12 個と文書でのパープレキシティが 6.20 から 6.18 (MXFP4 は 5.62)。重要度そのものは効いている
  (使わないと重み付き誤差が q2k で 8 %、q3k で 20 % 増える)。モデル自身の答えでは 2bit は MXFP4 より 10 %、文書では
  3.7 % 高い。残りは形式によるもので、縮めるにはコードブック (llama.cpp の i-quants、Unsloth の IQ2_XXS) か、
  ビットを増やすことになる。

今の計画は層 16-23 の gate と up も q3k にしたもの (`0-3:q2i/q3k,4-7:q3k/q3k,8-15:q2i/q3k,16-27:q3k/q3k,28-31:q2i/q3k,
32-39:q3k/q3k`、12.31 GB): モデル自身の答えが 2.53、文書が 11.00 (16-19 だけなら 12.04 GB で 2.57 と 11.02)。生成は
11.77 GB の計画と同じ 9.9-10.3 トークン/秒 (11.77 GB は 10.0-10.4、M2 16 GB で交互に測定)。2bit で、31422 トークンの
10 % の位置の針も見つかる (プロンプトの読み込み 603.7 秒、その後 5.1 トークン/秒)。

q2i とビットの配分を変えた計画 (11.77 GB) で、同じ M2 16 GB で MXFP4 と交互に測ると 7.7-10.0 トークン/秒、MXFP4 は 7.1-8.2
(6 プロンプト × 150 トークン)。下の表の MXFP4 の 5.2-5.9 は専門家を 8 つ先読みしていたとき (`ai/text/engine` が
`experts_prefetch` を渡していなかった) のもので、q2k の値も同じ条件。

測った値 (M2 16 GB、Neural Engine のプログラムはどれも lut8):

| 専門家 | 大きさ | パープレキシティ (別の文 6035 トークン) | 生成 (6 プロンプト × 150 トークン) |
|---|---|---|---|
| MXFP4 | 17.15 GB | 11.10 | 5.2-5.9 トークン/秒 |
| 2bit | 11.77 GB | 11.51 | 7.4-8.3 トークン/秒 (最初のカーネル) |
| 全層 q2k/q3k | 10.70 GB | 11.88 | 9.1-10.0 トークン/秒 |

## 採らなかったもの

- Qwen3.5-0.8B / 4B の lut6、Qwen3.5 の lut4: 精度 (「形式」)
- Qwen3 の lut6: KL 0.24 / 0.31
- Core AI での列のブロックごとの表やスケール: NE が最初のブロックの表を使う (答えが壊れ、7B の部品で
  コサイン 0.56〜0.84)。代わりに行全体の表 + GPTQ
- GDN のゲートつきの正規化を行の最大値で割ってから二乗する形: ANE でかえって悪い (17% → 40%)。原因は
  o の大きさだった
- (I + N) の逆行列を (I − N)(I + N²)(I + N⁴) で作る: 8 × 8 の積が NE から外れる
- Qwen3.5 の Q=1 と Q=64 の組: コンパイルが 24 分終わらなかった (Core ML)
- Anima のテキストエンコーダを Qwen3-0.6B と共有: Qwen3-0.6B-Base で別のチェックポイント
- Sana の Gemma 2 のチャットの型 `gemma2`: 同じ大きさの Gemma 4 E2B がある
- M1 の Qwen2.5-Coder: 0.8 トークン/秒 (`not_on: [M1]`)

## 未解決

- 16 GB の機械の Qwen3.5-4B: models.yaml は `machine: 24`。上の M3 / M2 の値はモデル 1 つだけのとき
- M2 以降の Qwen2.5-Coder-7B (速さ、4.0 GB が全速か)。14B (4 ビットで 7.0 GB、チェックポイント 29.5 GB、
  変換していない)。別の評価の文での KL。長い会話とエージェントの課題。AMD の書き出し (q4nx の 32 列
  ごとのスケールなら NE の表より細かい)
- Qwen3 / Qwen2 の AMD (書き出しなし) と Intel の NPU (測っていない)
- Qwen3.5 の Intel の NPU。2B の lut6 と HF の bf16 との KL。Qwen3.5 の GPTQ の lut6。0.8B / 2B の長い
  文脈の合言葉とエージェントの課題
- M1 での Qwen3.5-4B の lut4 (全速に収まり 10.9 トークン/秒) には KL と合言葉の照合が要る
