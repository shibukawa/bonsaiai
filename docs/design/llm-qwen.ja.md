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

Qwen4-35B-A3B (`qwen4_moe`) は models.yaml で Qwen3.6-35B-A3B に代わった (2026-12-06。Qwen3.6 の項目は models.yaml と
model-recipes.yaml から消し、コードは残す)。今あるのは config の読み込み、
ホストでの n-gram 埋め込み、CPU インタプリタで確かめた Core AI のプログラム (`qwen4moe`、登録済み)、
派生チェックポイント、チャットの書式、models.yaml (メモリは見積もり)、AMD の書き出し
(`iron_qwen4:Qwen4Moe`、下の「AMD」)、固定した Core AI の書き出し (`qwen4moe-lut8-c2048-q1-q128-last.coreai/v1`、
M1 で作成、2026-12-07)、n-gram 表のエントリ (`converted/MODEL/any/ngram`、`chat.NGramKind`: 派生チェックポイントの
`ngram.safetensors` だけ。鍵はリリースのコミットと派生の版)。Mac と AMD の NPU の用意はソースからキャッシュの
`context/OWNER/NAME/ngram` に取る (`chat.PrepareContextTables`) ので、何も変換しない機械はリリースも派生
チェックポイントも読まない。プロンプトを読むプログラムは 1 回 32 トークン (model-recipes.yaml の `prompt_rows`、版 2)。
専門家で分けたほかのモデルの 128 ではない: M1 (2026-12-08) では、生成するものの隣に 128 行の関数を持つ 41 のパートが
Neural Engine の持てる量を超え、呼び出しのたびに読み直していた (0.6 トークン/秒。順に呼ぶと 30 パートまでは 1 回
1.6 ms、32 以上で 12 ms。パート 1 つだけなら 1.5 ms)。重みではない: lut6 (2.12 GiB) も lut4 (1.62 GiB、8 トークン/秒の
Qwen3.6 の 1.98 より少ない) も 0.6〜0.8 のまま。models.yaml の `hold_mib` (M1 は 2867) は重みだけを数える。32 行なら
9.1 トークン/秒、840 トークンのプロンプトを 24 秒 (64 行は 8.7 と 26 秒、プロンプトのプログラムなしは 8.7 だがプロンプトが
1 秒 5 トークン)、lut8 のまま。`internal/llm/qwen4` の `TestBenchExportPartOnNeuralEngine` (`BONSAIAI_TEST_QWEN4_PARTS`:
書き出しの `PART.aimodel#q1` をカンマ区切り) がパートを載せて先頭 N 個を順に呼び、この段差を数分で見せる。
`TestBenchPiecesOnNeuralEngine` はパートの部品を 1 つずつ測る。まだないもの: M2 以降での実行 (同じ書き出し)。
2051 トークンを超える疎な注意の indexer は、注意で分けたプログラムとホストの indexer で動く (下の「注意で分け、indexer はホストで」。
PR #502 は main に届いていなかったので、版 13 でマージした)。AMD にもある (ホストのステップ `qsa`: 下記)。
実物のチェックポイントでの PyTorch との照合 (`bonsaiai-dev check`) はしない (リリースが 114 GB)。
トークンミキサは Qwen3.5 のものを `internal/llm/qwen4` に書き直したもので、
共有しない (`internal/llm/qwen35` は Qwen3.6 のエクスポートのコードハッシュに入っていた)。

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

### 文脈 131072: ホストに持つキャッシュの形式 (Mac)

文脈は 131072 (models.yaml)。Mac の Gated DeltaNet の状態はセッションの入力 1 つで、AMD の書き出しのような
256 トークンごとの状態の枠はない。128K で増えるのはホストのキャッシュで、1 位置 22.5 KiB (全注意 10 層の
キーと値 20 KiB、indexer の生のキー 2.5 KiB)、fp16 で 2.81 GiB になる。そこでキャッシュをホストの形式で持つ
(`decode.Session.SetKVFormat`、`internal/llm/decode/kvstore.go`):

- **形式** (models.yaml の `kv`、メモリの段ごと): `f16`、`int8`、`int4`。整数の形式は 32 値ごとに fp16 の
  スケール (最大の絶対値 / 127、/ 7) と対称の整数。行 (位置 × ヘッド) ごとに持つので、書くのはステップの行
  だけ。indexer の生のキーは `int4` でも `int8` (グループの選択を崩さないため)。128K で `int4` 0.87 GiB、
  `int8` 1.49 GiB、`f16` 2.81 GiB (indexer のグループのキー 0.16 GiB は別)。16 GB は `int4`、24 GB は `int8`、
  48 GB は `f16`。
- **注意** (`attendStore`): 層の呼び出しごとに、ステップのどれかのクエリが見る位置 (自分の位置まで、indexer が
  絞るときはそれが残すもの) を集め、それが収まる一番短い注意プログラムのバッファに fp16 に戻して並べる。
  収まらなければ一番長いもので何回かに分けて呼び、マージする。マスクはクエリごとに位置と indexer の選択。
  密な範囲 (2051 まで) では全位置、それを超えると 1 トークンのステップは予算の 2048 位置だけを読む。
  プロンプトの塊も、32 行の選択の和だけを読む (前の形ではキャッシュの全チャンクをマスクで読んでいた)。
- **戻す速さ**: NEON (`kvstore_arm64.s`): 整数を float32 にしてスケールを掛け、fp16 に 1 回丸める (Go の
  `decodeI8Go` / `decodeI4Go` とビットまで同じ)。256 値の行 1 つが M1 で 61 ns (int8)、56 ns (int4)。
  1 トークンで 2048 位置 × 10 層 × K と V で約 5 ms。
- **プロンプトの保存と退避**: `ExportRows` は fp16 で出す (保存の形式は変わらない)。`Save` (別の会話に
  移るときの退避) はホストの形式のまま持つ (128K の `int4` で 0.87 GiB)。チャットエンジンは退避の合計を
  メモリの 1/16 までにする (`putAside`)。
- **プロンプトの保存のマーク**: 再帰の状態とロジットで 1 つ約 31 MB。読み終えるまでメモリに持つので、
  512 トークンごとでは 128K で約 8 GB になっていた。8192 までは 512 ごと、32768 までは 4096 ごと、その先は
  16384 ごと (`nextMark`、128K で 27 個)。
- テスト (`TestKVFormatSessions`): 偽の注意プログラムで、チャンクの形と `f16`・`int8`・`int4` が、
  形式を通したキーと値の参照と fp16 の精度で一致する (4 トークンの塊で複数チャンクに分かれる読み込み、
  40 を超えて絞る indexer、最後の行だけの層、1 トークンずつ)。インポートとエクスポート、`Save` からの
  復帰も見る。わざと indexer のマスクを外す、集める位置をずらすと失敗する。

実物の重みでの比較 (`TestKVFormatsOnQwen4`、`BONSAIAI_TEST_QWEN4_KV`): M1 16 GB、
`2bit` の専門家、設計文書の 8192 トークン (7936 を 32 トークンずつ、残り 255 を 1 つずつ)、ロジットを `f16` と比べる
(2026-12-08):

| 形式 | プロンプト | 生成 | パープレキシティ | 最上位が同じ | KL 平均 / 最大 | 8K で持つ量 |
|---|---|---|---|---|---|---|
| `f16` (ホスト) | 35.8 トークン/秒 | 8.45 トークン/秒 | 11.42 | — | — | 180 MiB |
| チャンク (前の形) | 30.5 | 8.00 | 11.40 | 245 / 255 | 0.019 / 0.30 | 180 MiB |
| `int8` | 32.8 | 8.16 | 11.14 | 236 / 255 | 0.021 / 0.41 | 96 MiB |
| `int4` | 33.7 | 8.25 | 11.56 | 230 / 255 | 0.042 / 0.68 | 56 MiB |

同じ fp16 の値でもチャンクの形とホストの `f16` で KL 0.019 ずれる (足す順と、再帰の状態の fp16 の
ずれ)。`int8` はこの幅に収まり、`int4` はその 2 倍ほど (パープレキシティ +1.2 %)。16 GB はメモリを優先して
`int4` (models.yaml の `kv: int8` で戻せる)。ホストに持つ形はプロンプトも速い (選択の和だけを読む)。

120K の針 (M1 16 GB、`int4`、デーモンと `bonsaiai-chat` を `tools/memwatch` の下で、2026-12-08): リポジトリの
文書とコード 120,136 トークンの 1 割の位置に合言葉を置いた。読み込み 2338 秒 (51 トークン/秒)、合言葉を
答えた (直後の生成 10 トークンは 2.7 トークン/秒: 読み込みが専門家をページキャッシュから追い出す)。同じ
文書に別の問いを足した 2 回目はプロンプトの保存のマーク (114,688) から 5,468 トークンだけを 142 秒で読み、
120K で 5.1 トークン/秒、合言葉も再び正しい。プロセスの footprint は読み込みの間に 5.7 → 9.3 GB (ホストの
キャッシュ 0.85、保存のマーク 0.84、indexer のグループのキー 0.15 GB と Go のヒープの余り)、読み終えて
保存を書く間に一瞬 11.6 GB (Neural Engine と合わせて 12.6 GB)、空きメモリは最低 28 %。プロンプトの保存は
3.5 GB。この測定の後、indexer の選択の配列を使い回すようにした (1 回の呼び出しで 40 MiB の新しい配列)。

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

その後の高速化 (M2 16 GB、`2bit`、2026-12-06):
- **プロンプトの専門家を裏で** (`chain` の `tier.runMany`): 経路のあるパートの専門家を、4 ステップ (512 行) ずつ専用の
  ゴルーチンで動かし、その間に Neural Engine は次のステップのパートへ、専門家の終わったステップの次のパートへ進む
  (これまでは交互で、CPU は 8 コア中 2.8 コア)。3211 トークンのプロンプトの読み込みが 44.0 秒から 35.4 秒
  (`BONSAIAI_DEV=moe.pipe=0` で以前の動き)、31418 トークンで 603.7 秒から 450.7 秒。
  バッチを 1、2、4、8 ステップにすると 39.4、37.7、37.7、38.9 秒 (3211 トークン、2 回): ステージの立ち上がりと
  終わりの待ちは小さく、ステージをまたいで重ねても (`decode/wave.go`) 数 % まで。生成中の専門家の wire は、
  あってもなくても 8.1-8.3 トークン/秒 (配置の約 1 GB の入れ替えに見える損はない)。
- **ホストの indexer** (`hostindexer.go`): グループの点を NEON で (グループのキーを 1 回読む間に 4 ヘッド × 128、
  `score_arm64.s`)、予算のしきい値はソートでなく選択で: 31K での `Choose` が 1 層 2.48 → 0.22 ms。31418 トークンの
  後の生成が 5.1 から 8.4 トークン/秒で、短いプロンプトの後と同じ。`Choose` は問い合わせごとのゴルーチンから同時に
  呼ばれるので、配列は呼び出しごと (`sync.Pool`)。

- **試して採らなかったもの** (M2 16 GB、`2bit`、2026-12-06):
  - *1 回の呼び出しで下書きを 1 つ確かめる (q2、MTP 層の下書きに向けて)*: プロンプトの下書き (lookup) に 2 トークンずつの
    プログラム。最初は 6.0-8.3 トークン/秒、q1 は 7.7-9.3: 呼び出しごとに専門家を 2 行で動かし、断られた下書きは呼び出しを
    やり直していた。そこで、下書きのない呼び出しは専門家を 1 行で (chain の `stepRows` が `step_valid` を数える)、2 トークンの
    プログラムは Gated DeltaNet の行と行つきの窓を出し (`state-rows`)、ホストが残す行までの状態にする (`ReplayState`、Qwen3.5
    と同じ): プロンプトを写すコードが 9.1 トークン/秒 (q1 は 8.3)、文章が 7.8 (q1 は 8.7) (交互に 2 回)。全体では良くならない
    ので Qwen4 のレシピに `routed_draft` は置かない。仕組みは MTP 層の下書きのために残す (下の「MTP 層の下書き」)。
  - *重みの小さい専門家を飛ばす* (`BONSAIAI_DEV=moe.min-ratio=R`: 最大の重みの R 倍未満を飛ばし、残りの重みを同じ和に)、
    `2bit`: モデルの答えと文書のパープレキシティが 2.51 と 11.02 (飛ばさない)、2.52 と 11.09 (R 0.1)、2.60 と 11.37 (0.2)、
    2.87 と 11.92 (0.3)。生成は 9.15、8.98、9.17、9.45 トークン/秒。層の専門家はコアに分けて並べて動き、飛ばすのはあまり
    使われない専門家なので、時間はほとんど減らない。
  - *2・3 ビットの専門家で、プロンプトの熱い専門家を Neural Engine に* (MXFP4 のパックの `tryRunPrefillNPU`、lowbit の
    行を行ごとのスケールの int8 に): 3210 トークンのプロンプトの読み込みが 186 秒、CPU では 36 秒。熱い専門家の行列を
    丸ごと int8 にする手間が、その行を CPU で計算する (`Rows4`) より高く、専門家を裏で動かす今は Neural Engine の方が
    すでに忙しい。

**MTP 層の下書き (Mac、Core AI)** (M1 16 GB、`2bit`、2026-12-10。レシピの既定ではない: `BONSAIAI_DEV=routed.draft=2`):

- 仕組み: 本体の生成のプログラムを 2 トークンずつにし (`routed_draft` 2、`state-rows`)、MTP の層 (`mtp.*`、
  AMD の節の式) が毎回 1 つ下書きする。本体は 1 回の呼び出しで次のトークンと下書きを読み、下書きが合えば
  2 トークン進む。
  - 本体: `hidden-out` で最後の部品が、ミキサの前の 4 本の流れ `h` (1, 行, 8192) も出す
    (`internal/llm/qwen4/build.go`)。書き出しは `qwen4moe-lut8-h-…-sr-q2-last-q32-last.coreai`。
  - MTP の層 (`internal/llm/qwen4/mtp.go`、`-arch qwen4moe-mtp`): Qwen4 の 1 層のモデルとして同じビルダーで
    作る。部品は 2 つ (ルーターまで、専門家の後からミキサまで)、間で自分の 256 個の専門家をホストが MXFP4 で
    動かす。注意はプログラムの中の密な注意で、キャッシュは下書きを始めた位置から 1024 行
    (`routedMTPCache`。あふれたら直近 64 行から読み直す)。float64 の参照と 1.8e-7 (`TestMTPAgainstFP64`、
    キャッシュつきは `TestMTPCachedSteps`)。
  - 重み: 派生チェックポイントは MTP を含まない (そのまま)。MTP のプログラムを変換するときだけ、派生の
    フォルダに `model-mtp.safetensors` を作る (`qwen4.DeriveMTP`: `mtp.*`、専門家は MXFP4、共有する
    `lm_head.weight`。Hugging Face から 2.7 GB 読んで 1.55 GB、82 秒)。本体の書き出しは変わらない
    (作り直してプログラムがバイト単位で同じことを確かめた)。
  - 書き出し `qwen4moe-mtp-lut8-dv2-ds1-c1024-q2-last.coreai` はそれだけで動く: 部品 2 つ (0.05 GiB)、
    専門家のパック `experts.safetensors` (0.43 GB、`llm.PackExperts`)、出力層の代わりの索引
    `draftscan.bin` (0.15 GB) と `draft-vocab.json`。
  - 出力層: MTP のプログラムはミキサの出力 (2048) で終わり、下書きの語彙 (dv2、74272 行) の `lm_head` の行を
    CPU で int8 の内積で全部読む (`DraftScan`、`writeDraftScan`。出力層は埋め込みと共有でないので、索引は
    書き出しに入れる)。
  - 本体の出力層は行ごと (`decode.Program.RunTail`、`speculateTail`): 2 トークンのプログラムは `last` が選ぶ
    1 行の logits だけを出し、下書きが合ったときだけ最後の部品をもう一度 2 行目で動かす。
- 途中で測ったこと (日本語の説明 80 トークン、温度 0。q1 の既定は 8.9〜9.2 トークン/秒、1 ステップ 109 ms):
  - MTP の出力層 (74272 行、lut6r) を Neural Engine に: M1 は本体の 51 部品と合わせて、毎回の呼び出しで
    読み込み直しになった (1 ステップ 1070 ms、1.5 トークン/秒。`chips.M1` の崖)。
  - 同じプログラムを CPU で (`BONSAIAI_DEV=mtp.units=cpu`。Core AI の 1 プログラムだけを CPU に): 下書き 1 回
    26.6 ms、9.3 トークン/秒 (45 個中 33 個を受理)。
  - 出力層を外して CPU の索引に: MTP の 2 部品は Neural Engine のままで崖にならない。下書き 1 回 8.7 ms。
    索引のクラスタを 1/6 だけ読むと 48 個中 30 個、半分で 47 個中 32 個、全部で 44 個中 35 個 (7.6 → 8.7 ms)
    なので全部読む。
  - 2 行の出力層を一度に: 最後の段が 29.5 ms (q1 は 8.1 ms)。行ごとにして 8.9 ms、合ったときだけもう 8 ms。
    2 トークンのステップは 162 → 144 ms。
- 測った値 (`bonsaiai-chat --no-think -n 200`、既定と交互に。受理は 200 トークンでの下書きの数に対して):

  | プロンプト | 既定 (q1) | MTP の下書き | 受理 |
  |---|---|---|---|
  | 日本語の説明、温度 0 | 8.8 | **9.8〜10.3** (+11〜17 %) | 76 / 123 |
  | Go のコード、温度 0 | 8.6 | **10.7** (+24 %) | 93 / 105 |
  | 英語の説明、温度 0 | 8.8 | **9.9** (+13 %) | 76 / 122 |
  | 日本語の説明、既定の温度 | 8.8 | 9.5〜10.1 | 62〜75 / 123〜127 |
  | Go のコード、既定の温度 | 8.6 | 10.6〜10.9 | 95〜96 / 102〜104 |
  | 英語の説明、既定の温度 | 8.7 | 9.0〜9.9 | 56〜78 / 104〜124 |

  メモリ (`tools/memwatch`、200 トークンの回答 2 つ): footprint 0.41 → 0.71 GiB (索引 0.15 GB ほか)、wire した
  専門家 3.64 → 4.04 GiB (MTP の層の専門家 0.43 GB)、Neural Engine 2.58 → 2.48 GiB、合わせて最大 6.54 → 7.14 GiB、
  空きメモリの最低は 34 → 30 %。
- 既定にするには: レシピの `apple.convert` に `routed_draft: 2` を置いて版を上げ、16 GB・24 GB・48 GB の
  書き出しを作り直して固定する (24 GB からの 2048 の段つきの形、M2 以降では未測定)。それまでは
  `BONSAIAI_DEV=recipes,routed.draft=2` でこのマシンの書き出しを作って比べられる。

電力と CPU (M2 16 GB、`2bit`。`powermetrics` を 0.5 秒ごと、エンジンの CPU を `ps` で 1 秒ごと、memwatch。
2026-12-06): アイドル 0.71 W。3194 トークンのプロンプトの読み込み (46.6 秒) では CPU 10.93 W、Neural Engine 1.00 W、
エンジンは 1 コアの 279 % (専門家の行は CPU。クラスタの活動率は E 76 %、P 86 %)、アイドルを除いてプロンプトの
1 トークン 164 mJ。生成 (8.4-8.7 トークン/秒) では CPU 4.59 W、Neural Engine 2.03 W、エンジン 164 %、アイドルを
除いて 1 トークン 696 mJ。GPU はずっと 0 W。メモリは最大 7.95 GB (footprint 1.77 GB、wire した専門家 3.91 GB、
Neural Engine 2.64 GB)。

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

### AMD (IRON、`tools/amd/iron_qwen4.py`)

Qwen3.6 の書き出し (`iron_qwen35:Qwen35Moe`、[moe.md](moe.ja.md)) の上に作る。層はデコードで 2 コマンド
(A: ミキサと経路、B: 専門家)、プロンプトは 256 トークンの塊でホストが経路を選ぶ形のまま。専門家は q4、ミキサと
Gated residual と n-gram の射影は q8、置き場 (`--expert-places`) も Qwen3.6 と同じ。文脈は `--max-seq-len`
のとおり。2051 トークンを超えると疎な注意の indexer がキーを選ぶ (ホストで、下記)。

- **疎な注意** (`IndexedAttention`、10 の全注意層。ホストステップ `qsa`、`internal/llm/iron/qsa.go`):
  デバイスは Qwen3.6 の gated attention と同じく q、k、v を射影し (q は正規化・回転)、indexer のクエリと
  キーも射影して (`index_qk_proj` を q8 の 2 つの射影に分ける)、呼び出しの行を状態 `qsa_q`、`qsa_k`、`qsa_v`、
  `qsa_iq`、`qsa_ik` に書く。これらの層にはデバイスの KV キャッシュも MHA もない。2 つのコマンドのあいだでホストが:
  - 層ごとにキー・値・indexer キーを位置ごとに持つ (`qsakv.go`、1024 位置ずつのページ、ピン留めでなく
    ページアウトできるメモリ)。形式は `KVFormat`: bf16、int8 (ヘッドごとのスケール)、int4 (32 値ごとの
    スケール)。読み出しは bf16 に丸める。チャットエンジンはマシンのメモリで選ぶ (`KVFormatFor`: 48 GB 以上
    bf16、24 GB 以上 int8、それ未満 int4)。`BONSAIAI_DEV=iron.kv=bf16|int8|int4` で上書きできる。
    ExportRows / ImportRows はデバイスのキャッシュの行のあとに bf16 で運ぶ (プロンプトストアの形式は同じ)。
  - 層ごとにグループのキーを持つ (4 位置の indexer キーの平均を bf16 に丸め、正規化し、グループ先頭の
    位置で回転)。呼び出しが完成させたグループを計算し、`start` からの呼び出し (と ImportRows の先頭行) は
    そこに届くものを忘れる。
  - 2050 を超える位置 p の行は、完成したグループに点を付け (indexer の各ヘッドの q·k の ReLU の和 / √128、
    クエリは正規化して p で回転)、上位 512 と、p までの未完のグループを選ぶ (同点は小さいグループを先に。
    transformers の `topk` は同点の順を決めていない)。2050 までは p までのすべての位置。
  - 各行をその位置の上で注意する (位置の和集合が 8192 以下の最大 16 行の塊ごと、KV ヘッドごとに `sgemm`、
    bf16 のキャッシュから f32 で) 。ヘッドの出力は `qsa_o` に書き、ゲートと o_proj が読む。
  - MTP 層はデバイスの密な注意のまま (下書きは検査される)。
- 確認: `tools/ref/ref_qwen4.py` の注意は選択のマスク (`qsa_mask`) を取る。transformers の
  `Qwen4MoeTextAttention` (小さな乱数の層、eager) と比べ、密なら 3e-7 まで一致し、予算を超えると点がちょうど
  0 で同点のグループがある行だけが違う。`TestQSAAgainstReference` は Go のステップを float64 の参照と比べる
  (塊、ステップ、3 行の検査、巻き戻し)。`indexer_budget` 16 (位置 19 から疎、`ref_qwen4.py synth
  --indexer-budget 16`) の 4 層の合成チェックポイント、`--max-seq-len 512` で、300 トークンのプロンプトと 3
  ステップが参照とコサイン 0.99985-0.99994 (先頭トークンも同じ。密な参照は疎な参照と 0.9987)、プロンプトを
  デコードステップで流して 0.99995、下書きの検査 (`ironlm -verify`) はデコードステップと 0.99993-0.99996
  (2026-12-08)。行をホストに持つ形で: bf16 は同じ。int8 は 0.99985-0.99992 (下書きの検査は 0.99886-0.99996:
  丸めで 1 行のグループの選択が入れ替わった。乱数の重みは僅差が多い)。int4 は 0.99906-0.99990 で、最後の
  ステップの先頭トークンが別 (参照の差は 7.88 対 7.75)。本物の重みで長文の KL はまだ測っていない。
- 全注意層 1 つのホスト時間 (`BenchmarkQSA`、Ryzen AI 9 365、乱数、int8 の行): 256 行の塊が 2048 以内で 27 ms、
  32K で 156 ms、128K で 306 ms。デコード 1 ステップは 32K で 3.7 ms、128K で 5.8 ms。10 層・128K で塊ごと
  +3.1 秒、トークンごと +58 ms。呼び出しが読むキーと値は一度に f32 へ戻す (和集合が 32K 位置まで、
  `qsaMaxUnion`)。それを超えると行の塊ごとに戻す (乱数の行は選択がばらける。実際の文章はもっと重なる)。
- **状態の輪** (`--state-ring K`、`iron_qwen4.RING`、`internal/llm/iron/ring.go`): 再帰状態 (各 Gated DeltaNet の
  状態、プロンプトの畳み込み、n-gram の畳み込み) は 256 位置ごとに 1 スロット (30 層で 66 MiB、128K で 33 GB)
  ではなく K + 1 スロットを持つ。スロット 0 はゼロ、塊 k は (k - 1) % K + 1 番。ホストが呼び出しごとに読む
  スロットと書くスロットを渡し (値 `ckpt_read`、`ckpt_write`。`ring_call` が `iron_qwen35` のスロットの式が
  取る start と position に直す。そのファイルと `iron_export_lm.py` は変えないので、ほかのモデルの書き出しの
  キーは変わらない)、各スロットの状態がどの位置のあとかを覚える。輪が捨てた位置からの呼び出しや `StateAt` は
  断る。チャットエンジンは輪より前へはマーク (メモリに最大 8 個: ターン、プロンプトの終わり、学習した分岐点)
  かプロンプトストアで戻る。確認 (`ironlm -ring`、4 層の合成、輪 3 と 4、1200 トークンのプロンプト): 最後の境目
  から読み直して同じ logits、最初の境目は断る、末尾のマークを 512 ステップ後に戻して同じステップ。
- MTP 層のキャッシュは `MTP_CACHE` (4096) 行。位置は下書きを始めたところからの MTP 自身のもので
  (`chat.ironSession.mtpDraft` が `Model.MTPCache` を超えると数え直す)、系列の状態ではないので ExportRows に
  含めない。
- マーク: `Model.StateBF16` (48 GB 未満でチャットエンジンが使う) は float32 の状態を bf16 で渡す (66 MiB の半分。
  畳み込みの行は float32 のバッファの中の bf16 の対なのでそのまま: `conv_pairs`)。戻してコサイン 0.99995
  (int8 の行。int4 では 0.998)。プロンプトストアは `marksEvery` トークンごとにマークを取る: 512、マークが
  512 位置の行の半分より大きければもっと間を空ける (Qwen4 は bf16 で 3072)。
- 4 層の合成を `--max-seq-len 131072 --state-ring 4` で書き出すと、バンクは 4.12 GiB (512 では 4.08、差は RoPE
  の表)。デバイスには文脈で増えるものがない。
- **本物の重み** (2026-12-08、16 GB 版の引数に `--max-seq-len 131072 --state-ring 4`、キャッシュのリリース
  から): 書き出し 30.6 分、最大 46 GB。バンクは 6.06 GiB (同じ置き場の 2048 版は 6.30 GiB、状態は 454 対 716 MiB)。
  短い質問は従来どおり答える (「日本の首都は東京です。」、ルーン単位で反転する Go の関数)、5.4 トークン/秒。
  - 32K の深さ (`ironlm -forced`、リポジトリの日本語の設計文書と Go のコードの 32,768 トークンのプロンプトの
    あと 128 トークン) で、キーと値が bf16 のときに対して: int8 は KL 0.030 (中央値 0.013、p95 0.149)、先頭一致
    92.2 %。int4 は KL 0.044 (0.026、0.136)、90.6 %。bf16 を 2 回流すとビット単位で同じ (KL 0) なので、差は丸めの
    もの。128 トークンのパープレキシティは 8.96 / 9.18 / 8.62。
  - 32K、64K、128K トークンの日本語の文書の 1 割の位置に置いた合言葉を最後に聞く (int4): すべて答えた
    (「みかん色のペンギン 7413」)。
  - プロンプトは 32K で 51 トークン/秒、64K で 49、128K で 46 (128K で 47 分)。デコードは 32K で 1 ステップ
    200-216 ms (2048 以内で約 180)、128K で 4.4 トークン/秒。ホストの RSS は 32K / 64K / 128K で 13.5 / 15.0 /
    17.7 GB (対応付けた experts.bin と n-gram の表を含む)。
- 128K のメモリ (本物のモデル、見積もり): ピン留めは状態の 4 + 1 スロットと予備 2 (約 0.46 GB。今の 2048 の
  書き出しの 11 スロット 0.73 GB より少ない) と MTP のキャッシュ (8 MB)。ホスト (ページアウトできる) は位置ごとに
  bf16 で 23 KB、int8 で 11.6 KB、int4 で 6.6 KB (3.0 / 1.5 / 0.85 GB)、グループのキー (0.17 GB)、呼び出しの f32
  のキーと値 (最大 128 MB)、マーク (bf16 で 1 個 33 MiB)。

- **流れ** (1 行 4 × 2048): IRON には流れを混ぜる演算子も、行ごとの値を掛ける演算子もないので、
  `tools/amd/iron_hc.py` (`kernels/hc.cc`) の 4 つを足した。
  - `HcNorm`: 流れごとの RMS norm と (1 + w)。1 流れ 1 コア (IRON の重みつき RMSNorm は 4096 列まで)。
  - `HcMix`: Σ sigmoid(u_k)·hn_k / 4。8 列に分け、各コアが 4 流れの 256 チャネルずつ。
  - `HcScale`: 1 行を流れごとの重みで 4 流れへ: 2·sigmoid(g_k) (注入)、または g_k そのもの (n-gram)。
  - `PleGate`: n-gram の流れごとのゲート。内積が行全体なので 1 コア。
  - 1/4 (silu(down/4) と inject/4) は射影の行に入れ、注入の 4 行は down の後ろに 64 行に埋めて 1 つの
    射影にした (down 256 + 64 行、q8 の列ブロック 5 つ)。最初の流れは埋め込みを HcScale(x, 0) で 4 つに
    (2·sigmoid(0) = 1)。
  - 専門家の部分は何も足さない: デコードの `MoEExperts` が down の出口で足す残差と、プロンプトのホストの
    combine の残差は 0 のバッファ。専門家の出力はミキサの出力と同じく次のコマンドで注入する。
- **n-gram**: ホストが呼び出しのトークンの行を表 (`ngram.safetensors`、Apple と同じ MXFP4 の表を mmap) から
  読み、デバイスのバッファ `bonsaiai_ngram_rows` (256 × 2048、bf16) に書く (`internal/llm/iron/contextrows.go`)。
  行は位置ごとのトークンの記録から作るので、巻き戻しも下書きの確認もそのまま動く。プロンプトの保存から戻した
  とき (`ImportRows`) は、チャットエンジンが流したトークン (`Model.History`) を使う。表は書き出しのディレクトリ、
  次にキャッシュの `derived/*/*` から探し、config と照合して開く (`chat.OpenIronContextRows`)。書き出しには
  入れない (10.9 GB、置き場の 3 つの形で共有)。
  - 畳み込み (4 タップ、3 行おき) は IRON の `CausalConv1d` の 10 タップ (間は 0) にした。状態はほかの
    再帰の状態と同じくプロンプトの塊の境ごとの枠を持つ。
- **Gated DeltaNet**: ゲートつきの norm は sigmoid(z) (Qwen3.5 は silu(z))。デコードの演算子 (`gdn.cc` の
  `gdn_norm`) は silu しか取らず、コアのプログラムメモリは 48 バイトしか空いていない (sigmoid を足すと
  0.5〜1 KB あふれた)。そこで演算子には z の代わりに silu(w) = sigmoid(z) となる w を渡す
  (`iron_hc.sigmoid_as_silu`、`kernels/sigmoid_silu.cc`: s = sigmoid(z)、w σ(w) = s の根をニュートン法 3 回 (w を丸めるのでそれ以上は変わらない)、
  2s から。w を bf16 に 1 回丸めるので、silu(w) は s から bf16 の精度)。`gdn.cc` と `iron_gdn.py` は変えない
  (Qwen3.5 と Qwen3.6 の書き出しの鍵が変わらない)。プロンプトの塊の norm は float32 の silu (`iron_silu`)。
- トークナイザ: リリースの tokenizer.json は tiktoken のものなので、`tokenizer-compat/tokenizer.json` を書き出しに
  写す (`chat.checkpointFiles` が取ってくる)。

照合: 実物の形で層を 4 つにした乱数のチェックポイント (`tools/ref/ref_qwen4.py synth`、n-gram の表は小さく)
と、同じスクリプトの numpy の float32 の参照 (`ref_qwen4.py check`: build_test.go の float64 の参照と同じ式、
n-gram の行は MXFP4 の表から) を `ironlm` で比べる。

- 結果 (Ryzen AI 9 365、2026-12-04): 24 トークンのプロンプトの塊と貪欲法の 3 ステップ、どれもコサイン
  0.9972〜0.9974 (乱数の重みは丸めを拡大する。最上位が 1 つ違うのは 8.72 対 8.61 の僅差)。プロンプトを
  1 トークンずつデコードしても 0.9973〜0.9974。n-gram の文脈を落とした参照とは 0.74 なので、ホストの
  ハッシュとデバイスの n-gram の部分も確かめている。`iron_hc` の演算子は 1 行と 256 行で numpy と一致
  (`iron_hc.py check`、差は bf16 の 1 ulp 以内)。
- デコードの時間 (4 層): 層の A 3.2〜3.7 ms (n-gram のある層 1 は 6.5 ms)、B 0.8 ms。40 層で 1 トークン
  約 180 ms (全部の専門家で約 5.5 トークン/秒) の見込み。Qwen3.6 は 112 ms: Gated residual で A に演算子が
  1 層 12 個ほど増える。
- 実物の重み (置き場 32 の書き出し、2026-12-04): 書き出し 29.7 分、最大 RSS 31 GB、デコード 81 コマンド。
  「日本の首都はどこですか？」に「日本の首都は東京です。」、Go の文字列をルーンで逆にする関数を正しいコードと
  説明で 200 トークン (`ironlm -format qwen4moe -prompt`)。デコード 4.5〜4.6 トークン/秒 (置き場 32、
  専門家を experts.bin から写す)、34 トークンのプロンプト 3.5 秒、生成中 12 W。
  - float32 の参照 (`ref_qwen4.py check`) とのコサインは 0.96〜0.98 で、`ironlm` の 0.99 に届かない。参照の
    流れを bf16 に丸めるだけで参照どうしが 0.974〜0.979 になり、最初のトークンが NPU と同じものに変わる
    (重みを書き出しと同じ q4 / q8 にした参照 `--quant` でも同じトークン)。このモデルは bf16 で流れを持つと
    この程度ずれる (リリースも bf16)。Qwen3.6 の 0.989〜0.995 より低い。
- **デコードの融合** (`HcInjectNorm`、`kernels/hc.cc` の `hc_inject_norm`): 注入 (HcScale)、足し算、次の norm (HcNorm) を
  1 流れ 1 コアの 1 つの演算子にした: ミキサの注入と MLP の norm、MLP の注入と次の層の norm (n-gram の層の前は
  除く) または最後の mixer の norm、最初の流れと層 0 の norm。1 層で演算子 4 つ減る。プロンプトの塊は別々のまま。
  同じ層の A コマンド: 3.74 / 6.48 / 3.67 / 3.23 → 3.44 / 6.25 / 3.24 / 2.77 ms (約 9 %)。
- **`HcUpMix`** (`kernels/hc.cc` の `hc_upmix_*`): 混合のゲートの silu、up の射影 (q8)、HcMix を 1 つの演算子に。
  up の行を並べ替え (`iron_hc.up_order`)、列 c の 1024 出力がその列の混ぜる 4 流れの 256 チャネルになるように
  し、`q8_mv.cc` の呼び出しを列ブロックごとに回しながら σ(u)·hn を float で足す (`iron_q4` は変えない)。
  プロンプトの塊は並べ替えた u を読む HcMix (`permuted`)。4 層のチェックポイントの同じ書き出しで比べて A
  コマンド 3.47 / 6.10 / 3.35 / 3.00 → 3.21 / 5.84 / 3.03 / 2.56 ms (1 層 約 0.3 ms)。全部の専門家の書き出しで
  デコード 161〜164 → 150〜153 ms (6.2 → 6.6 トークン/秒)、ロジットは同じ。
- n-gram の key と value の射影を 1 つに (同じ行を読む。デコードは 1 つの GEMV を切る)。
- 測ってわかったこと: 演算子の費用は数だけでは決まらない。同じ演算子を 1 つの設計で 5 つ並べると、1 つ増える
  ごとの費用は HcNorm 10 µs、SiLUF32 (256) 8 µs、HcMix 25 µs、q8 の GEMV (down 320 × 8192) 75 µs、
  (up 8192 × 256) 48 µs、SigmoidAsSilu (4096) 88 µs。違う演算子に
  切り替わる設定の費用はこれに入らない。
- プロンプトの塊の n-gram の行は 8 つの goroutine で計算する (`contextReaders`): 1 トークン 16 行の表の
  ランダムな読み込みが、ページキャッシュにないとき直列のページフォールトになっていた。256 トークンの塊:
  キャッシュから外した表で 4.37〜4.40 → 4.09〜4.12 秒、キャッシュにあるとき 4.01〜4.06 秒 (変わらない)。
- 全部の専門家の書き出し (融合あり): 書き出し 30.4 分、最大 RSS 55 GB、バンクの一時ファイルを含めて約 56 GB の
  空きが要る (32 GB では最後に足りなかった)。デコード 160 ms (6.2 トークン/秒)、16 トークンのプロンプト 2.2 秒。
  float32 の参照とのコサインは融合なしと同じ (プロンプト 0.96254、デコードの最上位も同じ)。
  `bonsaiai-chat chat -m DIR` で考えてから「日本で一番高い山は、標高約3776メートルの富士山です。」
  (5.9 トークン/秒)。
  - 落とし穴: `bonsaiai-chat` は動いている `bonsaiaid` に頼む。main から作った古いデーモン
    (`~/go/bin/bonsaiaid serve`) は Qwen4 を知らず「needs Like, or Kind and From」で断る。このブランチの
    デーモン (`BONSAIAI_DAEMON_SOCKET` で別のソケット) では動く。
- **プロンプトの塊** (256 トークン、全部の専門家): 4.04〜4.10 → 3.53〜3.54 秒、16 トークン 2.18 → 1.94 秒、
  ロジットは同じ。4 層のチェックポイントを 1 演算子 1 コマンドにした書き出し (`--command-per-step`) で測ると、
  Qwen4 の演算子で重いのは HcMix (256 行で 5.04 ms、1 層 2 つ)、HcNorm (1.22 ms)、SigmoidAsSilu (2.5 ms)。
  - HcMix: 4 行を 1 つの DMA のオブジェクトにし、メモリタイルで 1 行ずつ列の 2 コアに分ける (`MIX_CORES`):
    5.04 → 2.88 ms。4 コアは入力 2 つの分割でメモリタイルの DMA チャネルが足りない
  - HcNorm: 同じく 1 流れ 4 コア (`NORM_CORES`、重みは 4 コアに同じオブジェクト): 1.22 → 0.50 ms
  - SigmoidAsSilu: ニュートン法 6 → 3 回 (3 回から誤差は w の bf16 の丸めのまま)
  - 残りで大きいのは専門家 (MoEGroupGateUp / Down、Qwen3.6 と共有の `iron_moep`) と q8 の射影の QDequant +
    GEMM。実物の塊の 3.74 秒のうち、層の専門家のコマンドが約 1.3 秒
  - 採らなかった: プロンプトの HcInjectNorm (コアの入力が 3 つ要り、入力チャネルは 2 つ)
- **実物の 40 層の塊を 1 演算子 1 コマンドで** (`--command-per-step`、NPU の 3.52 秒): MoEGroupGateUp 27.0 %、
  MoEGroupDown 13.8 %、ProjectionGEMM 11.3 %、SigmoidAsSilu 10.8 %、GatedDeltaRule 9.4 %、HcMix 6.1 %、
  QDequant 5.4 %。
  - SigmoidAsSilu は実物では 1 つ 12.7 ms (4 層では 2.5 ms): IRON の SiLU の演算子が選ぶ配置が悪かった。
    同じカーネルを列 8 × 4 コアの決まった配置にした (`GateSilu`、256 × 4096 で 3.39 ms)。塊 3.38〜3.45 →
    3.10 秒
  - ホストの手順 (route、combine): 層ごとに 16 MB の新しいバッファを確保していてページのフォールトが 1 層
    1.7 ms。使い回しと AVX2 で塊 171 → 約 120 ms (Qwen3.6 などと共有の Go)
  - 専門家 (MoEGroupGateUp / Down): gate-up の計算を消しても 29.3 → 24.2 ms (256 専門家 × 256 トークン)。
    行列命令に書き直しても最大 2 割弱。DMA も約 18 GB/s で帯域の上限ではない。4 行を 1 回の展開で: 29.3 →
    31.2 ms (遅い、採らない)。残りは 1 行 1 オブジェクトの同期と見られるが未確認
  - 専門家の gate-up を 8 行のオブジェクトで (`iron_moep.group_operators(sb=8)`、moe_rows.cc の
    `moe_gu_tile` を `aie::mmul<4, 8, 8>` で。ホストの x の流れは `rowsPassTiles`、専門家ごとに 8 行へ
    埋め、流れの決まった長さの残りはコアが読み飛ばす (個数は counts の語 257)): gate-up + down 29.9 →
    23.9 ms (256 専門家 × 256 トークン。4 行は 26.6 ms、16 行はコアのメモリに入らない)。塊 3.10 →
    2.88〜2.90 秒、895 トークン 11.5 秒 (78 トークン/秒)。ホストの手順の `sb` が並びを示し、無い書き出しは
    従来の 1 行ずつのまま
- **下書きの確認と MTP の下書き** (`--verify 2 --mtp`、2026-12-05):
  - MTP の層 (transformers の `MtpLayerHC`、`mtp.*` 0.86B): `fc_embedding(norm(embed(t+1)))` を本体の最後の
    ストリームごとの `fc_hidden` (グループの norm の後) に足し、Qwen4 の decoder 層 1 つ (full attention、MoE、
    ゲート付き残差)、自身の mixer、本体の head。1 ステップに下書き 1 つ。作る前の受理率
    (`tools/ref/ref_qwen4_mtp.py`、float32、貪欲、書き出しが生成した回答 200 トークン): 日本語の説明 0.71、
    Go のコード 0.94。注意を回答の行だけに限っても 0.67 / 0.90 なので、書き出しはプロンプトの分の MTP の
    キャッシュを持たない
  - 2 行の確認 (`iron_verify`、`verify_forward`): デコードの演算子を行に掛ける。MoE の層はホストで選ぶ
    (ホストの手順 `moe_route_rows`: 行のルーターの logits を読み、各行の専門家を値 `e<層>_<8 行 + k>` に、
    MoEExperts は 1 行ずつ)。ルーターは 1 回の GEMV (`num_batches`)。HcInjectNorm と HcUpMix は行を受け取り
    (`rows`)、ゲート付き残差の down と注入は 1 つの QGEMVRows をそのまま読む (`iron_hc.Within`)。
    GatedDeltaRule は `steps=2` でスロットを直接読み、全行の状態を `rows_state` に書く (スロットへのコピーは
    2.2 MB を 1 回、前は 1 回 0.36 ms のコピーが 3 回。`steps=2` はコア側のコードを展開しないとき
    (`--Xopt=-unroll-threshold=0`) だけコアに入る)。head は q4 の QGEMVRows 1 つ (`q4_mvr_*`、符号の展開を
    行で共有: 12.2 → 7.2 ms、`iron_q4.Q4_ROWS`、Qwen4 だけ)。`Keep` は n-gram の畳み込みの状態もウィンドウ
    から戻す (`keepConv`)。4 層のモデルで 48.9 → 33.9 ms (デコードの 2.08 → 1.44 倍)。実物: 260 ms、
    デコードは 168.8 ms (1.54 倍)、デコードとのコサイン 0.9996 / 0.9993、最上位も同じ (`ironlm -verify` PASS)
  - MTP の版 (`mtp_body`、`Model.MTP`): R 個の id と、直前の呼び出しの各行の本体の最後のストリーム
    (`bonsaiai_mtp_h`: デコードの行、プロンプトの塊の最後の行、確認の行) から、各行の logits。KV キャッシュは
    下書きを始めた位置から数える (RoPE は差だけを見る)。16.5 ms。float32 の参照とのコサイン 0.987、最上位も
    同じ (`ironlm -mtp`、`ref_qwen4_mtp.py --device`)
  - チャット (`internal/chat/iron.go` の `mtpDraft`): 呼び出しのたびにその行で MTP の層を回す (2 行とも
    受理なら行 1 の、1 行なら行 0 の推測)。プロンプトからの下書きの方が長く一致するときはそちら。下書きの
    ない 1 歩はデコード。確認の制御コード (62 MB) はデコードの (49 MB) と 64 MiB のヒープに入らないので
    呼び出しごとに作る (1 ms 未満)。ヒープの EAGAIN も ENOSPC と同じに扱う
  - 測った値 (`bonsaiai-chat`、200 トークン、`--no-think`、既定の温度): 日本語の説明 6.4 → 6.3 トークン/秒
    (122 の下書きの 64 % を受理)、Go のコード 6.4 → 7.4 (106 の 88 %)。1 サイクル (確認と MTP) 約 260 ms
  - その後: 確認の再帰の状態を予備のスロットに (`iron_verify.ROWS["slots"]`: GDN のチェックポイントに R 個
    スロットを足し、確認は各行の状態をそこに書き、次の確認は受理した行のものをそのまま読む (呼び出しの値
    `verify_slot`)。デコード・プロンプトの塊・マークの前だけ `iron.Model.flushVerify` が本来のスロットへ写す。
    Keep 3.5 → 0.02 ms)、各行の専門家の出力を HcInjectNorm がそのまま読む (`iron_hc.Rows`)、MTP の head を
    下書きの語彙に (`draft_vocab`: dv2 と、記号・タブ・改行で始まるコードのトークン。248320 行のうち 88576 行、
    日本語と Go の回答のトークンの 98.9 %、`draft-vocab.json`)。確認 260 → 214 ms (デコード 150 ms の 1.43 倍)、
    MTP の層 16.5 → 10.9 ms。チャット: 説明 6.4 → **6.8** トークン/秒 (127 の 57 %)、Go のコード 6.4 → **8.1**
    (106 の 89 %)
- **専門家を 16 GB と 24 GB で 2・3 ビットに** (2026-12-06、`tools/amd/iron_lowbit.py`、`kernels/kq.h`、
  `kq_mv.cc`、`--experts-format`):
  - Mac の K quants (`internal/lowbit`: 行の 256 値ごとに尺度 d、16 値ごとに 4 ビットの k、奇数の段階) を q4nx の
    ブロックの並びに (出力 32 × 入力 256、d は出力ごとに bf16、符号は [k][16 m]、3 ビットの上位ビットは単位ごとに
    128 ビットのマスク)。q2k 2368、q3k 3392 バイト/ブロック (2.31、3.31 ビット/値、q4nx は 5)。層 20 の専門家の
    相対 RMS 誤差: q4nx 0.071、q3k 0.158、q2k 0.315 (Mac と同じ)
  - NPU は掛ける前の展開が多い: 12800 × 2048 の GEMV で q4 0.64、q2k 0.90、q3k 1.06 ms (1.06 と 2.22 から:
    上位ビットをマスクの `aie::select` で、尺度はブロックに 1 回)。MoEExperts (デコード) q4 0.56、q2k 0.67、
    q3k 0.77 ms、プロンプトの gate-up のタイルと down (256 × 256) 23.1、30.0、30.2 ms
  - 層の表は 1 つの形式 (gate-up と down のブロックは MoEExperts の流れとオブジェクトの大きさを共有する)。
    Mac の 16 GB の分け方 (down を q3k) は、ここでは層ごとの分け方になる
  - 実物、プロンプト 256 トークンのあと 768 トークンを流す (`ironlm -forced` がパープレキシティを出す)、日本語の
    設計文書 / Go のコード: q4 7.257 / 3.938 (1 ステップ 156 ms)、q3k 7.530 / 3.982 (164.5 ms、895 トークンの
    プロンプト 12.25 秒、q4 は 11.5)、0-23:q2k,24-39:q3k 8.414 / 4.322 (162 ms)、同じものを列の重要度で丸めて
    (`--experts-stats`、`tools/ref/ref_qwen4_stats.py`: リポジトリの文書とコード 4096 トークン) 8.141 / 4.301
  - 2 ビットを置き場 48 で (16 GB のレシピ): 全部載せたときとパープレキシティが同じ、デコードの選択の 19.4 % を
    置き場へ写す (1 ステップ 7.9 ms、この機械ではページキャッシュから)、1 ステップ 175 ms。メモリの上限 12 GB
    (`systemd-run --user --scope -p MemoryMax=12G`) で experts.bin をページキャッシュから追い出してから
    (`posix_fadvise` の DONTNEED): 18.2 % を写して 16.2 ms、1 ステップ 181 ms (5.5 トークン/秒)。レシピ: 16 GB は
    2 ビットを置き場 48、24 GB は q3k を置き場 192、48 GB は q4 (下書きの確認と MTP つき)
- **16 GB を 3 ビットに、置き場の先読み** (2026-12-06):
  - q3k の置き場 40 (2 ビットの置き場 48 とほぼ同じメモリ、置き場の表 1.9 GiB): 統計で丸めて 7.570 / 4.051
    (2 ビットは 8.141 / 4.301)。1 ステップ 179 ms (2 ビット 175)、上限 12 GB で experts.bin を追い出してから
    191 ms (2 ビット 181)。下書きの確認と MTP つきで Go のコード 5.8 → 6.9 トークン/秒、文章 5.7 → 5.8。確認
    PASS (デコード 165 ms、2 行の確認 251 ms)。16 GB のレシピは 16 GB の機械での速さを先にして 2 ビットの
    置き場 48 のまま、確認と MTP をつけた。24 GB の q3k の置き場 192 にも (どちらもそれをつけては未測定)
  - 次の層の専門家の先読み (`internal/llm/iron/guess.go`、書き出しの `router-guess.bin`、manifest の
    `experts_pool.guess`): 層 l の選択に置き場を与えたあと、層 l の正規化した入力に層 l+1 のルーターを CPU で
    かけ (ゴルーチンで、NPU が層 l の専門家を動かす間に)、上位 8 (`BONSAIAI_DEV=iron.guess=N`) を置き場へ写す。
    層 l+1 の選択の上位 16 で 75 %、8 で 58 % を当てる (256 トークン)。写すのは選択の 22.4 → 14.9 % (8)、
    11.3 % (16)、1 ステップの写し 5.9 → 4.0 ms。ページキャッシュからは 1 ステップ 175-184 → 172 ms、上限 12 GB
    では 197 → 191 ms (24 は 208 ms と遅い: 外れの読み込みがディスクを取り合う)。CPU で推測を先に計算すると
    (ルーターを 1 層 2 MiB 読む) 1 ステップ 178 ms と遅くなったのでゴルーチンへ
  - 2・3 ビットの丸めを 128 行ずつスレッドで (`iron_qwen35.quantize_experts`、同じバイト): 6 専門家 1.2 →
    0.31 秒、実物の q3k の書き出しの専門家が 2 時間ほど → 30 分
- まだ: 16 GB の機械そのもの、24 GB の版の測定、24 GB を q4 の置き場 128 に (同じメモリでパープレキシティ 7.26)
- まだ: 置き場 128 の書き出しと速さ、確認の attention の層の行のコピー、プロンプトの塊の融合、n-gram の
  畳み込み (IRON の 10 タップの CausalConv1d) の融合 (層 1 だけで、効いても 2 % ほど)。

## 採らなかったもの

- Qwen4 の AMD のデコードで注入と正規化を次の down の GEMV と 1 つの演算子に (HcInjectGEMV: GEMV の各列が 4 本の
  ストリームの注入と正規化を自分の x に作り、列 0 が h、列 1 が hn を出す): 単体では HcInjectNorm と QGEMV の
  0.324 → 0.214 ms (1 ステップに 81 箇所)、パープレキシティは同じ (7.2568 / 3.9376) だが、1 ステップは変わらず
  (150-156 ms)、MTP つきのチャットも同じ (文章 6.4-6.7、コード 7.7-8.0 トークン/秒): ステップのコマンドの中では
  単体での差が出ない
- Qwen4 の AMD の 2・3 ビットのカーネル: 符号を bf16 にする変換を省く (0x3F80 | q << 4 で 1 + q / 8 のビットを
  直接作り、レベルのずれ 2q − top は小ブロックごとの x の和で尺度に寄せる)。12800 × 2048 の GEMV 単体では q2k
  0.813 → 0.677 ms、q3k 0.995 → 0.932 ms と速いが、モデルが使う専門家の演算子は変わらない (MoEExperts の
  q2k 0.523 → 0.540 ms、プロンプトのタイルと down 22.7 → 23.0 ms): そちらは展開ではなく重みの流れで決まる。
  int8 の行列ユニットは活性の量子化も要り、同じ理由で得がない
- Qwen4 の AMD のドラフトの確認で 2 行の専門家の和集合を 1 つの演算子で: 2 行の 16 の選択は平均 12.0 の専門家
  (`BONSAIAI_DEV=iron.union`)。IRON の DMA の長さは呼び出しごとに変えられず、和集合の大きさで流す量を変えられない。
  16 枠に固定すると MoEExperts 2 回 (18 専門家分) に対して 17 専門家分で、確認 1 回 214 ms の 2 % ほど
- Qwen4 の AMD の 2・3 ビットの専門家: 小ブロックの符号のあとに重み付き最小二乗で尺度を求め直す (llama.cpp の
  詰め): 誤差は同じ (重みつき 0.3046 → 0.3043、q2k)。誤差は形式の格子で決まっている。1 つの層で gate-up を
  q2k、down を q3k: ブロックが流れを共有し、q2k を q3k の大きさに埋めると q3k と同じメモリになる
- Qwen4 の AMD: ミキサーの射影を q4 に (`--attn q4`、ゲート付き残差の射影は q8 のまま): デコードの GDN の層
  2.95 → 2.90 ms だけ (2048 → 12800 の GEMV 単体で q8 0.64 ms、q4 0.58 ms、q4 を列 2 コアで 0.48 ms: バイト数
  ではなくコアの展開で決まる)。256 トークンのプロンプトで 1 位のトークンが変わった (q8 の書き出しの logits との
  余弦 0.962)
- Qwen4 のデコードを 1 演算子 1 コマンドで (`--command-per-step-decode`、4 層のモデル): GDN の層のコマンド A は
  GatedDeltaRule 0.79 ms、入力の射影 0.68、出力の射影 0.34、ゲート付き残差の演算子 1.1 (down の GEMV 0.21 と
  HcUpMix 0.27 が 2 回ずつ、HcInjectNorm 0.14)、GateSilu 0.23、ルーター 0.30 (それぞれコマンド自体の約
  0.06 ms を含む)。専門家のコマンド B は 0.72。大半を占める演算子は無い

- Qwen4 の AMD: プロンプトの塊を 512 トークンに: 長いプロンプトで 7〜8 % 速い (1024 トークン 13.26 → 12.15 秒)
  だけで、短いものは遅い (16 トークン 1.99 → 2.58 秒、256 トークン 3.20 → 3.72 秒)
- Qwen4 の AMD: プロンプトの塊で下書きを確かめる: MoE の層は行数によらず全部の専門家の重みを流す (16 トークン
  で約 1.9 秒の固定費)。下書きの確認は代わりに行ごとにホストで選ぶ (上)。装置で選ぶにはコマンド B の 32 語の
  スクラッチパッドに 1 行 16 語が要る
- Qwen4 の AMD: MTP の層の確率が低い下書きを確かめない (`BONSAIAI_DEV=iron.mtp.min`、確認の予備のスロットの
  後): なし 6.8 / 8.0〜8.3 トークン/秒 (説明 / コード)、0.3 で 6.7 / 8.0、0.5 で 6.0〜6.3 / 7.2。(最初の測定は
  キーを `internal/dev.Keys` に登録しておらず無視されていた: 差はサンプリングのばらつきだった)
- Qwen4 の AMD: 確認の 2 行の専門家を和集合で 1 つの演算子に: 2 行の専門家は合わせて平均 12.0 個 (8〜16、
  2 つの回答の 5781 層、`BONSAIAI_DEV=iron.union`)。1 層 18 回 (共有の専門家は 1 回に) の専門家の流しが約 13 回、
  225 ms のサイクルの 18 ms ほど。和集合の大きさが呼び出しごとに変わり、MoEExperts の流れとループはそれに
  合わない。未着手
- Qwen4 の AMD: デコードのゲート付き残差の演算子をさらに融合 (HcInjectNorm を down の GEMV に、down の GEMV を
  HcUpMix に): 1 つの ELF で並び 0.51 ms、HcInjectNorm はそのうち 0.09 ms なので、どちらも 1 トークン約
  5〜6 ms (4 %)。下書きの確認を先にした
- Qwen4 の AMD: Gated DeltaNet の射影の GEMV に SigmoidAsSilu をエピローグとして入れる (`GemvGate`、演算子
  1 つ減る): GDN の層の A コマンドが 0.15 ms 遅くなった (3.21 → 3.35 ms)。12800 × 2048 の GEMV が 520 → 778 µs:
  ニュートン法が GEMV の 8 コアの中で直列に回り、別の演算子 (88 µs) より遅い
- Qwen4 の AMD: Gated residual の down の射影を q4 に (1 トークン約 2 ms): 参照で down だけを量子化すると
  float32 とのコサインが q8 で 0.9876、q4 で 0.9760 (誤差が倍)。このモデルは丸めに敏感 (流れを bf16 に
  するだけで最初のトークンが変わる)。up は入力が 256 で q4 (入力 512 の倍数) にできない
- Qwen4 の AMD: n-gram の行をデコードの層 0 の間に裏で書く: 行は最初のコマンドで読まれる (`Copy`)。効くのは
  ページキャッシュにないときだけ (16 行)
- Qwen4 の AMD の置き場: 次の層の専門家をホストで先読みする経路 (`--host-route`): router の入力が Gated residual
  の混合で、ホストで計算すると 1 層に約 470 万の重み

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
