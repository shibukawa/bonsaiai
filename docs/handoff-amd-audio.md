# 引き継ぎ: Ryzen AI の音声モデルの速さ、残りの改善策

機械は Ryzen AI 9 365 (XDNA2)。2026-12-05〜06 に、Snapdragon で先に進んだ音声モデルの調整を AMD でも進めた。済んだものの記録は [docs/design/audio-models.md](design/audio-models.md) の各モデルの AMD の節にある。ここには、手を付けていない改善策と、その見込みと確かめ方を残す。

## 今の数字

| | 前 | 今 | M3 | Snapdragon |
| :-- | :-- | :-- | :-- | :-- |
| Whisper: 30 秒窓のエンコーダー | 830〜839 ms | 542 ms | 530 ms | 352〜381 ms |
| Whisper: デコード | 83〜85 トークン/秒 | 同じ | 244〜258 | 199〜207 |
| LFM3 TTS | 実時間の 0.55 倍 | 0.79 倍 | 1.6〜1.7 倍 | 2.9〜3.2 倍 |
| Magenta | 0.5〜0.6 倍 | 0.9 倍 | 2.1 倍 | 2.7 倍 |
| MOSS (1 ステップ) | 2.7〜3.0 秒 | 2.1 秒 | 1.8 秒 | 2.5 秒 |
| Supertonic | 6.2 倍 | 同じ | — | 19.9 倍 |

**pin がまだ**: Whisper の AMD v4、LFM3-Audio-2B-TTS の AMD v5、MOSS-SoundEffect-v2.0 / -lut8 の AMD v6。書き出しを作り直して NAS / HF に上げ、`bonsaiai-dev models pin` するまで `TestPinsOfVersion` が落ちる。

## 効いた考え方 (次も同じ見方で探す)

- **AMD の小さなグラフは演算の数で決まる。** 1 演算が約 0.12〜0.3 ms (アレイの設定のし直し)。計算量では決まらない。`--profile` (演算ごとにコマンドを切る、後述) で、どの演算が重いかを先に測る
- **小さなグラフは CPU のほうが速いことがある。** LFM3 の depthformer (64 行のうち 12 行が本物) は NPU 24 ms → CPU 9 ms。milcpu の fp16 パネル (`vecops.F16Panel32`) は 1 行の GEMV で 78〜130 GB/s 出る
- **生成のあいだ変わらないものを毎回計算しない。** MOSS のテキストの K/V を生成ごとに 1 回にし、グラフの state にホストが書く (`iron.GraphProgram.Named`)
- **同じ重みを使う呼び出しは行で積む。** MOSS の CFG の 2 分岐を 3072 行で 1 回に。結果はビット単位で同じ
- **既にある速い部品を使う。** 画像の DiT 用の `GELUEven`、`ImageMHA` (QK^T を bfp16、exp2 命令)、bfp16 に詰めた重み (flm.ProjectionGEMM)

## 残りの改善策

### 1. Whisper のデコーダーを 1 層 1 プログラムの常駐カーネルに (優先: 高、規模: 大)

**今**: 1 トークン約 12 ms、約 58 演算。1 層あたり: テキストへの注意 0.57 ms、自己注意 0.36、fc2 と次の LayerNorm 0.45、fc1 0.38、qkv 0.31、q 0.25、出力射影 0.21 × 2、GELU 0.18、LayerNorm 0.13 × 2、K/V の書き込み 0.12。最後の LayerNorm と logits (52224 × 1280、q8) で 1.9 ms。

**案**: LFM3 の `Lfm3Step` (`tools/amd/iron_lfm3_layer.py`、デコードを 11.2 → 17.2 トークン/秒にした) や、Qwen 系の `DenseStep` (`iron_dense_layer.py` + `kernels/dense_layer.cc`) と同じく、1 層の演算を 1 つのコアプログラムの段 (phase) にする。既存のものは RMSNorm・GQA・RoPE・SwiGLU 専用なので、Whisper 用に次を足す必要がある:
- LayerNorm (平均を引く、バイアス)
- q / v / 出力 / fc1 / fc2 のバイアス
- テキストへの注意 (1500 キー、20 頭 × 64。キーと値は窓ごとに固定の state)
- 正確な GELU、ゲートなしの MLP (5120)

**見込み**: 12 → 7 ms 前後 (約 140 トークン/秒)。LFM3 と同じ 1.5 倍の改善として見積もった値。

**試して効かなかったもの**:
- fc1 と GELU を `QGEMVGlu` (gelu) にまとめる案: up 側の重み (ほぼ 0) も読むので読み込みが倍になり、得にならない
- CPU (milcpu) に移す案: 1 トークン 14.7 ms。行列積自体は約 3.4 ms で、残りは注意の matmul が毎トークン encoder の K/V (約 61 MB) を `sgemm.Transposed.Pack` で詰め直す処理と、インタプリタの処理
  - CPU 案を続けるなら、入力の y で m = 1 の matmul を詰め直さずに計算する経路 (`constMatmul` の入力版) が先に要る

### 2. Supertonic の flow の演算を減らす (優先: 低、規模: 中)

**今**: flow の 1 ステップ 76 ms、8 ステップで 0.61 秒 (4.27 秒の英語を 0.68 秒、実時間の 6.3 倍)。1 ステップ約 300 演算で、うち ConvNeXt のブロックが 28 個 × 約 8 演算 (端のコピー、depthwise 畳み込み、LayerNorm、pwconv1、BiasGELU、pwconv2、足し算、マスク掛け)。

**案** (効果の大きい順):
- **足し算とマスク掛けを 1 つの演算に。** `ElementwiseMul.step(h + y, mask, h)` が 2 演算 → 1 演算 (28 ブロックと time / text / style のブロック)。`kernels/gelu_even.cc` と同じく `lut_kernel.cc` 系の自前カーネルで作れる。見込み 1 ステップ約 8 ms
- **LayerNorm を pwconv1 の GEMM の前段に。** アフィンは畳み込み済みで、残っているのは正規化だけ
- **8 ステップで変わらないものを外に出す。** テキストのブロックの k / v の linear と k の RoPE、スタイルのブロックの v の linear、`cs[...] = self.consts` のコピー。MOSS の `dit-textkv` と同じく、state にホストが書く。約 17 演算、5 % ほど

**効かなかったもの**:
- flow を CPU (milcpu) で: 155 ms で NPU より遅い (畳み込みが多い)
- MEDIUM の GEMM: 設定のし直しが支配的で速くならない (設計の記録にあり)
- GELU を GEMM の epilogue に: 精度が 25〜30 dB → 18〜21 dB に落ちる

### 3. Magenta を実時間より速く (優先: 中、規模: 中)

**今**: 12 秒の音楽を 12〜13 秒。CPU の言語モデルが 1 フレーム 36 ms (40 ms の枠に対して、復号器と並行で)、単独なら時間方向のデコーダー 12.5 ms + 深さ方向のデコーダー 1.2 ms × 12。NPU の復号器は 1 フレーム 26 ms 相当で、律速ではない。

**案**:
- **深さ方向のデコーダーの logits を、その符号帳の 1024 個だけ計算する。** 今は毎回 12294 個 (9.4M の重み) を計算している (`internal/music/lm.go` の `Depth.BuildCached` の `to_logits`)。重み 1 ステップの約 1/3。Apple と共有のプログラムなので、CPU 用 (AMD の機械の CPU の slot) だけ別の形にするか、符号帳の番号を入力にする
- **時間方向のデコーダーのインタプリタの処理を減らす。** 1 ステップ 12.5 ms のうち、行列積は帯域どおりなら約 6 ms。残りは小さな演算 (注意の matmul、concat、要素ごとの演算) のメインスレッドでの実行。試して効かなかった: 64 行のパネルのカーネル、goroutine の粒度、バッチの並列化 (どれも 12〜13 ms のまま)
- 復号器の窓を 112 フレームに: NPU の新しいフレームあたり −21 % だが、最初の音まで 3.8 秒かかる。NPU は律速ではないので後回し

### 4. LFM3 TTS を実時間に (優先: 中、規模: 中〜大)

**今**: 1 フレーム (80 ms) に、文のモデル 68 ms (NPU) + depthformer 3 回で 30 ms (CPU)。

**案**:
- **文のモデルの head を外す。** 読み上げでは logits を読まない (`tools/amd/iron_lfm3tts.py` の `head`)。65536 × 2048 の q8 (約 140 MB) を毎ステップ読んでいる。Go 側 (`iron.Model.StepRow`) が logits の形を前提にしているので、そこも直す
- **depthformer の `depth_linear` をフレームに 1 回に。** 3 回のパスで同じ h の射影 (2048 → 12288、25M の重み) をしている。CPU の 1 回 9 ms のうち 1〜2 ms
- **depthformer の符号帳の head を、そのパスで決める 4 本だけに。** 今は 12 本全部
- **文のモデルを LFM3 チャットと同じ常駐ステップ (`Lfm3Step`) に。** チャットの LFM3 は 58 ms/トークン。読み上げ用は MLP と head が q8 で、常駐ステップの q4nx の前提と合うかを確かめる

### 5. MOSS をさらに (優先: 低)

**今**: 1 ステップ 2.1 秒。1 ブロック (2 分岐) 約 63 ms のうち、注意が分岐ごと (自己注意 6.9 ms × 2、テキストへの注意 2.9 ms × 2)。
- 注意を 2 分岐まとめて 1 演算に (`ImageMHA` に分岐の次元を足す)
- 1 コマンドあたりのブロック数を増やす (今は 1 ブロック 1 コマンド。2 秒の制限には余裕がある)

## 道具と落とし穴

- **`--profile`** (`iron_whisper.py`、`iron_moss_sfx.py`): 演算ごとにコマンドを切った書き出し。`irongraph -runs 1` で 1 回だけ回す。2 回目の実行で NPU のコマンドがタイムアウトすることが 2 度あった (2026-12-06)。そのときはしばらく待つか、次の実行で TDR から戻る
- **一時的な差し替えの試験**: キャッシュの書き出し (`~/.cache/bonsaiai/entries/amd-xdna2/NAME`) のサブディレクトリを入れ替えて `bonsaiai-dev daemon -- SCRIPT` で動かすと、書き戻しをせずに試せる (entry.json があるため)
  - ロールの Revision を上げた build で動かすと、`~/.cache/bonsaiai/store.json` に、その一時的なパスを指す準備済みの記録が残る。終わったら消す
  - Revision を上げると準備をやり直すので、ディスクの空きの判定 (`BONSAIAI_CACHE_MIN_FREE`、既定 10 GB) に引っかかることがある
- **`--cpu`** の実行は、変換したパッケージを書き戻し先 (NAS) に上げる
- **精度の確かめ方**:
  - Whisper: LibriSpeech dummy の 73 クリップの WER
  - MOSS: `tools/ref/ref_moss_sfx.py run --dump 1` (`~/.cache/bonsaiai/dev/ref-venv`) の 1 回目の velocity と比べる
  - Magenta と MOSS の 2 分岐: 同じシードの WAV がビット単位で同じか
  - TTS: Whisper で書き起こす
