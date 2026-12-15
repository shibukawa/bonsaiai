# Qualcomm の Hexagon NPU (QNN、HTP)

[English](qualcomm.md)

Snapdragon の NPU で動かすために調べて分かったことの入口。仕様と制限、HTP の速い演算と遅い演算、数値の落とし穴、下ろし方の決まり、実行時の設定、電力、測り方の道具を 1 か所にまとめる。表と経緯の詳しいものは、それぞれの文書に置いたまま、ここからリンクする。

- ソフトウェアの層と配布のライセンス: [architecture.ja.md](architecture.ja.md) の Qualcomm
- 効いた変更ごとの速さと電力の表: [performance.ja.md](performance.ja.md) の「言語モデル: Qualcomm」
- 重みの形式と A16W8 の精度: [quantization.ja.md](quantization.ja.md) の「Qualcomm の Hexagon NPU」
- パッケージ (`qnn-ARCH`) の中身と鍵: [distribution.ja.md](distribution.ja.md)
- モデルごとの値と版 (`qualcomm:`): [../model-recipes.md](../model-recipes.md) の Qualcomm

## 1. 機械とソフトウェア

| | |
|---|---|
| 開発機 | Snapdragon X2 Plus (X2P42100、Hexagon V81、VTCM 8 MB、32 GB、省電力コアなし) |
| NPU ドライバ | qcnspmcdm 30.0.220.11010。HTP は Hexagon NPU Runtime Driver (HNRD) 2.41 |
| 窓口 | `QnnHtp.dll` 2.52 (QAIRT 2.52.0.261104)。Bao で `internal/qnn/qnnhtp` に訳して windows/arm64 にリンク (`noqnnbao` で外し `BONSAIAI_QNN_LIB` で指す) |
| 呼び方 | QNN の C API を purego で (`internal/qnn`)。cgo なし |
| ggml-hexagon | 多くのモデルは代わりに llama.cpp の Hexagon バックエンドで動く ([qualcomm-hexagon.ja.md](qualcomm-hexagon.ja.md))。GenieX v0.13.0 のライブラリをリリースの `bonsaiaid.exe` の後ろに zip で付け、初めて使うときに `%LOCALAPPDATA%onsaiai
ative` に取り出す。Visual C++ ランタイム (MSVCP140.dll。[再頒布パッケージ](https://aka.ms/vs/17/release/vc_redist.arm64.exe)) が要る。なければ、または `BONSAIAI_DEV=ggml=off` なら、それらのモデルはこれまでどおり QNN で動く |
| 試していない | Snapdragon X (V73)、Linux (HNRD は Windows だけ。Linux は QAIRT のランタイム一式と FastRPC と CDSP のファームウェアが要る) |

- `QnnHtp.dll` の横に `QnnHtpV*Stub.dll` がなければ、HNRD (ドライバの `HTP\HtpUsrDrv.dll`) に切り替わる。だから標準のドライバだけで動く。デバイスを出すのは、ドライバストアに `HtpUsrDrv.dll` があるときだけ
- **QNN に Go のコールバックを渡さない**: windows/arm64 の Go の `callbackasm1` は F8–F15 を保存しない (golang/go#82503)。ログのコールバックで QNN の浮動小数点の状態が壊れ、context の読み戻しが "invalid hash bucket count" で落ちた。ロガーはコールバックなし。非同期の実行の通知も Go のコールバックにしない
- 仕事はグラフ: QNN の演算 (`qti.aisw`) を足して `QnnGraph_finalize` で HNRD がコンパイルする。HNRD は独自の演算パッケージを拒むので、自前のカーネルは書けない。Intel と同じグラフ実行機で、プログラムは Core ML の MIL (`.mlpackage`) から下ろす (`internal/qnn/qnnlower`)

## 2. HNRD 2.41 で通るもの、通らないもの

| もの | 結果 |
|---|---|
| `FullyConnected` の重み: fp16、int8 の行ごとの scale (`AXIS_SCALE_OFFSET`)、int4 の行ごとの scale (`BW_AXIS_SCALE_OFFSET`) | 通る |
| ブロックごとの scale (`BLOCK`、`BW_FLOAT_BLOCK`)、LPBQ (`BLOCKWISE_EXPANSION`) | `NOT_SUPPORTED` (HTP の演算の文書には載っている) |
| 入力が 16 ビット整数で出力が fp16 の `FullyConnected` | finalize で `MEM_ALLOC`。出力にも範囲が要る |
| `MaskedSoftmax` | finalize で `MEM_ALLOC` |
| fp16 の `RmsNorm` | beta の入力が必ず要る (0 を渡す) |
| `FP16_CLAMP_OVERFLOW` の設定 | 受けない |
| `QnnGraph_executeAsync`、context の非同期の待ち行列の深さ | `NOT_SUPPORTED`、"Unsupported Qnn Context config option type: 3" |
| 演算ごとのプロファイル (詳細の段階) | `QNN_GRAPH_ERROR_SET_PROFILE`。グラフ全体の時間だけ取れる |
| 性能の投票: burst と RPC のポーリング | 効く。powersaver、balanced、high は何も変えない |
| `MatMul` の重みを [in, out] で | 一度だけ 129 GB/s を見たが再現せず、既定にしない |
| グラフの入力 (4 MiB 以上) を後ろの方で足す。Anima の残差 (1, 4096, 2048) をブロックの終わりで足す | finalize で `MEM_ALLOC`。入力の Reshape や Cast は畳まれて同じく落ちる。先に 1 を掛けると通る (`qnnlower` の `copyInputBytes`) |
| Anima の 1024² の VAE の段の context を 3 つ同時に (1 つ約 0.94 GB) | 読み戻しで "Failed to find available PD"、err 14001。2 つなら通る |
| context のテンソル (`QnnTensor_createContextTensor`: 1 つの context のグラフが共有する重み) | `NOT_SUPPORTED`。1 つの context の 2 つのグラフが同じ重みを読むと 2 重に持つ (重み 64 MB で binary 128 MB)。画像のモデルの大きさごとのグラフで重みを共有できない (`TestShareWeights`) |
| context の読み戻し | Anima の DiT の組 305 MB (int8) で約 1.1 秒、567 MB (fp16) で 1.5 秒。うち NPU 側 0.63 秒、ホスト側 0.45 秒 (`TestLoadProfile`)。4 つ同時で順に読む時間の 0.6〜0.85 |
| context の保存と読み戻し | 通る (context blob 3.3.3)。読むときに `QnnContext_validateBinary` で確かめ、通らなければコンパイルし直す |

- コンパイルしたばかりの context をそのまま走らせると、あとのグラフの重みが割り当てられないことがある ("Could not allocate persistent weights buffer"、そのあと `GRAPH_DOES_NOT_EXIST`)。コンパイルしたら binary から読み戻してから走らせる。それでもモデルをコンパイルする間は `Failed to map buffer` がログに出る (読み戻すと動く)

## 3. 数値の落とし穴

- HTP の `exp` は e^7 より上で 5 % ずれ、Qwen3-0.6B は 4 層で NaN になった。`blocks.SiLU` を x · `Sigmoid(x)` で下ろす
- MIL の RMSNorm (二乗の平均の列) は、ヘッドの norm の平均 (6e-6) が fp16 の正規数より下で 1 % ずれた。QNN の `RmsNorm` で下ろす
- 整数の経路 (16 ビットの活性化) は、範囲の大きい活性化に弱い。Qwen3-0.6B には 6388 があり KL 0.12 / 0.61 で落ちるので fp16 のまま。LFM3 の系統だけ int8 (model-recipes.yaml の `qualcomm.convert`)
- LFM3-1.7B は 4 ビットの重みを保たない。MLP を行ごとの int4 で KL 1.99、g128 でも 0.68、1 層でも 0.08。重みが既にガウスに近く、Hadamard 回転も効かない。出力層だけ int4 でも KL 0.015 → 0.035 で速くならない
- 1 層の誤差は fp16 で 2e-4、int8 と int4 で 3.5e-4 (符号ではなく HTP の演算の誤差)
- HTP の `LayerNorm` と `RmsNorm` は値 8500 までの行でも誤差が変わらない (float64 に対して 2e-4、`TestLayerNormRange`)。Neural Engine の fp16 の 2 乗と違い、行の最大の絶対値で先に割らなくてよい

- gpt-oss-20b の残差は 41540 に達する (プロンプトの最初のトークンで、層 6 の専門家の出力)。そのとき HTP の fp16 の演算が 2 つ壊れる。部品ごとに CPU のインタプリタと比べて見つけた (`TestPartsAgainstCPU`: `BONSAIAI_TEST_QNN_PARTS_OUTLIER`、`_QK`、`_CAUSAL`、中の値は `_EXTRA`):
  - ノルムの前の x / (max|x| + c): HTP は 128 行を逆数で割り、1/41536 は fp16 の正規数を下回って行が NaN になった (約 2 万から。1 トークンのプログラムの 1 行は保った)。x · rsqrt(d) · rsqrt(d) に下ろす
  - 注意の -1e4 でマスクしたスコアの exp: q と k が大きいと (広がり 4 と 20) Inf になり、l と o が NaN。exp(max(x, -64)) に下ろす (fp16 では同じ)
  - 前者は gpt-oss だけ (`qnnlower.RootDivide`)、後者は gpt-oss と Gemma 4 (`qnnlower.ExpFloor`、下)。プログラムの metadata、metadata のない注意と mass のプログラムは説明の先頭のモデル名で判定する。ほかのモデルのコンパイル済みのプログラムは変わらない。コンパイルキャッシュの鍵に入る (gpt-oss は `rootdivide`、`ExpFloor` だけのものは `expfloor`)
  - 直す前は、プロンプトを 1 回で読むと NaN がキャッシュに入り、答えは同じトークンの繰り返しだった。1 トークンずつのプログラムは正しかった (「The capital of Japan is」→「 Tokyo.」)
- HTP の `exp` は、入力がおよそ -1e4 以下で 0 でなく NaN か Inf を返す (2026-12-04: 同じスコアでマスクを -5000 にすると正しく、-9900、-10030、-12000 は NaN。単調でもない)。マスクの -1e4 から行の最大を引くとそこに入る。Gemma 4 は注意のスコアを縮めない (q と k を norm する) ので、合成の小さなモデルでも塊の 2 つ目のキーの位置で l と o が NaN になり、答えに広がった (`internal/llm/gemma4` の `TestQNNPaged`、プログラムの出力ごとの比較は `qnnlower` の `TestPartsAgainstCPU`、実行の入力を `BONSAIAI_TEST_QNN_PARTS_INPUTS` で与える)。exp(max(x, -64)) を Gemma 4 にも (`qnnlower.ExpFloor`)。直した後、合成のモデルは CPU と次のトークンが全部一致し、ロジットの相対誤差は最大 0.026

## 4. 速い演算、遅い演算

演算ごとの時間は HNRD が返さないので、グラフを N 個の演算で切った時間 (`qnnlower.CutOps`) と `internal/qnn` のテストで測った。burst か RPC のポーリングのあるとき。

| 演算、形 | 時間 | 分かったこと |
|---|---|---|
| fp16 の重みの読み (`FullyConnected`、1 行、8 × 4096²) | 87〜95 GB/s (一度だけ 122〜127) | 1 トークンの下限は重みの読み |
| int8 の重み、fp16 の活性化 | 最適化 3 でも fp16 の 1.2 倍 | 展開が律速。既定のコンパイルでは fp16 より遅い |
| **int8 の重み、16 ビットの活性化 (A16W8)** | 2048→7680→2048 の 8 層が 1.32 ms (fp16 2.62) | 半分のバイトを読みの下限の速さで: fp16 の 2 倍。既定のコンパイルでも速い |
| 128 行のゲートつき MLP を 16 ビット整数のまま (Sigmoid と積も) | 1 層 4.67 → 1.38 ms | 8 行では遅い (4.0 → 4.6 ms) ので 64 行以上だけ |
| `ReduceMax` (128 行 × 16 ヘッド × 8192 キー、キーにわたって) | 約 22 ms | 行の最大を取らせない。2 つの塊の統合に要る log-sum-exp が高い |
| `LogSoftmax` (4096 キー) | 27.8 ms | 同上 |
| `Softmax` とキー、値との 2 つの積 (128 行 × 8192 キー) | 4.8 ms | 1 つの塊の注意は Softmax 1 つで (`paged.Single`: 47.7 → 10.4 ms) |
| スコアへの要素ごとの演算 1 回 (同じ形) | 4〜5 ms | パスの数を減らす |
| スコアの reshape | 1 回のパス | kv ヘッドごとの形のまま通す (10.4 → 7 ms) |
| 128 × 7680 の fp16 の要素ごとの演算 | [128, 7680] 330 µs、[1, 128, 1, 7680] 70、[1, 16, 8, 7680] 30 | 形で 10 倍違うが、プログラム全体をその形にしても速くならなかった |
| 活性化どうしの積 (注意の、8 行 × 8192 キー) | 2 つで 1.4〜1.8 ms (読むのは 0.2) | 呼び出しごとに詰め直す |
| ずらしたタップの和 (切り出し 7、積 7、和 6) | → `DepthWiseConv2d` 1 つで 128 行のパート 9.54 → 9.10 ms | |
| 同じ入力の線形層の `Quantize` を 1 つに | 変わらない | コンパイラが既にまとめている |
| 呼び出しの終わりの通知 (ポーリングなし) | 約 1.5 ms 遅れる (attn512 がポーリングで 0.35 ms、なしで 2.26) | 1 歩の呼び出しの数を減らすか、ポーリングする |
| 入出力の写し | 8 MB で約 0.27 ms | 元々安い。共有メモリで 0.57 → 0.30 ms |
| 線形層の後の GELU、(1, 4096, 8192) | 3 次元のままで 366 ms。(1, 64, 64, 8192) にすると線形層に融合 (2 つで 23 ms) | 行の多い要素ごとの演算は 4 次元で (5 節) |
| fp16 の線形層 4096 × 2048 → 2048 (8 層) | `FullyConnected` 37 ms、`MatMul` 29 (毎秒 7.4〜9.5 TFLOP)。A16W8 31 ms | 行が多いと演算律速で、整数にしても得にならない |
| `LayerNorm`、(1, 4096, 2048) | 1.7 ms。行の最大の絶対値で先に割ると 5.4 | 3 節 |
| 自己注意 16 ヘッド × 4096 パッチ × 128 | 問い合わせ 512 ずつで 37 ms。256〜4096 で同じ | |

- 量子化の重みが得になるのは、コンパイラの最適化の段階 3 のときだけ (fp16 の活性化のとき)。整数の経路は段階 3 でさらに速くなる (LFM3-1.7B の短い答え 36.4 → 42.9〜44.1 トークン/秒)
- 1 つのプログラムが大きな塊の注意を 1 回で読むより、短い塊のプログラムを並べるほうが速い。いちばん短い塊は 512 (`GraphNPU.ShortestChunk`: 8192 だけで 11.1、512 から 15.3 トークン/秒。256 も同じ)

### 混合専門家: 選んだ専門家の重み (2026-12-03)

トークンの専門家はホストが選ぶ (llm.Routed) ので、HTP は実行時に知る重みを読むことになる。HNRD 2.41 の標準の HTP (自前の DSP コードなし) では、どの方法もグラフに持った重みの速さで読めなかった。LFM2-8B-A1B の形: 専門家は 2048 × 1792 の SwiGLU (int8 で 11 MB)、1 トークン 32 個から 4 個。1 行 (生成の 1 トークン)、最適化の段階 3、RPC ポーリング (`internal/qnn` の `TestDynamicExperts`、`TestSwitchedExperts`。下の結論が出たのでテストからは外した。d1fbf562 にある)。

| 1 層の 4 専門家 (int8 で 44 MB) | 1 行 | 16 行 | 備考 |
|---|---|---|---|
| グラフに持つ (int8 行ごとのスケール、fp16 の活性化) | 0.92 ms | 1.22 ms | 専門家ごとにグラフ、または選び方ごとのグラフになり、使えない |
| グラフに持つ、fp16 | 1.00 ms | 1.11 ms | |
| 共有メモリの入力、int8、16 ビットの活性化 | 2.45 ms | 2.68 ms | 呼ぶたびに並べ替えているらしい (16〜18 GB/s) |
| 共有メモリの入力、fp16 | 5.22 ms | 5.37 ms | |
| 入力の int8 を先に fp16 へ `Dequantize` | 10.9 ms | 12.2 ms | |
| 入力、int8、fp16 の活性化 | — | — | 16 行で finalize に 13 分 |
| 全専門家をグラフに持ち `Gather` で選ぶ (16 ビットの活性化) | 4.63 ms | 5.94 ms | 入力より遅い |
| 同じく fp16 の活性化 | 3.96 秒 | 63 秒 | HTP でない経路に落ちる |
| CPU、MXFP4 (`experts.Host`、NEON、8 コア以上) | 0.29〜0.40 ms | | 22 層で 1 トークン 6.3〜8.9 ms。128 行の 1 層は I8MM (SMMLA) で 10.5〜11.9 ms、なしで 21〜27 (`TestHostTimeLFM2` で計測。テストからは外した。e5a23aa6 にある) |

グラフに持った E 個から 1 個を選ぶ: 候補の出力を、専門家の番号 (入力) との `ElementWiseEqual` と `ElementWiseSelect` で選ぶ。

| グラフの設定 | E 8 | E 32 |
|---|---|---|
| 専門家 1 個だけ (下限) | 0.33 ms | 0.35 ms |
| 全専門家の和 (全部読む) | 1.76 ms | 6.14 ms |
| `ENABLE_PREDICATION` (19) | 0.82 ms | 2.01 ms |
| どちらもなし、または `ENABLE_SWITCHED_OPS` (23) だけ | finalize で `MEM_ALLOC` | |

プロンプトの行 (2026-12-03、`TestDynamicExperts` の QV_HIK、QV_ROWS、d1fbf562): 全専門家をグラフに静的に持つ、int8。

| プロンプトの 1 回の 1 層の専門家 | HTP | CPU (MXFP4、I8MM) |
|---|---|---|
| 32 個すべてを 128 行すべてに、重みを掛けて (密: 1 行が使うのは 4 個) | 17.2 ms (fp16 の活性化)、24.7 ms (16 ビット) | 10.5〜11.9 ms |
| 32 個すべてを 256 行に | 36.9 ms、29.9 ms | |
| 専門家 1 つを 16 / 32 / 64 / 128 行に (fp16 の活性化) | 0.46 / 0.73 / 0.54 / 2.70 ms | |
| 同じく 16 ビットの活性化 | 0.33 / 0.60 / 0.59 / 1.36 ms | |

- 密な形は CPU に負ける: 計算の 7/8 が行の選ばなかった専門家のぶん
- 専門家ごとのグラフに、その専門家を選んだ行を集めて流す形: 128 行 (1 専門家 16 行) では 1 層 11〜15 ms で CPU と同じ。512 行 (64 行ずつ、4 チャンクの波) なら約 18 ms で CPU の 44 ms より速い。ただし専門家を NPU に int8 でもう一組持つ (LFM2-8B-A1B で 7.75 GB、704 グラフ)。CPU の MXFP4 と別に: 採らない

- predication は選ばれなかった専門家の重みを読まずに済ませるが、飛ばした候補 1 つに約 53 µs かかる。LFM2-8B-A1B の 32 個から 4 個では 1 層約 8 ms
- `ENABLE_SWITCHED_OPS` (QAIRT 2.52、HTP API 5.52。「定数入力 (専門家ごとの重みなど) だけが違う候補の op から 1 つを実行時に選んで走らせる」、混合専門家向け) は predication と一緒なら通るが何も変わらない (E 8 で 0.89 ms)。探すグラフの形は文書にない
- `If` は QNN の CPU バックエンドだけ、`QMoE` (op set 2.15) はどのバックエンドにもない
- 公開されている Hexagon の速い混合専門家 (EStream arXiv 2609.06551、llama.cpp の Hexagon バックエンドの gpt-oss-20b 18.4 トークン/秒、MixMoMo、BigMoMo) は、どれも自前の DSP コード (FastRPC の skel。専門家の番地を DSP で計算し、タイルを DMA で VTCM へ) で動く。HNRD はそれを受け付けず、Windows では test signing が要る。EStream 自身の比較対象「専門家ごとの QNN グラフを実行時に切り替える」は EStream の 6〜21 倍遅い
- このため専門家は CPU で MXFP4 (`llm.ConvertRoutedGraph`、`experts.WriteMXFP4File`)、部品 (畳み込み、注意、ルーター) は HTP で動かす

### gpt-oss-20b の残りの時間、測ったもの (2026-12-04)

1 チャンクの注意のプログラム、HTP の 1 回 (`TestPartsAgainstCPU` の `_TIME`、因果マスク): 短いチャンクのモデルの grouped 形 (sink のための m と l つき) と `paged.Single`:

| チャンク | 1 行、grouped | 1 行、Single | 128 行、grouped | 128 行、Single |
|---|---|---|---|---|
| 512 | 0.23 ms | 0.23 ms | 9.5 ms | 0.69 ms |
| 1024 | 0.39 ms | 0.36 ms | 19.9 ms | 1.17 ms |
| 2048 | 0.67 ms | 0.44 ms | 50.6 ms | 4.3 ms |
| 4096 | 1.10 ms | 0.83 ms | 103.6 ms | 8.6 ms |
| 8192 | 2.61 ms (モデルのプログラム) | 1.50 ms | 112.6 ms | 22.8 ms |

- プロンプトの注意は grouped 形で Single の 10〜14 倍 (ReduceMax のため)。5534 トークンでは 128 トークンの 1 回 2.2 秒のうち 12 層で約 1.35 秒。ヘッドの sink を中に取る Single (スコアの横に 1 列足してから 1 回の Softmax) なら Single の時間で済む。生成は 2048 キー以上で 1 層 0.1〜0.3 ms
- gpt-oss-20b のホストの専門家だけ (`TestHostRowsTime`、固定、ランダムな選択): 128 行で 1 層 1 行 0.166 ms、512 行 0.179〜0.202、1024 行 0.179〜0.182。重みの読みでなく計算で決まるので、数回分の行をまとめても (波。gpt-oss は窓の層のリングがプログラムの入力なので `decode` の `waves` が無効) 速くならない。チェーンの中 (間に NPU の呼び出し) ではテストのプロセスで 0.24 ms、エンジンで 0.33
- エンジンの優先度: 測ったシェルが BelowNormal で、bonsaiaid とエンジンが引き継いでいた。Normal と BelowNormal を交互に: 1363 トークン 13.0〜13.2 秒 対 13.4〜14.4、生成 18.0〜18.2 対 13.1〜17.7 トークン/秒
- プロンプトの専門家は層ごとに配列を確保する (`runExpertsCPU`、128 行で 1 層約 18 MB)。0.166 ms にもこれは入っている
- SME (`IsProcessorFeaturePresent` の 70。ID_AA64PFR1_EL1 の SME 欄 1、SME2 ではない) は Go から動く (命令は WORD で): ストリーミングのベクトルは 64 バイト。SMOPA (int8 → int32) 3.3〜3.6 TMAC/s、演算器はコアで 1 つ (2 や 6 スレッドでも増えない)。FMOPA (fp16 → fp32) 0.74 TFMA/s。NEON の専門家は 6 コアで約 0.6 TMAC/s。MXFP4 の 32 個ごとのスケール (重みと int8 の活性化の両方) は SMOPA の k の和に合わない。fp16 の FMOPA を NEON のコアと並べれば最大 2 倍程度

- Single の中に sink (`paged.BuildSingleSink`、2026-12-04): sink を 1 つのキーにする (クエリ `[q·scale | sink | 0...]`、キー `[k | 0...]` と最後に `[0... | 1 | 0...]`、その値は 0)。スコアは積から c+1 の幅で出る。128 行: 512 / 2048 / 8192 キーで 1.44 / 3.91 / 22.4 ms、Single と同じ (grouped 形は 9.5 / 50.6 / 112.6)。採らなかったもの: sink をスコアに列として concat して後で slice する形 (2048 キー 16〜18 ms、8192 キー 138〜148: concat が HTP のマスク・Softmax・積の融合を切る。1 列でなく 32 列でも同じ)。1 回 1 行では毎回キーを写す分が勝つ (2048 キー 1.29 ms 対 grouped 形 0.67) ので、1 トークンのプログラムは grouped 形のまま。ファイルは `*.attnN-sinksingle3.mlpackage` (プロンプトのプログラム) と `*.attnN-sinks.mlpackage` (1 トークンの)、`*.sinks.json` に並べる
- これを使った gpt-oss-20b、デーモンは Normal の優先度: 1363 トークン 8.7〜9.4 秒 (前は 12.9〜13.2)、5534 トークン 59.0 秒 (98.9)。`qnn.shared=0` では 51.6 秒
- クライアントが何回か替わるとエンジンが落ちていた: クライアントのセッションが終わるたびにモデルを手放し、次のクライアントが読み直していたが、同じエンジンのプロセスでは gpt-oss-20b の 2 回目の読み込みが fp16 の重みを写せなかった ("Failed to map buffer"、"Could not allocate persistent weights buffer"、エンジンが 0xc00000aa で終わる)。短い会話を 5 回続けると 2 回目で落ちた。原因でなかったもの: 共有メモリ (`qnn.shared=0` でも長いプロンプト 2 回の後に落ちる。登録の上限も効かない)、専門家の固定 (`BONSAIAI_DEV=moe.wire=0`: 1 回目の "Failed to map" は 44 → 1 件、2 回目は同じ)、解放と次の読み込みの重なり。今 (2026-12-04):
  - bonsaiaid は最後のクライアントが手放したモデルを `ai.Linger` (5 分、`BONSAIAI_DEV=ai.linger=秒`) 持ち続け、次のクライアントはそのまま使う: 5 回の会話で読み込みは 1 回、残りは 0.1 秒で準備完了。ほかのモデルの読み込みやキャッシュを消すコマンドの前には手放す (`ai.EvictLingering`)
  - 文脈を閉じればすべて戻る: 残って見えた private 2.2 GB は、コンパイル済みの文脈を Go のヒープに読んだ分だった。今はファイルを写す (Windows の `internal/mapped`): 78 本の読み込みで private 0.27 GiB (前は 2.25)
  - 部品を int8 と 16 ビットの活性化に (重みが半分。較正は注意で分けて CPU で、`calib.MeasureRouted`): 1 回目の読み込みの "Failed to map" は約 244 → 34 件、読み込み 15 秒
  - HTP のプロセス領域 (PD) は約 2.8 GB ("Current PD has ~2811 MB in use" と登録の失敗のときに出る)。gpt-oss-20b は読み込みでほぼ埋める: プロンプトのプログラムと 1 トークンのプログラムがそれぞれ重みを持つ (37 部品で 1.14 GB ずつ、うち頭が 553 MB)。長いプロンプトのキャッシュの塊は登録できず (`QnnMem_register` 0x1f43) 写して渡す: それでも 5534 トークンは 55 秒
  - 文脈をすべて閉じても領域は全部は戻らない。同じエンジンでの 2 回目の読み込み (ほかのクライアントの設定: `--prompt-cache off` は読み込みの設定。ほかの共有のモデル) のあと、長いプロンプトが `QnnGraph_execute` 1003 で落ちた。今は最後のデバイスとグラフが閉じたら backend (とその領域) を解放し、次の読み込みで作り直す (`BONSAIAI_DEV=qnn.renew=off` で持ち続ける)。同じ流れ (短い会話、読み直し、1363 トークン、5534 を 2 回、読み直して短い会話 2 回): 作り直すと全部通り、作り直さないと 5534 トークンが落ちる
  - ほかのグラフへの登録に失敗した (nil として写す) バッファを閉じると panic していた (長いプロンプトでセッションの塊を長くするとき): エンジンが終わる ("the session has ended")。直した。閉じたバッファはグラフの一覧からも外す。`BONSAIAI_DEV=qnn.live` で共有メモリの登録数とバイト数を出す: ここでは最大 736 件 122 MiB で、共有メモリそのものではない
  - HTP のプロセス領域は 1 つではない: 文脈は空きのある最初の領域に入り、埋まると次の領域 (pdId 2 など) に入る ("Failed to map" は前の領域で断られた跡で、読み込みは通る)。共有メモリの登録は、その文脈の領域に写す。`TestQNNLoadMany` (`_SMALLER`、`_RUN`、`_SHARED`、`_SKIP`): gpt-oss-20b の 87 本を読んで 1 回ずつ走らせたあと、最後の注意のプログラム (別の領域) にはさらに 2120 MiB 登録できる。一方、最初の領域 (約 2.8 GB) の文脈には 1 つも登録できない。エンジンでは 1 トークンのチェーンの注意が最初の領域にあり、プロンプトのチェーンの部品がそこを埋めていた
  - 試したこと: (1) 注意のプログラムを全部品のあとに読む (別の領域へ): 登録の失敗は 0 になったが、1 トークンが部品と注意で領域をまたぎ、20 → 5 トークン/秒 (またぐ 1 回 約 3 ms)。採らない。(2) プロンプトのチェーンの最後の部品 (頭 553 MB) を持たず、1 トークンのチェーンの最後の部品を `last` の行に走らせる (`chain` の `borrowedHead`、HTP だけ、`BONSAIAI_DEV=chain.borrowhead=off`): 貪欲の出力は 3 つとも同じ。これだけでは最初の領域は埋まったまま (先にプロンプトの部品がもっと入るだけ)。プロンプトの部品の読み込みは 1 つ減る。(3) 1 トークンのチェーンを読んだらすぐ、その注意のプログラムに 512 MiB の共有メモリを登録して持ち (`chain.Reserve`、`BONSAIAI_DEV=qnn.reserve=MB`)、プロンプトのチェーンを読んだら放す: 最初の領域に KV の塊の場所が残る
  - (2) と (3) で: 登録の失敗 190 → 0、読み込みの "Failed to map" 20〜36 → 0。1363 トークンのあと 120 トークン 21.1 → 23.5 トークン/秒、5534 トークンのあと 13.6 → 15.2 (`qnn.reserve=0` との比較、同じバイナリ)。プロンプトは 1363 トークン 8.0 秒、5534 トークン 51.0 秒。貪欲の出力は (2) だけのときと同じ。読み込みは 22〜25 秒 (前は 15〜18)
  - まれにクライアントの接続がエンジンの側から切れる ("forcibly closed by the remote host"、"the session has ended"、エンジンは生きている)。予約の前の計測でも 1 度出ている。短い会話 12 回ずつ 4 組 (予約あり 2 組、なし 2 組) では 0 件。原因は分かっていない

## 5. 下ろし方の決まり (`internal/qnn/qnnlower`)

| 決まり | どこ | なぜ |
|---|---|---|
| 範囲のある int8 の線形層は `Quantize` → `FullyConnected` (uint16 × int8) → `Dequantize` | `RangesFile` (`qnn-ranges.json`) | 整数の経路が fp16 の 2 倍 |
| 範囲は変換のときに CPU で測る (3 つの文 × 256 トークン、最大の 2 倍、m·2^e に切り上げ) | `internal/llm/calib`、`chat.calibrateQNN`、`qualcomm.calibration` | どの機械でも同じ値。HTP で測らない |
| 64 行以上の呼び出しのゲートつき MLP は 16 ビット整数のまま | `findGatedMLP` (`GatedMLP`) | 128 行で 3.4 倍 |
| ずらしたタップの和は `DepthWiseConv2d` | `findConvTaps` (`ConvTaps`) | 20 の演算を 1 つに |
| 列の全部を持つ 1 つの塊の注意は Softmax 1 つ (m 0、l 1)、スコアは kv ヘッドごと | `paged.Single`、`GraphNPU.SmallerForm` | `ReduceMax` を避ける |
| 複数の塊にまたがる歩はモデルのプログラム (grouped) | `decode` の `Program.Attn` | Single は 1 つの塊だけのもの |
| SiLU は x · Sigmoid、RMSNorm は `RmsNorm` | `blocks.SiLU`、qnnlower | 3 節の精度 |
| (1, R, C) で R が 256 以上の要素ごとの演算、最後の軸の norm、reduce、softmax は (1, a, b, C) (a × b = R) で回す | `rowsForm` (`RowsForm`) | 4 節: Anima の DiT の 1 ブロック 527 → 215 ms (投票なし)。言語モデルの行 (8、128) のプログラムは変わらない (`TestImageRulesLeaveOthers`) |
| 行の最大の絶対値で割った x の norm (`milpart.AbsScaled`) は x の norm で | `findAbsScaled` (`NormUnscaled`) | 3 節: norm 1 つで 4 パス少ない (DiT の 1 ブロック 158 → 156 ms) |
| add か sub が読む 4 MiB 以上の入力は、行の形で先に 1 を掛ける | `copyInputBytes`、`copyInput` | 2 節の `MEM_ALLOC`。(1, 4096, 2048) のままの掛け算が、DiT の 1 ブロックの norm と変調と残差の 52 ms のほとんどだった (行の形で 5 ms) |
| R が 256 以上の (1, R, K) の fp16 か int8 の重みの線形層は、(1, a, b, K) の 1 × 1 `Conv2d` で | `convLinear` (`LinearConv`) | 4096 × 2048 → 8192: 16 ms、`FullyConnected` 26、`MatMul` 39。int8 の重みでも fp16 と 6 % 以内 (`TestLinearForms`) |
| MIL の conv と upsample_nearest_neighbor は NHWC の `Conv2d` と `ResizeNearestNeighbor` で、前後に転置。`layer_norm` は `LayerNorm`、gelu は `Gelu` | `image.go` | 画像のモデルのプログラム |

- lowering を変えたら `qnnlower.FormatVersion` を上げる (コンパイルのキャッシュとパッケージの鍵に入る)。パッケージの中身が変わったら `models.NAME.qualcomm.version` も (`TestQualcommVersions` が見る)

## 6. 実行時の設定

| 設定 | 既定 | 変える | 分かったこと |
|---|---|---|---|
| 性能の投票 | RPC を最長 4 ms ポーリング、クロックはドライバ任せ (`qnn.PerfPoll`、`PollMicros`)。`PowerPerformance` は burst | `BONSAIAI_DEV=qnn.perf=burst\|poll\|burst-nopoll`、`qnn.poll=US` | burst の効き目の大半はポーリング (クロックだけでは 21.3 → 23.4)。ポーリングは CPU のコアを 1 つ回す (3〜4 W) が、1 トークンのエネルギーはばらつきの中。バックエンドは開いているデバイスの投票の一番強いものを掛け、閉じたら掛け直す (`votes`): Anima はデバイスを `PowerPerformance` (burst) で開き (DiT の 1 ブロック 159 → 133 ms)、横のチャットは Anima が閉じればポーリングに戻る |
| コンパイラの最適化の段階 | 3 (`qnnbackend.OptLevel`、`DefaultOpt`)。端末のコンパイルと `Prebuild` で同じ | `BONSAIAI_DEV=qnn.opt=N` (0 はドライバ任せ) | 初回のコンパイルが長い (2 つのプログラムで 1 分 37 秒) |
| 共有メモリ | 入出力を HTP と共有 (`qnn.Shared`: ドライバの `libcdsprpc.dll` の `rpcmem_alloc` (heap 25、flags 1) と `rpcmem_to_fd` を `QnnMem_register` で ION として)。使うグラフのコンテキストすべてに登録 (`Shared.Register`) | `BONSAIAI_DEV=qnn.shared=0` で写す | 写しは元々安い。注意の塊を生成用とプロンプト用の両方が写さずに読む: 128 行の注意 60 → 52 ms |
| コンパイルのキャッシュ | context binary (`.qnn`、`.qnn.json`。ドライバが受けたものには `.qnn.valid` を、コンパイルしたときか最初に確かめたときに書き、`QnnContext_validateBinary` は 1 度だけ: 画像のモデルの VAE の段の読み込みで毎回約 1 秒かかっていた)。鍵は `bonsaiai-qnn-v1`、`FormatVersion`、プログラムの digest (`qnn-ranges.json` を含む)、窓口の build id、HNRD、HTP のアーキテクチャ、最適化の段階 | | LFM3-1.7B の起動 1 分 06 秒 → 12 秒 |

- 2 つのプログラム (生成とプロンプト) は重みを二重に持つ (LFM3-1.7B で 3.4 GB ずつ)。まだ共有していない
- 短い会話を 1 本のプログラム (cache を中に持つ 1 パート) にすると投票なしでは速い (21.3 → 31.9) が、ポーリングありでは分けたプログラムのほうが速い (37.4)。採らず、切り替えのコードも消した

## 7. 電力

- 測るのは Windows の Energy Meter のカウンタ (`\Energy Meter(*)`: NPU、MEMORY、SOC、CPU_CLUSTER_1、SYSTEM のレール。Energy はピコワット時、Time はミリ秒)。400 トークン答えた分から 1 トークン答えた分を引き、読み込みとプロンプトを除く
- SYSTEM のレールは機械全体で待機を含み、実行ごとに 10〜20 % 動く。NPU のレールは安定
- LFM3-1.7B (今の既定、ポーリング): NPU で 1 トークン 54.5 mJ (短い答え)、46.4 mJ (5.5K トークンの後)。設定ごとの表は [performance.ja.md](performance.ja.md)

## 8. 測り方の道具

| 道具 | 何を |
|---|---|
| `BONSAIAI_DEV=timing` | 1 歩のパート、注意の呼び出し、呼び出しの間のホストの時間 (バックエンド共通) |
| `BONSAIAI_PROFILE=1` | decode の 1 歩の内訳 (Mac と同じ物差し) |
| `qnnlower.CutOps`、`TestCutTimes` | プログラムを N 個の演算で切った時間 (演算ごとのプロファイルの代わり) |
| `internal/qnn` のテスト (`BONSAIAI_TEST_NPU=1`) | `TestWeightBandwidth`、`TestQuantBandwidth`、`TestQuantVariants` (`QV_ROWS`、`QV_OPT`、`QV_PERF`、`QV_ONLY`)、`TestA16Weights`、`TestMLPPaths`、`TestAttentionParts`、`TestElementwiseShapes`、`TestShared`、`TestMatMulHNRD`、`TestLinearForms` (`QV_FORMS`: 行の多い線形層の fp16、int8、A8W8)、`TestBroadcastMul`、`TestShareWeights`、`TestLoadProfile` (`BONSAIAI_TEST_QNN_BIN`) |
| `internal/qnn/qnnlower` のテスト | `TestA16KL`、`TestQuantKL` (HTP の fp16 に対する KL)、`TestChainKL` (bonsaiai-chat が作ったプログラムで HTP の CPU のインタプリタに対する KL。`BONSAIAI_TEST_QNN_MANIFEST`: 1 つのグラフに入らないモデル)、`TestPartsAgainstCPU` (部品の出力ごと。`_EXTRA` で中の値、`_INPUTS` で実行の入力)、`TestGatedMLPSame`、`TestAttentionSpeed`、`TestOpList` |
| `internal/qnn/qnnlower` の画像のモデルのテスト | `TestImageOps`、`TestProgramParts` (`BONSAIAI_TEST_QNN_PARTS`: 任意のプログラムを HTP で回し CPU のインタプリタと比べ、時間も)、`TestGeluSpeed`、`TestImageAttention`、`TestImageHeads`、`TestLayerNormRange`、`TestLoadBinaryTime`、`TestImageRulesLeaveOthers` |

## 9. 今の数字 (LFM3-1.7B、2026-12-02)

| | Snapdragon X2 Plus | M1 (Core AI) |
|---|---|---|
| 短い答え | 46.1〜46.7 トークン/秒 | 36.7 |
| 5.5K トークンの後 | 51.5 トークン/秒 | 41.6 |
| 5508 トークンのプロンプト | 5.0〜5.2 秒 | 4.2 秒 |
| fp16 に対する KL | 0.015 | |

int8 の重みと 16 ビットの活性化、`paged.Single`、最適化 3、ポーリング。

LFM2-8B-A1B (混合専門家、専門家は CPU: [moe.md](moe.ja.md)): 短い答え 42.7〜48.1 トークン/秒、5753 トークンのプロンプトを 17.5〜17.9 秒で読んだ後 32.7〜35.3、部品は int8 と 16 ビットの活性化 (2026-12-03)。

Gemma 4 E2B と PLaMo 3 Translate 0.8B (2026-12-04。パッケージはまだなく、初回に変換、較正、コンパイルをする)。ほかの NPU の記録 (M1: Core AI、Ryzen AI: IRON の q4) と並べる:

| | Snapdragon X2 Plus | M1 | Ryzen AI |
|---|---|---|---|
| Gemma 4 E2B、答え | **31.0 トークン/秒** (fp16 で下書きあり 10.5、なし 13.8、int8 で下書きあり 20.7) | 24.0〜24.5 | 9.3〜9.7 |
| Gemma 4 E2B、3.5〜5.9K トークンのプロンプトの後 | 26.3〜29.9 トークン/秒 | | |
| Gemma 4 E2B、プロンプト | 4054 トークンを 3.2 秒 (先読みの前は 5923 を 6.9 秒) | 4249 を 2.4〜2.7 秒 | 4K を 7.8 秒 |
| PLaMo 3 Translate 0.8B | **57〜66 トークン/秒** (fp16 で下書きあり 25〜32、なし 41.6) | 38〜44 | 約 22 |
| PLaMo 3 Translate 2B | **24.4 トークン/秒** (fp16 は下) | 19.0 | |
| PLaMo 3 Translate 8B | **5.9 トークン/秒**、279 トークンのプロンプトに 6.2 秒 (1 回 8 トークンのプログラム 1 つ。1 トークンなら 7.6〜8.1 トークン/秒と 35 秒) | M3 10〜11、M2 9〜10 | |

どちらも int8 の重みと 16 ビットの活性化 (整数の経路、model-recipes.yaml の `qualcomm.convert`) で、下書きなし (`draft: 1`。コマンドと定義が言わないとき `ai/text/engine` が読む):

- int8: Gemma 4 E2B の部品は 1 トークン 55 → 25 ms、出力層 (fp16 で 805 MB) は 12.5 → 4.4 ms。fp16 のプログラムに対する KL (`TestChainKL` に `BONSAIAI_TEST_QNN_REF_MANIFEST`、README の 64 トークン): Gemma 4 E2B 0.049 (中央値 0.018、p95 0.21、top-1 89 %。Apple の lut6 は CPU の確かめで 0.25、AMD の q4 は 0.15)、PLaMo 3 Translate 0.8B 0.0175 (top-1 94 %)、GPL-3 で 0.0098 (98 %)。較正は Gemma 4 E2B の線形層 277 個で CPU 12 分
- PLaMo 3 Translate 2B と 8B (2026-12-05)。0.8B と同じく int8 で下書きなし。2B: fp16 のプログラムに対する KL は README で 0.0108 (top-1 96 %)、GPL-3 で 0.0071 (99 %)。fp16 ではプログラムのコンパイルに 30 分かかり、最初の呼び出しでエンジンが終わった (`0xc00000aa`)。int8 ならそれはない。8B: 線形層 225 個の較正に CPU で 1 時間 7 分。プログラムは 1 つ (models.yaml の `prefill: off` のとおり、どの NPU でも): 128 トークンのプロンプトのプログラムは整数の経路でコンパイルできない (4096 × 4096 の線形層は 1 回 16 行から TCM が 9 MiB 要り、VTCM は 8。"q::Reshape not sufficiently tiled to fit in TCM"。出力で分けても同じ。1 回 12 行以下ならコンパイルできる)。fp16 の活性化ならコンパイルできる (最初の部品で 128 トークン 225 ms) が、1 トークンのプログラムの横に読み込めない (`QnnContext_createFromBinary` の MEM_ALLOC: HTP はプログラムごとに 8 GB の重みを持つ)。そこで 1 つのプログラムがプロンプトを 1 回 8 トークンずつ読む (`draft: 8`。下書きはほとんど当たらない: 559 中 14): 279 トークンのプロンプトが 35.0 → 6.2 秒、答えは 7.6 → 5.9 トークン/秒、翻訳全体 (279 トークンを入れて 276 出す) は 71 → 53 秒。1 回 12 トークンはコンパイルできたが答えが乱れた: 4 つの kv ヘッドの 12 行で、HTP がキーのヘッドの norm、半分の入れ替え、RoPE をまとめたところを誤った (1 行が NaN。その値を出力にすると正しい: `TestPartsAgainstCPU` の `_EXTRA`)。16 からは整数の経路でコンパイルできない。fp16 に対する KL は測っていない (16 GB の fp16 のプログラムが要る)。行ごとの int8 は、Mac が動かす 4 ビットの表より細かい
- 下書きなし: 下書きを使うモデルは、ステップにも 1 回 8 トークンのプログラムしか持たず、HTP ではそれが 1 トークンのものより重い (Gemma 4 E2B: fp16 で 81 対 61 ms、int8 で 50 対 29 ms。LFM3 の整数の経路では 8 行も 1 行も同じ)。プロンプトから引く下書きは、Gemma 4 E2B の物語で 1157 中 64、PLaMo の翻訳で 14 中 0 しか当たらなかった。AMD の、元が取れる下書きだけ確かめる方針 (`draftPolicy`) はここでは効かない: 1 トークンのプログラムがないので、下書きを確かめないステップも 8 トークンのプログラムで走る。PLaMo 3 Translate の 2B と 8B も `draft: 1`。形式はここで動かすまで既定のまま
- プロンプトの行を NPU の先に (`chat.Engine.lookAhead`): Gemma 4 の行 (int8 の層ごとの表と bf16 の埋め込み) をプロンプトの呼び出しの間に引いていて、2.07 秒のうち 0.59 秒 NPU を待たせていた (bonsaiaid のエンジンの CPU プロファイル、`BONSAIAI_DEV=engine.pprof=FILE`)。NPU が塊を読む間に、別の goroutine が次のトークンの行を引く: 残り 0.05 秒
- Gemma 4 は `qnnlower.ExpFloor` (3 節) が要った。それまでは注意が NaN を出した。同じ fp16 のプログラムで HTP の CPU のインタプリタに対する KL: Gemma 4 E2B 0.0003 (top-1 46/48)、PLaMo 3 Translate 0.8B 0.0001 (64/64)。1 つのグラフ (`TestModel`) では Gemma 4 E2B の 35 層が finalize できない (`MEM_ALLOC`)。2 GiB の部品ならできる。先頭の層だけの 1 つのグラフでは、ロジットが CPU と 7〜80 % ずれた (次のトークンは同じ)。bonsaiai-chat が動かす部品 (上) ではずれないので、追っていない
- 用意の記録はレシピの指紋を持ち、別のレシピで作った記録は用意し直す (`chat.CurrentRecipe`、[model-recipes.md](../model-recipes.md))。それまでは、Gemma 4 E2B を fp16 で用意した機械が、レシピを int8 にしても fp16 を使い続けた。PLaMo の短い答えは遅く見える (37 トークンで 31 トークン/秒): 1 回の要求の固定の時間。答えたあとの終了でエンジンが毎回落ち (`0xc0000005`、ドライバーの `HtpUsrDrv.dll` の中。LFM3-1.7B でも同じ)、プロセスが残っていた: 最後のクライアントの後も持ち続けるモデル (`ai.Linger`) がグラフと共有メモリを開いたまま、プロセスが終わっていた。bonsaiaid のエンジンが終わるときにそれも閉じる (`ai.EvictLingering`) ようにして、きれいに終わる

bonsaiai-chat が動かすほかのモデル (2026-12-05、Snapdragon X2 Plus、レシピのとおり: LFM3 の系統と d1 は int8 で整数の経路、PLaMo-Embedding は fp16。画像と音声のエンコーダーは fp16 で NPU):

| | 試したこと | 結果 |
|---|---|---|
| LFM3-1.7B | チャット | 正しい、42.0 トークン/秒 |
| Gemma 4 E2B | チャット | 正しい (17 × 23)、31.5 トークン/秒。画像と音声は断られる: その塔は AMD の NPU (IRON) にしか変換していない。MIL にはないので、ここでも Mac でも使えない |
| LFM3-VL-2B | 画像 (`dog.png`) | 正しい (縁側の柴犬)、30.1 トークン/秒。エンコーダーは NPU |
| LFM3-Audio-2B | 話し声 (Windows の音声合成、5 秒) | 文字起こしは正しいが「room twelve」が「room 11」(モデルの PyTorch の参照実装も同じに聞く: 下)、49.4 トークン/秒 |
| LFM3-Omni-2B | 画像、話し声 | 正しい。文字起こしは同じく「Room 11」(下) |
| PLaMo 3 Translate 0.8B / 2B / 8B | 日→英、英→日 | 正しい、58.1 / 18.8 / 5.6 トークン/秒 (11〜12 トークンの答え) |
| PLaMo-Embedding-1B | `search` | どの問い合わせも正しい文書が一番 (cosine 0.87 / 0.78 / 0.75、ほかは 0.56 まで)、1 文 0.1 秒 |
| d1-2B、d1-Omni-2B | `systemone` | 正しい (positive 0.996、negative 0.947) |
| LFM3-1.7B | `agent` (go.mod を読む) | 正しい、50.1 トークン/秒 |

エンコーダーの誤差 (2026-12-05): 話し声の本物の特徴 (783 フレームでマスクを 1 に。`TestPartsAgainstCPU` は mask という名前の入力を 0 にするので、全フレームを隠していた) で、LFM3-Audio のエンコーダーは fp32 の CPU のインタプリタから 3.96 % ずれた。値を全部 fp16 に丸めた CPU なら 0.73 %。fp16 を超えてずれたのは、ダウンサンプラーの SiLU (0.11 → 0.56 %、fp16 は 0.06 %) とアダプターの正確な GELU (0.6 → 2.65 %): HTP の `Sigmoid` (ドライバーが "High precision sigmoid is not supported by the user driver" と出す) と `Gelu` は、行の多い線形層 (画像の決まりで行の形に並べる) の後で精度を落とす (`TestPreciseActivations`。単独なら 0.04 %)。エンコーダー (`qnnlower.PreciseActivations`: `lfm3-audio-encoder`、`lfm3-vision`) では sigmoid を 0.5 + 0.5 tanh(x / 2)、正確な GELU を tanh の形に: LFM3-Audio のエンコーダーは 3.96 → 0.82 %、LFM3-VL のは 6.3 → 0.82 % (ランダムな入力)、fp16 そのものの水準。コンパイルキャッシュの鍵に `preciseact` を足す。言語モデルは HTP の Sigmoid のまま (SiLU は毎ステップにあり、パッケージもそのまま)。文字起こしは「room twelve」を今も「room 11」と書く。言語モデルを fp16 にしても同じで、ゆっくりの話し声 (「room twelve ... room number twelve ... twelve chairs」) でも毎回「11」、「no chairs」になった: もう HTP のせいではない。モデルの参照実装 (リポジトリの `modeling_lfm3_audio.py` を PyTorch 2.15 で、fp32、greedy、この機械の ARM64 の CPU) も同じに聞く: README の ASR のプロンプトでも質問でも「...in room 11.」、2 つ目の話し声では「...room number 11. Once. There are no chairs in 11.」と、bonsaiai とほぼ同じ言葉。LFM3-Audio-2B が Windows の合成音声の「twelve」を 11 と聞いているのであり、HTP の bonsaiai は参照実装のとおりに動いている

下ろし方が 2 つ足りなかった: d1 のプログラム (512 トークンの 1 つのプログラム) には LFM3 の短い畳み込みの前の MIL の `pad` が残り、下ろせなかった (`operation pad is not supported`。QNN の `Pad` に: `TestPad`)。PLaMo-Embedding の値をクエリのヘッドの数だけ繰り返す 5 軸の `Tile` は、線形層の後で HTP の実行を落とした (`QnnGraph_execute` 1003、その後の呼び出しはすべて 1007)。線形層、その reshape、転置、5 軸への reshape、tile だけの小さなプログラムでも落ちた (`TestTileFiveAxes`)。4 軸の tile なら動く。そうした tile を持つプログラム (Anima の text、LFM3 のエンコーダー、d1、PLaMo-Embedding) はコンパイルキャッシュの鍵に `tile4` を足すので、一度コンパイルし直す。答えと誤差は変わらなかった。

HTP 向けのパッケージ (`qnn-v81`。`bonsaiai-dev models package MODEL/qnn-v81` で NAS に。model-recipes.yaml の版 1): Gemma 4 E2B 6.1 GB、PLaMo 3 Translate 0.8B 1.8 GB、2B 5.9 GB、8B 9.1 GB。LFM3-1.7B の版 2 と並ぶ。空のキャッシュで NAS だけ (Hugging Face なし) から、PLaMo 3 Translate 0.8B はパッケージだけを取り (1.79 GB、約 9.5 MB/s)、何もコンパイルせず 12 秒で読み込み、50.8 トークン/秒で訳した。LFM3-VL-2B 4.5 GB、LFM3-Audio-2B 4.3 GB、LFM3-Omni-2B 4.7 GB もパッケージにした (版 1)。エンコーダーも中に入る ([distribution.ja.md](distribution.ja.md)): 空のキャッシュで NAS だけから、LFM3-Omni-2B はパッケージだけを取り (4.59 GB、17 MB/s。チェックポイントなし)、2 つのエンコーダーを NPU に読み込み、画像 (柴犬) と話し声に前と同じく答えた。パッケージにしないもの: d1 と PLaMo-Embedding (チャットのモデルでない)。どれも各機械が (NAS のチェックポイントから) 変換してコンパイルする。パッケージ作りには前は `BONSAIAI_QNN_LIB` が要ったが、Snapdragon のドライバーがあれば組み込みの QnnHtp.dll を使う (`HTPArch`。`Enumerate` と同じ)。

## 10. 採らなかったもの、まだのもの

詳しくは [performance.ja.md](performance.ja.md) の「まだ確かめていないこと」の Qualcomm。

- 8192 キーを 4096 の 2 つの塊で: 統合の log-sum-exp が高い (4 節)
- 出力層の int4、ロジットの top-k を HTP で、同じ入力の `Quantize` の共有: 速くならないか、ホストの時間が小さい
- 短い塊の注意を CPU で: bonsaiaid の中では NPU が動く間 CPU のクロックが下がり、1 回 1.5〜3.6 ms
- 要素ごとの演算を全部 `[1, 行, 1, n]` に: パートが速くならない
- まだ: 32K より長い文脈、2 つのプログラムの重みの共有、Snapdragon X (V73)、Linux、Snapdragon X2 Elite の省電力コア
- ほかの HTP (qnn-v73) の文脈はここでは作れない: HNRD は `QnnGraph_finalize` で自分の載っている HTP 向けにコンパイルする。V73 と X Elite の SoC (60) と書き換えたプラットフォーム情報でデバイスを作っても、できた文脈とこの機械のものとの差は 12 バイトで、自分のものを 2 回コンパイルしたときと同じ。V81 のドライバーもそのまま受け付けた (2026-12-04。実験のプロセスの終わりに "SSR Triggered while sending exit packet" が出たので、実験のコードは残していない)。V73 のパッケージは、HNRD のドライバーのある Snapdragon X の機械で作るか、QAIRT の prepare ライブラリでその SoC 向けにオフラインで作る (未試行。そうした文脈を HNRD が受け付けるかは分からない)
- どのドライバーがパッケージを読めるかは、文脈の blob の版で決まる (2026-12-04): HNRD 2.41 が書くのは blob 3.3.3 (自分でコンパイルした文脈を QnnSystem で読んだ)、読めるのはそれとそれより古いもので、新しいもの (QAIRT 2.42 の 3.3.4、2.52 の 4.0。2026-12-05、下) は断る。ここで作った `qnn-v81` のパッケージは、HNRD 2.41 では読め、新しい HNRD でもおそらく読める (古い blob は読めるはず。未確認)。blob より古い HNRD では読めない。その機械でも止まりはしない: `readQNNPackage` は一番小さい文脈をドライバーに確かめさせ (`QnnContext_validateBinary`)、断られたらパッケージがないときと同じくその場で変換してコンパイルする (チェックポイントのダウンロードと初回のコンパイル: LFM3-1.7B で約 1 分)。この切り替えは古いドライバーの機械では試していない。パッケージは、利用者の一番古いドライバーが読める道具で作るのがよい (古い SDK、または古いドライバーの機械の HNRD)。キーにドライバーや blob の版は入っていない (`qnnPlace`) ので、新旧のドライバー向けを並べて置くことはまだできない: キーかフォルダーに blob の版を入れれば置ける
- QAIRT 2.52 の SDK で試した (2026-12-04。`internal/qnn` の `TestOfflineCompile` と `TestOfflineRun`、`qnn.API.NewOfflineBackend`: カスタム設定の ARCH と SOC でデバイスを作る): arm64 の `QnnHtp.dll` は組み込んでいるものと同じファイルで、`QnnHtpV*Stub.dll` を置いても置かなくても HNRD に行き、自分の HTP 向けにコンパイルする (v81 と v73 で同じバイト)。x86-64 の `QnnHtp.dll` (`HtpPrepare.dll` と) を windows/amd64 のビルドで Prism のエミュレーションで読むと、頼んだアーキテクチャ向けにホストで prepare する (v81 と v73 で中身が違う。小さなグラフで 0.2 秒): x86-64 の Windows から、同じライブラリなら Linux (x86_64-linux-clang) からもオフラインで作れる (`internal/qnn` は amd64 でもビルドできるようにした)。ただし HNRD 2.41 はその文脈を断る: "Can't read future blob. Newest blob version supported: 3.3.x. Current blob version: 4.0.x"。HNRD の読める blob の SDK (HNRD と同じ版、QAIRT 2.41 あたり) が要り、まず v81 で往復を確かめる
- Software Center の QAIRT をすべて試した (2026-12-05。2.32〜2.52。zip から要るファイルだけを HTTP の Range で取る: 1.1〜1.5 GB のうち約 80 MB。ビルドは `2.32.0.250228`、`2.33.0.250327`、`2.34.0.250424`、`2.35.0.250530`、`2.36.0.250627`、`2.37.0.250724`、`2.38.0.250901`、`2.39.0.250926`、`2.40.0.251030`、`2.41.0.251128`、`2.42.0.251225`、`2.43.0.260128`、`2.44.0.260225`、`2.45.0.260326`、`2.46.0.260424`、`2.47.0.260601`、`2.48.0.260626`、`2.49.0.260730`、`2.50.0.260828`、`2.51.0.260929`、`2.52.0.261104`。違うビルドは 404)。x86-64 の `QnnHtp.dll` と `HtpPrepare.dll` で offlineGraph を v81 と v73 向けにコンパイルし (別のバイトになる)、QnnSystem で読み、HNRD 2.41 (V81) で動かした:

  | QAIRT | blob | HNRD 2.41 |
  |---|---|---|
  | 2.32 | 3.2.2 | 動く (v81 も v73 も) |
  | 2.33 | 3.2.2 | 動く |
  | 2.34〜2.36 | 3.2.3 | 動く |
  | 2.37〜2.41 | 3.3.3 | 動く |
  | 2.42〜2.47 | 3.3.4 | 断る (Skel が "Skel failed to process context binary"、err 5005) |
  | 2.48、2.49 | 4.0.4 | 断る |
  | 2.50 | 4.0.5 | 断る |
  | 2.51、2.52 | 4.0.6 | 断る |

  - HNRD 2.41 が読むのは自分の書く 3.3.3 とそれより古い blob。patch も効く (3.3.4 は断る) ので、パッケージの blob は major.minor でなく版全体で見分ける。HNRD 2.41 向けのパッケージは QAIRT 2.37〜2.41 で作る
  - v73 向けの文脈も V81 で動く (v81 向けと同じ出力)。Snapdragon X のドライバーが読むかは確かめていない
  - `QnnHtpDevice_CustomConfig_t` の union は、ポインタを持てば 8、持たなければ 4 にあり、HTP の API の版 (QAIRT の版でない。2.42 は 5.41) で決まる: 5.34、5.47、5.48 と 5.50 から 8 (`qnn.customConfigUnionAt`)。2.41 に 8 で書くと、アーキテクチャは指定なし ("Unsupported HTP Arch") と読まれ、どのアーキテクチャでも既定のもののバイトになり、HNRD はそれを受け付けて間違った値を出した (相対誤差 0.84)。SoC は 0 と読まれた (`INVALID_CONFIG`)
  - モデルをオフラインでコンパイルした (2026-12-05、`qnnlower` の `TestOfflinePrebuild`: x86-64 の QAIRT 2.41 を Prism で、v81、最適化 3): PLaMo 3 Translate 0.8B の int8 の 20 プログラムが 1 分 47 秒。`qnn-v81` のパッケージの文脈と置き換えると (`.qnn.json` も。テンソルの番号はビルドのもの)、HNRD がコンパイルしたパッケージと一字一句同じに訳し、ネットへの要求はなかった。VTCM は渡す (`qnnlower.VTCMMB`): HNRD はデバイスの 8 MB を使い、オフラインのコンパイルは自分の小さな既定を使う。プロンプト 132 トークン、生成 119 トークン、3 回ずつ: オフラインのままで 44〜68 トークン/秒 (プロンプト 0.5〜0.6 秒)、VTCM 8 MB で 75〜96 (0.3〜0.4 秒)、DLBC の重みも足して 95〜99。HNRD のものは 100〜109 (0.3 秒)。まだ 1 割ほど遅い。SLC の割り当て (最適化 7) はコンパイルが終わらなかった
  - arm64 の `QnnHtpPrepare.dll` (`aarch64-windows-msvc`) はホストで prepare しない: Stub があってもなくても、arm64 の `QnnHtp.dll` は Skel を試して HNRD に行き、自分の HTP 向けにコンパイルする。オフラインのコンパイルは amd64 のプロセスで (Windows、または Linux の `x86_64-linux-clang` の `libHtpPrepare.so`)
- 2026-12-06 から、パッケージはオフラインでコンパイルする。v73 と v81 を Windows の機械 1 台で (`bonsaiai-dev models package MODEL/qnn`。[distribution.ja.md](distribution.ja.md) の Qualcomm のパッケージ): model-recipes.yaml の `qualcomm.prebuild` が、アーキテクチャごとに QAIRT の版 (どちらも 2.41.0.251128: blob 3.3.3)、VTCM (8 MB)、SoC (なし: アーキテクチャの既定) を書く。`internal/qnn/qairt` が、固定した x86-64 の `QnnHtp.dll` と `HtpPrepare.dll` を SDK の zip から Range で取り (約 70 MB、80 秒)、`internal/qnn/qnnprep` が各プログラムをコンパイルする: windows/amd64 ではそのプロセスで、それ以外では補助プログラム `internal/qnn/qnnprep/qnnc` をチェックアウトから `GOARCH=amd64` でビルドし、Prism で動かす (または `BONSAIAI_QNN_COMPILER`)。パッケージの鍵は `prebuild` を持ち (`qnnPrebuiltVersion` 2)、全モデルの `qualcomm.version` を 1 つ上げた。Snapdragon のドライバーでコンパイルして書き戻す経路 (`qnnbackend.Prebuild`) は消した。ドライバーがパッケージを断る利用者の機械は、今までどおり自分のドライバーで変換してコンパイルする

## 11. 画像のモデル (Anima-Turbo、2026-12-03)

Anima は Intel の NPU と同じく、初回に端末で変換する: model-recipes.yaml の `qualcomm.convert` の値 (文と DiT の重みは int8、1 プログラム 4 ブロック、注意の問い合わせは 512 ずつ、VAE の 10 段は 2 本のプログラム: `vae_split: [5]`、DiT は行を固定: `dit_rows: [1024, 4096]`) で Core ML パッケージ (`anima.Convert` のバックエンド `qnn`)、DiT の注意はヘッドをまとめた形 (`QChunkAttention`)、`aspect.All` のどの縦横比も 1 つの書き出しで。

### どの縦横比も (`dit_rows`)

HTP はグラフの間で重みを共有できない (2 節) ので、大きさごとの DiT は 2.3 GB と 45 分のコンパイルを 8 回持つことになる。DiT のブロック、時刻、最後の層は自己注意のほかは行ごとに働き、位置は RoPE の表だけが持つ: 行を固定し、表とキーのマスクを入力にして書けば (`mil.BlocksRows`、`FinalRows`)、1 組のプログラムがパッチの入るどの大きさも回す。ホストはパッチより後ろの行を 0 で埋め、その大きさの表 (`RopeValues`、後ろは 0) とそのキーに -10000 を渡し、出力のパッチの行を取る (`progEngine.rowsInputs`)。

| 大きさ | パッチ | DiT の行 |
|---|---|---|
| 1:1 (1024²) | 4096 | 4096 |
| 2:3、3:2 (832 × 1248) | 4056 | 4096 |
| 3:4、4:3 (880 × 1168) | 4015 | 4096 |
| 9:16、16:9 (752 × 1360) | 3995 | 4096 |
| 1:1s (512²) | 1024 | 1024 |

- マスクはただ: 16 ヘッド × 4096 キーの注意がなしで 17.18 ms、ありで 17.19 (最適化 3。Softmax に融合する)。880 × 1168 の 4015 パッチを 4096 行で回した組は、その大きさ専用のプログラムと 1.5e-4〜2.1e-4 違う (fp16 の丸め)
- VAE (畳み込みと、全画素への中央の注意) は大きさごと: それぞれ 2 本 (`vae_split`)、1 つの大きさで fp16 約 0.25 GB。manifest の `Sizes` に、大きさごとの行 (`Rows`)、その行の DiT のプログラム、VAE を書く
- 大きさの VAE と 1024 行の DiT は、その大きさを初めて描くときにコンパイルする (段 1 本約 3 分、最適化 0)。準備のときにはしない
- 同じ行の別の大きさは、開いているプログラムを引き継ぐ (`anima.Reopen`: 文、時刻、DiT の組、最後の層): 1024² → 832 × 1248 の読み込みは 6 秒でなく 1.1 秒。行を持つ書き出しのモデルは、最初の絵の大きさで開く (前は 512² でも 4096 行の DiT を無駄に読んでいた: 1 枚 18.3 → 11.0 秒)この NPU での違いは `internal/imagegen/anima/backends.go` にあり、Core AI の版はハッシュしない。

Ryzen AI 9 365 のベースライン (seed 1、同じプロンプト、1024 × 1024、8 ステップ、1 枚ごとにデーモンを起動) に対して:

| | Ryzen AI 9 365 | Snapdragon X2 Plus、最適化 3 | 最適化 0 |
|---|---|---|---|
| 1 枚 | 32.2 秒 | 36.0 秒 | 38.9 秒 |
| 読み込み | 0.5 秒 | 5.9 秒 | 6.1 秒 |
| DiT の 1 ステップ (2 ステップ目から) | 3.27 秒 | 3.2 秒 | 3.6〜3.7 秒 |
| DiT の 1 ブロック | 113 ms | 112 ms | 133 ms |
| VAE | 4.17 秒 | 2.8 秒 | 2.5 秒 |
| メモリの最大 | 1.31 GiB | 5.0 GB (エンジンのワーキングセット。プライベート 3.2) | |
| 初回 (変換とコンパイル) | | 49 分 46 秒 | 19 分 |

- 残る差は読み込み: ドライバは何をしても context を 1 つ約 1.1 秒で作り (2 節)、12 本でどう並べても約 6 秒。Ryzen の実行系は重みを使いながら読む
- DiT の 1 ブロック (投票なし、最適化 0) は書いたままで 527 ms。下げたもの: 行の多い要素ごとの演算を 4 次元で (527 → 215)、残差の入力の写しもその形で (投票ありで 174 → 131)、Anima を開いている間は burst (159 → 133)、最適化 3 (133 → 112)。GELU は線形層に融合、norm の前の割り算をなくす (158 → 156)、線形層を 1 × 1 の Conv2d に (ブロックでは変わらない。int8 の重みが fp16 の速さで動く)
- 131 ms のときのブロックの部分を 1 つずつ抜いた差 (最適化 0、burst): 自己注意 62 ms (うち注意の本体 18。Ryzen は 58.5)、交差注意 21、MLP 32、norm と変調と残差 5。線形層は HTP の fp16 の上限 (毎秒約 8.6 TFLOP。Ryzen の bfp16 は 12〜18)
- 読み込み: 全部を先に読んで確かめると 23 秒だった。キャッシュの確かめを 1 度に (`.qnn.valid`)、DiT の組は裏で 3 本ずつ、VAE の段は起動時に開かない、プログラムの解放は裏で
- VAE: 1 段の実行は 0.1〜0.5 秒、読み込みと解放は 1〜2.5 秒。段を先に読み裏で解放して (同時に 2 段まで。3 段で HTP のメモリが足りなくなった) 15 → 5.6 秒、5 段ずつ 2 本のプログラムで 2.5 秒
- メモリ: fp16 で 8.9 GB (文 1.1 GB、DiT の組 0.66 GB × 7、1024² の VAE の段 1.2 GB × 2)。int8 と、文をプロンプトの後に閉じて 5.0 GB
- 採らなかったもの: DiT の組を 7 か 14 ブロックに (読み込み 8.1 → 6.7 / 6.3 秒、コンパイルは 1 組 2 → 3.5 / 8 分)、交差注意のキー 512 を 1 回で、GELU の tanh の形、問い合わせの塊を 512 以外に、VAE の 10 段を全部持つ (6.9 GB)
- その後 (2026-12-03): VAE の 2 本は 1 ステップ目のあとに裏で読んで持つ (VAE 2.9 → 0.9 秒。読み込みと重なるステップが約 0.6 秒延びる: ドライバの context 作りは NPU でも働く)、頭の norm の重みを RmsNorm の gamma に、RoPE の入れ替えを 1 つの 1 × 1 Conv2d に (`findHeadRules`: 最適化 0 で 1 ブロック 134.7 → 131.2 ms)、DiT を 7 ブロックずつに (context 4 つ: 読み込み 5.5〜6.3 → 5.0〜5.7 秒。1MP 級の 1 枚 34 → 32〜34 秒、512² 8.6 → 9.2 秒)。最適化 3 で 1:1 33〜34 秒、3:4 32 秒、512² 9.2 秒 (Ryzen は 32.2 と 9.9)、1 枚のシステムのレール 485〜517 J
- A8W8 は試して外した: 線形層の入力は ±557、出力は ±694 に達し (512² の 8 ステップを 4 枚、すべての線形層の入出力を出すグラフで較正)、HNRD は 8 ビット入力に 8 ビット出力しか受けない (16 ビット出力は `MEM_ALLOC`)。テンソル全体の範囲の 8 ビットでは絵がノイズになり、512² で 1 ステップ 0.6〜0.7 秒 (int8 は 0.7)。外れ値を重みに移し (SmoothQuant)、敏感な線形層を fp16 に残しても、残る得は 1 枚 1〜2 秒の見込み
- まだ: HTP での Anima-Aesthetic、初回のための prebuilt パッケージ (`qnn-ARCH`)

## 12. 音声のモデル (bonsaiai-audio、2026-12-05)

`bonsaiai-audio` のモデルは Intel の NPU と同じ形で HTP で動く: 初回に端末で Core ML パッケージに変換し (`llm.GraphFormat`: Neural Engine 向けの参照表は fp16 に、レシピの int8 はそのまま。`llm.ProgramDir`: プログラムは `Dir/qnn` に)、読み込むときに下ろす。`ai/sound/engine` (音楽、効果音、ピッチ、音符) は Core AI と Intel に並べて形式 `qnn` を受け付ける。SwiftF0 と Basic Pitch は Snapdragon では既定で HTP で動く (models.yaml の `device: {qualcomm: npu}`。`chat.ConvertedDevice` はこれを Qualcomm に限って受け取る。`bonsaiai-image` の変換するモデルも続いた: 13 節)。

| モデル | プログラム | 結果 (Snapdragon X2 Plus) | 初回 |
|---|---|---|---|
| Whisper large-v3-turbo | fp16 | 8.4 秒の声を正しく ("Room 12")、1.1 秒 (実時間の 7.7 倍) | 14 分 (エンコーダーのコンパイル) |
| Cohere Transcribe 2 nano / 2B (2026-12-08) | int8 (重みだけ、活性化 fp16) | FLEURS の 28 本で transformers と同じ文が 27 / 25 本 (fp16 は 28 / 25)。24.7 秒を 0.55 / 1.02 秒。メモリは fp16 の半分 (作業セット 0.60 / 2.30 GB) | 15 分 / 12 分 42 秒 (fp16 は 3 分 24 秒 / 34 分。2B の符号器は 2 つの部分で、DDR へのあふれ 2.7 GB と 2.6 GB) |
| LFM3-Audio-2B-TTS | 文は int8 (較正あり)、depthformer とコーデックは fp16 | 英語も日本語も正しい (Whisper で聞き直した)、実時間の 1.3 倍 (文のモデルは 1 フレーム 26 ms) | 15 分 |
| Magenta RT2 small | fp16 | 10 秒の音楽を 5.3 秒 (実時間の 1.9 倍。うちデコーダー 2.8 秒)、スタイル 0.3 秒 | 2 分 |
| SwiftF0 | fp16 | 3.5 秒を 0.07 秒。CPU のインタープリターとの差は最大 0.09 セント、有声の判定は同じ | 18 秒 |
| Basic Pitch | fp16 | CPU と同じ 7 音、時刻の差は 11 ms 以内 | 4 秒 |
| MOSS-SoundEffect v2.0 | 文と DiT は fp16 | 犬の鳴き声 5 秒 (100 ステップ) を 10 分 52 秒: 1 ステップ 6.5 秒、全部 NPU。CPU のインタープリターとの差は文のエンコーダーの第 1 部分 0.47 %、DiT の 1 組 0.08 %、DAC の各段 0.10〜0.17 % | 約 1 時間 30 分 (DiT の 7 本が各約 10 分、文 3 分、DAC 16 分) |
| Supertonic 3 | fp16 | 英語も日本語も正しい (Whisper が一字一句そのまま聞き取る)、実時間の 10〜13 倍 | 3 分 |

- Whisper: エンコーダー (1500 フレームに 32 層) のコンパイルが約 13 分。`qnn.opt` や int8 は試していない
- TTS: 文のプログラム (`hidden-out` つきの lfm3) は int8 で範囲がないと 1 フレーム 63 ms (HTP の int8 の重みと fp16 の活性化)。チャットのモデルと同じく較正して (`chat.Program.Tokenizer` で `ConvertProgram` にトークナイザーを渡し、`calibrateQNN` が範囲を測る: CPU で 154 の線形層を 3 つの文で 2 分 19 秒) 26 ms
- Magenta: SpectroStream のデコーダーには `elu` (max(x, 0) + α(exp(max(min(x, 0), -30)) − 1): HTP の exp は -1e4 あたりより下で NaN)、`clip`、`conv_transpose` (QNN の `TransposeConv2d`。出力の形が足す分は output padding)、バッチ 2 の畳み込み (`nhwc` はバッチ 1 だけだった) が要った。同じプログラムを CPU のインタープリターと比べると (`internal/music` の `TestSpectroStreamQNNAgainstCPU`、`TestMusicCoCaQNNAgainstCPU`): デコーダーのサンプルは 1.07 % (Neural Engine は参照に対して 0.68 %)、エンコーダーの第 1 段の符号は 250 中 248 が同じ、MusicCoCa の埋め込みはコサイン 0.999998 以上 ("disco funk" の符号は 3 つ目から違う。Core AI と Core ML でも同じ: docs/design/audio-models.md)
- `findConvTaps` (LFM3 の) は MOSS の DiT の変調 `mul(layer_norm, slice(mod))` をタップと見て、定数でない入力で失敗していた (`maybeConst`)
- MOSS の DAC デコーダー: Neural Engine 向けのフレーム数 (1 回 1026〜7992) の段はコンパイルに何時間もかかった (最適化 3 で段 0 が 55 分たっても "VTCM Allocation"。最適化 1 で 10 分 37 秒)。コンパイルはフレーム数より速く、しかも不規則に伸び (段 1: 207 フレーム 2 分 37 秒、405 で 59 秒、801 で 25 分超)、1 フレームあたりの実行はどれでも同じ。そこで HTP の段は 1 回のフレームを減らす (`sfx.DACStagesFor`。`dacFrames` を `internal/sfx/backends.go` が埋める: 261、405、999、2250、3996。デコーダーは段のフレーム数をプログラムから読む)。各 1〜5 分。Intel 向けの DAC の形 (幅方向の畳み込み、dilation そのまま) もコンパイルは同じく遅く、実行は遅かった (段 0 で 1.70 秒対 1.22 秒)
- MOSS の DiT は正しいが遅い: 1500 行に 5 ブロックの 1 組が 642 ms (1 ブロック 128 ms。調整後の Anima は 4096 行で 112 ms)。int8 (A16W8)、要素ごとの演算の行の形、ステップ数の削減はまだ
- Supertonic には 1 次元の畳み込み ((N, C, 1, T) の 2 次元として)、`erf` (QNN にない: tanh((2/√π)(x + 0.0894 x³))、厳密な GELU の tanh 形。CPU との差 0.057 %)、`softplus` (max(x, 0) + log(1 + exp(−|x|))) と replicate の `pad` (QNN の edge は HTP で NaN になった: 端の 1 枚を Tile して Concat) が要った。そのあと流れ (flow) がスタイルの注意で HTP を落とした (`QnnGraph_execute` 1003): 2 バッチ 2 ヘッドの定数 y ((2, 2, 128, 50)、誘導ありとなしで別のキー) との matmul は 1 つの MatMul だと値が全く違う (`TestBatchedConstMatMul`: 相対誤差 1。(2, 1, …)、(1, 2, …)、TTS の depthformer の (12, 1024, 2017) は正しい)。いまはバッチごとの MatMul をつなぐ。下ろし方のこうした変更の前に作ったコンパイルキャッシュは古い文脈のまま使われる (キーはパッケージと下ろし方の版だけで、個々の決まりは入らない): この作業の Supertonic の流れは手で消した

### 速さ (2026-12-05、最初の対応のあと)

ほかの NPU の数字 (docs/design/audio-models.md) と比べて、Snapdragon X2 Plus:

| | 前 | 今 | M3 (Core AI) | Ryzen AI 9 365 |
|---|---|---|---|---|
| Whisper、1 窓のエンコーダーと cross | 835〜885 ms | 352〜381 ms | 530〜560 ms | 840 ms |
| Whisper、デコード | 130〜170 トークン/秒 | 199〜207 | 244〜258 | 78 |
| Whisper、英語 6.8 秒 / 27.7 秒 | 1.13 / 1.46 秒 | 0.53 / 0.83 秒 (12.8 倍 / 33 倍) | 5.6 秒を 0.70 秒 | |
| LFM3-Audio TTS | 実時間の 1.3 倍 | 2.9〜3.2 倍 | 1.6〜1.7 倍 | 0.43 倍 |
| Magenta RT2 | 実時間の 1.9 倍 | 2.7 倍 | 2.1 倍 | 0.3 倍 |
| MOSS-SoundEffect、1 ステップ | 6.5 秒 | 2.5 秒 | 1.8 秒 (lut8) | 2.8 秒 |
| MOSS-SoundEffect、60 秒の窓の 1 ステップ | | 4.2 秒 (45 秒の音を 50 ステップで 3 分 30 秒) | 4.5 秒 (lut8) | 30 秒まで |
| Supertonic 3 | 10〜13 倍 | 19.9 倍 | | 6.2 倍 |

- 音声のモデルは HTP を最高のクロックで開く (`llm.AudioOptions`: 性能優先の方針、burst。Anima と同じ)。既定の投票は RPC をポーリングしてクロックはドライバー任せで、計算律速のこれらのグラフではクロックが低いままだった: Whisper のエンコーダー 870 → 375 ms、MOSS の DiT の 1 組 328 → 171 ms。投票は開いているデバイスの最も強いものなので、音声のモデルを開いている間は横のチャットも burst になる
- TTS の文のモデルからヘッドを外した (lfm3 の `hidden-out` 2、`speech.hiddenOnly`、プログラム `…-h`): 128000 × 2048 の int8 を、音声の出力が読まないロジットのために毎フレーム読んでいた。既定の投票で 1 フレーム 24.5 → 20 ms
- MOSS の DiT: 注意のスケールをクエリーの正規化の重みに (`sfx.scaledQueries`。12 × 1500 × 1500 のスコアへの掛け算が自己注意 39 ms のうち 31 ms)、FFN の GELU を厳密形に (`sfx.exactGELU`。HTP の `Gelu` は線形層に融合し、tanh 形の 6 演算は 51 ms のうち 22 ms)、正規化の前の `max(x, −x)` を `abs` と同じく省く (`findAbsScaled`)、DiT を int8 に (`qualcomm.convert` の `dit_format`: 1 ブロックで fp16 との差 0.52 %、Neural Engine の lut8 程度)。`TestDiTScaledQueries` が Core ML のブロックと CPU で比べる (0.000136。スケールが打ち消し合っていた最初の試みを 0.238 で見つけた)
- MOSS の最長 60 秒の音 (2026-12-06、Core AI の PR #520 のあと): HTP はグラフの間で重みを共有できないので、60 秒の窓 (3000 フレーム) は DiT のグループごとに別のプログラムにする (`windowPrograms`、`bonsaiai-dit-blocks-N-f3000-r1-int8`、30 秒の窓のものとは別に各 224 MB)。初めて読み込むときにコンパイルする。3000 フレームの 5 ブロックの 1 組はコンパイル 2 分 17 秒 (6 組で約 14 分)、実行 362 ms (1500 フレームは 171 ms)、CPU のインタープリターとの差 0.00105 (`TestWriteDiTGroup` のあと qnnlower の `TestProgramParts`)。浜辺の波 45 秒: 1 ステップ 4.2 秒、50 ステップで 3 分 30 秒、最後まで音が出る (1 秒ごとに −31〜−34 dB)
- 採らなかったもの: MOSS の DiT の 16 ビット整数の活性化 (A16W8: 370 ms 対 342 ms。1500 行では線形層は計算律速)、Whisper のデコーダーの重みだけ int8 (1 ステップ 22 ms 対 12 ms: HTP が重みを展開する)、1500 行を 1536 行に (tanh の GELU なら FFN 51 → 40 ms、`Gelu` では差なし)。fp16 の線形層の上限は約 3.2〜3.5 TFLOPS (`TestFFNRows`)。Whisper のデコーダーを整数の経路にするには、実際の声で線形層の範囲を測る必要がある (cross の注意がエンコードした音声を読む) が、準備のときの機械にはその音声がない
- 9 節とこの節の最初の表のクリップは Windows の既定の声 Microsoft Haruka (日本語) が話していた: Whisper は言語を日本語と判定し、LFM3-Audio は "room twelve" を "11" と聞いた。Microsoft Zira (en-US) なら Whisper は英語と判定し "room 12" と書く

## 13. 画像のモデル (bonsaiai-image の認識、2026-12-06)

`bonsaiai-image` の画像生成以外のモデルは、音声のモデル (12 節) と同じく Core ML パッケージを読み込むときに下ろして HTP で動く: bonsaiai が変換する ONNX のモデル (RTMDet、RTMO、PP-OCR、YuNet、EfficientSAM のエンコーダー) は CPU の実行器が動かすパッケージから、DA3 と MoGe-2 は自分の書き出し (`NAME-vN.qnn`、`depth.ownFormats`) から、SigLIP 2 も同じく (`siglip.ownFormats`: Format coreml の書き出しは Apple の Neural Engine を開く)。どの NPU がモデルの変換したプログラムを動かすかは `chat.ConvertedNPU`: Apple と Intel、Hexagon NPU は models.yaml が HTP で確かめたと書くモデル (`device: {…, qualcomm: npu}`: 今はここのもの全部) かコマンドの `--device npu`。

| モデル | 結果 (Snapdragon X2 Plus、CPU との比較) | 1 枚 | 初回 |
|---|---|---|---|
| RTMDet-tiny / s / m | CPU と同じ物とスコア (差 0.02 以内。s は閾値ちょうどの 0.31 の suitcase が 1 つ落ちる) | 21 / 30 / 50 ms (CPU 300 / – / 1000) | 17〜43 秒 |
| RTMO-s | CPU のキーポイントと 4 px 以内 | 30 ms (378) | 4 秒 |
| PP-OCRv6 small | CPU と同じ行と文字列、スコアの差 1e-6 以内 | 検出器 1280 × 736 で 48 ms (526)、認識器 2 回で 186 ms (828) | 大きさごとに最初の絵で 30 秒〜1 分 |
| YuNet | CPU と同じ顔、箱の差 0.1 px 以内 | 640 × 480 で 4.2 ms (8.2) | 3 秒 |
| EfficientSAM-Ti / S | CPU と同じマスク (Ti 42014 対 42017 画素、S 44059 対 44058) | エンコーダー 0.43 秒 (bonsaiai の実行器で 13.4 秒)。デコーダーは CPU のまま (0.26 秒) | 70 秒 |
| DA3 SMALL / BASE / MONO-LARGE / METRIC-LARGE | SMALL は CPU インタープリターに対し vit 0.24 %、head 0.11 % (ランダム入力) | 504 × 504 で 0.18 + 0.03 / 0.23 + 0.06 / 0.62 + 0.12 / 0.62 + 0.13 秒 | 50 秒〜5 分 |
| moge-2 vits / vitb / vitl | vits は vit 0.61 %、dense 0.024 % | 700 × 700 で 0.17 + 0.77 / 0.52 + 0.78 / 1.70 + 0.83 秒 | 3 / 10 / 35 分 |
| SigLIP 2 base / large | CPU と同じラベルの順、スコアの差 4 % 以内 | 22 / 51 ms (352 / 1439) | 20 秒 / 2 分 |

HTP に要ったもの:

- `max_pool` (`PoolMax2d`: RTMDet と RTMO の SPPF、PP-OCR の入口) と `pixel_shuffle` (モード CRD の `DepthToSpace`: DA3 と MoGe-2 のヘッド、PP-OCR の検出器)
- 多くの値の `reduce_mean` は軸を 1 つずつ: PP-OCR の squeeze-and-excitation の 240 × 240 画素の平均が、値 4 のところ Inf になった (和が fp16 の 65504 を超える)
- SiLU でない `x / (1 + exp(z))` (SigLIP 2 の exp で書いた tanh 形の GELU、PP-OCR の二値化 `1 / (1 + exp(-50 x))`、ONNX の Sigmoid): HTP の大きな z の exp は Inf で、1 + Inf での割り算が 0 でなく NaN を出し、SigLIP の埋め込みが全部 NaN になった。x sigmoid(−z) にする (`expSigmoid`)。定数の x はシグモイドの tanh 形 (精度の良い方。Basic Pitch と SwiftF0 のパッケージの CPU との差は前と同じ)。exp の前で z を 8 で頭打ちにしても HTP の exp は Inf のままで (融合)、exp の形は 30 % ずれもした
- HTP の Sigmoid (ドライバが高精度の形はないと言う) が RTMDet のスコアをずらした: ランダム入力で CPU インタープリターに対し rtmdet-m 44.6 %、s 38.8 %、tiny 9.7 %、tiny は人の絵で人を見つけなかった。`rtmdet` に `PreciseActivations` (12 節の 0.5 + 0.5 tanh(x / 2)): 0.50、0.96、0.44 %、m の 1 回 37 → 60 ms。MoGe-2 の ViT も厳密な GELU で同じ (3.7 → 0.61 %、139 → 193 ms)。書き出しがそれを名乗る (`moge.vitArch`: Hexagon NPU の書き出しの ViT のメタデータにだけ `moge-vit`)。DA3 の ViT は得がなく (どちらも 0.24 %、170 → 307 ms)、RTMO はシグモイドを `sigmoid` で書くので規則は触らない (0.86 %)
- 道具: `TestProgramParts` は出力を全部比べる。`TestProgramIntermediates` はすべての値を出力にしてプログラムを CPU インタープリター (fp16 に丸め) と比べる (NaN の最初の値)。`TestProgramCuts` は数演算ごとに切ったプログラムの最後の値を、グラフを融合させたまま比べる (RTMDet の誤差は 1 つの演算でなく層とともに増えた: すべての値を出力にすると何も融合せず、ずれなかった)
- まだのもの: EfficientSAM のデコーダーを HTP で (Intel のプログラムは持つ: `llm.HoldsParts`)、MoGe-2 の dense ヘッド (0.77 秒、1 回 3 GB のスピル)、PP-OCR の大きさごとの最初の絵のコンパイル
- Hugging Face のパッケージだけで動かす (2026-12-10): これらのモデルの Hexagon NPU のプログラムは CPU の Core ML パッケージ (取得元の `coreml`) で、プログラムのほかに実行が読むものを部品ファイル (`.onnxpart`: EfficientSAM のデコーダー、PP-OCR の辞書としきい値、Supertonic の表。YuNet の形はメタデータ) として持つ。`llm.HoldsParts` が `coreml` と `coreai` だけ true だったので、キャッシュが空で自分の取得元のない Snapdragon は、そのパッケージに加えて元のリポジトリから ONNX ファイルを落としていた (YuNet 0.2 MB、EfficientSAM-Ti 41 MB、PP-OCR 31 MB と `inference.yml`、Supertonic 400 MB)。そのうち読んでいたのは YuNet のファイル (読み込みのたびに解析していたが、形はパッケージのメタデータにあるので不要)、EfficientSAM のデコーダー、PP-OCR の `inference.yml` で、RTMDet と RTMO は ONNX ファイルの大きさだけを元のリポジトリに聞いていた。`qnn` でも true にした (`GraphNPU.Parts`、`internal/llm/backends.go`: どの書き出しの版のハッシュにも入らないファイル)。計画がファイルの大きさをリポジトリに聞くのは、そのファイルが部品に入るときだけにした。HTTP/2 の要求を全部記録して確かめた (`GODEBUG=http2debug=1`): YuNet、EfficientSAM-Ti、PP-OCRv6 small、Supertonic 3、RTMDet-tiny、RTMO-s、SwiftF0、Basic Pitch は `huggingface.co/bonsaiai/…` への要求だけで準備と実行ができ、結果は前と同じ。PP-OCR の設定は部品ファイルから 1.5〜3 ms (mmap、辞書 18,710 項目は JSON)、`inference.yml` からは 12〜20 ms。プログラムの読み込み (0.1 秒以上) に比べてどちらも小さく、専用のバイナリ形式にするほどではない
- Magenta RealTime 2 は Hugging Face からまったく取っていなかった: Hexagon のプログラム (`Dir/qnn`、fp16) は `coreml` のパッケージと別物 (重みは同じで `model.mlmodel` が違う。言語モデルは向こうでは lut8) で、どの取得元にもなく、Snapdragon は `google/magenta-realtime-2` から落としたチェックポイント (MusicCoCa の TensorFlow Lite を含めて 2.1 GB) から手元で変換していた (builder でない機械でも)。今はチャットのモデルと同じく、HTP 向けにコンパイルしたパッケージとして取得元に置く (`qnn-v73`、`qnn-v81`: [distribution.ja.md](distribution.ja.md) の「Qualcomm のパッケージ」の音楽のモデル)。それを Hugging Face に上げて models.yaml にコミットを固定するまでは、持っている取得元のない Snapdragon は前と同じく手元で変換する

### ほかの NPU との速さ (2026-12-06、最初の対応のあと)

ネットワークの 1 回 (ホストの縮小や後処理を除く)。Snapdragon X2 Plus を docs/design/vision-models.md の数字と比べる:

| | 前 | 今 | Apple | Ryzen AI 9 365 |
|---|---|---|---|---|
| RTMDet-m | 50 ms | 23.5 ms | M1 18 ms、M3 10 ms | 330 ms |
| PP-OCR 検出器 (1280 × 736) | 48 ms | 23 ms | M1 13 ms | CPU |
| PP-OCR 認識器 (8 × 320) | 1 回 69 ms | 38 ms (アプリの 2 回で 64) | M3 4〜5 ms | CPU |
| EfficientSAM-Ti エンコーダー | 430 ms | 80 ms | M3 150〜190 ms | 340 ms |
| DA3-BASE (504²) vit + head | 0.23 + 0.06 秒 | 0.06 + 0.04 秒 | M3 0.106 + 0.016 秒 | 0.43 秒 |
| moge-2-vits vit | 0.17 秒 | 0.15 秒 | 全体で 0.3〜0.5 秒 | 全体で 2.7 秒 |

- PP-OCR の認識器: ONNX の AveragePool (3 × 2、stride (3, 2)。`internal/onnx` は重み 1/6 の depthwise 畳み込みで書く) が `DepthWiseConv2d` で 69 ms のうち 32 ms (`PoolAvg2d` は 75 ms)。窓が重ならないので、NCHW のまま (N C Ho, kh, Wo, kw) の kh と kw の `ReduceMean` に
- EfficientSAM の ViT: 厳密な GELU の erf (tanh 形の 6 演算) が 3 次元の (1, 4096, 768) で 1 ブロック 33 ms のうち 28 ms: erf と clip も行の形 (11 節) に。スコアのスケールはクエリーに (`findScaledScores`、`softmax(matmul(q, kᵀ) c)`。これだけで 430 → 407 ms)
- DA3 の 1297 トークン (36 × 36 とクラストークン) は素数で、8 以上の a と b の行の形がなく、要素ごとの演算が全部 3 次元だった。(1, 1, R, C) で同じく速い (テストで ViT 196 → 115 ms、アプリの burst で 60 ms。CPU との差 0.31 → 0.68 %)。(1, R, 1, C) は遅い (539 ms)
- `PreciseActivations` の SiLU を h (1 + tanh(h))、h = x / 2 の 4 演算に (5 演算から。RTMDet-m 60 → 54 ms)。厳密には同じ h + h tanh(h) は HTP で rtmdet-m が 50 % ずれた (融合)。tiny は正しかった
- 採らなかったもの: 畳み込みの間の NCHW のテンソルを NHWC のまま流す (要素ごとの演算を NHWC で、NCHW は読むときに作る。RTMDet-m の Transpose 260 → 60): コンパイルは 35 秒が 6 秒に縮んだが実行は遅く、RTMDet-m 55 → 76 ms、認識器 38 → 54 ms。HTP のコンパイラがもともと Transpose を畳んでいる。まだ Apple に負けるもの: CNN (RTMDet、PP-OCR) が 2〜8 倍、EfficientSAM のデコーダーは CPU (0.26 秒。Intel のプログラムのように HTP に)、MoGe-2 の 400² と 800² のヘッド (0.8 秒)
- `ImageRulesVersion` 3: 前にコンパイルした画像のモデルのコンテキストは作り直す (Anima も 1 度)

## 14. FLUX.2 klein 4B (2026-12-06)

Anima と同じく、初回に端末で変換する (`flux2klein.ConvertQNN`、model-recipes.yaml の `qualcomm.convert`): Core ML パッケージを読み込むときに下ろし、文と DiT は int8 (A16W8 の範囲なし)、文は 9 層ずつ 3 本、DiT は double 2 ブロック・single 4 ブロックずつ 8 本、VAE は fp16。QNN との違いは `internal/imagegen/flux2klein/qnn.go`、`mil/ranges.go`、`fluxvae/ranges.go` にあり、Core AI の版はハッシュしない (共有のファイルには Core AI の書き出しを変えないフックだけ: Core AI の DiT のプログラムを新旧のコードで書き、`metadata.json` の日付のほかバイト単位で同じことを確かめた)。

### どの縦横比も、どの編集も (`dit_rows`)

HTP はグラフの間で重みを共有できない (2 節)。Core AI のように大きさと編集ごとの関数を持つと、DiT の 3.7 GB (int8) を何度も持つことになる。Anima と同じく DiT の画像の行を固定し (`mil.Dit` の `Fixed`)、パッチと参照のパッチの後ろを 0 で埋め、そのキーをマスクで外す (入力 `mask`、注意はヘッドをまとめて問い合わせ 512 ずつ: `QChunkAttention`)。最後の組は固定の行をすべて出し、ホストが絵のパッチを取る。行を詰めるのはプログラムを包むローダー (`rowsProgram`): 最初の組にパッチと RoPE の表を、行の後ろを 0 にして渡し、組の間の残差は固定の行のまま渡す。

| 組 | 描くもの | 重み |
|---|---|---|
| 4096 行 | `npu.qualcomm.sizes` の 8 つの大きさ (3995〜4096 パッチ。512² も) | 3.68 GB |
| 8192 行 | 行に入るすべての編集 (`QNNEdits`): 1MP の絵なら同じ大きさの参照 1 枚か半分の参照 4 枚まで、512² なら 4 枚まで (辺のパッチが奇数の 880 × 1168 などは半分なし) | 3.69 GB |

- 書き出し 13.0 GB: 文 2.73 GB、DiT 2 組 7.37 GB、VAE の復号器 8 大きさ × 2 本 0.80 GB、符号器 (参照の大きさごと) 0.89 GB
- 8192 行の組だけで全部を回すと 9.3 GB で済むが、1 ステップが約 2 倍になる。利用者の判断で 2 組のまま (2026-12-06)
- CPU のインタプリタで、固定の行のプログラムが diffusers の参照と相対誤差 3e-4 (行を詰めないものと同じ。`TestDitFixedRows`)

### 速さ (Snapdragon X2 Plus、コンパイル済み)

| | 時間 |
|---|---|
| 1024 × 1024 の 1 枚 (デーモン起動直後) | 45 秒: 文 17 秒、4 ステップ 27 秒 (1 ステップ 4.9 秒)、VAE 17 秒 |
| 2 枚まとめて | 1 枚 37 秒 |
| 512 × 512 | 1 ステップ 4.9 秒 (4096 行の組で回す) |
| 参照 1 枚の編集 (1024 × 1024) | 1 ステップ 12.8 秒 |
| 初回 | 変換 3 分、文のコンパイル約 10 分、4096 行の DiT 約 35 分、8192 行約 2.5 時間 (single の組 1 本 20〜24 分)、大きさごとの VAE 1〜20 分 |

- 読み込みが長い: context は 1 本約 1 秒以上で作られ、最初は 66 秒のうち 41 秒が読み込みだった。今は (`heldLoader`) DiT の組と VAE の最初の 1 本を、プロンプトの最初のプログラムを読むときに裏で読み始め、絵の間も持つ。編集では、先に符号化した参照の大きさからその編集の行の組を読む。DiT と VAE の 2 本目は HTP に一緒に入らない (`QnnContext_createFromBinary` の MEM_ALLOC) ので、VAE の段を開くと DiT を (裏で) 閉じ、次のプロンプトで読み直す
- VAE は最適化 1 (`vae_opt`、プログラムの metadata `com.github.shibukawa.bonsaiai.qnn.opt`、`qnnlower.MetaOptimization`): 最適化 3 では 1024² の前半 5 段が 22 分、後半は 40 分を超えてもコンパイルが終わらなかった。最適化 1 で 3 分と 6.5 分、実行は 2.2 秒から 2.7 秒
- コンパイル中に "Failed to prepare graph … Error 6020"、"Failed to map buffer" が出るが、読み戻せば動く (2 節)

### Core ML パッケージを同じバイトに (2026-12-06)

コンパイルのキャッシュの鍵はパッケージの digest で、`Manifest.json` の識別子が乱数だったため、同じプログラムでも変換し直すたびにキャッシュが外れていた (FLUX.2 klein で 3 時間のコンパイルのやり直し)。識別子を `model.mlmodel` のバイトから作り、metadata などの map も順に書く (`mlpackage` の `write`)。どのモデルのパッケージも次の作り直しから同じプログラムなら同じバイトになる (`TestPackageSameBytes`)。それより前のパッケージとキャッシュはそのまま使える

### まだ

- 1024² の参照 1 枚の編集のほか (半分の参照、ほかの大きさ) は描いていない
- 512² を 1024 行の組で: 1 ステップ 4.9 秒が約 1/4 になるが、DiT をもう一組 (3.7 GB)
- AMD の 1024² 約 29 秒に対して 45 秒。文 (17 秒) は毎回 3 本を読み直している (3.6 GB を DiT と一緒に持てるかは未確認)
- `qnn-ARCH` のパッケージ

## 15. Ming-Image-0.2-Design (2026-12-07)

FLUX.2 klein と同じ型で、初回に端末で変換する (`ming.ConvertQNN`、model-recipes.yaml の `qualcomm.convert`)。書き出しは Apple のものと同じ並び (`ling/`、`text/`、`image/` とそのマニフェスト) で、Apple のプログラムの関数ひとつずつが QNN では別のプログラム (`NAME_FN.mlpackage`) になる。名前は Apple のまま (`NAME.mlpackage#FN`) で、実行側 (`NEPipeline.open`) が `image/qnn.json` を読んで読み替える。Ling の専門家は Apple と同じく CPU (導いた MXFP4)、ほかの部分は行のバケツ (512、1088) ごとのプログラム。QNN との違いは `internal/imagegen/ming/qnn.go` (Core AI の版はハッシュしない) と実行側のファイル (もともとハッシュしない) にあり、変換側には Core AI の書き出しを変えないフックだけ (`mil/dit.go` の `Fixed`、`QChunk`、`text.go` の Core AI 以外の経路。DiT の最初と最後の組と caption の Core AI のプログラムを新旧のコードで書き、`metadata.json` の日付のほかバイト単位で同じ)。

- DiT (6.15B) は画像の行を固定する (`mil.Dit` の `Fixed`): 4096 行 (caption 512) で 8 つの大きさの生成、8192 行 (caption 1024) で全部の大きさの編集 (絵と同じ大きさの参照 1 枚)。フレームの後ろの行と caption の空きのキーはマスクで外し (noise refiner はフレームの行だけ)、注意はヘッドをまとめて問い合わせ 512 ずつ。行を詰めるのは `qnnDitProgram`。CPU のインタプリタで、固定の行の組が行を詰めないものと相対誤差 1.6e-7 (`TestDitFixedRows`)
- 大きさは Apple の 8 つ (DiT のパッチが 32 の倍数: AMD の 880 × 1168 などは通らない)
- 書き出し: 文 (Ling の非専門家の部分 2 バケツ)、DiT 2 組 (int8 で 1 組約 6 GB)、connector、vision tower、VAE (段を 3 本: 0〜4、5〜8、4 チャンネルの頭。最適化 1)

### HTP で直したこと

- **caption のプログラムが NaN**: Neural Engine の形 (ヘッドひとつずつ、exp と最大と割り算で組む softmax) は、HTP の exp が -1e4 あたり (空きのマスク) で NaN になる。QNN では caption もヘッドをまとめた形 (QNN の Softmax) に (`TestDitCapHeadsTogether`: 2.4e-7)
- **DiT の注意の出力の射影が fp16 を超えた**: noise refiner の最初のブロックで、入力の最大 410 に対し出力が 65504 を超えて 4096 個 Inf、そこから全部 NaN (実際の入力を `TestPartsAgainstCPU` の `_INPUTS` で与え、`_EXTRA` で中の値を見て見つけた)。その出力は倍率の効かない norm (`attention_norm2`) に入るので、ヘッドをまとめた形では射影を 1/64 で出す (`HeadsOutScale`。feed-forward の下りの射影も: 1/16 では 17808 に達した)。最初の組の HTP と CPU の差は 0.92 %
- **編集の参照の VAE の符号器が NaN**: 符号器の最後の段 (mid block) で活性化が 394 に達し、チャンネルの norm (`chanNorm`: 2 乗の平均) の 2 乗が fp16 を超えた (Anima の復号器は 8 未満で済んでいた)。HTP では 2 乗の前に 1/64 にする (`mil.NormScaled`、norm は同じ)。最後の段の HTP と CPU の差は 0.15 %
- **DiT の 11 組を全部は持てない**: 8 組 (int8 で 1 組約 0.55 GB) を持つと 9 組目の context が作れない (`QnnContext_createFromBinary` の MEM_ALLOC)。1 枚のステップの間、最初の 7 組を持ち、残りを毎ステップ読む (`QNNHeldGroups`。1 組約 1.6 秒)。編集の 8192 行の組は 4 組で 5 組目が作れず、3 組 (`QNNHeldEditGroups`)

### 速さ (Snapdragon X2 Plus、コンパイル済み)

| | 時間 |
|---|---|
| 1024 × 1024 の 1 枚 | 3 分 30〜45 秒: プロンプト 25〜27 秒 (Ling 17〜19 秒、connector 8 秒)、11 ステップ (1 ステップ 16〜17.5 秒。うち後ろの 4 組の読み込み約 5 秒)、VAE 10 秒 |
| 512 × 512 | 3 分 33 秒 (4096 行の組で回す) |
| 参照 1 枚の編集 (1024 × 1024) | 14 分 26 秒: 画像とプロンプト (625 行) 2 分 39 秒、1 ステップ 60〜130 秒 (8192 行。持てる組が 3 つで、残りの 8 組を毎ステップ読む)、VAE 24 秒 |
| 初回 | 変換 9.5 分 (Ling の専門家の MXFP4 を含む)、Ling のプログラム約 2 分、connector 2 分、4096 行の DiT 約 1 時間 (1 組 5〜7.5 分)、大きさごとの VAE 2〜5 分、編集の 8192 行の DiT 約 11 時間 (最適化 3 で 1 組 14 分〜2 時間 16 分。後ろの組ほど VTCM の割り当てが長い。最適化 1 にすれば短くなるが、利用者の判断で 3 のまま)、vision tower 15 分 |

M1 は 1024² で約 3 分、AMD は約 2 分。

### まだ

- 編集のステップの大半は 8 組の読み込み (1 組 5〜7 秒)。8192 行の組を小さくして持てる数を増やすか、次の組を裏で読む
- 後ろの組を毎ステップ読む約 5 秒: 組を大きくして context を減らすか、次の組を裏で読む
- connector の int8 は HTP で CPU と 3.7 % 違う (ランダムな入力)。絵は崩れていないが、fp16 にするかは比べていない

## 16. FLUX.3 klein (2026-12-08)

FLUX.2 klein と同じ型で、初回に端末で変換する (`flux3klein.ConvertQNN`、model-recipes.yaml の `qualcomm.convert`)。他のチップと同じく文からの生成だけ。QNN との違いは `internal/imagegen/flux3klein/qnn.go` にあり (Core AI の版はハッシュしない)、共有のファイル (`mil/config.go`、`mil/dit.go`、`pipeline.go`) には Core AI の書き出しを変えないフックだけ (DiT のテキストと画像の mode ブロック、最初と最後の single の組の Core AI のプログラムを新旧のコードで書き、`metadata.json` の日付のほかバイト単位で同じ)。

- Core AI はテキストの長さ (80、160) と大きさごとの関数を持つ。HTP ではそれぞれ重みを持つことになるので、プログラムは行を固定する: テキストはいちばん長い 160 行 (`QNNTextRows`。Qwen3-VL、context_embedder、テキストの mode ブロック、single ブロック)、画像は 4096 行 (`dit_rows`、`mil.Dit` の `Fixed`)。80 行のプロンプトは 80 行目から後ろのテキストのキーを、絵のパッチの後ろの画像のキーをマスクで外す (`QChunk` の入力 `mask`)。Qwen3-VL は因果で、空きはプロンプトしか見ないので、80 行の関数と同じ計算になる。行を詰めるのは `qnnProgram`。マニフェストは大きさとテキストの長さの全部の組を持ち、プログラムは同じファイル
- CPU のインタプリタで、固定の行のプログラムが diffusers の参照と相対誤差 3.3e-4 (行を詰めないものと同じ。`TestDitFixedRows`)
- 書き出し 9.3 GB (34 本): Qwen3-VL (int8、4 層ずつ 8 本)、DiT (int8、テキストと画像の mode ブロック、single 4 ブロックずつ 7 本)、VAE (FLUX.2 の。大きさごとに 2 本、最適化 1)
- FLUX.2 klein と Ming で出た fp16 のあふれ (注意の射影、norm の 2 乗) は出なかった: FLUX.3 の射影は既に 1/32 で出す (`DitScale`)

### 速さ (Snapdragon X2 Plus、コンパイル済み)

| | 時間 |
|---|---|
| 1024 × 1024 の 1 枚 | 4 分 10 秒: 文 18 秒、16 ステップ 3 分 46 秒 (1 ステップ 14.2 秒)、VAE 23 秒 |
| 初回 | 変換 40 秒、Qwen3-VL 約 5 分、DiT 約 40 分 (1 本 3〜7 分)、1024² の VAE 10 分 |

AMD は 1024² で約 1 分 45 秒、M3 は約 2 分。

### まだ

- DiT の 9 本のうち 6 本を持ち、残りを毎ステップ読む (`QNNHeldGroups`): 1 ステップの読み込みを減らす
- 編集 (他のチップにもまだない)、`qnn-ARCH` のパッケージ

## 17. Qwen4-35B-A3B (2026-12-09)

注意と専門家で切ったプログラム (`qwen4` の `paged.go`、[llm-qwen.ja.md](llm-qwen.ja.md)) を HTP で動かし、専門家は CPU で (`internal/lowbit` の 2・3 ビット、models.yaml の `experts`)、注意と indexer はホストで動かす。部品は int8 と 16 ビットの活性化 (model-recipes.yaml の `qualcomm.convert`)。1 トークンのプログラムと 128 トークンのプロンプトのプログラム、それぞれ 51 パート。

### HTP で直したこと

- **減衰の exp が Inf**: Gated DeltaNet の減衰 exp(G) で、層 1 の G が 1 トークンで -112.9 になり、HTP は 1 ヘッドで 0 でなく Inf を返した。状態が Inf と NaN になり、答えは意味のないトークンの列だった。3 節の `exp` の不具合と同じもので、-1e4 より手前でも起きる。`qnnlower.ExpFloor` に Qwen4 を加えた。直した後、1 トークンのプログラムの 51 パートは CPU と最大 1.6 % (`TestPartsAgainstCPU`、`step_valid` は 1 で)
- **プロンプトのプログラムのコンパイルが落ちる**: ブロックの出力を 4 本の流れに重みを掛けて足す形 (出力を 4 つ concat した写し (1, s, 4, d) × 重み (1, s, 4, 1)) が線形層の後ろにあると、HNRD 2.41 の `QnnGraph_finalize` が 128 行でアクセス違反で落ちる (1 行では落ちない)。写しを作らず (1, s, 1, d) × (1, s, 4, 1) のブロードキャストにする (`qnnlower.StreamsBroadcast`、`findStreamCopies`)。`TestStreamsInject`: copies、rows (流れを行に)、tile は落ち、broadcast だけが通る
- **小さなヘッドの RMS norm**: 転置の後の RMS norm は、ヘッドが 4 と 32 で複数行のとき誤る (相対誤差 0.7〜30)。128 (このモデルの 32 × 128) は 1〜32 行で正しい (`TestHeadNormAfterTranspose`)。小さな合成のモデルの検査はヘッドを 128 にして行う (`qwen4.TestQNNPaged`: 密な文脈まで 0.9 %、その先は indexer の選ぶグループが入れ替わり 10 % 以内、次のトークンは全一致)
- fp16 の 2 つのプログラムは一緒に載らない (重みを写せず、ドライバのコンパイラが落ちる)。int8 なら載る

### 較正

- CPU の較正 (`calib.MeasureRouted`) は、パートの名前付きの出力 (`hc_res_N` など) を後のパートに渡し、トークンの行に n-gram の行を足す
- インタプリタは走らせたパートの重みを float32 で持ち続け、51 パートでプロセスが 21 GB になり、32 GB の機械で専門家の横に収まらなかった。重みが float32 でメモリの 1/4 を超えるモデルは、パートを実行のたびに開いて閉じる (`cpuProgramReopened`): 8.9 GB、7 分 22 秒、値は同じ
- 専門家は実行時と同じくメモリに応じて置く (固定しないと、Windows では 17 GB を 1 ページずつ読み直し続けた)

### 速さと精度 (Snapdragon X2 Plus 32 GB、温まった状態)

| 部品の形式、専門家 | fp16 に対する KL (英文 / Go / 日本語) | top-1 | プロンプト | 生成 |
|---|---|---|---|---|
| fp16、3 ビット (1 トークンのプログラムだけ) | — | — | 1.3 トークン/秒 | 4.7 トークン/秒 |
| **int8 (較正つき)、3 ビット** | 0.029 / 0.005 / 0.027 | 94〜97 % | 80 トークン/秒 (1457 トークン 18.3 秒。128 行。今の 32 行は 68 トークン/秒) | 6.3〜7.7 トークン/秒 |
| int8、2 ビット、KV int4 (16 GB の構成、32 GB の機械で) | 未計測 | — | — | 6.8 トークン/秒 |
| int8、MXFP4 (`--memory 48`) | — | — | — | 4.2 トークン/秒 |
| int4 (行ごとのスケール、較正なし)、3 ビット | 2.64 / 0.37 / 2.62 | 44〜85 % | 68 トークン/秒 | 10.0〜10.7 トークン/秒 |

- KL は `chain` の `TestQNNKL` (3 つの文 × 128 トークン、n-gram の行つき)。int4 は使えない。int8 を採る
- 1 ステップ 136 ms の内訳 (int8、3 ビット、`BONSAIAI_PROFILE`、`BONSAIAI_DEV=timing,moe.time`): NPU の部品 51 回で約 73 ms (Gated DeltaNet の層は 1.4〜2.5 ms、状態 1 MB を出し入れ。注意の層は 0.5〜1 ms、頭 4.8 ms)、専門家 40 層で約 53 ms (1 層 1.32 ms)、ホストの注意 10 回で約 15 ms
- MXFP4 の専門家は 1 層 2.85 ms で 3 ビットより遅い。32 GB は models.yaml のとおり 3 ビット
- 初回のコンパイルは 2 つのプログラムで約 32 分 (128 行のプログラムが 29 分。32 行なら 5 分で、合わせて約 8 分)。コンパイル済みの読み込みは 20〜30 秒
- 同じモデルは AMD で 5.8〜7、M1 で 9.1 トークン/秒

### 16 GB (32 GB の機械で 16 GB をロックして、2026-12-09)

16 GB を `VirtualLock` で持つプロセスを横に置き、専門家の置き方を 15.6 GB の機械のものにして (`BONSAIAI_DEV=moe.physical=15.6`、`BONSAIAI_MEMORY=16`) 測った。ほかのアプリと Windows が約 5.7 GB 使う状態。

| プログラム | 結果 |
|---|---|
| 2 つ (1 トークンと 128 トークン) | 2 つ目の読み込みで空きが 0.2〜0.3 GB になった (16 GB のロックで 2 回、14 GB のロックで 1 回。14 GB では 2 つ目の読み込みに 5 分 55 秒)。そのあと機械が落ちたが、蓋を閉じたときの動作がスリープに戻っていて、スリープへの移行 (バグチェック 0x19C は電源の移行の監視) が原因の可能性がある。答えまで走った記録はない |
| 1 つ (生成するプログラムがプロンプトも読む) | 動く。温まった状態で生成 3.6 トークン/秒、プロンプト 31 トークン 8.7 秒。再起動の直後は 1.6〜2.5 トークン/秒。空きは最小 0.5 GB |

- 16 GB では 2 つ目を載せる余地がない: レシピの `prefill_from: 24` で、24 GB 未満の機械は指定のないかぎり 1 つにする (`chat.PrefillFor`)
- 1 ステップ 257 ms のうち専門家が 1 層 4.33 ms (32 GB では 1.3 ms): 固定は 3.8 GB (実行の 75 %)、残りはページキャッシュに入りきらずディスクから読む
- プロンプトは 1 トークンずつなので長いプロンプトは遅い (1000 トークンで約 5 分)。まだ: 1 つのプログラムを 8 トークンずつにする (PLaMo 3 Translate 8B の形)、2 つのプログラムの重みの共有

### プログラムが持つメモリ (2026-12-09)

HTP が持つ分はどのプロセスのものでもない (ドライバとの共有メモリ)。システムのコミット済みの量で測る (ロックなし、専門家は固定せず `moe.wire=0`)。

| 読み込んだもの | コンパイル済みの大きさ | コミット済みの増加 |
|---|---|---|
| 1 トークンのプログラム (51 パート) | 2.30 GiB | 約 +3.4 GB |
| プロンプトのプログラム (51 パート。頭は 1 トークンのものを使う) | 1.92 GiB | 約 +6.6 GB (128 行でも 32 行でも同じ) |
| 2 つとも | | +10.3 GB。うち全プロセスの private は +1.0 GB、非ページプール +2.2 GB |

- パート 1 つ (context) は、中身の大きさと別に約 33 MiB を取る (`TestPartsMemory`: binary 17.5 MiB のパートで +49 MiB、47 MiB で +81 MiB、71 MiB で +107 MiB)。パート 102 個と注意のプログラムで約 3.6 GiB
- 余分の約 3 GB は、2 つ目のプログラムで HTP のプロセス領域 (PD) が 2 つになることから来る。1 つのテストのプロセスに部品を読み続けると (`TestPartsMemory` の `_KEEP`): プロンプトのプログラムの 50 部品だけで +4.1 GiB、1 トークンのものの 50 部品だけで +3.1 GiB、両方 100 部品で +9.2 GiB。最初の 50 部品は PD 0 に入り、そのあとは PD 0 で 45 回断られて (err 1002 と 5005) 次の PD に入り、そこからは 1 部品ごとに約 85 MiB 増える。共有メモリ (`qnn.shared=0` でも同じ)、KV の予約 (`qnn.reserve=0` でも同じ) は関係ない
- プロンプトの行数は効かない: 32 行にしても同じ。32 行は 1457 トークンを 21〜22 秒 (128 行は 18.3 秒)、初回のコンパイルは 5 分 (128 行は 29 分): レシピの `prompt_rows: 32` にした
- まだ: 複数のグラフを 1 つの context に (固定の分を減らす)、プロンプトのプログラムの残りの 2.5 GB

### 生成を速くする (2026-12-09、[amd-flm.ja.md](amd-flm.ja.md) の考えから)

| 変更 | 1 プログラム (16 GB の形) | 2 プログラム | 1 トークンのエネルギー |
|---|---|---|---|
| 前 | 8〜10 トークン/秒 (回によって 12) | 6〜9 | |
| **注意のプログラムを部品より先に読む** (`chain` の `loadAttnSet`、HTP だけ、`BONSAIAI_DEV=chain.attnfirst=off` で前の順) | **12.1〜13.6** | 8.5〜9.8 | 1.22〜1.29 J (システム) |
| さらに専門家の CPU のワーカーを眠らせない (`mxfp4.spin=300,mxfp4.workers=4`) | 16.1〜16.3 | 11.7〜11.9 | 2.07〜2.10 J。CPU が約 15 W |
| **`bonsaiai-chat --boost`** (設定 `boost: on`): NPU は burst (`PowerPerformance`)、ワーカーは 300 µs 待つ (`chat.Config.Boost`、`mxfp4.SetSpin`) | **18.4〜18.5** | | 1.85〜1.96 J (既定 1.32 J) |

- 原因: HTP は context を空きのある最初のプロセス領域に入れる。部品 51 個の後に読んだ注意のプログラム (生成では 512 キーの `attn512-single2` を 1 トークンに 10 回) が次の領域に入ると、呼び出しのたびに領域をまたいで 1 回 2.4〜4.8 ms (同じ領域なら 0.2 ms)。どちらに入るかは読み込みの時の空きで決まり、回によって速さが 8 と 12 トークン/秒に分かれていた
- ワーカーを眠らせないと専門家 1 層は 0.88 → 0.26 ms で、ステップ全体も縮む (NPU の呼び出しの間の CPU も速い)。待つ時間は 100 µs でも 5 ms でも同じ速さで、エネルギーは 1 トークン +65 %。既定にせず、`--boost` で選ぶ。既定の投票はもともと RPC のポーリング (6 節)
- 専門家の CPU のカーネルは遅くない: 3 ビットの 1024 × 2048 の行 1 スレッド 76 µs、MXFP4 47 µs (`internal/lowbit` の `BenchmarkRows`)。生成の 1 層 1.3 ms の大半はワーカーの起き上がりの待ち (中央値 0.52 ms、平均 1.48 ms、p90 4.3 ms)。MXFP4 の専門家が遅かったのは (`--memory 48`) 17 GB が固定に入りきらなかったため
- プロンプトの専門家はもう塊をまとめて CPU で回している (`decode` の波、`chain` の `runMany`、`moe.pipe`)。1 トークン 1 層 0.17 ms で、`moe.pipe` 4 と 16 で同じ。CPU の時間で約 10 秒だが NPU と重なっている (`moe.pipe`)
- 低ビットの形式の複数行のカーネル: 行を一度 int8 (k×レベル) と 32 要素ごとの倍率に展開し (`lowbit` の `DecodeI8`、NEON)、8 本ずつのベクトルと SMMLA で掛ける (`mxfp4.RowsI8`、`mmI8NEON`)。1 つの層の専門家に 6 本以上のベクトルが来るとき (`experts` の `runJobsI8`、`BONSAIAI_DEV=moe.i8mm=off` で前の `Rows4`)。16 本で Q3 585 → 250 µs、Q2 523 → 230 µs (`BenchmarkRows16`)。ただし今の Qwen4 のプロンプトは速くならない: 1457 トークンで 20.7 → 19.7 秒。プロンプトの律速は NPU の部品 (32 行の 1 ステップ 280 ms のうち 265 ms、46 ステップで約 13 秒) で、専門家はその裏で動いている。効くのは専門家が前に出るとき (128 行のプロンプトのプログラム、NPU の部品が速くなったあと)
- プロンプトの NPU の時間 (1457 トークンで 10.9 秒) は、Gated DeltaNet の層の部品が 30 層 × 46 回 × 約 6.5 ms で約 9 秒。delta rule を 32 行 1 塊にして三角の連立を倍化で解く形 (積が逐次の 28 回から 9 回に) は、実物の形の部品で 5.37 → 4.98 ms (−7 %、全体で約 0.5 秒) で採らなかった: 時間は約 210 の演算と 1 MB の状態の読み書きに広がっている。行の多いプログラムの方が効く: 128 行は 1457 トークン 18.3 秒 (32 行は 21 秒) で、メモリは同じ。32 行にしたのは端末での初回のコンパイル (29 分 対 5 分) のためで、QAIRT でオフラインに作るパッケージでは 128 行がよい
- プロンプトの CPU の側 (2026-12-09): 1457 トークンの 21 秒は、NPU のステップ約 12.6 秒と、それに重ならない CPU の約 8.5 秒だった。エンジンの CPU のプロファイル (`BONSAIAI_DEV=engine.pprof=FILE`) で 2 つ:
  - n-gram の行を 1 トークンずつ順に計算していた (`chat` の `rows`)。1 トークン 16 行を 10.9 GB の表からランダムに読み、ディスクの読みを 1 つずつ待っていた (8.8 秒が `mxfp4.Dequantize` に見えた)。32 トークンずつ並べる (`ctxRowsAtOnce`、`llm.ContextRows` は並行に呼べる)
  - SMMLA の経路 (`runJobsI8`) は、1 回の全部の専門家が 6 本以上のときしか使っていなかった: 専門家ごとに分ける
  - 21 → 14.6〜15.6 秒 (約 95 トークン/秒)。`moe.pipe=16` で 14.8 秒、SMMLA なしでは 17.7 秒。残りはほぼ NPU のステップ
- MTP の下書きはまだ: Go の Qwen4 に MTP の層がなく、派生チェックポイントが `mtp.` を落としている。AMD では 5.8 → 6.9 トークン/秒

### まだ

- 16 GB の実機での計測 (上は 32 GB の機械で 16 GB をロックして塞いだもの)
- `qnn-ARCH` のパッケージ (版なし)、生成の残りの時間 (専門家 1 層 1.3 ms、Gated DeltaNet の層の部品)
- 準備の先読みは、派生チェックポイントから変換するモデルの bf16 のリリース (117 GB) を取らない (`chat.FetchConvertInputs`)

## 18. FrogNano-4B (2026-12-12/13)

Qwen3.5-4B の構造 (`qwen35`: Gated DeltaNet の層 24、全注意の層 8) を HTP の整数の経路で (model-recipes.yaml の `qualcomm.convert`: int8、633 の linear を 11 分で較正)、注意で分けて、MTP の層の下書きつきで動かす。`qnnlower.ExpFloor` に `qwen35` (減衰の exp。Qwen4 と同じ)。

### 速くしたこと (Snapdragon X2 Plus 32 GB、600 トークンの答え)

| 変更 | トークン/秒 |
|---|---|
| 最初: 1 回 8 行のプログラム、MTP の層は fp16 で 248320 行の出力層も HTP | 10.1〜12.9 |
| MTP の層の出力層を CPU に。隠れ状態を Mac と同じく `DraftScan` で採点 (`chat.mtpHostHead`): 下書き 1 つ 31 → 11 ms | 11.8 |
| Gated DeltaNet の状態のホストでの再生 (`qwen35.ReplayState`) を NEON に (`vecops.DecaySub`、`AddScaled`)、全層を同時に (`decode.replay`): 1 分あたり CPU 12 → 5 秒 | 12.5 |
| 1 回 4 行のプログラム (`draft: 4`。MTP の層の下書きは最大 2): 1 ステップの 9 部品 92 → 65 ms。3 行は遅い | 15.4〜15.7 |
| 表のファイルを 1 ページずつ先読みし、ワーキングセットに固定 (Windows の `safetensors`): 数秒ごとにワーキングセットが削られ、トークンの行が毎回ページフォールトだった (2 分のうち 4.7 秒) | 18.6〜19.6 |
| パッケージ (qnn-v81)、機械が空いているとき | コード 20.3〜23.3、文章 17.5〜18.7 |
| プロンプトのプログラムのデルタ則を 64 行のチャンクで (`qwen35.deltaRuleWide`。Qualcomm AI Hub の Qwen3.5 に倣う: チャンクをバッチの軸に、(I + N)^-1 を帯の種と積で 1 回解く、状態との積はチャンクに 1 回。`llm.GraphNPU.DeltaChunk`)、パッケージの A/B を 4 回ずつ、電源は最適なパフォーマンス | 2512 トークンのプロンプト 7.75 → 6.4 秒 (部品 25〜29 → 18〜26 ms)。生成は変わらず 22〜26 トークン/秒 |

4 行のステップ: 9 部品が 4.9〜5.4 ms、出力層 10.3 ms、注意 8 回 0.8 ms、下書き 2 つ 10.7 ms (MTP の層の 3 プログラム)、ホストが 2 割ほど。2508 トークンのプロンプト: 5.9〜6.0 秒 (1 回 128 行、1 回の 9 部品 32〜36 ms)。

### メモリ

システムのコミット: 2 つのプログラム (プロンプトを読むもの) で 15.3 GB、生成のプログラムだけで 9.2 GB (プロンプトを 1 回 4 トークンで読む: 443 トークンを 7.7 秒)。レシピの `prefill_from: 24` で 24 GB 未満はプログラム 1 つ (Qwen4 と同じ)。2 つ目のプログラムの部品は HTP の 2 つ目のプロセス領域に入る (17 節)。

### 試して採らなかったこと

- 3 行のプログラム (15.3 トークン/秒、4 行は 15.7)、較正なしの int8 の MTP の層 (part1 2.3 → 5.3 ms)、`DraftScan` のクラスタを減らす (受理 298 → 244、約 600 中)
- 256 行のプロンプトのプログラム: グラフのメモリが用意できず (`Failed to map buffer`、PD 0 が満杯)、コンパイルが 1 時間を超えた
- デルタ則のチャンクのほかの形: 三角の連立方程式をただ倍々で解くと fp32 でも値が壊れた (N の冪が打ち消し合う。Qualcomm の種の帯がそれを防ぐ)。全チャンクの連立を 1 つのブロック対角の行列にすると部品 33 → 50 ms (積が 8 倍)。16 行のチャンクを順の級数で解くのは 8 行より速くない。広い形を 4 行の生成のプログラムに使うと遅くなった (21.6 → 13.9 トークン/秒): そちらは 8 行のチャンクのまま。fp16 で 64 行のチャンクと帯の解法は 0.21 % (8 行 0.17 %)、同じトークンの繰り返しで 0.32 % (0.31)
- 切ったグラフ (`TestCutTimes`) では部品の時間がデルタ則の連鎖にあったが、実行時の電力の投票なしでコンパイルされ 73 ms (実行では 33 ms) なので、int8 の部品の内訳は分からない。ドライバは演算ごとの時間を出さない (2 節)

### まだ

- プロンプト: ここで約 390 トークン/秒 (2512 トークンを 6.4 秒)、M2 で約 540、AMD の NPU で約 1650 (FastFlowLM のカーネル)、Qualcomm 自身の Qwen3.5-4B は Snapdragon X2 Elite で 2122 (llama.cpp の `ggml-hexagon`、GenieX。手書きの HVX/HMX のカーネル)。演算ごとの時間 (QNN の詳細なプロファイル、optrace) があれば部品の内訳が分かる。`ggml-hexagon` の上の実行系が大きな一歩
- 測定はぶれる: 電源を最適なパフォーマンスにして再起動すると 22〜26 トークン/秒、同じパッケージがその前、エンジンを強制終了したあと数時間は 13〜14 (それより前は 20〜23)。続けて測る前に再起動し、A と B を交互に
- 2 つのプログラムで重みを共有 (1 つのコンテキストに複数のグラフ)。16 GB でもプロンプトを 1 回 128 行で読めるようになる
- Snapdragon での agentbench、`qnn-v73` のパッケージを Snapdragon X で動かすこと
