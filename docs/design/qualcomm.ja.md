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
| context の保存と読み戻し | 通る (context blob 3.3.3)。読むときに `QnnContext_validateBinary` で確かめ、通らなければコンパイルし直す |

- コンパイルしたばかりの context をそのまま走らせると、あとのグラフの重みが割り当てられないことがある ("Could not allocate persistent weights buffer"、そのあと `GRAPH_DOES_NOT_EXIST`)。コンパイルしたら binary から読み戻してから走らせる。それでもモデルをコンパイルする間は `Failed to map buffer` がログに出る (読み戻すと動く)

## 3. 数値の落とし穴

- HTP の `exp` は e^7 より上で 5 % ずれ、Qwen3-0.6B は 4 層で NaN になった。`blocks.SiLU` を x · `Sigmoid(x)` で下ろす
- MIL の RMSNorm (二乗の平均の列) は、ヘッドの norm の平均 (6e-6) が fp16 の正規数より下で 1 % ずれた。QNN の `RmsNorm` で下ろす
- 整数の経路 (16 ビットの活性化) は、範囲の大きい活性化に弱い。Qwen3-0.6B には 6388 があり KL 0.12 / 0.61 で落ちるので fp16 のまま。LFM3 の系統だけ int8 (model-recipes.yaml の `qualcomm.convert`)
- LFM3-1.7B は 4 ビットの重みを保たない。MLP を行ごとの int4 で KL 1.99、g128 でも 0.68、1 層でも 0.08。重みが既にガウスに近く、Hadamard 回転も効かない。出力層だけ int4 でも KL 0.015 → 0.035 で速くならない
- 1 層の誤差は fp16 で 2e-4、int8 と int4 で 3.5e-4 (符号ではなく HTP の演算の誤差)

- gpt-oss-20b の残差は 41540 に達する (プロンプトの最初のトークンで、層 6 の専門家の出力)。そのとき HTP の fp16 の演算が 2 つ壊れる。部品ごとに CPU のインタプリタと比べて見つけた (`TestPartsAgainstCPU`: `BONSAIAI_TEST_QNN_PARTS_OUTLIER`、`_QK`、`_CAUSAL`、中の値は `_EXTRA`):
  - ノルムの前の x / (max|x| + c): HTP は 128 行を逆数で割り、1/41536 は fp16 の正規数を下回って行が NaN になった (約 2 万から。1 トークンのプログラムの 1 行は保った)。x · rsqrt(d) · rsqrt(d) に下ろす
  - 注意の -1e4 でマスクしたスコアの exp: q と k が大きいと (広がり 4 と 20) Inf になり、l と o が NaN。exp(max(x, -64)) に下ろす (fp16 では同じ)
  - どちらも gpt-oss だけ (`qnnlower.RootDivide`。プログラムの metadata、metadata のない注意と mass のプログラムは説明の先頭のモデル名で判定)。ほかのモデルのコンパイル済みのプログラムは変わらない。コンパイルキャッシュの鍵に入る (`rootdivide`)
  - 直す前は、プロンプトを 1 回で読むと NaN がキャッシュに入り、答えは同じトークンの繰り返しだった。1 トークンずつのプログラムは正しかった (「The capital of Japan is」→「 Tokyo.」)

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

- 量子化の重みが得になるのは、コンパイラの最適化の段階 3 のときだけ (fp16 の活性化のとき)。整数の経路は段階 3 でさらに速くなる (LFM3-1.7B の短い答え 36.4 → 42.9〜44.1 トークン/秒)
- 1 つのプログラムが大きな塊の注意を 1 回で読むより、短い塊のプログラムを並べるほうが速い。いちばん短い塊は 512 (`GraphNPU.ShortestChunk`: 8192 だけで 11.1、512 から 15.3 トークン/秒。256 も同じ)

### 混合専門家: 選んだ専門家の重み (2026-12-03)

トークンの専門家はホストが選ぶ (llm.Routed) ので、HTP は実行時に知る重みを読むことになる。HNRD 2.41 の標準の HTP (自前の DSP コードなし) では、どの方法もグラフに持った重みの速さで読めなかった。LFM2-8B-A1B の形: 専門家は 2048 × 1792 の SwiGLU (int8 で 11 MB)、1 トークン 32 個から 4 個。1 行 (生成の 1 トークン)、最適化の段階 3、RPC ポーリング (`internal/qnn` の `TestDynamicExperts`、`TestSwitchedExperts`)。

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
| CPU、MXFP4 (`experts.Host`、NEON、8 コア以上) | 0.29〜0.40 ms | | 22 層で 1 トークン 6.3〜8.9 ms。128 行の 1 層は I8MM (SMMLA) で 10.5〜11.9 ms、なしで 21〜27 (`TestHostTimeLFM2`) |

グラフに持った E 個から 1 個を選ぶ: 候補の出力を、専門家の番号 (入力) との `ElementWiseEqual` と `ElementWiseSelect` で選ぶ。

| グラフの設定 | E 8 | E 32 |
|---|---|---|
| 専門家 1 個だけ (下限) | 0.33 ms | 0.35 ms |
| 全専門家の和 (全部読む) | 1.76 ms | 6.14 ms |
| `ENABLE_PREDICATION` (19) | 0.82 ms | 2.01 ms |
| どちらもなし、または `ENABLE_SWITCHED_OPS` (23) だけ | finalize で `MEM_ALLOC` | |

プロンプトの行 (2026-12-03、`TestDynamicExperts` の QV_HIK、QV_ROWS): 全専門家をグラフに静的に持つ、int8。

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

- lowering を変えたら `qnnlower.FormatVersion` を上げる (コンパイルのキャッシュとパッケージの鍵に入る)。パッケージの中身が変わったら `models.NAME.qualcomm.version` も (`TestQualcommVersions` が見る)

## 6. 実行時の設定

| 設定 | 既定 | 変える | 分かったこと |
|---|---|---|---|
| 性能の投票 | RPC を最長 4 ms ポーリング、クロックはドライバ任せ (`qnn.PerfPoll`、`PollMicros`)。`PowerPerformance` は burst | `BONSAIAI_DEV=qnn.perf=burst\|poll\|burst-nopoll`、`qnn.poll=US` | burst の効き目の大半はポーリング (クロックだけでは 21.3 → 23.4)。ポーリングは CPU のコアを 1 つ回す (3〜4 W) が、1 トークンのエネルギーはばらつきの中 |
| コンパイラの最適化の段階 | 3 (`qnnbackend.OptLevel`、`DefaultOpt`)。端末のコンパイルと `Prebuild` で同じ | `BONSAIAI_DEV=qnn.opt=N` (0 はドライバ任せ) | 初回のコンパイルが長い (2 つのプログラムで 1 分 37 秒) |
| 共有メモリ | 入出力を HTP と共有 (`qnn.Shared`: ドライバの `libcdsprpc.dll` の `rpcmem_alloc` (heap 25、flags 1) と `rpcmem_to_fd` を `QnnMem_register` で ION として)。使うグラフのコンテキストすべてに登録 (`Shared.Register`) | `BONSAIAI_DEV=qnn.shared=0` で写す | 写しは元々安い。注意の塊を生成用とプロンプト用の両方が写さずに読む: 128 行の注意 60 → 52 ms |
| コンパイルのキャッシュ | context binary (`.qnn`、`.qnn.json`)。鍵は `bonsaiai-qnn-v1`、`FormatVersion`、プログラムの digest (`qnn-ranges.json` を含む)、窓口の build id、HNRD、HTP のアーキテクチャ、最適化の段階 | | LFM3-1.7B の起動 1 分 06 秒 → 12 秒 |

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
| `internal/qnn` のテスト (`BONSAIAI_TEST_NPU=1`) | `TestWeightBandwidth`、`TestQuantBandwidth`、`TestQuantVariants` (`QV_ROWS`、`QV_OPT`、`QV_PERF`、`QV_ONLY`)、`TestA16Weights`、`TestMLPPaths`、`TestAttentionParts`、`TestElementwiseShapes`、`TestShared`、`TestMatMulHNRD` |
| `internal/qnn/qnnlower` のテスト | `TestA16KL`、`TestQuantKL` (HTP の fp16 に対する KL)、`TestGatedMLPSame`、`TestAttentionSpeed`、`TestOpList` |

## 9. 今の数字 (LFM3-1.7B、2026-12-02)

| | Snapdragon X2 Plus | M1 (Core AI) |
|---|---|---|
| 短い答え | 46.1〜46.7 トークン/秒 | 36.7 |
| 5.5K トークンの後 | 51.5 トークン/秒 | 41.6 |
| 5508 トークンのプロンプト | 5.0〜5.2 秒 | 4.2 秒 |
| fp16 に対する KL | 0.015 | |

int8 の重みと 16 ビットの活性化、`paged.Single`、最適化 3、ポーリング。

LFM2-8B-A1B (混合専門家、専門家は CPU: [moe.md](moe.ja.md)): 短い答え 42.7〜48.1 トークン/秒、5753 トークンのプロンプトを 17.5〜17.9 秒で読んだ後 32.7〜35.3、部品は int8 と 16 ビットの活性化 (2026-12-03)。

## 10. 採らなかったもの、まだのもの

詳しくは [performance.ja.md](performance.ja.md) の「まだ確かめていないこと」の Qualcomm。

- 8192 キーを 4096 の 2 つの塊で: 統合の log-sum-exp が高い (4 節)
- 出力層の int4、ロジットの top-k を HTP で、同じ入力の `Quantize` の共有: 速くならないか、ホストの時間が小さい
- 短い塊の注意を CPU で: bonsaiaid の中では NPU が動く間 CPU のクロックが下がり、1 回 1.5〜3.6 ms
- 要素ごとの演算を全部 `[1, 行, 1, n]` に: パートが速くならない
- まだ: 32K より長い文脈、2 つのプログラムの重みの共有、Snapdragon X (V73)、Linux、Snapdragon X2 Elite の省電力コア
