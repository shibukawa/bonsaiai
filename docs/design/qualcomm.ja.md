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
| `internal/qnn/qnnlower` のテスト | `TestA16KL`、`TestQuantKL` (HTP の fp16 に対する KL)、`TestGatedMLPSame`、`TestAttentionSpeed`、`TestOpList` |
| `internal/qnn/qnnlower` の画像のモデルのテスト | `TestImageOps`、`TestProgramParts` (`BONSAIAI_TEST_QNN_PARTS`: 任意のプログラムを HTP で回し CPU のインタプリタと比べ、時間も)、`TestGeluSpeed`、`TestImageAttention`、`TestImageHeads`、`TestLayerNormRange`、`TestLoadBinaryTime`、`TestImageRulesLeaveOthers` |

## 9. 今の数字 (LFM3-1.7B、2026-12-02)

| | Snapdragon X2 Plus | M1 (Core AI) |
|---|---|---|
| 短い答え | 46.1〜46.7 トークン/秒 | 36.7 |
| 5.5K トークンの後 | 51.5 トークン/秒 | 41.6 |
| 5508 トークンのプロンプト | 5.0〜5.2 秒 | 4.2 秒 |
| fp16 に対する KL | 0.015 | |

int8 の重みと 16 ビットの活性化、`paged.Single`、最適化 3、ポーリング。

## 10. 採らなかったもの、まだのもの

詳しくは [performance.ja.md](performance.ja.md) の「まだ確かめていないこと」の Qualcomm。

- 8192 キーを 4096 の 2 つの塊で: 統合の log-sum-exp が高い (4 節)
- 出力層の int4、ロジットの top-k を HTP で、同じ入力の `Quantize` の共有: 速くならないか、ホストの時間が小さい
- 短い塊の注意を CPU で: bonsaiaid の中では NPU が動く間 CPU のクロックが下がり、1 回 1.5〜3.6 ms
- 要素ごとの演算を全部 `[1, 行, 1, n]` に: パートが速くならない
- まだ: 32K より長い文脈、2 つのプログラムの重みの共有、Snapdragon X (V73)、Linux、Snapdragon X2 Elite の省電力コア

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
