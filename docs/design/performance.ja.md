# 性能

[English](performance.md)

改善ごとに何が得られたか、組み合わせるときに気をつけること、速さの上限とソフトウェアでまだ動かせるところ、まだ確かめていないこと。改善 1 つに 1 行。設計と測った値の全体はリンク先の topic の文書にある。

機械: Apple の数値は M1、M2、M3 (16 GB、macOS 27、Core AI) の Neural Engine で、書いたとおり。AMD の数値は Ryzen AI 9 365 (Strix Point、XDNA 2)。「生成」は 1 トークン、「プロンプト」はプロンプトを読む時間、「起動」は 2 回目以降の起動。GPU は使わない。

## ひと目で

### 言語モデル: Apple

| 変更 | 得られたもの | 代わりに払うもの | 詳しく |
|---|---|---|---|
| 層で分ける (1 パッケージ 1 GiB、1 部分 0.9 GiB) | ANE に収まる。RSS は約 1 部分 | | [apple-coreml.ja.md](apple-coreml.ja.md) |
| KV キャッシュ | 1 トークン 34 → 17〜21 ms (M3、LFM3-1.7B) | | [llm-engine.md](llm-engine.md) |
| 窓の層を輪に | 4K で −26 %。KV −43 % | | [llm-engine.md](llm-engine.md) |
| `SDPAGrouped` (まとめた注意) | 生成 −45 %、プロンプト −25 %。tile の写しなし | | [llm-engine.md](llm-engine.md) |
| 1 つのキャッシュに 2 本のプログラム (生成、プロンプト) | 860 トークンのプロンプト 35 秒 → 1.6 秒 | 重みが 1 回になるのは 1 本の `.aimodel` の関数にしたときだけ | [llm-engine.md](llm-engine.md) |
| 前のプロンプトをメモリで使い回す | 2 往復目から 0.1〜0.5 秒 | | [llm-engine.md](llm-engine.md) |
| ディスクのプロンプトの保存 | 7.9K トークン 14.6 秒 → 0.2 秒 | 1 本約 145 MB | [llm-engine.md](llm-engine.md) |
| 注意で分ける (`--paged`、既定) | 生成 1.3〜1.7 倍。文脈 262144。費用は使った長さに従う | 注意の層ごとに NE を 2 回呼ぶ: 全部が注意のモデル (Qwen3-0.6B) は分けないほうが 2〜4 倍速い (`llm.Unpaged`) | [llm-engine.md](llm-engine.md) |
| 注意の塊を kv ヘッドごとに (Core AI、`paged.Heads`) | M1: Qwen3-0.6B 30.3 → 32 tok/s。128 トークンの呼び出し 88〜91 → 85 ms | kv ヘッド 1 つのモデル (Gemma 4 E2B、PLaMo 3 0.8B) はまとめたまま | [apple-coreai.md](apple-coreai.md) |
| 2 段の注意 (`-sparse`) | 1 回の呼び出し 128K で −52 %、250K で −58 % (LFM3)。プロンプト −24 % / −44 % | 近似 (パスキーは保つ)。メモリ +1/8。64K で読むのが 1 割遅い | [llm-engine.md](llm-engine.md) |
| プロンプトを 1 回 128 トークン、ロジットは最後の行だけ (`LastRow`) | 16K で −20〜25 %。文書を読むのが −25 % | | [llm-engine.md](llm-engine.md) |
| Gemma 4 の KV を共有する層を最後の行だけ | E2B 16K 27.8 → 12.6〜13.2 秒、64K 205 → 94.6 秒 | | [llm-models.md](llm-models.md) |
| キャッシュを書く最後の層までのプロンプトのプログラム (`-kv-only`) | M1 の E2B: 4249 トークン 4.2〜4.6 → 2.4〜2.7 秒。重み 3.20 → 1.98 GiB | | [llm-models.md](llm-models.md) |
| ソフトキャップをホストで (`llm.LogitSoftcap`) | M1 で 1 歩 −2.3 ms (4 %)。出力層が全部 NE に | | [llm-models.md](llm-models.md) |
| `blocks.SiLU` (exp で書いた silu) | lut8 の KL が 2.5 分の 1 (LFM3 0.058 → 0.022)、PLaMo 3 −20〜40 % | 生成 +3 % | [apple-neural-engine.ja.md](apple-neural-engine.ja.md) |
| 重みの形式 lut4 / lut6 / lut8 | 1 回 1.81 / 2.65 / 3.49 ms。lut6 / lut8 の KL は lut4 の 1/6〜1/10 | バイト | [quantization.md](quantization.md) |
| lut の前の回転 (`llm.Rotate`、Qwen3.5 2B lut6、既定) | NE での KL 0.054 → 0.029。MTP ありで 45 → 52 tok/s (M2) | 初回に書き出し直し | [quantization.ja.md](quantization.ja.md) |
| プロンプトの検索の下書き | 課題全体で 1.2〜1.5 倍 (15.9 → 23.7 tok/s) | Q=8 の呼び出しは Q=1 より 13 % 高い | [llm-decoding.md](llm-decoding.md) |
| MTP の下書き、GDN の状態をホストで作り直す (`state-rows`) | Qwen3.5-0.8B (M1) コードで 26.1 → 43.8 tok/s、日本語 25.8 → 30.3 | NE に +0.27 GiB | [llm-decoding.md](llm-decoding.md) |
| 語彙の一部の MTP の出力層 (`HeadRows`、74272 行) | Qwen3.5-4B 17.4〜18.2 → 19.6〜20.1 tok/s。出力層 0.68 → 0.26 GiB | | [llm-decoding.md](llm-decoding.md) |
| 考える予算、繰り返しの検出 | 何分も回り続けるのを止める | | [llm-decoding.md](llm-decoding.md) |
| 塊の形の Gated DeltaNet (WY 形) | Qwen3.5-4B 1 歩 96 → 83〜89 ms。128 トークン 511 → 304〜344 ms。初回のコンパイル 15.8 → 7.0 秒 | | [llm-qwen.md](llm-qwen.md) |
| Mac のバックエンドを Core AI に | どのチャットのモデルも 2 回目の起動 0.7〜5.5 秒。Qwen3.5-4B 20.5〜21.9、E4B 20.3〜20.7 tok/s (M2)。2K のプロンプト 4.0 / 1.8 秒 | Mac ごとの初回のコンパイル | [apple-coreai.md](apple-coreai.md) |
| 重みの同じ部分を 1 本の `.aimodel` の関数に | NE が重みを 1 回だけ持つ (LFM3-1.7B 2.56 → 1.34 GiB)、+13 % | 初回のコンパイルは全部の関数の分 | [apple-coreai.md](apple-coreai.md) |
| 入力の配列を 1 回だけ作る、呼び出し側が直接書く | PLaMo 3 0.8B 25 → 38〜44 tok/s。LFM3-1.7B 3K トークンで 39.8 → 43.0 tok/s (M1) | | [apple-coreai.md](apple-coreai.md) |
| M1 では分けない 1 本を使わない (`chat.wholeSlower`) | M1: LFM3-1.7B 33.6 → 39.9、Qwen3-0.6B 20.2 → 30.3 tok/s | | [apple-coreai.md](apple-coreai.md) |
| 会話の短いうちは短い文脈のプログラム (`ringTiers`) | M1 の PLaMo 3 Translate 2B 12.9 → 19.0 tok/s | 初回のコンパイルが 2 倍 | [llm-models.md](llm-models.md) |
| PLE の表を層の切れ端ごとの int8 に | E2B の表 4.4 → 2.2 GiB。Mac のダウンロードは E2B 4.94 GB (チェックポイントは 10.2)。KL 0.00005 | なし: 速さと最大のメモリは同じ | [llm-models.md](llm-models.md) |

### 言語モデル: AMD

| 変更 | 得られたもの | 代わりに払うもの | 詳しく |
|---|---|---|---|
| 1 つの full ELF | 演算ごとの 0.46 ms の xclbin の切り替えがない | | [amd.md](amd.md) |
| デコードの演算子の切り替えを減らす (`QGEMVGlu`、`SandwichAdd`、`ShortConvStep`、状態の枠を直接、PLE をまとめる、QGEMV を 1 列 1 コアに) | LFM3-1.7B 11.2 → 17 tok/s、Gemma 4 E2B 7.7 → 9.7、E4B 5.5 → 6.4、Qwen3.5-0.8B 13.7 → 18.7、Qwen3.6 8.4 → 8.9 | KL はばらつきの中で同じ (LFM3 0.0642 → 0.0646) | [amd-llm.md](amd-llm.md) |
| デコードの 1 歩を 1 つの常駐の配列に (`GptOssStep`) | gpt-oss-20b 79.2 → 49.4 ms (20.2 tok/s)、読みの下限の 93 % | +1.06 GiB (0.67 は `Q8XDequant` で戻る) | [moe.md](moe.md) |
| プロンプトの塊の短い畳み込みを 1 つの演算子に (`ShortConvChunk`、`GdnConvChunk`) | LFM3-1.7B 16 トークン 443 → 386 ms。Qwen3.5-0.8B 343 → 259 ms | | [amd-llm.md](amd-llm.md) |
| プロンプトの MHA を 8 パイプラインで (`--mha-pipelines`) | 塊が 2〜5 倍速い。電力量 −66〜−83 % | 書き出し直し | [amd-llm.md](amd-llm.md) |
| プロンプトの塊 1024 (注意)、512 (GDN) | 2048 より −20 % | | [amd-llm.md](amd-llm.md) |
| 4 ビットの重み (`--q4`、注意は q8) | 生成 1.3〜1.6 倍。固定 1/2〜1/5 | KL はモデルで 0.009〜0.097 | [quantization.md](quantization.md) |
| 小さな Qwen3.5 の MLP を q6 に | 0.8B の GPL の KL 0.34 → 0.044。0.8B はホストの埋め込みと合わせて 1858 → 1069 MiB | | [llm-qwen.md](llm-qwen.md) |
| チェックポイントの MXFP4 のまま (mx4) | 1 重み 4.3 ビット。q4nx に丸め直すと KL 2〜3 倍だった | | [moe.md](moe.md) |
| PLE と埋め込みをホストに | E2B の固定 9.08 → 4.60 GB | | [amd-llm.md](amd-llm.md) |
| Gemma 4 の KV を共有する層をプロンプトの最後の行だけ | E2B のプロンプト 2.3 倍、E4B 1.7 倍 | | [amd-llm.md](amd-llm.md) |
| 窓の層は窓だけ読む | プロンプト −12 % | +12 MB。`chunkBarrier` が要る | [amd-llm.md](amd-llm.md) |
| 塔は使うときに読む | E2B の文だけのとき 2818 → 1826 MiB | 最初の画像 / 音声 +0.6〜0.7 秒 | [amd-llm.md](amd-llm.md) |
| `-idle` | 待つ間の固定 0 | 次の要求 0.8〜2 秒 | [amd.md](amd.md) |
| 下書きを 1 回で確かめる (`--verify 3`) | 3 行の確認がデコード 1.27 歩分。Qwen3.5-0.8B はプロンプトの検索で 1.15〜1.3 倍 | 制御コード +30 MB。q8 / q6 だけ | [llm-decoding.md](llm-decoding.md) |
| 専門家を置き場に (`--expert-places`) | gpt-oss-20b P=16: 固定 6.90 GiB、17.2 tok/s (全部: 12.22 GiB、20.2)。Qwen3.6 置き場 32 で 7.5 GiB、5.8〜6.0 tok/s (全部: 8.8〜8.9) | 置いていない専門家が選ばれたら写す | [moe.md](moe.md) |
| ホストのロジットと上位 k をベクトルのループで | gpt-oss の 201088 のロジット 1 トークン 1.33 → 0.23 ms | | [amd-llm.md](amd-llm.md) |

### 言語モデル: Qualcomm

Snapdragon X2 Plus (X2P42100、32 GB、NPU ドライバ 30.0.220.11010、HNRD 2.41、QnnHtp.dll 2.52)、MIL から下ろした fp16 のプログラム ([architecture.ja.md](architecture.ja.md) の Qualcomm)。

| 変更 | 得たもの | 代償 | 詳しく |
|---|---|---|---|
| コンパイルのキャッシュの context binary (`.qnn`、`.qnn.json`) | LFM3-1.7B の起動 1m06s (コンパイル) → 12 s | | [architecture.ja.md](architecture.ja.md) |
| burst の投票 (`qnn.PerfBurst`: `PowerPerformance`、または `BONSAIAI_DEV=qnn.perf=burst`) | bonsaiai-chat の LFM3-1.7B 15.3 → 23〜27 トークン/秒。8 × 4096² を 1 行: fp16 −9 %、int8 −25 %、int4 −36 % | 電力は測っていない。既定は DCVS をドライバに任せる | [quantization.ja.md](quantization.ja.md) |
| 512 の塊からの注意のプログラム (`shortestChunk`) | LFM3-1.7B、短い答え: 8192 だけで 11.1 トークン/秒 → 1024 から 14.5、512 から 15.3 (256 も同じ) | | [llm-engine.ja.md](llm-engine.ja.md) |
| コンパイルした context を走らせる前に binary から読み戻す | 1 つのプロセスでコンパイルしたモデルが動く (後のグラフの重みが割り当てられず "Could not allocate persistent weights buffer"、そのあと `GRAPH_DOES_NOT_EXIST` だった) | | [architecture.ja.md](architecture.ja.md) |
| 行ごとの scale の int8 / int4 の重み (`AXIS_SCALE_OFFSET`、`BW_AXIS_SCALE_OFFSET`)、最適化 3 でコンパイル | 層だけで: int4 は fp16 の 1.5 倍、burst で 2.4 倍。Qwen3-0.6B: burst で MLP を int8 にして 1 回 −10 % (13.1 に対して 11.8 ms) | 0.6B では int4 は使えない (KL 1.5)。最適化 3 でなければ fp16 より遅い | [quantization.ja.md](quantization.ja.md) |
| int8 の重みと 16 ビットの活性化 (A16W8: `Quantize`、`FullyConnected`、`Dequantize`)、範囲は変換のときに CPU で測る (`internal/llm/calib`、`qnn-ranges.json`)。LFM3 の `QNNFormat` を int8 に | bonsaiai-chat の LFM3-1.7B、burst: 23.4 → 40〜45 トークン/秒 (8 行の 1 歩 46 → 26 ms: パート 37 → 21.7 ms)。5509 トークンのプロンプトを 14.6 秒 (377 トークン/秒)、その後 30.3 トークン/秒。fp16 に対する KL 0.017 | 初回の変換が CPU で +2 分 (較正)。burst の投票なしでは 21 トークン/秒 (ドライバの DCVS が整数の経路のクロックを上げない) | [quantization.ja.md](quantization.ja.md) |
| 短い会話は 1 本のプログラム (cache N を中に持つ 1 パート。QNN のパートの上限 1 → 2 GiB)、その後は注意で分けたプログラム。開発用の切り替えで測り、その後消した: RPC をポーリングすると分けたプログラムのほうが速い (37.4) | 投票なしの LFM3-1.7B 21.3 → 31.9 トークン/秒 (512、1 歩の呼び出し 13 → 1)。システム全体で 1 トークン 389 mJ、どの設定より少ない | 重みをもう一組持つ (+1.8 GB、プロンプト用のプログラムも)。注意は毎回 cache 全体: 共有メモリで 512 / 1024 / 2048 が 33.8 / 32.4 / 27.9 トークン/秒。burst では 33.2: 1 回 24 ms が RPC のポーリングの最長 (9999 µs) を超える | [performance.ja.md](performance.ja.md) |

M1 との比較 (同じプロンプトと seed。`BONSAIAI_PROFILE=1` の 1 歩のパートと注意、注意はキーと値の書き込みを含む): 短い答えの 8 行の 1 歩のパート 21.6 ms (1.72 GB を約 80 GB/s) に対し 25.8 (1.30 GB を 50.5 GB/s)。5.5K トークンの後の 8 行の注意 1 歩 14.8 → 14.2 ms に対し 8.1。128 行のパート 104.6、注意 79 ms に対し 65 と 28。HTP が遅くする所は `qnnlower.CutOps` (N 個の演算で切ったプログラムの時間: HNRD は演算ごとの時間を返さず、詳細の段階で `QNN_GRAPH_ERROR_SET_PROFILE`) と `internal/qnn` のテスト (`TestAttentionParts`、`TestElementwiseShapes`、`TestMLPPaths`) で見つけた:
- 128 行 × 16 ヘッド × 8192 キーのキーにわたる `ReduceMax`: 約 22 ms。そのスコアへの要素ごとの演算は 1 回 4〜5 ms。Softmax と 2 つの積で 4.8 ms
- 128 × 7680 の fp16 の要素ごとの演算: [128, 7680] や [1, 128, 7680] で 330 µs、[1, 128, 1, 7680] で 70、[1, 16, 8, 7680] で 30。プログラム全体の値をそう (`[1, 行, 1, n]`) 並べてもパートは速くならなかった (29.8 → 28.9 ms): 採らなかった
- 活性化どうしの積 (注意の) は呼び出しごとに詰め直す: 8 行 × 8192 キーで 2 つの積だけで 1.4〜1.8 ms、16 MB を読むのは 0.2
| 入出力を HTP と共有するメモリに (`qnn.Shared`: ドライバの libcdsprpc.dll の rpcmem を `QnnMem_register` で ION として。グラフの `AllocInput` / `AllocOutput`。`BONSAIAI_DEV=qnn.shared=0` で写す) | 512 の 1 本のプログラムが何も写さない (以前は入力 9 MB、出力 2.9 MB): 31.3 → 33.8 トークン/秒。分けたプログラム 21.3 → 21.8、burst で 39.8 → 40.9。8 MB の入力だけで 1 回 0.57 → 0.30 ms | 別のグラフに渡した領域は今までどおり写す | |
| 答えの文をクライアントに別の goroutine で送る (`ai/text/engine` の `deltas`)。1 歩ごとの往復をやめる | 呼び出しの間のホストの時間 1 歩 8 → 5 ms (LFM3-1.7B、1 本のプログラム): 30.7 → 31.9、分けたプログラムで burst 39.4 → 39.8、投票なし 20.3 → 21.3 トークン/秒 | クライアントが断った文は 1 歩遅れて生成を止める (答えはそこまで切り詰める) | |
| 既定の投票は RPC を最長 4 ms ポーリング (`qnn.PerfPoll`、`PollMicros`。`BONSAIAI_DEV=qnn.poll=US`)、クロックはドライバ任せ。`PowerPerformance` は burst | 分けたプログラムの LFM3-1.7B: 短い答え 21.8 → 37.4 トークン/秒、5508 トークンのプロンプトの後 23.8 → 39.9 | CPU のコアがポーリング: 3〜4 W。システム全体の 1 トークンのエネルギーは実行ごとのばらつきの中 (402〜487 mJ、ポーリングなし 437〜446、burst 489〜527) | [performance.ja.md](performance.ja.md) |
| 列の全部を持つ 1 つの塊の注意を Softmax 1 つで (`paged.Single`: q にスケール、キーとの積、マスク、Softmax、値との積。m は 0、l は 1)、モデルの塊 (8192) まで全部の塊の大きさに。複数の塊にまたがる歩はモデルのプログラム (`decode` が `Program.Attn` を取る) | 128 行 × 8192 キー 47.7 → 10.4 ms、8 行 2.7 → 2.4。LFM3-1.7B の 5508 トークンのプロンプト 18.2 → 13.4 s | m と l は塊のものでない: 1 つの塊だけのプログラム | [performance.ja.md](performance.ja.md) |
| 64 行以上の呼び出しのゲートつき MLP を 16 ビット整数のまま通す (`qnnlower.findGatedMLP`: w1 と w3 を整数で出し、Sigmoid と積も整数、そのまま w2 に、Dequantize は最後の 1 つ) | LFM3-1.7B の 128 行: 1 層の MLP 4.67 → 1.38 ms。プロンプト用のパート 1 回 161 → 103 ms。5508 トークン 13.6 → 10.0 s | 8 行ではこの形のほうが遅い (パート 4.0 → 4.6 ms): fp16 のゲートのまま | [performance.ja.md](performance.ja.md) |
| 1 つの塊の注意の出力をそのままパートの入力に写す (統合しない、`decode.Session.attend`) | 128 行の 1 歩のホストの時間が約 30 ms 減る: 5508 トークン 10.0 → 7.5 s (734 トークン/秒、M1 は 1340) | | |
| HTP のコンパイラの最適化の段階 3 を既定に (`qnnlower.Optimization`。`BONSAIAI_DEV=qnn.opt=0` でドライバ任せ) | LFM3-1.7B: 短い答え 36.4 → 42.9〜44.1 トークン/秒、5.5K トークンの後 36.5 → 49.5〜50.4、5508 トークンのプロンプト 7.4 → 5.1 s (1080 トークン/秒)。1 トークンの NPU のエネルギー 短い 57 → 54.5 mJ、長い 70 → 46.4。KL は同じ (0.015)。fp16 のプログラムでは差がなかった | 初回のコンパイルが長い (2 つのプログラムで 1 分 37 秒) | [performance.ja.md](performance.ja.md) |
| 共有の領域を、それを使うグラフのコンテキストすべてに登録 (`qnn.Shared.Register`): キャッシュの塊を生成用とプロンプト用の注意のプログラムの両方が写さずに読む | 128 行の 1 歩の注意 60 → 52 ms。5.5K トークンの後 35.4 → 36.5 トークン/秒 | | |
| ずらしたタップの和 (LFM3 の短い畳み込み: 切り出し 7、積 7、和 6) を DepthWiseConv2d 1 つに (`qnnlower.findConvTaps`) | 128 行のパート 9.54 → 9.10 ms。全体で短い答え 46.1〜46.7 トークン/秒、5.5K トークンの後 51.5、5508 トークンのプロンプト 5.0〜5.2 s | | |
| `blocks.SiLU` を x · `Sigmoid` で下ろす | Qwen3-0.6B が正しくなる (HTP の `exp` は e^7 より上で 5 % ずれ、4 層で NaN) | | [architecture.ja.md](architecture.ja.md) |
| MIL の RMSNorm を `RmsNorm` で下ろす | ヘッドの norm の二乗平均 (6e-6、fp16 の正規数より下) 1 % → fp16 の範囲 | | [architecture.ja.md](architecture.ja.md) |
| 下書きが少ないときは生成のプログラムを 1 回 8 行でなく 4 行に (`qualcomm.convert` の `draft: 4`。MTP の層の下書き 2) | FrogNano-4B: 1 ステップの 9 部品 92 → 65 ms、12.5 → 15.7 トークン/秒 (3 行は 15.3) | | [qualcomm.ja.md](qualcomm.ja.md) 18 節 |
| MTP の層の出力層をホストに、隠れ状態を `DraftScan` で採点 (`chat.mtpHostHead`、Mac と同じ) | FrogNano-4B: 下書き 1 つ 31 → 11 ms (fp16 の 248320 行の出力層がそのうち 26) | CPU が下書きごとに int8 の索引の一部を読む | [qualcomm.ja.md](qualcomm.ja.md) 18 節 |
| Gated DeltaNet の状態のホストでの再生を NEON に (`vecops.DecaySub`、`AddScaled`)、全層を同時に (`decode.replay`) | FrogNano-4B: 生成 1 分あたり CPU 12 → 5 秒 | | |
| プロンプトのプログラムの Gated DeltaNet のデルタ則を 64 行のチャンクで (`qwen35.deltaRuleWide`。Qualcomm AI Hub の形: チャンクをバッチの軸に、帯の三角解法、状態との積はチャンクに 1 回) | FrogNano-4B: 2512 トークンのプロンプト 7.75 → 6.4 秒 (パッケージの A/B、4 回ずつ)。部品のコンパイルは 5 分でなく 1 分 | | [qualcomm.ja.md](qualcomm.ja.md) 18 節 |
| ディスクから写像した表を 1 ページずつ先読みし、ワーキングセットに固定 (Windows の `safetensors`。メモリの 1/8 まで) | FrogNano-4B: 15.4 → 18.6〜19.6 トークン/秒、文章 15.9 → 19.0 (Windows がワーキングセットを削った後、トークンの行が毎回ページフォールトだった) | 表がメモリに残る | [qualcomm.ja.md](qualcomm.ja.md) 18 節 |

今の位置: bonsaiai-chat の LFM3-1.7B (int8 と 16 ビットの活性化、burst): 短い答えで 40〜45 トークン/秒 (8 行の 1 歩: パート 21.7 ms、注意の呼び出し 6 回 2.1 ms、呼び出しの間のホスト 2.5 ms。`BONSAIAI_DEV=timing`)、burst なしで 21。以前 (fp16、注意で分ける、512 からの塊、下書き 7、burst): 短い答えで 23〜27 トークン/秒、7758 トークンのプロンプトのあとで 23.6。プロンプトは 19.3 s で読んだ (402 トークン/秒、1 回 128)。3.4 GB の読みの下限ぐらい (95 GB/s で 1 トークン 36 ms)。コンパイラの最適化の段階 (2、3) と下書きの有無は、実行ごとのばらつき (±3 トークン/秒) の中だった。Qwen3-0.6B を分けずに fp16、キャッシュ 128 / 512 / 2048: burst なしで 50.4 / 39〜41 / 16.2 トークン/秒。キャッシュは呼び出しのたびに client buffer で出し入れされる (15 / 59 / 235 MB)。

電力 (Snapdragon の Energy Meter のカウンタ `\Energy Meter(*)`: レールごとのピコワット時。LFM3-1.7B が 400 トークン答えた分から 1 トークン答えた分を引き、読み込みとプロンプトを除く。短い会話、AC 電源)。system のレールは機械全体で、待機の電力を含む:

| 設定 | トークン/秒 | NPU | メモリ | SoC | CPU (cluster 1) | システム | システム 1 トークン | NPU 1 トークン |
|---|---|---|---|---|---|---|---|---|
| 分けたプログラム、投票なし | 21.3 | 1.30 W | 0.62 W | 2.56 W | 0.19 W | 9.5 W | 446 mJ | 61 mJ |
| 分けたプログラム、burst | 39.8 | 3.15 W | 1.80 W | 9.22 W | 3.95 W | 21.1 W | 517 mJ | 77 mJ |
| 分けたプログラム、`poll` (RPC のポーリングだけ) | 36.5 | 2.08 W | 1.62 W | 8.00 W | 3.99 W | 19.0 W | 526 mJ | 57 mJ |
| 分けたプログラム、`burst-nopoll` | 23.4 | 1.91 W | 0.99 W | 3.80 W | 0.42 W | 12.3 W | 521 mJ | 81 mJ |
| 1 本のプログラム (512)、投票なし | 31.9 | 2.66 W | 1.33 W | 3.34 W | ~0 | 13.1 W | 389 mJ | 79 mJ |
| 1 本のプログラム (512)、burst | 33.2 | 2.95 W | 1.41 W | 5.18 W | 0.35 W | 14.9 W | 421 mJ | 83 mJ |

- burst の効き目の大半は RPC のポーリング (`configRPCPollingTime` 9999 µs): 呼び出しの終わりをホストがすぐ知る。ポーリングなしでは約 1.5 ms 遅れて起きる (attn512: ポーリングありで 1 回 0.35 ms、なしで 2.26)。ポーリングは CPU のコアを 1 つ回し続ける: 4 W。HTP のクロックだけ (`burst-nopoll`) では 21.3 → 23.4。`high` と `balanced` は何も変えない。
- だから 1 歩の呼び出しを減らす: 1 本のプログラムは 1 回。

RPC のポーリングの最長 (`qnn.perf=poll`、`qnn.poll`)、分けたプログラム、短い答え: 400 µs で 24.0 トークン/秒、10.0 W、1 トークン 415 mJ。1000 µs で 27.5、11.3 W、404 mJ。4000 µs で 37.3、17.5 W、462 mJ。5508 トークンのプロンプトの後: 投票なし 23.8 トークン/秒、437 mJ。4000 µs で 40.0、402 mJ。burst 39.2、527 mJ。system のレールは実行ごとに 10〜20 % 動く (同じ設定で 462 と 487 mJ)。NPU のレールは安定 (短い答えで 1 トークン 57〜61 mJ、長いと 70〜75)。

### Mac の MoE

| 変更 | 得られたもの | 詳しく |
|---|---|---|
| Core AI で経路つきの専門家 (`llm.Routed`) | LFM2-8B-A1B が動く。プロンプト 138 tok/s (1 行ずつなら 24) | [moe.md](moe.md) |
| 専門家を CPU で MXFP4 (`llm.HostRouted`)、丸ごと読む、プロンプトを部分の順に (wave) | M3 の Qwen3.6-35B-A3B: 11.0 tok/s、2602 トークンのプロンプト 21.5 秒、NE と合わせて 2.69 GB | [moe.md](moe.md) |
| gpt-oss-20b、専門家は CPU、予算まで固定 | M3 17.3 tok/s、1 トークン 0.52 J。M2 13.9 tok/s、0.50 J | [moe.md](moe.md) |
| 1 トークンの専門家: 活性化を NEON で (`f32.GLU`)、配列をトークンの間で使い回す | M2、合成の重みの gpt-oss-20b の 1 層、層の間 1.5 ms: 平均 1.51 → 1.39 ms、p99 6.7 → 5.9 ms (1 層の確保 217 KB → 3 KB) | [moe.md](moe.md) |

### 画像生成

| 変更 | 得られたもの | 代わりに払うもの | 詳しく |
|---|---|---|---|
| CFG の 2 パスを重みの組ごとに | Anima 512² 1 ステップ 3.0 → 2.7 秒 | | [image-models.md](image-models.md) |
| DPM-Solver++ 2M (`--sampler dpm2m`) | 25 ステップが Euler 30 より Euler 100 に近い | | [image-models.md](image-models.md) |
| CFG は雑音の多いステップだけ (`--cfg-sigmas 0.6,1`) | AMD の Anima-Aesthetic 1024² 4 分 40 秒 → 3 分 19 秒、4.8 → 3.8 kJ | | [image-models.md](image-models.md) |
| 変調は sigma ごとに 1 回、キーと値はプロンプトごとに 1 回 | ステップの間に持たない | | [image-models.md](image-models.md) |
| Core AI: 注意のスケールを q の norm に、絶対値は `abs`、ヘッドごと、キーを 2 のべき乗の塊に | Anima-Turbo 1024² 1 ステップ 7.1 → 5.6 秒 (M1)。Chroma1-Flash 1024² 1 枚 5 分 36 秒 (M1) | 書き出し直し | [image-apple.md](image-apple.md) |
| Core AI: 次のプログラムを先に読む、DiT の組を入れ替える | Chroma の DiT 1 回 7.2 → 5.4〜5.8 秒。NE が持つもの 8.3 → 2.2〜2.6 GiB | | [image-apple.md](image-apple.md) |
| Core AI の `--batch` | Chroma の DiT 1 回 1 枚 5.4 → 5.05 秒 | 1 枚ごとのホストのメモリ | [image-apple.md](image-apple.md) |
| 全部の大きさを 1 つの書き出しの関数に | 全部の大きさで 1 回のダウンロード (Anima の大きさごとの書き出しは 1 つ 2.9 GB だった) | 初回のコンパイルは全部の大きさの分 | [image-apple.md](image-apple.md) |
| チップごとの prebuilt (`bonsaiai-dev models package MODEL/coreai-ARCH`) | M1 の FLUX.2 klein の初回 40 分 → 7 分 48 秒 | チャットのモデルと VAE には作らない | [apple-coreai.md](apple-coreai.md) |
| Core AI の FLUX.2 klein 4B | M1: 512² 11 秒、1024² 41 秒 / 枚 | | [image-apple.md](image-apple.md) |
| VAE の段の間にホストのメモリを返す | FLUX.2 klein 1024² の最大 5.8 → 4.1 GB | 復号 +0.4 秒 | [image-apple.md](image-apple.md) |
| AMD: DiT の重みをホストで bfp16 に | 1 ステップ: Anima-Turbo 1024² 4.1 → 3.6〜3.8 秒、Chroma1-Flash 29.9 → 22.8〜25.4 秒、Chroma1-HD 27.5 → 20.2 秒 | 1 重み 9 ビット。書き出しが 3〜4 倍長い | [image-amd.md](image-amd.md) |
| AMD: GELU の tanh の引数を fp32 で (`GELUEven`) | Anima 1024² 1 ステップ 4.6 → 4.2 秒 | | [image-amd.md](image-amd.md) |
| AMD: 交差注意をプロンプトの行だけに (`zero_keys`) | Anima-Turbo 1024² 1 ステップ 3.7 → 3.2 秒 | 絵が細部で変わる | [image-amd.md](image-amd.md) |
| AMD: 画像の注意を 64 キーのブロックで (`ImageMHA`) | 146 → 59 ms (4096² × 16 × 128) | | [image-amd.md](image-amd.md) |
| AMD: VAE を格子の上で (`GridGEMM`) | Anima の VAE 9.3 → 5.2 秒 | | [image-amd.md](image-amd.md) |
| AMD: DiT の組を 1 つの bank に (`SwapVariants`) | Anima の固定 3445 → 1236 MiB | +2 % | [image-amd.md](image-amd.md) |
| AMD: DiT を q8 に | 固定 5020 → 3445 MiB。潜在のコサイン 0.966 → 0.961 | +2 % | [image-amd.md](image-amd.md) |
| AMD: コアの丸めを最近接の偶数に | Anima の q8 のステップ 0 の誤差 0.088 → 0.031 | | [amd.md](amd.md) |
| AMD: 全部のアスペクト比を 1 つの書き出しに (`share_banks`) | FLUX.2 klein の 2 つの大きさ 22.68 → 11.77 GB。8 つで 16.23 GB | | [image-amd.md](image-amd.md) |
| AMD: FLUX.3 klein | 1024² 1 分 43 秒、512² 32 秒 | | [image-amd.md](image-amd.md) |

### 画像を読むモデルと音声

| 変更 | 得られたもの | 代わりに払うもの | 詳しく |
|---|---|---|---|
| ONNX のプログラムの sigmoid / SiLU を exp で (`ExpSigmoid`) | RTMDet-s の箱の誤差 98 → 5.5 px | 1 枚 6.6 → 9.3 ms | [vision-models.md](vision-models.md) |
| PP-OCR の認識器を NPU で | 98 行のページ 1528 → 488 ms | 幅ごとにプログラム | [vision-models.md](vision-models.md) |
| ホストの拡大縮小をクロージャなしで全部のコアに | 1 枚 37〜55 → 5〜7 ms | | [vision-models.md](vision-models.md) |
| ホストの拡大縮小で組み込みの min / max、RGB の行を全部のコアで | M2、512² の画像: RTMDet-m 1 枚 19.3 → 15.9 ms (拡大縮小 5.7 → 2.6)、NE の YuNet 5.5 → 3.3 ms。バイトは同じ | | [vision-models.md](vision-models.md) |
| NE の SigLIP 2 | base 1 枚 7.3〜7.9 ms (M3。AMD 84 ms) | | [vision-models.md](vision-models.md) |
| AMD: Whisper large-v3-turbo | 復号 78 tok/s。30 秒の窓のエンコーダ 0.84 秒 | | [audio-models.md](audio-models.md) |
| AMD: LFM3-Audio の読み上げ、MOSS-SoundEffect、Magenta RT2 の復号器 | 実時間の 0.43 倍、1 ステップ 2.8 秒、実時間の 0.3 倍 | | [audio-models.md](audio-models.md) |
| 小さな CNN のための `milcpu`: 値のバッファの使い回し、AVX2 (amd64) と NEON (arm64) の深さ方向、直接と 1×1 の畳み込み、畳み込みと ReLU を 1 回で | Ryzen AI 9 365 の 1 コアで YuNet 320×256 が 12.6 → 2.3 ms、1 枚 243 → 約 30 mJ (ONNX Runtime 20 mJ、AMD の NPU 184 mJ)。M2 の 1 スレッドで Go のループ → NEON: YuNet 320×256 24.0 → 2.7 ms、640×480 89.6 → 9.0 ms (`face-detect --device cpu` 1 枚 92.7 → 10.6 ms)。SwiftF0 1.09 → 0.62 秒、Supertonic のエンコーダ 105 → 24 ms | | [vision-models.md](vision-models.md) |

### どこでも

| 変更 | 得られたもの | 詳しく |
|---|---|---|
| サンプリング: 貪欲法と MTP の下書きを `vecops.MinMax` の塊で (top k と同じ)、logits は 1 回の答えで 1 つの配列に写す | M2、248320 の logits: 貪欲法 1 トークン 0.20 → 0.03 ms、top k 0.11 → 0.05 ms (トークンごとの複製が 1 MB のゴミだった) | [llm-decoding.md](llm-decoding.md) |
| ディスクで同じファイルを共有 (`cache.Clone`) | M3 約 50 → 20 GiB。AMD の書き出し 2 つ 15.2 → 8.2 GiB (ext4 ではなし) | [distribution.md](distribution.md) |
| 取得を 4 本並びに | Wi-Fi と NAS で 5 → 9 MB/s | [distribution.md](distribution.md) |
| 会話の印は使っている輪の行だけ、変換の後にメモリを返す | 578 → 183 MB。2.4 GB → 154 MB | [memory-and-power.md](memory-and-power.md) |

## 組み合わせるときの注意

- **lut6 と段**: `--tier auto` は 4 ビットの表のときだけ短い文脈の段を作る。8 GB の機械では作らない (models.yaml の `tier`)
- **2 段の注意**は近似: 注意が 1 つのキーに集まると誤差が大きくなる。250K までパスキーは通る。64K あたりではプロンプトを読むのが 1 割遅い。`-sparse=false` で切る
- **長いプロンプト**: 256K を一度に読むと約 29 分 (LFM3)。プロンプトの保存が前提
- **ばらつき**: M3 のスワップ、AMD の電源の状態で数値が最大 1.4 倍動く。続けて測った組だけを比べる。AMD ではほかに `/dev/accel` を使うプロセスがないか、Mac では `top` (`mediaanalysisd`) を見る
- **AMD の 4 ビット**: 失うものはモデルで違う (LFM3 の KL 0.036、E2B 0.097)。bf16 なら `--q4` なしで書き出す
- **AMD の Anima の DiT の 8 ビット**: 軌道が分かれやすい種では構図が変わることがある (4 プロンプトに 1 つ)
- **カーネルの直しは書き出しの中にある**: AMD の書き出しは、作ったときのカーネル (丸め、まとめた演算子) を書き出し直すまで持つ。新しい書き出し器の書き出しを古い BonsaiAI が拒むことがある (gpt-oss の常駐の 1 歩)
- **`-idle`**: 次の要求が 0.8〜2 秒払う。**使うときに読む塔**: 最初の画像か音声が 0.5〜0.7 秒待ち、その間は古い bank と新しい bank の両方が固定される
- **AMD の barrier**: 塊の barrier は 1 塊 0.3〜0.5 ms、1 歩の barrier は 1 歩 0.3 ms (gpt-oss の常駐の 1 歩では配列を載せ直す 2.4 ms になるので飛ばす)
- **AMD の時間の測り方**: `BONSAIAI_DEV=iron.timing=1` は各コマンドの往復を足す。`ironlm -forced` の 1 歩の時間を読む。層で違う `array=True` の引数はコマンドごとに配列を載せ直し、それでも確認は通る
- **ディスクの共有はファイルシステムによる**: ext4 は何も共有しない。Btrfs か XFS に (Windows は Dev Drive)
- **Core AI の初回**はどの部分も 1 回コンパイルし、関数の多い `.aimodel` は全部の関数をコンパイルする (Chroma1-Flash の 512² と 1024² で 1 時間 14 分)。キャッシュは OS のビルドとプロセスの名前ごと: OS の更新の後、`aicheck` や `go test` からはコンパイルし直す。ディスクが減ると macOS が消す (空き 11〜22 GB で見た)。変換にも空きが要る
- **書き出しの名前に配置の版**があると、1 回変換とコンパイルをし直す。絵は前の版とビット単位では同じでない (和の順が違う)。古い書き出しは消すまで残る
- **NE での数値の変更の判断**: 2 つの NPU の形が互いに 0.97 違っても、どちらも fp32 の参照に同じだけ近いことがある。それぞれを参照と比べ、絵を見る

## 速さの上限

### 上限は NPU が DRAM を読む速さ

`bonsaiai-dev probe` ([PROBE.md](../../PROBE.md))、16 層 (0.97 B):

| | M1 | M2 | M3 | AMD (Ryzen AI 9 365) |
|---|---|---|---|---|
| NPU の公称 | 11 TOPS | 15.8 TOPS | 18 TOPS | 50 TOPS |
| DRAM の帯域 | 68 GB/s | 100 GB/s | 100 GB/s | 90〜120 GB/s |
| int8 の重みを読む速さ | 62 GB/s | 62 GB/s | 23 GB/s (M3 だけ) | — |
| 4 ビットの重みを読む速さ | 44 GB/s (lut4) | 63 GB/s | 64 GB/s | 53〜55 GB/s (q4、q8、bf16 を続けて) |
| 行列積の測った最良 | 約 5 TFLOPS (Core AI) | — | 13.7 TFLOPS (K=64、Core ML) | 15.2 TFLOPS (bfp16 の重み、4096 行) |
| 下書きの確認: 1 回 4 トークンの費用 | — | — | 1.0 歩 (64: 1.10) | 1.28 歩 (8: 2.83) |

- **ANE は測ったどの Apple のチップでも重みを約 62〜64 GB/s で読む**: 上限は DRAM でなく ANE 自身のメモリへの道。計算でなくバイトを動かすのが上限 (M2 で int8 と lut4 が同じに読む)。計算で決まるのは M1 の lut4 だけ (表の展開)
- **NE そのものの費用** (M2、`aicheck limits`): 1 回の呼び出しの下限 160〜175 µs。要素ごとの演算 16〜20 GB/s。4096 × 4096 を 1 行: fp16 742 µs、int8 466、lut8 449、lut6 387、lut4 351、int4 329 ([apple-coreai.md](apple-coreai.md))
- **AMD の DMA は 8 チャネルで 55〜57 GB/s が上限**。4 ビットの GEMV は 16 コアで届く。ただしチャットのモデルの書き出しの 1 歩はその 3 分の 1 ほど: 演算子の切り替えのたびに配列の設定を書き直す (85〜100 µs、`elfconfigs`)。gpt-oss-20b の常駐の 1 歩は下限の 93 % で回る (1 トークン 2.53 GB: 55 GB/s で 46 ms、実際 49.4)
- **計算は逆**: bfp16 の重みの AMD の GEMM は 15.2 TFLOPS で、M3 の NE より上、M1 の約 3 倍。計算で決まる仕事 (画像の DiT、プロンプト) は AMD が先 (FLUX.2 klein 1024² 約 29 秒、M1 は 41)
- TOPS が効くのはプロンプトと長い文脈の注意だけ。生成の 1 トークンは [model-fit.md](../model-fit.md) の 2 節: 重みのバイト ÷ 読む帯域 + 注意 + 約 3 ms

### 新しいチップで何が変わるか (見積もり、測っていない)

| | NPU の読みの見込み | M3 に対する生成 | BonsaiAI で動くか |
|---|---|---|---|
| Apple M6 (Neural Engine 2 つ、170 GB/s) | 1 つが 64 GB/s のままなら同じ。両方を同時に使えれば 2 倍まで | 1.1〜2 倍 | 動く |
| Snapdragon X2 Elite (80 TOPS、152 GB/s) | 75〜100 GB/s | 1.3〜1.6 倍 | バインディングだけ (`internal/qnn`) |
| Snapdragon X2 Elite Extreme (228 GB/s) | 115〜150 GB/s | 1.8〜2.2 倍 | バインディングだけ (`internal/qnn`) |

Snapdragon X2 Plus (X2P42100、32 GB、AC 電源。`internal/qnn` の `TestWeightBandwidth`: fp16 の重み、1 行、4096×4096 を 8 層) で測った値: 88 GB/s、burst の投票で 96 GB/s で、X2 Elite の見積もりぐらい (一度だけ 122〜127 を読んだが、その後は出ない: まだ確かめていないこと)。生成は上の「言語モデル: Qualcomm」。

新しい機械で確かめる: `bonsaiai-dev probe` の 16 層の lut4 の "weights GB/s"。約 64 なら生成は M3 と同じ。

### ソフトウェアでまだ動かせるところ

トークン/秒 ≈ 読む帯域 ÷ 1 トークンに読むバイト × 1 回の読みで進むトークン − 読んでいない時間。

| 項 | 手法 | 状態 |
|---|---|---|
| 1 トークンのバイト | ビットを減らす (lut3 と lut4 を混ぜる、表を合わせる、AWQ 風の尺度) | GPTQ と表の合わせは入った。AWQ は書いていない。精度との引き換え |
| 〃 | MoE (使う専門家だけ読む) | AMD と Mac に入った |
| 1 回の読みのトークン | プロンプトの検索、MTP の下書き | Apple に入った。AMD はプロンプトの検索を `--verify` で (q8 / q6)。AMD の MTP はまだ |
| 〃 | 1 回の読みで複数の要求 (batch) | していない |
| 〃 | 小さなモデルの下書き (2B / 8B に PLaMo 3 0.8B。訳ではプロンプトの検索が 113 に 1 回しか当たらない) | 測っていない: 一致 80 % で約 1.9 倍 |
| 読んでいない時間 | AMD: デコードの演算子の切り替え | どのモデルも減らした。1 つの常駐の配列は gpt-oss だけ (ほかのモデルは q4 で約 2.7 倍の余地) |
| 〃 | AMD のプロンプト: 重みを DiT のように bfp16 で持つ (呼び出しごとに展開しない) | していない: probe で 256 行の q4 / q8 は 86〜88 ms、bfp16 は 28 |
| 〃 | Apple: 呼び出しの固定の費用、部分の切り替え、ホストの仕事 | M1 の LFM3-1.7B の 1 歩 31.2 ms = 重み 26.8 (48 GB/s) + 注意 4.2 + ホスト 0.5: 残りは 1 割 |
| 長い文脈の注意 | `SDPAGrouped`、分ける形、2 段の注意 | 入った |

AMD の手法で Apple と Intel に持っていけそうなもの (試していない): gated MLP の gate と up を 1 つの linear に。Intel で尺度のバイトを減らす。注意の sink を 1 列足して。そこでは要らないもの: バイアスと残差を linear で、常駐の 1 歩 (Core ML / OpenVINO はまとめてプログラムを載せたままにする。ただし大きな Core AI のプログラムが別のものに続くと 50〜70 ms 払う)。

## 採らなかったもの

測って外した、モデルをまたぐ速さの案 (モデルを入れるときのものは [new-model-checklist.md](new-model-checklist.md)):

- 下書きの幅 Q=4: Q=8 より 3 % 安いだけで、当たりが 1 割減る
- 下書きを残さないとき用の 1 回 1 トークンの関数: 8 トークンの呼び出しから 4 % (M1)
- Gemma 4 の短い輪: 40.1 ms に対し 40.4 ms
- M1 だけ lut8 でなく int8: PLaMo 3 2B の 128 トークンの部分が NE で取り消された (status 0xf)。チップごとの書き出しも要る
- Anima の DiT をホストの段をはさんだコマンドに分ける (AMD): 最初のコマンドが時間切れ。4 ブロックの 1 つのグラフに
- 1 トークンのコマンドを 1 本の鎖に (`ERT_CMD_CHAIN`): 19.3〜19.6 tok/s に対し 19.6〜19.7。境の 0.1 ms はファームウェアがコマンドを始める時間
- 1 トークン 1 コマンド (gpt-oss): mlir-aie は scratchpad を 1 列に 1 回しか読まず、経路が壊れた (コサイン 0.877)
- デコードの注意のスコアに bfp16 の行列命令: 速くならず、出力が 3.6 % ずれる
- プロンプトの sandwich norm を 1 つの演算子に (`SandwichRows`): 速くならない (設定が小さい)。GDN のカーネルを `-Os` に: 小さくならない
- Gemma 4 の MLP の gate と up を GELU つきで 1 つの演算子に: 9.3 → 9.9 tok/s だが KL が上がり (0.154 → 0.158)、ロジットがずれる。採らなかった。コードは消した
- Mac で専門家の worker を回し続ける (`BONSAIAI_MXFP4_SPIN`)、スレッドを USER_INTERACTIVE に、層の間 worker を起こしておく: NE の呼び出しが遅くなるか得がない。コードは消した
- 16 GB で Qwen3.6 の専門家を予算まで固定: 固定なしの 10.6 に対し 8.6〜8.8 tok/s。メモリの 3/4 を超える専門家は固定しない
- 画像の DiT の Core AI: 重みのビットを増やす (NE では int8 が最速)、q / k / v を 1 つの linear に、7 ブロックの組、自己注意で softmax の和を P·V の後に割る (fp16 を超える)、値の int8 の重みに 1/256 (絵が変わった)、norm の行の最大の割り算を定数に
- Core AI: VAE の段の fp16 の出力をそのまま次へ、小さな部分の先読み: ばらつきの中
- AMD の画像の DiT: IRON の tanh GELU (プロンプトの服が変わった)、x sigmoid(2u) の GELU (速くならない)、ゲートつきの残差を 1 つの演算子に (入力の DMA チャネル 2 本に入らない)

## まだ確かめていないこと

### Apple

- 2 段の注意: Qwen3.5 のパスキー。`Refresh` を既定で 4 か 16 に (1 回 14〜32 % 速いが NE で KL を測っていない)。始める位置 (約 57K)。`choose` の写し (128K で 1 回の 12 %)
- 128K を超えてからの遅れ (1K あたり 1.14 → 1.43 ms)。256K のプロンプトの後の最初の数回 (1 回 1.29 秒)
- NE のメモリのうち重み以外 (KV、途中の値) を分けていない
- M4 以降: 上限 (`bonsaiai-dev probe limit`、`probe split`) と、既定の部分を大きくして得か
- 塔と多モーダルのモデルの `blocks.SiLU` (VL の説明、TTS) を前と比べていない
- Apple での Gemma 4 / Qwen3.5 の `bonsaiai-agent`、Gemma 4 とプロンプトの保存
- d1-Omni-2B のチームの答えが README と逆 (HF は 16 問をまとめて読む)。LFM3-Audio の TTS を llama.cpp の音と。PLaMo-Embedding の長い文。BERT の本物の重みを ANE で
- GPTQ の codes で答えが良くなるか (NE で KL は下がる。12 問では決まらない)。NE で lut4 + wkmeans
- Qwen3.5-2B の lut6 を HF の bf16 と (今は lut8 とだけ)。Whisper の形式を実際の録音で
- Core AI: OS の版をまたぐ `.aimodel`。写しがなくなった後の M2 / M3 での分けない 1 本。Qwen3.5 の GDN の状態を次の入力にそのまま渡す (1 歩 18〜24 MiB)。注意の塊を 1.5 倍刻みに (3〜6 % の見込み)。キーと値を int8 の入力に
- Anima: diffusers の fp32 との残りの誤差 (文の符号器の int8 か)、1024² より大きな絵、M3 / M4 での v5
- MoE: M1 (尺度の `gather_nd` がない) と M4。持つ専門家が増えると上がる束ねの費用 (メモリの圧迫か Core AI の上限か)。LFM2-8B-A1B の agent の課題。gpt-oss のプロンプトの専門家 (SMMLA が 1 コア 112 GMAC/s、単独なら約 190)、その GPTQ の codes、M3 が忙しいとき、M4 で固定しないとき

### Intel

**実機の NPU ではまだ何も動かしていない**。OpenVINO の CPU で精度だけ ([intel.md](intel.md))。残り: ドライバのコンパイラがモデルと分けた形を受けるか、引数の名前 (`argNames`)、int8 と int4-g128 の速さ、大きさの上限 (`-target intel` の 2 GiB は仮)、コマンドリストを記録し直す費用、段つきのメモリ、bonsaiai-chat での本物のチェックポイント、Linux での IR の共有、実機での PLaMo 3 と Anima。

### Qualcomm

- fp16 の重みを 122〜127 GB/s で読んだのは一度の作業だけ (ロガーなし、投票なし)。その後はどれも 82〜97。burst 以外の投票 (powersaver、balanced、high) は何も変えなかった: HNRD 2.41 は burst だけを取るのかもしれない
- 1 歩の呼び出しを積む (`QnnGraph_executeAsync`。通知は kernel32 の SetEvent にして、QNN のスレッドで Go のコールバックを走らせない): HNRD 2.41 は `NOT_SUPPORTED`。コンテキストの非同期の待ち行列の深さ (`QNN_CONTEXT_CONFIG_ASYNC_EXECUTION_QUEUE_DEPTH`) も受けない ("Unsupported Qnn Context config option type: 3")
- 8192 キーの注意を 4096 の 2 つの塊で (128 行 × 4096 キー 2.4 ms、8192 で 8.1): 統合に各塊の log-sum-exp が要るが、HTP にそれを安く出す手がない (`ReduceMax` 約 22 ms、4096 キーの `LogSoftmax` 27.8 ms)。64 行を 2 回でも 128 行 1 回と同じ (Softmax の行の長さで決まる)。`MaskedSoftmax` は finalize で `MEM_ALLOC`
- 1 つの入力の線形層 (q、k、v。w1、w3: 範囲が同じ) の Quantize を 1 つに: 1 歩のパート 21.6 → 23.3 ms、36.7 → 37.2 トークン/秒でばらつきの中。HTP のコンパイラが既にまとめているらしい
- 出力層 (128000 × 2048、重みの 15 %) を整数の経路で int4 に: KL 0.015 → 0.034〜0.037 (README、GPL-3)、1 回 21.7 ms (fp16 35.8) とばらつきを超えて速くならない。ほかの重みは 4 ビットをさらに保たない (上)
- ロジットの top-k を HTP で: ホストのサンプリングはプロファイルで CPU の 1 % 未満、1 歩のパートの間の時間 (約 2 ms) は大半が呼び出しの待ち。試していない
- 短い塊の注意を CPU で (1 層 1 回の NPU の呼び出しを減らす): 単体では 1 回 0.05〜0.2 ms (64〜512 キー、NEON の sgemm) なのに、bonsaiaid の中では 1.5〜3.6 ms。NPU が動く間 CPU のクロックが下がる (仕事は同じ: CPU のプロファイルでは sgemm の時間)。burst で速くならず、投票なしでは遅くなった。採らなかった。タイマーの分解能 1 ms (`timeBeginPeriod`) も、Windows の電力の絞り (EcoQoS) を外すのも、待ちを変えなかった
- 注意の塊は共有メモリになった (`qnn.Shared`)。32K より長い文脈は測っていない
- 2 つのプログラムの重みを二重に持つ (LFM3-1.7B で 3.4 GB ずつ)。モデルをコンパイルする間は NPU への割り当てがまだ失敗する (`Failed to map buffer`)。読み戻せば動く
- Snapdragon X (V73): 何も動かしていない

### AMD

- NPU1 (Phoenix、Hawk Point): 1 歩 1 xclbin は 4 列の模擬の NPU でだけ確かめた
- Windows: 実機の xrtshim、MSVC でのビルド。ReFS / Dev Drive の複製はコンパイルしただけ
- bcachefs、ZFS、NFS での共有
- NPU だけの電力: Linux 7.0 にはセンサーがない (パッケージの値だけ。gpt-oss 1 トークン 0.92 J)
- 長い文脈: 書き出しの文脈は固定 (4096。LFM3 は 2026 年 12 月 20 日から 8 GB で 64512、16 GB 以上で 128000、amd-llm.ja.md)
- gpt-oss: 1 歩の barrier なしで何時間も、常駐の配列での `-idle`、注意の射影を GPTQ で q8 未満に
- Qwen3.5-2B (q6) と 4B (q4 の数行の GEMV が要る) の下書き。`--verify` での Gemma 4 の共有の層と輪
- Qwen3.6 のプロンプトの注意はパイプライン 1 のまま (8 は測っていない)
- 短いプロンプト: `ProjectionGEMM` と展開が 16 トークンの塊の 6 割で、行の数に従わない (行に従う GEMM が要る)
- GDN を 1 列 1 コアに (Qwen3.6 で 1 トークン約 12 ms の見込み)
- q6 の GEMV の速い並び。aiecc の BD の使い回しの警告。64 トークンからの `iron_moep.py check`。`iron_q4.py check --valid`

### 原因のわからないもの

- 16384 の上限で CPU に落ちる形と残る形 (Core ML のコンパイラの中)
- 128K の英語の文書で、2 段の注意のほうが普通の注意より損失が低い (普通の注意は遠いトークンに気を取られる?)
- AMD: `chunkBarrier` なしで full ELF の 2 つ目の塊が止まる。ホストの段で分けた Anima の DiT が時間切れ。同じ演算が 1 回目と 2 回目で 1.4 倍違う (電源の状態?)。`--command-per-step` の Qwen3.6 のロジットが誤る (時間を測るだけに使う)
