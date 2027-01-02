# Nemotron-H のモデル

[English](llm-nemotron.md)

NVIDIA の Nemotron-H の専門家の混合のモデル (`nemotron_h`、NemotronHForCausalLM):
Nemotron-Labs-Cascade-3-30B-A3B (Nemotron 3 Nano 30B-A3B から事後学習したもの)。開発中で、Qwen4-35B-A3B と
同じ順に進める ([llm-qwen.ja.md](llm-qwen.ja.md)): Core AI のプログラム (CPU で float64 の参照と照合) と、
ggml のグラフでの Snapdragon の経路 (`internal/llm/ggmldec`、Snapdragon X2 Plus で動かして測った)、FastFlowLM の
Qwen4 のオーバーレイでの AMD の NPU の経路 (`internal/llm/flmdec` の NH、Ryzen AI 9 365 で動かして測った) はできた。
ホストの専門家と派生チェックポイントはまだ。ホストが専門家を回す仕組みは [moe.ja.md](moe.ja.md)。

## 状態

| 部分 | 状態 |
|---|---|
| `internal/llm/nemotronh` (arch `nemotron_h_moe`、ホワイトリストに登録) | config、E のブロックで切った Core AI のプログラム、ホストが持つ KV キャッシュ・畳み込みの窓・走査の状態 |
| 確かめたこと | CPU インタプリタ (milcpu) で float64 の参照と: ロジットの相対誤差 2.1e-7。3 トークンずつ、途中に詰め物のある 4 トークンずつ、1 トークンずつで 2.2e-7 (Windows x64) |
| Snapdragon (ggml) | `ggmldec.OpenNemotronH` と `WriteNemotronHGGUF`: HTP0 (層 9-51) と CPU (層 0-8) で動く。測った値は「Snapdragon」。チャットのエンジンで動く (`internal/chat` の ggml のモデル、チャットの書式 `NemotronH`) |
| カタログ | models.yaml の `Nemotron-Labs-Cascade-3-30B-A3B` (32 GB の機械、Snapdragon だけ)、レシピの `qualcomm.ggml` (専門家 Q4_0: 品質優先、キャッシュ 32768)。`ggml-hexagon` のパッケージ v1 (model.gguf と tokenizer.tok、18.91 GB) は `bonsaiai-dev models package` が書き (`WriteNemotronHCascade3GGUF`)、ソースに置いた。bonsaiaid 経由の `bonsaiai-chat` がそこから答える。ハブにはまだない (models.yaml の `hub` の固定) |
| AMD (FastFlowLM のオーバーレイ) | `flmdec.NHModel`: デコードは Qwen4 のデコードのオーバーレイ、プロンプトはそのプリフィルのオーバーレイで、どちらもそのまま使う (「AMD」)。チャットのエンジンがそのエクスポートを動かす (`internal/chat` の `loadFLMNH`)。レシピの `amd` (`flm_nemotronh_prepare.py`、finish の `flm: nemotronh`) は版 1。`bonsaiai-dev models package` で作り (36 分。GGUF はハブから読む)、NAS のソースに置いて固定した (models.yaml の `exports`)。NAS だけから動くことを確かめた (NAS だけの確認、2027-01-01)。ハブにも置いた (`bonsaiai/Nemotron-Labs-Cascade-3-30B-A3B` の eb861854、models.yaml の `hub`。ファイルの SHA-256 をエントリと照合済み) |
| まだのもの | ホストの専門家 (ゲートなし、relu²。`experts` はゲート付きだけ)、派生チェックポイント、Neural Engine |
| トークナイザー | `internal/tokenizer` の `tekken` の型 (Mistral のパターン): リリースの `tokenizer.json` で、正解 45 件とランダムな文字列 3045 件が HF tokenizers と一致 |
| 走らせていないもの | リリースでの `bonsaiai-dev check` (PyTorch の参照がない。「参照」を参照) |

## 構造 (リリースの `modeling_nemotron_h.py`)

`hybrid_override_pattern` (`MEMEM*EMEMEM*…`) に従う 52 ブロック: Mamba2 (M) 23、専門家の混合 (E) 23、注意 (*) 6。
`-` (密な MLP) にも対応する。各ブロックは `x + mixer(norm(x))` (NemotronHRMSNorm、`w * x`、eps 1e-5)。
hidden 2688、語彙 131072、出力層は共有しない。

- **Mamba2** (NemotronHMamba2Mixer): `in_proj` (10304 行) が z (4096)、xBC (6144)、dt (64、ヘッドごとに 1 つ) を出す。
  xBC はバイアス付きの 4 タップの depthwise の因果的畳み込みと silu を通り、x (64 のヘッド 64 個)、B と C (128 状態の
  グループ 8 つ) になる。ヘッド h はグループ h / 8 を読む。dt = softplus(dt + dt_bias)、クランプなし
  (`time_step_limit` は (0, inf))。走査: S ← exp(dt·A) S + dt·x ⊗ B、y = C S + D x、A = −exp(A_log)。ゲート付きの norm
  (`rmsnorm_fn`、`norm_before_gate=False`): y·silu(z) を 512 ずつ 8 グループで正規化し、重みを掛ける。`out_proj`。
- **注意**: 128 のヘッド 32 個、kv ヘッド 2 個。RoPE なし (config の `rope_theta` は読まれない)、q と k の norm なし、
  尺度 1/√128。
- **専門家**: 2688 × 1856 が 128 個から 1 トークン 6 個。ゲートなしの `down(relu(up x)²)`。ルータ
  (NemotronHTopkRouter、forward では重みを fp32 で): ロジットの sigmoid、点数と `e_score_correction_bias`
  (チェックポイントでは F32) の和で上位 6 個、重みは点数を和 1 に正規化して 2.5 倍 (`routed_scaling_factor`)。
  `n_group` は 1。共有の専門家は 3712 のもの 1 つで、これも relu²。
- `A_log`、`D`、`dt_bias` はチェックポイントでは bf16、選択のバイアスは F32。

## プログラム (Core AI)

E のブロックで切る (`llm.PlanRouted`): 24 パート。E ブロック N から始まるパートは、
ルーティングされた専門家の `moe_o_N` を足し、その後の Mamba2 と注意のブロックを、次の E ブロックの norm
(`moe_x_N`)、ルータのロジット (`moe_logits_N`、重みは fp16)、共有の専門家まで回す。なので 1 つのパートが E ブロックの
後の複数のブロックを持つことがあり、`blocks.BuildRouted` (1 パートにルーティングされた層 1 つ) は
それを組み立てない。どの書き出しのコードにも入る `internal/llm/blocks` (`internal/recipe` の版のテスト) を
変えずに、このパッケージがパートを自分で書く。Qwen4 は 41
パートに切れる。M1 が全速で呼べるのは 30 パートまで ([llm-qwen.ja.md](llm-qwen.ja.md))。

- **塊ごとの走査** (`ssdChunks`、16 行): Mamba2 は Gated DeltaNet の塊の形から delta rule の補正を除いたもの
  (q = C、k = B、v = x·dt、減衰の対数 dt·A)。塊の中の dt·A の累積和を G として:
  `y = ((C Bᵀ) ∘ exp(G_t − G_j) ∘ tril) v + exp(G) ∘ (C S₀)`、`S = exp(G_c) S₀ + Bᵀ (exp(G_c − G_j) ∘ v)`。累積和とその差は
  dt·A の行への linear (Qwen3.5 のもの) で、差は exp の前に 0 以下に切る。1 行の塊は、内側の次元 1 の matmul
  (Neural Engine で誤る) でなく broadcast の積で計算する。
- **ホストが持つ状態**: `kv_k_N`、`kv_v_N` (注意)、Mamba2 ブロックごとの `win_conv_N` (3 行 × 6144) と `st_ssm_N`
  (1, 64, 128, 64)。`step_valid` を dt に掛けるので、詰め物の行は状態を減衰させず、書きもしない。`step_window` が
  ステップのトークンの後の畳み込みの窓を選ぶ。
- **fp16 の relu²**: up の出力を 8 で割ってから relu² にし、down の重みを 64 倍する (`relu2Div`)。256 以上の二乗は fp16
  の範囲を超える。8 で足りるかはリリースで測っていない。

状態は fp32 で 23 × 2 MiB (vLLM は fp32 で持つ、`--mamba-ssm-cache-dtype float32`)。プログラムは fp16 で持ち、Neural
Engine ではまだ確かめていない。KV キャッシュは fp16 で 1 トークン 6 KiB (6 層 × kv ヘッド 2 × 128 × 2)。

## 参照

リリースの `modeling_nemotron_h.py` は `mamba_ssm` と `causal_conv1d` を無条件に import する。その `torch_forward`
(CUDA なしの道) は自分と食い違う: 塊で読むプロンプトは B と C を `repeat(1, 1, heads/groups, 1)` でヘッドに広げ
(`[g0, g1, …, g0, g1, …]`)、キャッシュを使う 1 ステップは CUDA のカーネルと同じく `expand` で広げる
(`[g0 × 8, g1 × 8, …]`)。プログラムと float64 の参照 (`build_test.go`) はカーネルに従う。`bonsaiai-dev check` 用の
PyTorch の参照には、その道を直し、CUDA の import を差し替える必要がある (transformers 自体の `nemotron_h` は未確認)。

リリースは bf16 で 63 GB。Qwen4 と同じく、モデル全体を fp32 の PyTorch とは比べない。予定は、層ごとに読む少数の
ブロックの照合 (`tools/ref/stream_weights.py`: 最初の M、E、* のブロック) と、量子化したモデルの KL とモデル自身の
答えのパープレキシティ ([new-model-checklist.ja.md](new-model-checklist.ja.md))。

## Snapdragon (ggml: `internal/llm/ggmldec/nemotronh.go`)

Qwen4 と同じく ggml のグラフで動かす (llama.cpp の `nemotron_h_moe` のグラフ、GenieX b13041 の ggml)。
トークンの表はマップしたファイルからホストが読む。層は最後の層から `NemotronHTPBytes` (15000 MiB) まで HTP の
セッションに置き、残りの先頭の層は CPU (行列は `CPU_REPACK`)。走査の状態 (Mamba の層ごとに 2 MiB) と畳み込みの
窓は f32、KV キャッシュは f16。

- **GGUF** (`WriteNemotronHGGUF`): bartowski の Q8_0 の GGUF (33.6 GB) をディスクから、または HTTP で範囲ごとに
  (32 MiB ずつ、8 本の接続で) 読む。パッケージの `WriteNemotronHCascade3GGUF` は、固定したコミットの bartowski の
  リポジトリから Q8_0 と重要度行列を読む。ハブからは 23 分で、ディスクから書いたものとバイト単位で同じ。ルーティングする
  専門家だけを ggml の量子化器と bartowski の重要度行列で Q4_0 にし、残りはそのまま書く。18.9 GB、70 秒。
  `NemotronHQuant` で、専門家の型と、層のほかの行列のどれを何にするかを Q4_0 か IQ4_NL から選べる (「量子化」)。
  HTP の `MUL_MAT` と `MUL_MAT_ID` (llama.cpp 56354d9) は Q4_0、Q4_1、Q5_0、Q5_1、Q8_0、IQ4_NL、MXFP4、K-quant
  などを取るが、量子化した型は行がブロックで割り切れるときだけ: K-quant の 256 は 2688 と 1856 を割り切れない
  (密な行列の 4096 は割り切れる)。bartowski のファイルはどのテンソルにも末尾に 1 の次元を付けているので、それを落とす。
- **Mamba-2**: `ggml_ssm_conv` の後に `ggml_ssm_scan` (このために `internal/ggml` に結び付けた。HTP で走る)。
  ヘッド h がグループ h/8 を読むのは走査自体が行う。走査の `y` は使う前に連続にする: ggml-hexagon の f16 への
  lowering (`GGML_HEXAGON_OPLOWER`) が走査の結果の飛び飛びのビューを読み違え、HTP0 で NaN になった
  (`TestNemotronHTiny` を M のブロックだけで。lowering を切ると正しい)。
- **ルーティング**: シグモイドのスコア、選ぶのはスコア + `exp_probs_b`、選んだスコアを和 1 に正規化して 2.5 倍
  (llama.cpp の `build_moe_ffn` と同じ)。
- **nhScale** (`{64, 1, 64, 64}`): 残差に戻す射影 (専門家の down、共有専門家の down、`ssm_out`、`attn_output`)
  の入力をその場所の倍率で掛け、出力を割る (専門家では重みにまとめる)。ggml-hexagon のデコードの積は活性を fp16 の
  スケールの Q8_0 にし、6e-5 より下を 0 にする (`inScale` の注記)。共有専門家の relu² は 128 と 256 で fp16 を
  あふれ (NaN)、8 や 16 でも良くならない。HTP0 と CPU、160 トークン (実行ごとの差は ±0.02 ほど):

  | 倍率 (専門家、共有、ssm、attn) | 1 トークンずつの KL | まとめての KL |
  |---|---|---|
  | なし | 0.049 | 0.080 |
  | 64, 64, 64, 64 | 0.036 | 0.050 |
  | 64, 1, 64, 64 (既定) | 0.041 | 0.054 |
  | 64, 8, 64, 64 | 0.073 | 0.074 |
  | 256, 8, 256, 256 | 0.056 | 0.073 |

  共有専門家の 64 はこの 160 トークンではあふれなかったが、128 で壊れるので余裕がない。1 にした。
- **チャット** (`internal/chat`): `openGGML` は GGUF の `nemotron_h_moe` を `nemotronh` として開き、その書式
  (`NemotronH`、`internal/chat/nemotronh.go`) はリリースの `chat_template.jinja` と同じものを書く: 常に system の
  ターン、XML の要素で宣言するツール、Qwen3-Coder の XML の呼び出し、tool の役のターンの応答、前の答えの思考はすべて
  残す (`truncate_history_thinking` が切)、思考なしは `<think></think>`。transformers の `apply_chat_template` と
  10 の会話で照合 (`testdata/nemotronh_template.json`、tools/ref/template_golden.py)。セッション (`nemotronhstate.go`):
  注意の層の K と V が行、Mamba-2 の層の窓と走査の状態が状態 (46 MiB)。
  `TestNemotronHGGMLChat` を HTP0 で (専門家だけの GGUF、greedy): 思考なしで "The capital of Japan is Tokyo."、思考
  ありで 91 トークンの後に 富士山です。、思考ありで `get_weather` {"city":"Tokyo"} を呼び、その応答の後に応答からの答え
  (会話の 284 トークンは残した状態から読み直し)。思考なしでは、ツールを呼ばずに天気を作って答えた。
- **下書きの検査** (`nemotronhstate.go`。プロンプトからの下書き: チャットの `LookupDraft` とその方針): 次のトークンと
  下書き 3 つを 1 回で読む (CheckRowsN)。先に窓と走査の状態を写しておき、検査の行の、各 Mamba-2 層の畳み込みの入力と
  dt を残す。残す行が少ない検査は状態を戻し、それらの層の畳み込みと走査だけを残す行について走らせ直す (replay。
  Qwen4 の Gated DeltaNet と同じ)。`TestNemotronHTiny` で確かめる (4 行の検査で 1 から 4 行を残す。CPU と HTP0)。
  replay、状態の書き戻し、行のずれのどれを壊しても失敗する。リリースでの `TestNemotronHCheckReplay`: CPU デバイスでは
  検査の行がステップのロジットと完全に一致し、HTP0 ではロジットの幅の平均 0.026 だけ違う (積の丸めがステップと違う)。
  90 トークンで差は増えない。HTP0 での費用 (512 トークンの後、`TestNemotronHCheckCost`、ステップ 37.9 ms):

  | 検査の行 | すべて残す | 1 行残す (replay 込み) |
  |---|---|---|
  | 2 | 1.55 ステップ | 2.03 |
  | 4 (既定) | 2.26 | 2.62 |
  | 8 | 5.05 | 5.60 |

  8 行は 4 行の倍かかる (行ごとに専門家が違う)。チャットで (`TestNemotronHGGMLDrafts`、greedy、思考なし): 変数名を
  変えた Go の関数の書き直しは 26.6 -> 31.0-32.0 トークン/秒 (101 トークンに下書き 81、残したもの 61、呼び出し 42)。
  150 語の文章は 25.8 -> 24.3 (下書き 3、残したもの 0: 方針が下書きをやめる)。文章は 42 トークン目から両者で違う:
  " coll" の後、HTP0 のステップは "anges" を "ides" より 0.97 ロジット上に、検査の行は "ides"、CPU デバイスは "apses"
  を選ぶ。下書きではなく、HTP のステップの丸めによる。
- **トークナイザー**: `internal/tokenizer` の `tekken` の型。o200k のパターンから短縮形を外し、数字を 1 桁ずつ
  (`\p{N}`) にしたもの。プロンプトはチャットの書式で思考を切ったもの (`<think></think>`)、BOS なし (リリースの
  トークナイザーは付けない。GGUF は `add_bos` を true としている)。

測った値 (Snapdragon X2 Plus、31.6 GB、2026-12-30):

| 何を | 結果 |
|---|---|
| `TestNemotronHTiny` (小さな f32 の GGUF を、テストに書いた float64 の参照と: まとめて、1 トークンずつ、3 トークンずつ) | CPU 相対誤差 1.1e-4、HTP0 3.0e-3 (広い形で 1.8e-3)。わざと 19 通りに壊し、どれも CPU で検出 |
| 答え (greedy) | "The capital of Japan is Tokyo."、富士山 (3,776 m)、rune で文字列を逆にする Go の関数 |
| HTP0 と CPU デバイス (同じ GGUF、160 トークン、HTP0 は層 14-51) | 1 トークンずつ: 平均 KL 0.039、top-1 148/160。まとめて: 0.047、145/160 |
| 自前 (CPU、1 トークンずつ) と llama.cpp (CPU、master、同じ GGUF) | top-1 153/160、llama.cpp の上位 20 での KL 0.032 (中央値 0.0017: 数か所によるもので、1 か所は 1.87) |
| Q8_0 (llama.cpp、CPU) と (既定の配置) | 自前の HTP0 で、1 トークンずつ 149/160、上位 20 での KL 0.070。まとめて 145/160、0.102。llama.cpp 自身の Q4_0 専門家の GGUF (CPU) は 147/160、0.073 |
| 読み込み | 66 秒 (HTP0 の詰め直し) |

速さ (キャッシュ 8192、ランダムなトークン 2048 のプロンプト、128 トークン生成。ggml の CPU スレッド 4。3 行目は下のスレッドの設定での既定):

| 配置 | プロンプト | 生成 | 生成中のシステムの電力 |
|---|---|---|---|
| CPU 0-13、HTP0 14-51 (13500 MiB) | 326 トークン/秒 | 26.8 トークン/秒 | 28.9 W |
| CPU 0-8、HTP0 9-51 (15000 MiB、既定) | 419 | 25.3 | 26.7 W |
| 既定、プロンプトは 6 スレッド | 504 | 25.1-25.6 | 26.5 W |
| CPU 0-6、HTP0 7-51 (16000 MiB) | 471 | 22.9 | 25.1 W |
| CPU だけ | 119 | 25.6 | 36.9 W |

速さのために試したこと (2026-12-31):

- **CPU のスレッド** (`NemotronHCPUThreads`、`NemotronHPromptThreads`): CPU の層はプロンプトを、メモリはステップを
  律速する。X2 Plus の 6 コアのうち、4 スレッド (ggml の既定) でプロンプト 424 トークン/秒・生成 25.2、5 で 468 と
  23.0、6 で 504 と 22.4: スレッドを増やすとステップが遅くなる。そこで、検査より多い行の呼び出しは全コア、ステップと
  検査は 4。
- **配置の見直し** (このスレッドで): 13500 MiB (CPU 0-13) で 411 と 26.7、12000 MiB (CPU 0-17) で 353 と 26.7。
  15000 のまま。
- **出力層を HTP のセッションに** (先頭の層が CPU にあると出力層も CPU で、1 トークンに Q8_0 の 374 MB をそこで読む):
  分割は 1 つ減るが、生成は速くならない (23.8-24.9 トークン/秒)。エネルギーはわずかに減る。CPU のまま。ステップは
  どこで走らせてもメモリで律速される: 1 トークンに約 2.8 GB を読み (うち Q8_0 の密な行列が 1.8 GB)、25 トークン/秒で
  約 70 GB/s。
- **ステップと検査を交互に** (チャットと同じ。形の違う 2 つのグラフ): 別々に測った和の 1.07-1.09 倍。グラフの
  組み立ては 1 回 1.2 ms、確保は 0.6 ms。状態の退避は 1.8 ms、replay のグラフだけで 2.8 ms。グラフを 2 つ保持する
  ほどの差はない。

HTP でプロンプトは 3.5 倍速くなり、1 トークンのエネルギーは 4 分の 1 ほど減る。生成の速さは CPU と同じ
(1 トークンに効くパラメーターは 3B)。

キャッシュ 32768 (レシピの値)、ランダムなトークン 16384 のプロンプト: プロンプト 409-421 トークン/秒、その深さで
生成 21.2 トークン/秒。プロセスのワーキングセットの最大は 18.97 GB (プライベートは 4.78 GB、残りはマップした GGUF)。
システムのコミットは 40.18 GB で、アイドル時の 20.92 GB との差が 19.3 GB (models.yaml の memory)。注意の 6 層の
キャッシュは 1 位置 6 KB (32768 で 0.2 GB)。リリースの 1048576 位置は試していない。

### 量子化

HTP0 でのデコードの 1 トークン (`GGML_HEXAGON_PROFILE`、専門家だけの GGUF) は HTP の時間で 24.4 ms で、
75-105 GB/s のメモリで律速される: `ssm_in` (Q8_0、2688×10304) 5.3 ms、専門家の down 4.3 ms と up 3.4 ms、
`ssm_out` と `attn_output` 2.7 ms、共有専門家の down と up が 2.0 ms ずつ。密な行列を 4 ビットにすればその分が半分に
なる。Q8_0 と比べて (上と同じ、HTP0、1 トークンずつ、160 トークン。実行ごとの差は ±0.02 ほど):

| 専門家 | 密な行列 | GGUF | 1 トークンずつの KL (top-1) | まとめての KL (top-1) |
|---|---|---|---|---|
| Q4_0 (既定) | Q8_0 | 18.9 GB | 0.070 (149) | 0.102 (145) |
| IQ4_NL | Q8_0 | 18.9 GB | 0.072 (146) | |
| Q4_0 | `ssm_in` を Q4_0 | 18.6 GB | 0.131 (143) | |
| IQ4_NL | `ssm_in` を IQ4_NL | 18.6 GB | 0.111 (139) | |
| Q4_0 | 共有専門家と注意を Q4_0 | 18.6 GB | 0.149 (141) | |
| Q4_0 | `ssm_out` を Q4_0 | 18.8 GB | 0.381 (138) | |
| Q4_0 | `ssm_in`、共有専門家、注意を IQ4_NL | 18.3 GB | 0.109 (146) | 0.138 (142) |
| Q4_0 | すべて Q4_0 | 18.2 GB | 0.447 (134) | 0.411 (138) |
| Q4_0 | `ssm_in`、共有専門家、注意を Q5_0 | 18.4 GB | 0.129 (140) | 0.171 (137) |
| Q4_0 | すべて Q5_0 | 18.3 GB | 0.155 (143) | |

4 ビットに耐えないのは `ssm_out`。IQ4_NL の格子は密な行列では Q4_0 より良いが、専門家では変わらない (書き出しは
70 秒が 300 秒になる)。速さ (上と同じ、既定の予算):

| GGUF | 配置 | プロンプト | 生成 | 生成 1 トークンのエネルギー |
|---|---|---|---|---|
| 専門家 Q4_0 (既定) | CPU 0-8、HTP0 9-51 | 419 トークン/秒 | 25.3 トークン/秒 | 1056 mJ |
| + `ssm_in`、共有専門家、注意を IQ4_NL | CPU 0-6、HTP0 7-51 | 327 | 32.1 | 845 mJ |
| 同じもの、プロンプトは 6 スレッド | CPU 0-6、HTP0 7-51 | 411 | 31.5-31.9 | 855 mJ |
| + `ssm_in`、共有専門家、注意を Q5_0 | CPU 0-7、HTP0 8-51 | 363 | 30.1-30.9 | 957 mJ |
| + 密な行列をすべて Q5_0 | CPU 0-6、HTP0 7-51 | 376-388 | 30.8-31.5 | 908 mJ |
| すべて Q4_0 | CPU 0-6、HTP0 7-51 | 472 | 33.7 | 791 mJ |

混ぜた GGUF は生成が 27% 速く、KL が 0.04 増える。同じ配置のすべて Q4_0 よりプロンプトが遅いので、HTP の IQ4_NL
の積はプロンプトでは Q4_0 より遅い。既定は専門家だけのままにした。Q5_0 (1 重みあたり 5.5 ビット。HTP は 32 の
ブロックで取る) はこれらの行列で IQ4_NL より良くならず (0.109 に対して 0.129)、遅い。`ssm_out` も含めると 0.155。

## AMD (FastFlowLM のオーバーレイ: `internal/llm/flmdec/nh*.go`)

AMD FastFlowLM に Nemotron-H はない。`flmdec` がすでに Qwen4 で動かしている FastFlowLM の Qwen4-35B-A3B の
オーバーレイ ([amd-flm.ja.md](amd-flm.ja.md)) を、そのまま使って動かす。独自のカーネルはなく、作り直しもしない。

- **デコード** (`decode.xclbin` の常駐の実行。ホストが BD のエントリのフェーズを置き、ハブがそれを積む)。密な行列は
  Q8 のラウンド (16 チャネルの `OP_GEMV_Q8`。GGUF の Q8_0 を bf16 のスケールで量子化し直す): `ssm_in`、`ssm_out`、
  注意の q | k | v と o、ヘッド。入力の特徴数は 256 の倍数に詰める (隠れ 2688 を 2816、専門家の 1856 を 2048、共有の
  専門家の 3712 を 3840)。詰めた分の重みと入力は 0。混合は 2 つのフェーズ: ルーティングする専門家の up
  (`OP_GEMV_Q4K`。選んだ 6 つの専門家の 32 行の単位の組を 10 チャネルに分け、1 チャネルの範囲は専門家 2 つまで:
  ヘッダ 1 つと重みの BD 2 つ) と、その横で共有の専門家の up (残り 6 チャネルで Q8、`flmdec.Sub`)。ホストで relu² の
  あと、それらの down (ルーティングのチャネルは 2 タスク。入力は専門家ごとのもの)。ホストはルーティング (シグモイドの
  スコア、スコアとバイアスの和で上位 6、正規化して 2.5 倍)、Mamba-2 (畳み込み、float32 の走査は AVX2 の行、ゲート付き
  のグループの正規化)、注意 (float32 のキーと値、キーを 20 の作業者に分ける)、正規化をする。Qwen4 のエンジンの
  デバイス上のルーティングは使わない: その `OP_DOT` は行が 2304 まで、ハブは softmax の上位 8。
- **プロンプト** (`prefill.xclbin`): 1 パス (最大 1024 行) の行に対して積をまとめて行い、デコードの重みの単位を
  その場で読む。並びはそのために選んだ: 密なラウンドは 1 グループ 4 単位 (64 行。プリフィルの配列の列のグループ)、
  専門家の up と down は 32 行の単位の組。512 の倍数を超える入力の特徴は、列のブロックを 1 つ余分に流す
  (`DQWeights.ExtraCB`: グループの後の単位。そこでの x は 0。バッファには 4 単位の余白を持たせる)。共有の専門家の
  6 チャネルは明示する (`DQWeights.Ch`)。混合は 2 回の実行 (共有の専門家の up と専門家の up、ホストで relu²、次に
  それぞれの down)。ホストの Mamba-2 は行を (ヘッド、状態の 8 行) ずつ回し、注意は kv ヘッドごとのブロックの sgemm
  (1 ブロックにクエリ 128 行。softmax はベクトル演算で正規化せずに計算し、その和で出力を割る)。2 つのパスを同時に
  走らせる (`NHPromptPasses`。パスごとに実行器とバッファを持ち、0.66 GB)。パスは、前のパスが層の Mamba-2 や注意の
  状態を使い終えてからその状態を使う。一方のパスのホストの仕事が、もう一方の NPU の待ちを埋める。ロジットは 1 パス
  ずつ回したときとビット単位で同じ。
- **エクスポート** (`WriteNHExport`、finish の `flm: nemotronh`): デバイスのイメージ (`nh-layerNN.bin`、
  `nh-upNN.bin`、`nh-dnNN.bin`、`nh-lm.bin`)、`host.safetensors` (正規化、Mamba-2 の小さなテンソル、float32 の
  ルーター、トークン表の Q8_0 の行)、リリースの config とトークナイザー: 21.05 GB。bartowski の Q8_0 の GGUF を
  ハブから範囲ごとに読んで書く (`gguf.OpenAt`、`internal/httprange`。ディスクから読むのと同じバイト)。ルーティング
  する専門家はその重要度行列で Q4_K に合わせる (`QuantizeQ4KUnitImp`、llama.cpp の重み: 重要度 × √(σ² + w²))。
  ディスクからなら 226 秒。このレシピではパイプラインはリリースの重みをダウンロードしない。

測った値 (Ryzen AI 9 365、59 GB、2027-01-01):

| 項目 | 結果 |
|---|---|
| 答え (貪欲) | "The capital of Japan is Tokyo."、富士山を 3 文で、rune 単位で文字列を反転する Go の関数。チャットのエンジン (`TestNemotronHFLMChat`) で `get_weather` の呼び出しとその応答からの答え。保った状態から 284 トークンを読み直す |
| ホストでの GGUF の Q8_0 に対して (`NHRef`、同じホストのコード。英語 / 日本語の文章 128 トークン) | KL 0.051 / 0.033、top-1 はどちらも 116/128。パープレキシティ 11.6 / 12.9 (参照は 11.0 / 12.5) |
| Q4_K の専門家だけ (`NHRefQ`: エクスポートの専門家を正確な float32 で) | KL 0.044 / 0.033: オーバーレイの bf16 の演算が足す分は小さい |
| 同じ単位でのホストとの積ごとの比較 (`FLMDEC_CHECK=1`、ランダムな重み) | 密と共有は 1e-3 未満。専門家の up は 0.6 %、down は 1.3-1.9 % (カーネルの bf16 の部分和。relu² の入力はすべて正) |
| デコード | 14.9-15.1 トークン/秒 (1 ステップ 66 ms、うち NPU 55.7)。8192 位置の後で約 79 ms、16384 の後で 94 |
| プロンプト | 1024 トークン 2.3 秒 (448 トークン/秒)、100 で 0.8、2048 で 3.2、4096 で 6.6、8192 で 14.2、16384 で 34.1 (注意が fp32 のときは 4096 で 6.9、8192 で 16.3、16384 で 40.5。1 パスずつだと 4096 で 10.1、8192 で 22.7、16384 で 61.9)。チャットのエンジンで 284 トークン 1.6 秒 (デコードのステップでは 19.8)。2048 トークンの後のロジットをデコードのステップと比べて KL 0.0115、最上位のトークンは同じ |
| メモリ | 常駐の最大 23.1 GB (キャッシュ 32768、プロンプト 16384)。そのうち固定したバッファが 21.6 GB |

デコードの 1 ステップの内訳 (`FLMDEC_PROF=1`、ms): 混合 29.4、`ssm_in` 14.4、ヘッド 7.0、`ssm_out` 6.2、注意の積
3.4、ホストの Mamba-2 3.0、ルーター 1.0。NPU は 1 トークンに約 2.87 GB (`ssm_in` 0.71、混合 1.36、ヘッド 0.39) を
46-56 GB/s で読む: メモリで決まる。次はバイトを減らすこと (4 ビットの `ssm_in`) だが、HTP では品質を落とした。
試したこと: ホストの silu を float64 からベクトルのシグモイドに (Mamba の層 1 つで 0.39 ms から 0.12)。プロンプトの
畳み込みをチャネルごと (飛び飛び) から行ごとに、注意をキー 1 つずつから sgemm に、走査をヘッドごと (64 を 20 コアで)
から (ヘッド、8 行) ごとに: 1024 トークンで 2.9 秒から 2.3 秒。長いプロンプト: softmax のスカラーの繰り返しを
ベクトル演算に (8192 トークンで注意が 8.3 秒から 7.2 秒)。次に 2 つのパスを同時に (4096 で 10.1 秒から 7.1 秒、16384
で 61.9 秒から 41.4 秒)。3 つにすると 4096 で 0.2 秒縮むだけで、0.66 GB 増える。そこで注意の 2 つの積を bf16 にした (`MulBF16`: AVX512-BF16 の VDPBF16PS による 8 × 32 のカーネルで、
sgemm の 1.3〜2.2 倍。キーと値はパスごとに 1 回詰める): 16384 トークンで 34.1 秒、8192 で 14.2、4096 で 6.6。2048 トークンの後の
デコードのステップとの KL は 0.0058 (fp32 では 0.0115)。fp32 のときは 16384 でホストの注意が 40.5 秒の
うち 37 秒: 約 13 TFLOP を 455 GFLOPS で、CPU の sgemm が出せる値に近い。NPU には載せない: プリフィルのオーバーレイの
積は bf16 で書き出す (スコアには粗すぎる)。またヘッドの 128 値では 512 値のタイルの 4 分の 1 しか埋まらない。

## テスト (`internal/llm/nemotronh`)

- `TestAgainstFP64`、`TestPartsOneByOne`: 小さなモデル (`MEM*EM-E`: 4 のヘッド 8 個とグループ 2 つの Mamba2、注意 4 対 2、
  32 の専門家 8 個から 2 個) を 21 トークン (走査の塊 2 つ) で float64 の参照と比べる: 各 E ブロックの後の隠れ状態、
  `moe_x_N`、最後のブロックの後の隠れ状態 (NoHead)、ロジット。
- `TestCachedSteps`: ホストの状態で 3 トークンずつ、4 トークンずつ (有効 4、2、4、1、3、4、3)、1 トークンずつ。
- `TestCascade3Config`: リリースの config.json、そのテンソルの形、24 パート。
- わざと 18 通り壊すと、どれも失敗する: B と C のグループを交互に、D なし、グループに分けない norm、silu(z) なし、
  畳み込みのバイアスなし、減衰の倍率違い、塊の間で状態を渡さない、状態を減衰させない、step_valid なし、塊の中の
  減衰なし、relu² の代わりに relu、因果的マスクなし、共有の専門家なし、畳み込みのタップを逆順に、kv ヘッドの入れ替え、
  窓の 1 行ずれ、`moe_o_N` を足さない、最終 norm なし。

## 未解決

- ホストの専門家: ゲートなしの並び (up だけ) と relu² を `experts.Host`、`internal/lowbit`、IRON の MoE のカーネルに。
  `HostRouted`、`HostDerived` (専門家を層ごとに MXFP4 と q2k/q3k に)。
- Neural Engine: 走査の状態とその積の fp16、`relu2Div`、塊の長さ。
- AMD: 下書き (オーバーレイは 1 タスク 1 行なので、検査は 1 行ごとに 1 ステップかかる)。
- Snapdragon: ハブへのパッケージの公開 (models.yaml でのその固定)、MXFP4 の専門家、HTP のデコードの品質 (CPU の
  Q8_0 に対して 1 トークンずつの KL 0.070。CPU では起きない top-1 の入れ替わり)。

## 採らなかったもの

- モデル全体を fp32 の PyTorch と比べる: リリースは bf16 で 63 GB。
- 行を 256 に詰めて (2816 と 2048) 専門家を Q3_K にする: HTP は Q3_K を 1 重みあたり 4 ビットのタイルで持つので、
  専門家 1 つが 5.4 MB で Q4_0 の 5.6 MB と変わらず、詰めた GGUF (15.95 GB) は HTP のセッションのマップに失敗した
  ("buffer mapping failed" の後に例外)。
