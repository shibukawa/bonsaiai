# FastFlowLM との比較 (AMD の NPU)

[English](amd-flm.md)

AMD の公式の LLM ランナー FastFlowLM (FLM、[github.com/ROCm/FastFlowLM](https://github.com/ROCm/FastFlowLM)) が、同じ XDNA 2 の NPU でどうやって速く動かしているかを、BonsaiAI と同じモデルで比べた記録。読んだのは FLM の c8106a2 (2026-12-07) と BonsaiAI の main (1e0572ef、2026-12-09)。FLM の NPU のカーネル、IRON の設計、エンジンは `flm-dev-kit/` に MIT で公開されている (`FLM_Xclbin/` がカーネルと配列の設計、`FLM_DLL/detail/<モデル>_npu/` がホストのエンジン、`FLM_Q4NX_Converter/` が重みの形式)。BonsaiAI 側の設計は [AMD](amd.ja.md)、[AMD の LLM](amd-llm.ja.md)、[MoE](moe.ja.md)。

注意: FLM の数字は FLM が公開したもので、機械が違う (Strix Halo の Ryzen AI Max+ 395、Kraken Point の Ryzen AI 7 350)。BonsaiAI の数字は Ryzen AI 9 365 (Strix Point)。NPU は同じ 8 列の XDNA 2 だが、メモリの帯域は機械で違う。FLM は Strix Point と Kraken Point を「同程度」としている。下の差は同じ機械で測ったものではない。

## 速さ

| モデル | FLM のデコード (1k) | BonsaiAI のデコード | FLM のプロンプト | BonsaiAI のプロンプト | FLM の機械 |
|---|---|---|---|---|---|
| Inkling-2-Mini | 11.6 tok/s (DFlash 2 で 25〜30) | 5.5 tok/s (中断、PR #503) | 742〜1080 tok/s | — | Strix Halo |
| LFM3-1.7B | 41 tok/s (24.4 ms) | 16.8〜16.9 tok/s | 1092 (1k)〜1543 (2k) tok/s | 約 1730 tok/s (1010 トークン)、12288 で 1092 | Strix Halo |
| Gemma 4 E2B | 22.6 tok/s (44 ms) | 11.0 tok/s (91.2 ms) | 721 (1k)〜1124 (8k) tok/s | 要再測定 (下) | Kraken Point |
| gpt-oss-20b | 18.2 tok/s | 20.2 tok/s | 221 (1k)〜477 (8k) tok/s | 約 140 tok/s | Kraken Point |
| Qwen3.6-35B-A3B | 17.5 tok/s | 8.8〜8.9 tok/s (全専門家を常駐) | 102 (1k)〜281 (32k) tok/s | 約 83 tok/s | Kraken Point |
| Qwen3.5-4B (FrogNano-4B) | 18.8 tok/s | 20.5 tok/s (下書きつきのコード編集で 62) | 約 1700 tok/s | 1654 tok/s (2048 トークン) | Strix Halo |
| Whisper large-v3-turbo | 20 ms/トークン、エンコーダ 606 ms/窓 | 約 12 ms/トークン、542 ms/窓 | | | Strix Halo |

FLM の数字は `docs/docs/benchmarks/*_results.md`。gpt-oss と Whisper では BonsaiAI の方が速い。LFM3、Gemma 4、Qwen3.6、Inkling では FLM が 2 倍前後速い。差の大部分は、デコードで配列の設定をし直すかどうかで説明できる (下)。

## FLM の速さの源

### 1. 配列を設定し直さない (常駐の overlay)

FLM のデコードは、モデルごとに 1 つの xclbin (`layer.xclbin` か `decode.xclbin`) の配列が全層を受け持つ。各コアは自分の役割 (GEMV、注意、norm、RoPE、GLU、畳み込みなど) のプログラムを常駐させて回り続け、層の種類 (窓の注意か全体か、畳み込みか注意か、KV の共有か) は RTP の値で切り替える。トークンの間も層の間も、配列の設定は書き直さない。

- LFM3 (`FLM_Xclbin/LiquidAI/lfm3_npu_bin/iron/flowArch_aie.py`): GEMV 16 コア (列 2〜5)、注意 8 コア (列 0 と 7)、RMS、RoPE、畳み込み、GLU の glue コア。GEMV コアは RTP の `IS_ATTN` で相の並びを選ぶ (`kernel/proj.cc:320-348`)。1 層が 1 回の実行
- Gemma 4 (`FLM_Xclbin/Gemma4/decoding/iron/layer_aie.py`): GEMV 16 コア (列 0、1、6、7)、注意 1 列、PLE の 4 コア (列 4〜5、shim 4 と 5 から別に読む)、RMS / GLU / RoPE の glue コア。命令列は 4 種 (全体、窓、全体の KV 共有、窓の KV 共有)
- Qwen3.6 (`FLM_Xclbin/Qwen3_6/qwen3_6_moe_decoding/iron/layer_aie.py`): GDN の層と注意の層を同じ配列で。GDN は列 4、注意は列 3。GDN の fp32 の状態 (1 層 2 MiB) は DRAM に置き、毎トークン shim 4 で読み書きする
- 層の中の値は、コアからコアへの stream で渡し、DRAM に戻さない

BonsaiAI は、演算子ごとに配列の設定を書き直す (約 40 µs + 2.3 µs/KB)。1 トークンで LFM3 は 226 回、Gemma 4 E2B は 507 回、Qwen3.6 は 81 コマンドとその中の設定のし直し。重みを読む時間 (重み ÷ 50 GB/s) を引くと、LFM3 で約 35 ms、Gemma 4 で約 55 ms、Qwen3.6 で約 60 ms が設定のし直しとコマンドの費用になる。常駐の配列は gpt-oss (`GptOssStep`) にしかなく、そこだけ FLM より速い。`Lfm3Step` (`tools/amd/iron_lfm3_layer.py`) は main にあるが、デコードの速さはまだ文書にない。

### 2. NPU への投入を減らし、CPU の仕事を重ねる

投入の数は FLM の中でも世代で違う。

| 形 | 1 トークンの投入 | モデル |
|---|---|---|
| 層ごとの実行 + 出力層 | 25 (層 24 + 出力層)、同期の実行 | LFM3 |
| 層を `xrt::runlist` にまとめる + 出力層 | runlist 1 + 出力層 1 | Gemma 4 (35 層)、gpt-oss (24 層)、Qwen3.6 (40 層 + 別の `lm_head.xclbin`) |
| 1 トークン 1 実行 | 1 (出力層も同じ窓で) | Inkling 2 (`inkling2_fused.cpp`)、Qwen4 (`Q4M_DECODE_PERSIST`) |

どの形でも、次のトークンの命令列は、今のトークンの出力層が NPU で動いている間に CPU で作る (`set_context_length`、Inkling 2 は `run_token_pipe`)。MiniCPM-V の測定で、runlist の作り直し 2.6 ms が出力層の下に隠れている (`FLM_Xclbin/MiniCPM_V/decoding/ANALYSIS.md`)。命令列は aiebu を通さず ELF を直接書く (`set_elf_writer`、`launch::txn::to_elf`。aiebu より約 7 倍速い)。Gemma 4 は、出力層の後に空の実行で層のコンテキストに戻し、その間に CPU が標本を引く。

BonsaiAI は 1 コマンドの境目が約 0.1 ms (`ERT_CMD_CHAIN` でも)。FLM の launchlib の測定では runlist の中の 1 実行が約 17.5〜20 µs。差が `ERT_START_NPU_PREEMPT_ELF` と `load_pdi` とスクラッチパッドから来ているかは確かめていない。

### 3. デバイスの上での経路選択 (MoE)

FLM の MoE は、上位 k 個の専門家を NPU のコアが選び、そのコアが control packet で shim の DMA の記述子 (アドレスと長さ) を書き換えて、選んだ専門家の重みを流させる。ホストへの往復も、コマンドの境目もない。

- gpt-oss: router のコア (CT(6,2)/(6,1)) が上位 4 個を選び、列 2〜5 の shim の BD 12〜15 を書き換える (`FLM_Xclbin/GPTOSS/gpt_npu_bin/kernel/gptoss_moe_router_slave.cc`)
- Qwen3.6: router のコアが上位 8 個を 4 個ずつ 2 回 (`qwen3_6_moe_npu_sequence.cpp:564-594`)
- Inkling 2 と Qwen4: hub のコア (`decode_layer/kernel/hub.cc`、`hub_ctrl.hpp`) が専門家の半分を 1 つの BD で読ませる (Inkling 2 は 1 層で 32 個の BD)。Qwen4 はさらに、ホストが DDR に書いた命令の塊を hub が読んで BD を書く (1 トークン 1 実行)
- 必要なのは、コアから shim の TileControl への packet の経路と、ホストからのコアのプロセッサバスの有効化 (`0x32038` の bit 0 への maskwrite)。XRT の機能ではなく、ハードウェアとファームウェアの機能

BonsaiAI の gpt-oss と Inkling 2 は、経路を「次のコマンドのスクラッチパッドの語」に書く。スクラッチパッドはコマンドごとに 1 回しか読まれないので、層ごとにコマンドを区切る必要がある ([performance](performance.ja.md))。BonsaiAI はデバイスのアドレス (`BO_SHARE` の vaddr) を知っているので、FLM が XRT の下でやっている「アドレスを読み出すための実行」は要らない。

### 4. 重みを読む順に並べておく

FLM は読み込みのときに一度、重みを配列が読む順に並べ替える (`reorder_cpy`)。

- Inkling 2 と Qwen4: Q4_K の 4736 バイトの単位を、コアが使う順に並べる。行列ごとに 1 チャネル 1〜2 個の BD。各タスクの先頭の「ヘッダの単位」に処理の内容を書くので、コアはホストの命令なしに次の仕事を知る
- LFM3、Gemma 4、Qwen3.6: 512 行の組ごとに、列ごとに 2 つの BD を交互に使う。32 行の帯を 2 つずつ組にして、1 つの BD が 64 行 × K の連続した範囲になる

BonsaiAI の Inkling 2 の常駐の配列は 1 層に 768 個の記述子があり、1 コマンドの時間は制御コードの命令の数にほぼ比例していた。

### 5. 重みの読み込みの帯域

FLM の MiniCPM-V の測定 (Krackan、DDR5-5600、ピーク 89.6 GB/s): DMA で読むだけなら 1 チャネル 13.7 GB/s、8 チャネル約 55 GB/s、**16 チャネル 78.7 GB/s**。8 チャネルで重みを流す配列は 44〜50 GB/s で頭打ちになり、16 チャネルにすれば 1 トークン 4〜5 ms 速くなると見積もっている。新しい配列 (Inkling 2、Qwen4) は、16 本の shim のチャネルを memtile を通さずに 16 の stream コアへ直接つなぐ。

BonsaiAI の Strix Point の測定 ([amd-xdna2-bench](../amd-xdna2-bench.md)) は、8 チャネルでも 16 チャネルでも 54〜57 GB/s で増えない。FLM は shim の BD に AxCache 0x0E (`aggressive_cache`、`npu_cmd.hpp`) を付けて重みと KV を読む。launchlib の既定は AxCache 2 と最大の burst (512 B)。BonsaiAI の `tools/` は AxCache も burst も指定していない。機械の違い (メモリの種類と帯域) かもしれないが、BonsaiAI の上限が 55 GB/s である理由は確かめていない。

### 6. launchlib (1 つのハードウェアコンテキストでの切り替え)

FLM の古い形は xclbin ごとにハードウェアコンテキストを持ち、切り替えに 2.2〜2.7 ms かかる (出力層が別の xclbin なら 1 トークン 2 回)。`aie2p-launchlib` は、前の app が使ったものだけを戻す「warm」な命令列を作り、プログラム、ロック、BD を control packet で各列に並べて流す。測定 (32 コア): プログラムだけの切り替え 24.5 µs、全部の切り替え 77.5 µs、ハードウェアコンテキストの切り替え 2196 µs。Qwen3.5-4B、d3、r2t2、Inkling 2 で `.switches` として出荷している。

注意点として、AIE2P の shim の DMA のチャネルにはリセットのビットがなく、前の app が残した shim のタスクが次の app に当たる (`aie2p-launchlib/launchlib/README.md`)。BonsaiAI の「プロンプトの塊の前に空の ELF を走らせないと止まる」(`chunkBarrier`、原因不明) の原因はこれかもしれない。

BonsaiAI はもともと 1 つの full ELF を 1 つのハードウェアコンテキストで動かすので、この切り替えの費用は払っていない。BonsaiAI の演算子ごとの設定のし直し (約 40 µs + 2.3 µs/KB) は、launchlib の warm な切り替えと同じくらいの費用なので、launchlib を入れても速くはならない。BonsaiAI の control packet での設定の試み (`--load-pdi-to-ctrl-pkt`) が負けた理由 (aiecc が約 123 の小さな DMA を出し、それぞれ待つ。[amd](amd.ja.md)) は、launchlib の「列ごとに 1 つの packet の流れ、全列並べて、列ごとに Sync 1 回」で解けている。

### 7. 重みの形式と計算

| 形式 | 中身 | ビット/重み | 使うモデル |
|---|---|---|---|
| Q4_0 (min の面を残す) | bf16 のスケール + int4、32 ごと | 5 | LFM3 (LiquidAI の量子化を意識した Q4_0 の GGUF から) |
| Q4_1 | bf16 のスケールと min + uint4 | 5 | Gemma 4、gpt-oss の注意と出力層 |
| Q4_K | 32 ごとに uint8 の s / m、256 ごとに bf16 | 4.625 | Inkling 2、Qwen3.6、Qwen4 の専門家 |
| Q8_0 | int8 + bf16 のスケール | 8.5 | Qwen3.6 と Inkling 2 の出力層、Qwen4 の専門家以外 |

活性は bf16 のまま量子化しない。32 の組を fp32 で x と足し合わせてからスケールを掛け、K の全体を fp32 で足す。`quant.md` によると、精度を決めるのは形式で、計算の経路はほとんど効かない。

BonsaiAI は注意と畳み込みを q8 に残し、MLP と出力層を q4nx にしている。Gemma 4 E2B では q4 の注意を試して採らなかった (KL 0.229、q8 で 0.097)。Inkling 2 の I4 の射影は x を int8 にして掛けたので、KL が 0.11 になった (FLM の Q4_K は 0.018)。

### 8. プロンプト

- LFM3: 128 トークン未満のプロンプトは CPU で動かす (`lfm3_npu_detail.hpp:61`)。BonsaiAI の 16 トークンは 386 ms で、その 6 割は 1024 行の塊の GEMM と逆量子化
- Gemma 4 の `flash`: プロンプトを 1 つの `fused_prefill.xclbin` (列 1〜6 が Q4_1 の逆量子化と行列積、列 0 が全体の注意、列 7 が窓の注意) で、128 行単位。KV を共有する 20 層は最後のトークンだけ (BonsaiAI の `Gemma4Tail` と同じ考え)
- MoE: 塊は 4096 トークン。Qwen3.6 の 256 の専門家から 8 個なら、1 つの専門家に平均約 128 行が集まり、行列演算器に向く。BonsaiAI の Qwen3.6 は 256 トークンの塊 (1 つの専門家に約 8 行) で、16 レーンのベクトルの積和
- Qwen4: 1 層の全専門家を 1 回の実行で (gate|up と GLU、次に down)、専門家ごとの行の数 (16〜128) を実行時に渡して詰め物をしない。デコードと同じ重みのバッファを読む。625〜735 tok/s
- 投機的デコード: DFlash 2 (下書き 7 トークンを 8 行の確認の配列で 1 回に確かめる) で、Inkling 2 のコードは 12.3 → 30.2 tok/s

## モデルごと

### Inkling-2-Mini

FLM は 1 トークン 1 実行 (`FLM_DLL/detail/inkling2_npu/inkling2_fused.cpp`、`FLM_Xclbin/Inkling2/decode_layer/`)。配列は stream コア 16 (行 3〜4、shim のチャネルから直接)、glue コア (行 2 と 5)、hub コア (0,5)。出力層は Q8_0 で、同じ窓の中で launchlib の切り替えで動かす。1 トークンで読む重みは約 2 GB (専門家の Q4_K が約 1.83 GB)。11.6 tok/s なら約 24 GB/s で、帯域は使い切っていない。

BonsaiAI の常駐の配列 (PR #503) は 1 トークン 49 コマンド、180 ms。うち専門家が約 64 ms (データは約 47 GB/s で上限近く)、出力層 8 ms、残りの約 100 ms がコマンドと制御コード。差は §1〜§4 でほぼ説明でき、帯域ではない。

### LFM3-1.7B

FLM は常駐の `layer.xclbin` (LFM2 の配列から派生) で、1 トークン 25 回の同期の実行。設定はし直さない。重みは全部 Q4_0 (5 ビット) で、1 トークン約 1.08 GB、24.4 ms なら約 44 GB/s でほぼ帯域で決まる。注意の層では x をホストに戻し、16 個のゲートを CPU (AVX-512) で計算する。BonsaiAI は約 1.23 GB (q8 の注意と畳み込みで +14%、50 GB/s で約 3 ms) を読み、226 回の設定のし直しが約 35 ms。

### Gemma 4 E2B

FLM は常駐の `layer.xclbin` を 35 層の runlist で 1 回投入し、出力層は別の `lm_head.xclbin` (1 トークンでコンテキストの切り替え 2 回。CPU の仕事と重ねて隠す)。全部 Q4_1 で 1 トークン約 1.48 GB、44 ms なら約 34 GB/s (帯域の約 7 割)。PLE の表は Q8_0 で、ホストが層ごとの 256 の値を書き、射影と gate は配列の中で bf16 で計算する。BonsaiAI は 507 回の設定のし直しで約 55 ms。

### gpt-oss-20b

FLM は 24 層の runlist と出力層で 25 実行。BonsaiAI の `GptOssStep` も 25 コマンドで、DMA の上限の 93% (2.53 GB を 55 GB/s で)。FLM は MXFP4 を Q4_1 の大きさの塊に詰めて 5 ビットにし (BonsaiAI は 4.3)、重みを流すのは 4 列の shim (8 チャネル、memtile 経由) だけ。BonsaiAI の方が約 1 割速い。

### Qwen3.6-35B-A3B

FLM は GDN と注意を同じ常駐の配列で、41 実行の runlist と別の xclbin の出力層 (Q8_0、約 540 MB)。全部の行列が Q4_K で 1 トークン約 2.1 GB、約 37 GB/s。経路選択は §3。BonsaiAI は約 2.3 GB で 50 GB/s なら約 46 ms のところ、112 ms かかる。差の約 60 ms は、層ごとの 2 コマンドと演算子の設定のし直し (GDN の演算子 1.06 ms の大半は読み込みと流れの組み立て)。

### Qwen3.5-4B (FrogNano-4B)

BonsaiAI は FLM 自身の Qwen3.5-4B の経路をそのまま動かす (2026-12-11、`internal/llm/flmdec` の F35。オーバーレイは `flmdec/overlay` に埋め込み、`tools/amd/flm/build.sh OUT qwen35` で c8106a2 から作る)。命令列はすべて Go で作り、FLM の生成コードの出力と 1 語ずつ照合する (`tools/amd/flm/qwen35-gold.cpp`、`testdata/q35_gold.bin.gz`)。書き出しはデバイスの像だけ (層が読む順の q4_k の塊、4 帯に並べた q4_k の出力層、Gated DeltaNet の小さい重み) で、bf16 のチェックポイントから FLM の重みつきの q4_k の当てはめで作る。

- 生成: `qwen3_5_decoding` の `layer.xclbin` を層ごとに 1 回 (32 回)、RTP の 1 回、出力層は `qwen3_5_decode.switches` で層のコンテキストに相乗り (コンテキストの切り替えなし)。48.5 ms (チャットで 20.5 トークン/秒)。FLM の公表値 18.8 トークン/秒は Strix Halo のもの
- プロンプト: acc16 の行列積のオーバーレイ (`dequant_mm_bfp16_acc16_512x1024`) に、畳み込み・Gated DeltaNet・注意を相乗りさせる (`prefill_switches_acc16`)。ホストは正規化、ゲート、x の bfp16 への詰め直し (AVX-512)。2048 トークンが 1.24 秒 (1654 トークン/秒)。FLM は Strix Halo で約 1700。ホストに残る時間 (秒): 詰め直し 0.10、alpha/beta 0.07 (NPU の裏)、正規化 0.06、残差の足し算 0.05、ゲートつき正規化 0.04
- 下書き: `verify_switches` の 8 行の Gated DeltaNet・注意の層と 8 行の出力層を 1 つのコンテキストで (49 回の実行、層の種類が変わるたびに切り替え)、生成と同じバッファを使う。注意は 8 行の鍵と値を書き、Gated DeltaNet は状態を読むだけで、採った行の分はパスが残す arena からホストが畳み込む (AVX-512、2 ms)。採らなかった注意の行は 0 にする。確認 1 回 78 ms (層 67、出力層 7、確定 3)、生成 1 ステップは 49 ms。プロンプトからの下書きでコードの編集が 62 トークン/秒。それ以外は FLM の DFlash2 の下書き器 (`dflash2_layer`、同じコンテキストの draft アプリ。`f35draft*.go`) が 1 回に 7 つ下書きする。1 回約 37 回の実行で 21 ms。英語のコード生成 20.5 → 24.6 トークン/秒 (FLM は Strix Halo で 27.6、コードで 32.9)、日本語の短い答えはゲートがあっても 20.4 → 17.8
- 精度: HF fp32 との KL は文章により 0.07〜0.17。およそ半分が量子化、半分がカーネルの bfp16 の計算 (IRON の q4 は 0.03〜0.08)

### Gemma 4 E4B

BonsaiAI は FLM の Gemma 4 の経路を動かす (2026-12-26、`internal/llm/flmdec` の G4。オーバーレイは `flmdec/overlay` に埋め込み、`tools/amd/flm/build.sh OUT gemma4` で c8106a2 から作る)。命令列はすべて Go で作り、FLM のホストのコードの出力と 1 語ずつ照合する (`tools/amd/flm/gemma4-*gold.cpp`、`testdata/g4*_gold.bin.gz`)。Q4_1 の詰め方はバイトごとに照合する (`cpu_q4_1.hpp`)。書き出しはデバイスの像だけで、Google の量子化を意識して学習した版から作る (その q4_0 の格子は最小二乗の当てはめで Q4_1 に収まる: 元の版に対して KL 0.05。普通の版を Q4_1 にすると 0.74 で、層 17 がいちばん弱い)。

- デコード: `Gemma4/decoding` の `layer.xclbin` を 1 層に 1 回 (42 回)、その後に出力層 (`lm_head_npu_bin`、別のコンテキスト)。1 トークン 72 ms、NPU は 61 ms (チャットで 13.9 tok/s。IRON の書き出しは 7.0)。出力層の softcap の RTP は E4B のビルドでは 10240 にあり、dev kit のホストのテストが書く 49152 (E2B のもの) ではない。そこに書くとロジットがすべて 0 になる。sliding の注意は渡された行をすべて見るので、ホストが位置ごとのキャッシュから窓の行を渡す (巻き戻しても壊れない)
- キーと値: 位置のキーの行と値の行を隣に置く (`G4Layer.KVInter`)。full の層は位置ごと、sliding の層は `G4Layer.Base` からの 8448 位置のバッファに持ち、ステップやパスが端を越えるときにホストが詰め直す (`slideTo`。残した窓の行より前に戻ると最初からやり直す)。文脈 32768 で NPU に 4.14 GB (sliding の層も位置ごとに持つと 5.36)。FLM の半分ずつ (K を位置ごと、V を MAX_L DK から) では、プロンプトの注意の K から V への飛びが BD の 20 ビットのストライドになり、E4B の full の層は 2048 位置を超えるとあふれる。切れた記述子は NPU を止める (一度はファームウェアごと止まり、再起動が要った)。`npuseq.Seq.Err` がそういう欄を知らせるようにした
- プロンプト: 8 列の Q4_1 GEMM (`dequant_mm_Q4_1_bfp16`。x は AVX-512 で bfp16ebs8 に詰め、デコードの像をその場で読む。MLP の up と gate の行は 2 回に分け、gate は GEMM の GELU つき) と、単独の注意 (`attention_DH_512_prefill`、`_256_`。2048 位置で融合オーバーレイの 7.7 倍と 4 倍)。層ごとの入力の行列も Q4_1 にして同じ GEMM で (デコードは bf16)。融合のプレフィル (`Gemma4/fused_prefill`) は 256 行以下のパスに使う。そのホストのコードは IRON の設計より古い (k と v は別のチャネルへ、q は列 3 か 6 から): FLM の命令列では止まるので、G4AttnSeq はできた設計のとおりに動かす。norm、RoPE、残差、キャッシュの行はホストが受け持つ。チャットで 1649 トークンを 2.4 秒、4096 トークンを 6.1 秒、16384 トークンを 25.6 秒。最後のロジットの HF に対する KL は 0.003〜0.1 (4096 トークンでデコードの KL 0.07、top-1 91 %)。残り: 1 パスに約 0.5 秒のホストの仕事、5 つのハードウェアコンテキストの切り替え
- 下書き: Google のアシスタント (`google/gemma-4-E4B-it-qat-q4_0-unquantized-assistant`) をホストで動かす (`G4Assistant`、7 つで約 13 ms)。本体のキーと値を読む。貪欲法の 150 トークンの答えで、1 回の確かめに残るのは文章で 1.6〜1.7 トークン、コードで 3.3。FLM の 8 行の確かめ (`verify_decoding`、`lm_head_8`) は移していない

### Whisper large-v3-turbo

ここは BonsaiAI の方が速い。FLM のデコーダは 1 トークンで 41 回の同期の実行 (層ごとに 10 回と出力層)。LayerNorm、softmax、bias、GELU は CPU で、そのたびに BO を同期する。出力層は別の xclbin で、毎トークン 41.5 MB の重みを `sync_to_device()` している。エンコーダは xclbin 3 つの間で 1 層 2 回コンテキストを切り替え (1 窓で約 170 ms)、launchlib での切り替えは試しただけで出荷していない。FLM から取れるのは、デコーダと出力層の q4 (1 トークン約 70 MB 減、2〜3 ms の見込み) と、エンコーダの注意の工夫 (スコアの塊を mmul の並びのまま QK^T から P·V まで使う、512 キーごとに行の最大、q を 1/8 で前もって割る) 程度。

## BonsaiAI が採るとよいもの

効く見込みの大きい順。見込みは FLM の数字と BonsaiAI の費用の式から出したもので、測ってはいない。

| | 内容 | 見込み | 費用 |
|---|---|---|---|
| 1 | **`Lfm3Step` のデコードを測る。** 1 トークンで設定を 1 回にできていれば | LFM3 59 → 26〜30 ms | 小 (測るだけ) |
| 2 | **読み込みの上限を確かめる。** `dma_bw.py` と `gemvbench` で、shim の BD の AxCache (0x0E / 2) と burst を変える | 55 GB/s が上がれば全モデルのデコード | 小 |
| 3 | **Gemma 4 と Qwen3.6 のデコードを常駐の配列に** (`GptOssStep`、`Lfm3Step`、Inkling 2 の配列を土台に)。層の種類は RTP かヘッダで選ぶ | Gemma 4 91 → 約 50 ms、Qwen3.6 112 → 50〜55 ms | 大 |
| 4 | **経路選択をデバイスの上で。** router か hub のコアが control packet で shim の BD を書き換える。gpt-oss、Qwen3.6、Inkling 2 で層ごとのコマンドの境目がなくなり、1 トークン 1 コマンドにできる | gpt-oss は投入 25 → 1、Inkling 2 は約 100 ms の多く | 中〜大 |
| 5 | **重みを読む順に並べ、行列ごとの記述子を 1〜2 個に。** 16 チャネルを stream コアへ直接 | 制御コードが短くなる。帯域は 2 次第 | 中 |
| 6 | **出力層の間に次のトークンの命令列とスクラッチパッドを作る**、短い実行は眠らずに待つ | 1〜3 ms/トークン | 小 |
| 7 | **Qwen3.6 のプロンプト**: 塊を大きく (4096)、専門家の行列積を逆量子化つきの bf16 / bfp16 の `mmul` に、Qwen4 のように 1 層の全専門家を 1 回で | 83 → 数百 tok/s | 中〜大 |
| 8 | **短いプロンプト**: 128 トークン未満を CPU か、行の多いデコードの配列で | LFM3 の 16 トークン 386 ms を大きく | 小〜中 |
| 9 | **混ぜる層の 4 ビット化** (Qwen3.6 の GDN と注意 0.6 GB/トークン減、gpt-oss の注意 0.35 GB 減)。KL を見てから | 7〜12 ms/トークン | 小〜中 |
| 10 | **Whisper**: デコーダと出力層を q4、エンコーダの q / k / v を 1 つの GEMM に、V の bias を o の bias に畳む | 2〜3 ms/トークン、約 30 ms/窓 | 小 |

## 採らないもの

- 出力層を別の xclbin にする、xclbin ごとのハードウェアコンテキスト: BonsaiAI は 1 つの full ELF で切り替えを払っていない
- launchlib の切り替えそのもの: BonsaiAI の演算子の設定のし直しと同じ費用。必要になるのは control packet の流し方 (§6) だけ
- gpt-oss の MXFP4 を 5 ビットに詰める、重みを 4 列の shim だけで流す
- Whisper のエンコーダの要素ごとの仕事を CPU に、毎トークンの重みの BO の同期、bf16 の逆量子化の常駐 (1.25 GB)
- Gemma 4 の注意を q4 に (KL が倍)

## 確かめていないこと

- FLM を BonsaiAI と同じ Strix Point で測っていない。FLM の Inkling 2 は RAM 64 GB 以上が要る (NPU が使えるのは RAM の約半分)
- BonsaiAI の 55 GB/s の上限が機械の帯域か、DMA の設定 (AxCache、burst) か
- BonsaiAI のコマンドの境目 (約 0.1 ms) と FLM の runlist の 1 実行 (約 20 µs) の差の出どころ
- Gemma 4 のプロンプトの数字は文書の中で食い違う (4K で 6.87 秒と、1024 行の塊 0.49〜0.63 秒から計算した約 2.2 秒)。FLM の 4K の約 3.8 秒と比べる前に測り直す
