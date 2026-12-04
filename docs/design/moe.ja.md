# 専門家の混合 (MoE)

[English](moe.md)

BonsaiAI が専門家の混合 (MoE) のモデルをどう動かすか: Apple の gpt-oss-20b、Qwen3.6-35B-A3B、LFM2-8B-A1B 、AMD の NPU の gpt-oss-20b、Qwen3.6-35B-A3B、Qualcomm の Hexagon NPU の LFM2-8B-A1B。経路の選択と専門家をどこで回すか、専門家をメモリにどう置くか、今の値と、何がそれを決めているかを書く。

## モデルと動く場所

| モデル | 形 | Apple (Core AI) | AMD (IRON) | Intel |
|---|---|---|---|---|
| gpt-oss-20b (`gpt_oss`、21B、トークンあたり 3.6B) | 24 層、窓 (128) と全体の注意が交互、sink、YaRN。専門家 32 個から 4 個、チェックポイントは MXFP4 | 部品は Neural Engine、専門家は CPU でチェックポイントの MXFP4 のまま (`llm.HostRouted`、`experts.Host`) | 専門家は MXFP4 のまま (`mx4`)、経路は NPU。16 GB の機械は置き場 16 とホストの経路 | なし |
| Qwen3.6-35B-A3B (`qwen3_5_moe`、arch `qwen35moe`、35B、3B) | 40 層 = Gated DeltaNet 30 + 全注意 10、hidden 2048。専門家 256 個 × 中間 512 から 8 個と、sigmoid のゲートつきの共有の専門家 (512) 1 個。bf16 で 72 GB | gpt-oss と同じ形: 専門家は CPU で、派生のチェックポイントの MXFP4 | 専門家は q4。メモリに合わせて置き場 32 / 128 / 全部 | なし |
| LFM2-8B-A1B (`lfm2_moe`、8.3B、1.5B) | 専門家 32 個から 4 個 | 専門家は Neural Engine で、重みを持たないプログラム (`llm.Routed`)。M2 以降 | なし | なし |
| Ming-Image-0.2-Design の Ling (`bailing_moe_v2`、Ling-mini-2.0 の形)、画像モデルのテキストエンコーダとして | 20 層 (最初は密)、hidden 2048。専門家 256 個 × 中間 512 から、8 グループのうち 4 グループの中で 8 個 (sigmoid + バイアス)、共有の専門家 1 個 | テキストエンコーダ (`internal/imagegen/ming`): Qwen3.6 の形で、専門家は CPU で派生チェックポイントの MXFP4、固定しない | テキストエンコーダ: 集めたプロンプトのスロット (PR #397) | なし |
| gpt-oss-120b | 36 層、専門家 128 個から 4 個 | — | 確かめただけで models.yaml にはない (採らなかったもの) | — |
| Inkling 2 Mini (`inkling2_loop`、arch `inkling2loop`、26.4B、3.4B) | 24 層 (窓 1024 が 20、全体が 4)、hidden 2304、層 6〜17 を 3 回 (1 トークン 48 層)。専門家 128 個 × 中間 1152 から 8 個 (sigmoid + バイアス、×8)、共有の専門家なし。配布の専門家は NVFP4 (層 0〜19) と MXFP8 (20〜23) | 移植済み、機械ではまだ動かしていない: 部品は Neural Engine、専門家は CPU で、NVFP4 は配布のまま、MXFP8 は Q8 に (`llm.HostDerived`) | なし | なし |

- Neural Engine と Intel の NPU は経路の `gather` を回せない。Apple では部品の間でホストが専門家を選ぶ。Intel の形はない。
- models.yaml は機械のメモリで書き出しを選ぶ (`variants`):

| モデル | 16 GB | 24 GB | 48 GB |
|---|---|---|---|
| gpt-oss-20b、AMD | `--expert-places 16 --host-route` (8.3 GB) | 全部 (14.6 GB) | 全部 |
| gpt-oss-20b、Apple | 専門家を予算まで固定 (6.4 GB) | 全部固定 (12.2 GB) | 全部固定 |
| Qwen3.6-35B-A3B、AMD | `--expert-places 32` (8.2 GB) | `--expert-places 128` (17.2 GB) | 全部 (26.3 GB) |
| Qwen3.6-35B-A3B、Apple | 固定しない (2.7 GB とページキャッシュ) | 同じ | 同じ |

- 32 GB の AMD の機械は置き場 128 のまま: 全部 (26 GB) は余裕が少ない。
- bonsaiai-chat (`internal/chat`) は MoE のモデルで下書きとキャッシュの tier を使わない (採らなかったもの)。

## 専門家の使われ方、芯、先読み (両方の会社)

- **数える**: `experts.Usage` が層ごとの選択を記録する。bonsaiai-chat はモデルとアプリのキーごとにファイルを持つ: Mac は `~/Library/Caches/bonsaiai/models/<モデル>/experts-usage/<キー>.bin`、Linux は `~/.cache/bonsaiai/models/<モデル>/experts-usage/<キー>.bin` (`--experts-key`。測るときは `off`)。`BONSAIAI_DEV=moe.usage=FILE` も同じ形で書く。AMD の `iron.Model.CountExperts` は、プロンプトはホストの経路で数え、デコードは次のコマンドのスクラッチパッドに書かれた位置の語を読み戻す (費用は測れない)。
- **`tools/moeusage`**: `prompts.tsv` (110 プロンプト、19 分野、約 25 言語)、`collect.sh`、`analyze.py`、`place.py`。結果:

| | gpt-oss-20b (32 個から 4 個) | Qwen3.6 Mac (256 個から 8 個) | Qwen3.6 AMD | gpt-oss-120b (128 個から 4 個) |
|---|---|---|---|---|
| 分野の中で、よく使う半分 | 74〜90 % | 89〜95 % | — | — |
| 全分野を混ぜて、半分 | 81 % | 81 % | 上位 64 個で 59 %、128 個で 83 % | 上位 64 個で 88 % |
| ほかの分野で選んだ半分: コンピュータ、数学 | 59 %、63 % | 60 %、63 % | 45 %、48 % (上位 64 個) | 69 %、70 % (上位 64 個) |
| 芯 (どの分野でも均等な割合以上) | 141 個 (1.9 GB)、選択の 31〜41 % | 841 個 (1.4 GB)、21〜28 % | 901 個、24〜31 % | 515 個、29〜40 % |
| 使われない専門家 | なし | なし (10 回未満は 8 個) | 少しある (10 回未満は 78 個) | 5 個 (10 回未満は 39 個) |

- gpt-oss-20b の AMD の統計は Mac とほぼ同じ (芯 140 個と 141 個、131 個が共通): 注意と mx4 の専門家で選ばれ方が同じになる。models.yaml の `experts_core` は両方の会社で 1 つ。
- AMD では、置き場の半分を超える層の芯は外す (`internal/llm/iron/pool.go`): 置き場 32 では芯が置き場の大半を取り、コピーが 34.4 → 36.7 % に増えた。
- **次の層の予測**: 層 l の専門家に入った残差に層 l+1 の norm の重みと router を掛けると、層 l+1 の専門家を予測できる (Fate、MoE-CORE)。当たり: gpt-oss-20b は上位 4 個に 86〜87 %、8 個に 97〜98 %。Qwen3.6 は上位 4 個に 44〜48 %、8 個に 72〜82 %、16 個に 95 %。低いのは 256 個から 8 個を当てる問題の大きさのためで、専門家の分かれ方のためではない。

## Apple: 専門家を CPU で (gpt-oss-20b、Qwen3.6)

### 切り方

- `llm.PlanRouted` は MoE の層ごとにモデルを切る。Neural Engine の部品は token mixer、経路のロジット、(Qwen3.6 は) 共有の専門家を回す。部品の y は「残差 + 共有の専門家」で、ホストの専門家の出力 (`moe_o_N`) を次の部品が足す。
- ホストは上位 k 個を取り (`experts.Routing{softmax, Norm}`: 全体の softmax を選んだ分で正規化し直す)、選んだ専門家を `experts.Host` で回す。SwiGLU (`ActSiLU`) と bias なしの専門家も扱う。記録に経路と norm の名前 (`MXFP4.Router`、`Norm`、`NormOffset`: 0 中心の norm は 1 を足す) があり、先読みがどのモデルでも動く。
- 書式: gpt-oss の注意は `lut8r` (行ごとのスケールつきの lut8)、出力層は `lut6r`、router は fp16 (アーキテクチャの Revision 4)。Qwen3.6 は経路と共有の専門家のゲートが fp16、ほかは lut8、出力層は lut6r。
- 専門家はチェックポイントを写像して読む (`safetensors.File.Map`、コピーしない)。gpt-oss は 10.2 GB。

### MXFP4 のカーネル (`internal/mxfp4`、NEON)

- e2m1 は表で引く。活性の行は 32 個ごとに int8 にする。1 ベクトルは SDOT、同じ専門家の 8 行以上は SMMLA (`mm28NEON`、FEAT_I8MM、M2 以降)。
- 累算は `EOR v,v,v` でなく `MOVI` で 0 にする: M3 では EOR がレジスタの前の値を待ち、和が直列になる。MOVI でカーネルが倍に (1 ベクトルの行 65 → 32 µs)。
- `mxfp4.Rows` (`mvNEON`): 複数の行を 1 回の呼び出しで。1 コア 45.6〜47.3 GMAC/秒。メモリでなく NEON の命令数で決まる (2 ブロックに約 20 個)。`Dot` とビット単位で同じ。
- 符号化 (`mxfp4.Encode`): 32 値ごとの 2 の冪の scale は、OCP の規則 (最大値の指数 − 2) とその前後のうち二乗誤差の小さいもの。値は最も近い e2m1 (同じ距離は偶数)。正規分布の値で相対誤差 0.113。

### 生成: 1 トークンの専門家

- `Host.runRow`: 専門家を一片 (重み 128 × 2048 個) に分け、どのコアもどの一片でも取る。gate/up の最後の一片を終えたコアが活性化を計算し、その専門家の down を開ける。働き手を起こすのは 1 層 1 回。呼び出し側は仕事の中にいる働き手だけを待ち、後から起きた働き手は閉じた実行を見て寝直す。前は専門家 1 個を 1 コアに渡していて、効率コアや遅く起きたコアを層が待った (8 本の働き手の後ろの 4 本は起きるのに 85 µs〜3 ms、`TestWake`)。
- 活性化は `f32.GLU` (arm64 は NEON: LD2 で gate と up を分け、Cephes の expf)。値ごとの float64 の `math.Exp` ではない: gpt-oss の専門家の 2880 個が M2 で 22 µs かかり、その間 down が待っていた。バイアスは積に足し込み、専門家の出力は `f32.Axpy` で足す。`runRow` の配列は次のトークンに使い回す (`Host.rowBufs`): 1 層 217 KB の確保で、GC の消去と返却が専門家の CPU の 16 % だった。合成の gpt-oss-20b の 1 層、M2、層の間 1.5 ms (`TestHostRunGap`): 平均 1.51 → 1.39 ms、中央値 1.11 → 1.07、p99 6.7 → 5.9。続けて (`BenchmarkHostRun`) は約 2 % で揺れの範囲: 積が 425 MB の重みを読む。
- `mem.Probe`: 範囲の 2 ページだけを `mincore` に聞き (範囲はまるごと読まれ、まるごと使われる)、1 秒以内には聞き直さない (`hostLayer.fresh`)。割り付けたファイルの `mincore` は 1 ページ 0.25 µs で、専門家の CPU 時間の 47 % を占めていた。
- 1 層の専門家 8 個、全部メモリ (`TestHostTokenTimeQwen36`): 続けて 8 コアで 0.28 ms (1 コア 0.64)、1.2 ms の間のあと 0.79〜0.90 ms。間のあとの遅さは呼び出し側のスレッドが眠るため (`BONSAIAI_TEST_QWEN36_SPIN` で消える)。未解決を参照。

### メモリ: 固定 (`experts.Host.wiring`、`experts.Placement`)

| 専門家の大きさとメモリ | 既定 |
|---|---|
| 1/2 以下 | 全部固定 (mlock)。M4 32 GB で固定なしに対し 1 層 1.8 → 0.9 ms、13.5 → 18.0 トークン/秒 |
| 1/2 超、3/4 以下 (16 GB の gpt-oss-20b) | メモリの 1/4 (16 GiB で 4.3 GB) の予算まで専門家ごとに固定: 芯が先、次にアプリの統計。30 秒ごと (初回は 5 秒後) に入れ替え、`--idle` (5 分) 後は芯以外を外す |
| 3/4 超 (16 GiB の Qwen3.6、17.1 GB) | 固定しない。ページキャッシュに載る分だけ載り (6〜7 GB)、システムはそれを空きに数える |

- これを変える設定はない: `BONSAIAI_MOE_WIRE` は 2026-11-27 になくした (測定には `BONSAIAI_DEV=moe.prefault=wait` で、最初の実行の前に全部のページを固定して読み込める)。
- Qwen3.6 を固定してもページキャッシュの取り分が移るだけ: なし 10.6、2 GB 9.1、4.3 GB 8.6〜8.8 トークン/秒で、全部メモリにある層まで遅くなった (システムの空き 19 % 対 51 %)。
- **空きメモリに追う予算** (`placer.effective`、`mem.PressureNow`、5 秒ごと): 予算 = 空き + このプロセスが固定した分 − 25 % (システムの警告の後 5 分は 35 %)。危機 (Level 4) では芯だけ。空きの 2 % 以内の変化では動かさない。自分の固定を空きに数えるので落ち着く点がある。空きの割合だけで決めると振動した。
- **警告の後** (芯より多く固定しているとき、`placer.warned`): そのときの固定より 1 段 (予算の芯より上の 1/4) 下を上限にして 10 分保ち、その後 1 段ずつ戻す。戻した直後の警告で保つ時間を倍に (最長 80 分)。起動をまたいで `experts-usage/ceiling` に残す (`Placement.Ceiling`)。
- 読み込み中の ENOMEM はその場でやり直す。
- **入れ替えの方式**: 点数を半分にして直近の割合を足す。`place.py` で比べたほかの方式も平均の当たりは 72〜74 % で、変えていない。

### メモリに無い専門家を読む

- 割り付けたファイルを各コアのフォールトで読むと 16 KB ずつで 0.4〜0.6 GB/秒。同じ SSD は 1 MiB の `pread` 1 本で 2.6 GB/秒、4 本で 4.7 GB/秒。
- `Host.readIn` / `readChosen` / `experts.reader` (`reader.need`): 行 (またはプロンプトの塊) の専門家を回す前に、メモリに無い範囲を `pread` (1 MiB ずつ、読み手を複数) でまるごとページキャッシュに読み、写像から使う。`mem.Resident` の無い OS では `madvise(WILLNEED)` に戻る (0.5 GB/秒)。`BONSAIAI_DEV=moe.need=0` でフォールトに任せる。
- **先読み** (`experts.prefetcher`、既定で入): 予測は Neural Engine の部品の間に別の goroutine で回す。予測した専門家のうち固定されていないものに `madvise(WILLNEED)` をかけ、読み手が読む。数 `prefetchN` は 1 トークンが選ぶ数、最小 4 (gpt-oss 4、Qwen3.6 8)。ディスクから専門家を読んだ後の 10 秒は上位 2 個だけ (`prefetcher.auto`、`reader.short`)。`BONSAIAI_DEV=moe.prefetch=N` で数を固定、`0` で切る。
- 冷えた読み込みの計測 (`tools/moeusage/read_bench.py`、ページキャッシュを落とす): gpt-oss-20b の専門家 1 個 (13.2 MB) は写像のページフォールトで 13.9 ms、O_DIRECT で 3.0 ms、2 MiB 読みを 4 本で 2.6 ms。Qwen3.6 (6.3 MB) は 6.9 対 1.4 ms。ページキャッシュにあれば 0.04 ms。Mac の直接読みは未計測。
- M2 (`TestColdRead`、`mincore` でメモリに無い専門家を選ぶ、1 個 13.3 MB): フォールトで 0.5〜0.6 GB/秒 (1 専門家 20〜27 ms)、`madvise(WILLNEED)` してから触れて 1.7〜1.8 GB/秒 (7.1〜8.1 ms)、1 MB ずつ 4〜8 スレッドの `pread` で 2.7〜2.8 GB/秒 (4.7〜4.8 ms)。4.8 ms でも Neural Engine の部品の間 (約 1.5 ms) より長く、SSD から読む外れは先読みで隠しきれない。

### プロンプト

- **wave** (`decode.Session.Steps`、`decode.Program.RunMany`、`chain.tier.runMany`): 128 トークンのステップを全部 1 つの部品に通してから次の部品へ。段は注意の層で切る (`RunPart(i)`)。1 ステップずつ全部の部品に通すと、ステップごとに専門家をほぼ全部読む (Qwen3.6 で 1 ステップ 17 GB、2602 トークンで 190.9 GB)。wave は 1 回だけ読む (14.6 GB)。
  - 段の間でステップごとに持ち越すもの: `decode.Program.Carry(i)` (Qwen3.6 で 1 ステップ 2.6 MB)。wave は持ち越しが 64 MB までのステップ数 (25 ステップ、3200 トークン)。
  - 印 (プロンプトの保存の 512 トークンごと) は wave の中でも取れる。ステップと部品の間で `ctx` を見て、中断した wave は前の印に戻す。
  - ステップのマスクは fp16 のバイトで直接書く (`step.stepMasks`、3 → 0.1 ms)。
  - `TestPagedWave`: 合成モデルで 1 ステップずつとビット単位で同じ。長いプロンプトは丸めが違う (wave は最初から注意のキャッシュを最後の塊の大きさにする)。
- **複数のステップの行をまとめて** (`chain.moe.runMany`、`hostRows` 512、Core AI の先頭オフロード有効時は `prefillHostRows` 2048): 専門家は 1 回の呼び出しで 1 回読む。1 行 1 層: 128 行で 0.139 ms、512 行 0.089、1024 行 0.085。`Host.Run` は (専門家 × 行) 1024 個ずつの組で回すので、持つ量は 1 ステップ分 (12 MB) のまま。
- **Core AI でのプロンプトの Neural Engine オフロード** (`experts.Host.EnablePrefillNPU`、`BONSAIAI_DEV=moe.prefill=0` で切): 24 行以上 (`moe.prefill-min-rows`) が集まった熱い専門家を、重みを持たない 4 次元バッチ積のプログラム (`G=8, M=64` または大きい専門家は `G=4, M=128`、0.1〜0.2 秒でコンパイル) で Neural Engine に流し、少ない行の冷たい専門家を裏で CPU が同時に回す。MXFP4 は NEON のレジスタ内変換 (`mxfp4.DequantizeF16`、M1 1 コア 40.3 GB/s) で交互の入力配列 (`AllocInput`) に直接 fp16 で開き、1 トークンの生成に入った時点で入力配列を解放する (生成中の追加メモリ 0)。M1 実測 (1 層、CPU 8 コア NEON 対比、コサイン 0.99994): `gpt-oss-20b` 512 行で壁時計 222.4 → **160.1 ms (1.39 倍)**、CPU 時間 1691.6 → **484〜522 ms (3.2〜3.5 分の 1)**。`Qwen3.6` wave 2048 行で壁時計 275.2 → **222.4 ms (1.24 倍)**、CPU 時間 1940.5 → **618〜706 ms (2.8〜3.1 分の 1)**。512 行でも 65.6 → **61.7 ms**、CPU 時間 1.24 分の 1。
- LFM2-8B-A1B とそれ以前: `experts.BuildRows`、`chain.moe.runRows` が選ばれた専門家を呼び出しの全部の行に 1 回ずつ回す。

### Apple の Qwen3.6

- **派生のチェックポイント** (`bonsaiai-dev mxfp4`、`qwen35.DeriveMXFP4`): bf16 の専門家 (72 GB のうち 64 GB) は 16 GB にもディスクにも入らない。各層の `gate_up_proj` (256, 1024, 2048) と `down_proj` (256, 2048, 512) を gpt-oss の形の MXFP4 (`*_blocks`、`*_scales`、gate と up の行を交互、gate が偶数行) で書く。専門家 17.1 GB、全体 22.0 GB (視覚の塔と MTP は落とす)。
  - Hugging Face から Range 要求で層ごとに読む (`HTTPSource`、4 本並び): 1 層 45〜70 秒、M3 で 39 分。層ごとのファイルなので続きから書ける。config.json の `bonsaiai_mxfp4` は最後に書く。
  - bonsaiai-chat (`llm.HostDerived`) は配布物を落とさず、キャッシュの `derived/Qwen/Qwen3.6-35B-A3B` に書く (`chat.DerivedDir`)。`bonsaiai-dev convert` は専門家の MXFP4 が無いチェックポイントを、`bonsaiai-dev mxfp4` を案内して断る。
  - 取得元のエントリにもなる (`chat.DerivedKind`、`converted/Qwen3.6-35B-A3B/any/Qwen3.6-35B-A3B/`。鍵は配布物のコミットと `derivedVersion`): 機械はそこから取り、自分では作らない。作った機械は書き戻す取得元に置く (`bonsaiai-dev models package Qwen3.6-35B-A3B/coreai`、2026-11-22)。AMD は使わない (専門家は IRON の書き出しで NPU)
  - 動かすときに読むのは専門家だけで、gpt-oss と同じくその pack から読む (`chat.ExpertsKind`、`experts/Qwen/Qwen3.6-35B-A3B/experts.safetensors`、17 GB。派生のチェックポイントの MXFP4 の tensor と router、norm をバイトのまま。レシピに `derived` を残す)。Mac は pack、Core AI の書き出し、表、tokenizer を取得元 (か Hugging Face。`bonsaiai-dev models hf plan` は pack と tokenizer を `apple` の組に入れる) から取り、配布物も派生のチェックポイントも読まない (合わせて約 20 GB。72 GB ではない)。派生のチェックポイントを取るか作るのは、変換するときと pack を作るときだけ (`chat.prepareHostExperts`)。書き出しが名指す派生のパスは `llm.localCheckpoint` が pack に読み替える (2026-12-02)
- **対応しない設定**は `ParseMoE` が断る: `mlp_only_layers`、`decoder_sparse_step` > 1、`norm_topk_prob` false、32 の倍数でない大きさ。
- **Neural Engine が内側の次元 1 の matmul を誤る**: Gated DeltaNet の出力 o = (QKᵀ ⊙ E) U + Γ Q S0 で、塊が 1 行だと `matmul (1×1)·(1×128)` になり、Neural Engine が誤る (値 40〜70 に対して 8 ほど)。1 トークンの生成が同じトークンを繰り返した。塊が 1 行のときは broadcast の mul にする (`deltaRuleChunks`)。密な Qwen3.5 の 1 トークンのプログラムも同じ変更 (Revision 2)。
- **畳み込みの窓の出力** (Revision 2): GDN の窓 `win_conv_N_new` はホストが使う 3 行だけを出す (1 トークンのプログラムは slice、128 トークンのプログラムは入力 `step_window` (1, 3, 131) との matmul。`PagedStepInputs` がステップの有効なトークンから作る)。64 MB 減る。この形はステップの途中までを残せない (下書きの一部だけの採用) ので、そのときは走らせ直す (`wholeWindow`)。密な Qwen3.5 は変えていない。
- 照合: `TestMoEAgainstFP64` (合成モデル、modeling_qwen3_5_moe.py から書いた float64 の参照と相対誤差 2.5e-6。共有のゲートの sigmoid を外す、共有の専門家を足さない、norm の前の値を渡す、を検出する)、`TestMoEPagedSteps`、`TestDeriveMXFP4` (MXFP4 を戻した重みとコサイン 0.99995 以上)、`TestMoEStepWindow`。実物の float32 の参照 `tools/ref/ref_qwen36_moe.py` (層の出力の最大 48.5: fp16 はあふれない)。KL は測っていない。
- 初回の起動: 変換と Core AI のコンパイルで約 10 分 (51 部品、2 つのプログラム)。2 回目からは 0.9 秒で読み込む。
- 16 GB での文脈: 180224 (KV 22 KiB/トークン)。

### Apple の gpt-oss-20b

- 部品: sink つきの注意、YaRN、bias つきの router。部品の間で上のカーネルが専門家を回す。
- 精度 (Neural Engine、float32 の transformers との KL、5 つの文): 注意が lut8 (16 行ごとに 1 つの表) 0.284、`lut8r` 0.069、fp16 0.033。射影の行の大きさは最大 6600 倍違うので、16 行の表では小さい行の段が足りない。`lut8r` は行ごとに最大値 (fp16、1 以下) で割り、bias の前に掛け戻す。出力層の `lut6r` は lut8 に対して平均 KL 約 +0.004、1 ステップ 10.2 → 8.1 ms。答えが最も良いのは `--format-for=self_attn=fp16`。

### Apple の Inkling 2 Mini (移植中)

- 移植 (`internal/llm/inkling2`、transformers の modeling_inkling2_loop.py から): 回を層として扱う (Layers 48、`WeightLayer`)。Ouro と同じ。毎層の router で切る (`llm.Routed`)。部品は、層の終わり (専門家の出力の post_mlp_convolution と残差) と、次の層の router まで (attention residual、2 回目と 3 回目のメッセージ、注意とその畳み込み、MLP の入力と norm)。層が隠れ状態のほかに受け取るものは、名前で部品の間を渡す: `blk_V` (塊を始める層に入る隠れ状態) と `loop_P` (回 P の出力)。
- キャッシュつきでは全部の層の注意をプログラムが行い、注意で分けない (相対位置のバイアスとトークンごとの sink がプログラムの側にあるため)。窓の層は窓のリング、全体の層は `Cache` 位置、畳み込みの窓が層ごとに 4 つ (`win_k/v/a/m_V`)。キャッシュのキーの相対バイアスは、ホストが渡す距離の one-hot (`rel_sliding`、`rel_full`: 範囲 × キー) から、ステップの中のキーのものは相対シフト (Transformer-XL の) で。全体の層の問い合わせの倍率は `log_scale` (8192 位置までは 1)。
- fp16: attention residual の norm は、2 乗する前に状態ごとに最大値で割る (残差の流れの状態で、テストの乱数の重みでは 900 に届く)。epsilon もそれに合わせる。
- 専門家: 派生のチェックポイント (`DeriveHostExperts`、配布を HTTP で 1 層ずつ読む、約 19 GB)。NVFP4 は配布のまま (値、16 個ごとの FP8 の倍率、専門家ごとの amax / 分母)、MXFP8 は Q8 に (32 個ごとの int8 と fp16 の倍率: 層 21 の専門家 0 で重みの誤差 0.54 %、コサイン 0.99999)。
- カーネル (`mxfp4.RowsNV`、`RowsQ8`、NEON): NVFP4 の 32 個は MXFP4 の 1 ブロックの 16 バイトと同じ並び。2 ブロックの SDOT の和を ADDP すると半分ずつの和になり、シフトで fp16 にした FP8 の倍率 (USHLL #7、FCVTL。値はその 256 倍) を掛ける。専門家の gate と up (2304 × 2304) を M3 の 1 コアで: NVFP4 116 µs、MXFP4 113 µs、Q8 78 µs (ベクトルの倍率は呼び出しごとに 1 回並べる)。全部メモリにある層の 8 専門家は、空いた M3 で 0.52 ms。4 コアを超えても速くならず、重みをメモリから読む速さで決まる。
- `experts.Host` は層ごとの形式 (`MXFP4.Format`)、softcap つきの SwiGLU (`ActSoftcap`)、選択に足す router のバイアス (`Routing.Bias` と `Host.RouterBias`。chain のホストの経路はこれまでバイアスを渡していなかった) を扱う。
- 回は専門家を共有する: 記録で同じテンソルを名指す層は 1 つの写像を共有し (`Host.canon`)、メモリ (26 GB でなく 15.8 GB)、使用回数、固定は最初の回の層で 1 回だけ数える。pack も各テンソルを 1 回だけ持つ。16 GB では Qwen3.6 と同じく固定しない。
- 次の層の専門家は他のモデルと同じく推測して先に読む (prefetcher: この層の専門家の入力をこの層の norm の重みで割り、次の層のものを掛け、次の router に通す)。バイアスは経路の選び方と同じくロジットの sigmoid に足す (`MXFP4.RouterSigmoid`)。Inkling-2-Mini の参照 (33 トークン、47 の層の組) で、推測の上位 8 個が実際に回した専門家の 75.7 % (バイアスをロジットに足すと 72.4 %)、上位 16 個が 92.1 %。回が始め直す所は 68.8 %。機械ではまだ測っていない。
- 照合: `TestAgainstFP64` (合成、modeling_inkling2_loop.py から書いた float64 の forward: ロジット 1.1e-5)、`TestCachedSteps` (1 ステップ 1 トークンと 3 トークン、リングのキャッシュ: 1.4e-5)、`TestDeriveHostExperts`、`TestHostFormats`。乱数の重みで transformers 5.26 そのものと (`TestWriteTinyRelease` → `tools/ref/ref_inkling2.py` → `TestReference`): 参照の入力を与えた各部品が 5e-4 以内 (fp16 の重み)、全演算を fp16 に丸めて 0.0013。専門家を float64 で回した全体: ロジット 0.0023、argmax 12/12。ホストの専門家 (int8 のベクトル、1 層あたり約 1.2 %) では tiny の乱数のモデルがずれる (argmax 3/12)。実物ではずれない (下)。
- Inkling-2-Mini を transformers 5.26 と (`TestReference`、派生のチェックポイント、チャットのプロンプト 33 トークン、fp16 の重み、M3 16 GB): テンソルは足りないもの 0、形違い 0、専門家のほかに使わないもの 0。参照の入力を与えた 49 の部品はどれも 2e-4 以内 (全演算を fp16 に丸めて 0.0016)。参照の入力でのホストの専門家は 1 層あたり 0.8〜1.2 % (コサイン 0.99993 以上)。全体: 専門家を float64 で argmax 33/33、KL 0.0012 (fp16 に丸めて 33/33、0.0019)、ホストの専門家で 32/33、KL 0.0088 (fp16 に丸めて 31/33、0.0146)。残差の流れは 349 に届き (attention residual の入力)、fp16 の 2 乗を越える: 上の最大値で割る norm が要る。参照は 175 秒、13.5 GB。HTTP での派生のチェックポイントは 39 分。
- 機械で (`TestReferenceOnNeuralEngine`、M3 16 GB、Core AI、fp16 の重み、キャッシュ 256、1 ステップ 1 トークン。49 部品、変換 8 秒): 参照の 33 トークンに KL 0.0067、argmax 31/33。そこから貪欲法で、英語で考えてから「東京です。」と答える。128 トークンで 2.3 トークン/秒: 専門家が層の 1 行に 6.6 ms (1 トークン 430 ms のうち 317 ms)。全部メモリにあれば 1.48 ms、読むものがあれば 7.84 ms (行の 59 %)。1 トークンの専門家は 1.8 GB (約 4.5 MB を 48 層で 8 個ずつ)。15.8 GB のうち 4.2 GB がメモリに残り、選んだものの 10.8 % がなかった (1 トークン約 200 MB を読む)。推測の上位 8 個が回した専門家の 75.8 %。
- 出力層の部品は、ロジットの softcap をホストに任せる (`HostSoftcap`)。20 万 58 のロジットに tanh を掛けると Core AI が部品ごと GPU に置いた (M3)。外すと全部の部品が Neural Engine に載る。lut8 の部品 (レシピの形): KL 0.0138、argmax 32/33、128 トークンで 2.7 トークン/秒。1 トークン 370 ms のうち専門家が 297 ms。
- bonsaiai-chat (`-m Inkling-2-Mini`、`develop`。チャットの書式は `chat.Inkling2`、テンプレートの出力と一致): キャッシュ 8192 (`UnpagedContext`: プロンプトの 128 トークンの呼び出しが 16384 のキーに収まる)、1 トークンと 128 トークン (最後の行のロジットだけ) のプログラム。M3 16 GB の初回、専門家のページが冷えた状態で: 考えてから「東京です。」、1.5 トークン/秒。準備 1 分 57 秒 (専門家の pack 15.8 GB は 1 回だけ書く)。派生のチェックポイントの専門家は、どちらの形式でも同じ名前 (`w13_values` など) で、ホストが型で NVFP4 か Q8 かを見分ける (`experts.FormatNVFP4OrQ8`)。準備は配布の config.json を読み、どの層が MXFP8 だったかはそこに書いていないため。準備が派生させるモデルのチェックポイントは、前もってダウンロードしない (`chat.FetchConvertInputs`: 配布の 19.5 GB を落としていた)。
- キャッシュの長さの費用: 8192 (bonsaiai-chat の値) では 1 トークン 439 ms、256 では 377 ms だった (2.3 と 2.7 トークン/秒、M3 16 GB、lut8、128 トークン)。キャッシュのキーの相対バイアスは距離の one-hot (範囲 × キー) で、ホストが毎ステップ作り (8192 で float32 の 33.5 MB)、注意の層ごとに読んでいた (48 層で 1 トークン約 218 MB)。キャッシュが大きいぶん、専門家に回るページキャッシュも減る (メモリに残ったのは 3.3 GB、256 では 4.5 GB)。今は範囲の倍数のキャッシュなら距離を 2 つのブロックで渡す (`blockedDistances`: ステップの 1024 位置前までのキーは、直前のスロットのブロックとその前のブロックにある。`rel_full_a`/`_b` が 1024 × 1024 の one-hot、`_c`/`_p` がどのブロックか)。8192 で 2.9 トークン/秒 (Revision 2)。同じプログラムをその後に回すと 2.5〜3.6 (ページキャッシュの状態による。専門家は 5.6〜6.6 GB 残る)。
- プロンプト: 1 回に s 個のクエリだと、相対バイアスのずらし (行 t を t ずらす。行を平らにして読む) の次元が s × (e + s) になる。128 ではステップ内のキーで 32768、キャッシュのキーで 147456 と、Neural Engine の 16384 を越え、Core AI は 128 トークンのプログラムの 49 部品のうち 48 を GPU に置いた (1 トークンのものは全部 Neural Engine)。`skew` は行をまとまりに分け、平らにしても 16384 未満にしてずらす (Revision 3。`TestCachedSteps` に 5 トークンを 3 と 2 のまとまりで)。128 のプログラムも全部品が Neural Engine に載り、33 トークンのプロンプトを 1 回で 8.7 秒 (前は 17.4 秒)。ただしプロンプトを読むプログラムを生成のプログラムと並べると、生成が遅くなる: 16 GB では Neural Engine が約 4.8 GB 多く持ち (wired が 4.6 GB から 9.5 GB)、メモリに残る専門家は 1.6 GB (32 トークンのプログラムでは 3.4 GB) に減り、1.3 トークン/秒 (2.5) になる。1 トークンのプログラムだけなら 3.4。プロンプトはあまり速くならない (33 トークンが 128 で 8.3 秒、32 で 5.3 秒。どちらも専門家の読みで決まる)。そこで models.yaml では 16 GB はプログラム 1 つ (`prefill: off`)、32 GB から 2 つ。
- ループの回の部品で重みが同じもの (層 6〜16 は 3 つ、17 は 2 つ) を 1 つの Core AI プログラムの関数にし (`llm.ConvertAI` の `loopStart`、`Looped` かつ `Routed` のモデル)、重みはディスクにも Neural Engine にも 1 回だけ置く。出力層は lut6r に (レシピの版 3)。プログラムは 1.8 GB から 1.0 GB (49 の部品が 25 の Core AI プログラムに)、KL は 0.0138 から 0.0145。速さは計測の揺れの内 (交互に 2.8〜3.0 トークン/秒、前は 2.8〜2.9)。
- 試して採らなかったもの: 先読みが、読み手が取る前に層を通過した読みを捨てる (1 回で約 120 個を捨てる。あってもなくても 3.5 トークン/秒)。Q8 の層 (20〜23) を NVFP4 に (16 個ごとの 4 ビットと FP8 のスケール、専門家ごとの係数。Q8 から丸めた): 専門家は 13.8 GB、交互に回して 3.4〜3.6 トークン/秒 (Q8 は 2.5〜2.8)。ただし KL は 0.0382 (Q8 は 0.0138) で、貪欲のトークンは 10 個目から分かれる。16 個ごとの FP8 のスケールを探しても (近いものの 3 つ下から 1 つ上で、2 乗誤差が最小のもの) 重みの誤差は同じ (4 層のどのテンソルも 8.6 %: 値の散らばりが正規分布ほどで、4 ビットではこれ以上近づかない)、KL 0.0314 (出力層 lut6r。Q8 では 0.0145)。層 22〜23 だけなら 0.0202 (argmax 32/33)、20〜21 だけなら 0.0293 (30/33): 4 層のうち前の 2 層が、配布が 8 ビットに残した理由になっている。冷えた専門家をページキャッシュを通さず読む (`moe.nocache`、既定で有効) ことで、前の回が読んだものを後の回が読み直すことはない: 切っても 2.7〜2.9 トークン/秒、読む量 24〜25 GB で同じ。重みの小さい後ろの専門家を飛ばす (`moe.min-ratio`): R 0.1 で 2 % を飛ばして KL 0.091 (argmax 26/33)、0.2 で 10 % を飛ばして 0.17、0.3 で 23 % を飛ばして 0.56。sigmoid の経路の重みは平らで、どれも効いている。先読みする専門家の数 (`moe.prefetch`、交互に 2 回ずつ、専門家は 3〜3.6 GB が残る状態): 0、2、8 のどれも 2.0〜2.2 トークン/秒。8 では選んだ時にメモリにない専門家が半分になる (11 %、なしでは 24 %) が、読みにかかる時間は同じ: トークンを決めるのはディスクで、いつ読むかではない。
- まだ (見込みの効果の順): プロンプトの専門家を 1 行ずつ回している (NVFP4 と Q8 はベクトルごとに `hostLayer.rows`)、キャッシュ全体への相対バイアス (直近 1024 個のリングなら one-hot は 1024 × 1024。実行時の位置からの slice は Neural Engine では GPU に回る)。

### Neural Engine の LFM2-8B-A1B

- 部品は MoE の層ごとに、fp16 の経路のロジットと専門家の入力 (`moe_x_N`、`moe_logits_N`) で終わる。ホストが上位 4 個を取り、選んだ専門家に重みを持たないプログラムを回す。int8 の重みは全部の層の専門家を持つそのプログラムの配列にある (7.22 GiB、1 回読み、`Share` するチェーンで共有)。
- 専門家のスケールは int16 の添字の `gather_nd` で引く: M2 と M3 は回り、M1 は回らない (`not_on: [M1]`、`chat` が M1 で断る)。
- `PlanRouted` に `Paged` を付けると注意でも切り (層なしの部品、`NoLayers`)、文脈 128000。
- メモリが足りないと macOS が専門家の配列を圧縮し、プロンプトが最大 3 倍かかる。アプリの `reserve_moe_memory` (`ai.LoadSettings`、bonsaiai-chat の `--reserve-moe-memory=8GB` や `50%`) でその量まで固定する。既定は固定しない: 固定した配列は、使っていない間もモデルを読み込んでいる限り固定されたまま。16 GB の M2 の LFM2-8B-A1B (2026-11-27、プロンプト 2352 トークン、生成 300、3 回ずつ交互): なし 17.0〜17.1 s、11.9〜12.8 トークン/秒、4GB 16.5〜16.9 s、12.8〜13.4、全部 (7.23 GiB) 16.1〜16.3 s、12.9〜13.6。ほかのプロセスが 6 GB を使っているとき、なし 19.1〜19.3 s、5.9〜6.3 トークン/秒、全部 17.8〜18.0 s、11.6〜11.7。固定しなくても Neural Engine が実行中の配列 4〜5 GB を固定する (固定のメモリは最大 6.7〜7.1 GB、全部固定で 10.1 GB)。

### テキストエンコーダとしての Ming-Image の Ling (Apple)

- チャットのモデルではない: `internal/imagegen/ming` がプロンプトの行を 1 回通し、隠れ状態 5、12、20 を返す (Ming の `selected_hidden_states_layers`、最後は最終の正規化の後)。カタログにもレシピにもまだない。コネクタ、DiT、VAE は移していない。`tools/coreai/minghidden` が派生、変換、実行をする。
- **派生チェックポイント** (`ming.DeriveMXFP4`、`minghidden derive`): Ming の `mllm/` (34 GB、専門家の 3 つの射影がそれぞれ bf16 のテンソル) → 8.8 GB。専門家は Qwen3.6 の派生と同じ形 (gate と up を交互、gate が偶数行)、ほかはそのまま Ling 自身の名前で (`model.model.` → `model.`)。視覚のタワー、`linear_proj`、音声の経路、ヘッド (0.6 GB) は除く。画像の経路 (`image_gate`) は学習済みのクエリの行のために残す (派生の版 2)。M1 で手元のコピーから 4 分、ピーク 1.7 GB。Hugging Face から 1 層ずつ読むこともできる (`hf:`)。
- **プログラム** (`mil.TextPart`): MoE の層ごとに 1 つ (19)。注意、共有の専門家 (lut8)、経路のロジット (fp16) を専門家の入力と並べて 1 つの出力にする。最初のものは密な層 0 を含む。各プログラムはプロンプトの長さごとに関数を持ち (`r128`、`r512`、`r2048`、重みは 1 回)、プロンプトは収まる最短のもので回り、後ろは詰め物の行 (因果)。注意は 512 クエリずつ、各塊はその最後の行までのキーだけ。部分 RoPE (128 のうち 64)。`video_rope` はテキストの行では普通の RoPE。
- プログラムの間の**ホストの段**: グループを限った経路 (`mil.Ling.Choose`、BailingMoeV2Gate のもの)、`experts.Host` の専門家、残差の加算、最終の正規化を float32 で。専門家はマップするだけで固定しない (`experts.Placement.Unwired`): 46 トークンのプロンプトでも層の専門家の大半が回り、絵 1 枚に 1 回の段のために 8 GB を固定すると取られたままになる。
- 残差は最大 14900 (最初のトークン): fp16 に収まるので `TextScale` は 1。
- 精度: Ming の `modeling_bailing_moe_v2.py` に沿った numpy の float32 の参照 (`tools/ref/ref_ming_ling.py`) に対して、PR #397 と同じ指標 (3 つの隠れ状態の Ming の `proj_directvlm`、参照の平均を引いた行での相対誤差)、46 / 49 / 197 / 1407 トークン: Neural Engine 0.077 / 0.081 / 0.090 / 0.115。専門家を MXFP4 から戻した同じ参照で 0.078 / 0.080 / 0.088 / 0.110。誤差は専門家の 4 ビットで、Neural Engine はほぼ何も足さない (197 トークンまでは MXFP4 の参照に対して 0.032〜0.041、CPU インタプリタの float32 で 0.020〜0.030。残りはホストのカーネルの int8 の活性と経路の入れ替わり)。1407 トークン (`r2048` の関数) では Neural Engine の分が増える: MXFP4 の参照に対して 0.070、最悪の行のコサイン 0.90 (MXFP4 の参照だけなら 0.94)。原因は調べていない (未解決)。AMD (注意 q8、専門家 q4nx): 0.078〜0.113。1407 トークンのプロンプトは 1 段落の繰り返し。
- M1 16 GB (macOS 27.2)、ページキャッシュに載った状態: 46 / 197 / 1407 トークンで 0.5 / 0.9 / 5.1 s (プログラム 0.27 / 0.32 / 0.97 s、残りは専門家)。プロセスのピーク 0.5 GB と、ページキャッシュの専門家。初回はデバイスが 19 のプログラムを (関数をまとめて) 約 136 s でコンパイルする。専門家 (8.1 GB) を冷えた状態から読む時間は測っていない。

- **Neural Engine での lut4 の専門家 (試し、2026-11-29、M1)**。専門家の射影の bf16 に対する重みの誤差: MXFP4 0.112、16 行ごとの表の lut4 で一様 0.15〜0.20、最小最大からの k-means 0.13〜0.16 (`minghidden lut4`)。専門家を lut4 k-means にした Ming の条件 (`ref_ming_ling.py --lut4`): 0.098 / 0.098 / 0.102 / 0.135、MXFP4 は 0.078 / 0.080 / 0.088 / 0.110。Neural Engine の DiT を通した絵は同じ (両者の差 26 dB、参照に対して 21.1 → 19.2 dB)。1 層の 256 専門家を 1 本のプログラムの定数に (`mil.ExpertsPart`、`tools/coreai/mingexperts`): 0.40 GB。専門家をまとめた batched matmul はコンパイラが落ちる ("Dram legalizer internal error")。専門家ごとの 2 つの linear ならコンパイルでき (枠の大きさ 4 つで 81 s)、Neural Engine で動く: 1 回の呼び出しは専門家あたり 8 / 16 / 32 / 64 行で 11 / 14 / 19 / 37 ms。読み込み 0.03〜0.06 s (ほかのプログラム 4 GB の後でも)。19 層で 7.6 GB、M1 が持てる約 3 GB を超えるので、プロンプトごとに順に読み込む。選べるようにつないだ (`TextOptions.Experts`、`minghidden convert -experts`: 層ごとにテキストの部品の後にプログラム 1 本、プロンプトの長さで枠 16 行か 64 行、専門家の行が残る間は呼び出しを重ねる。`TextEncoder.HostExperts` で CPU に固定): M1 でテキストエンコーダは 6.7 s、CPU の MXFP4 なら 3.5 s (46 トークンとクエリ 256 行、温まった状態。19 本を初めて読むときは 67 s)。`proj_directvlm` の参照からの誤差は 0.102 と 0.070、絵は同じ (両者の差 24.9 dB)。なので M1 では CPU が既定のまま。Neural Engine のプログラムをもっと持てる Mac は測っていない。

### 値 (Apple)

| モデル、機械 | 生成 | プロンプト | メモリ |
|---|---|---|---|
| Qwen3.6-35B-A3B、M3 16 GB (MacBook Air 15、macOS 27.2) | 10.9〜11.0 トークン/秒 (8 問 × 150 トークン) | 2602 トークン 21.0〜21.5 秒、621 トークン 8.1 秒 | プロセス 0.75 GB + Neural Engine 1.94 GB = 2.69 GB、ほかにページキャッシュ 6〜7 GB |
| gpt-oss-20b、M3 16 GB、静かな状態 | 全部固定 17.0〜18.1、予算 4.3 GB 17.5〜18.1 | 3914 トークン 33〜38 秒 | プロセス 0.5 + 予算 + Neural Engine 1.44 GiB |
| gpt-oss-20b、M3 16 GB、ページキャッシュが埋まった状態 | 生成の節の CPU の変更で 12.2〜12.4 → 14.1 トークン/秒 | 8 問で 707 トークン 14.2〜14.5 秒 | |
| gpt-oss-20b、M4 32 GB | 固定 17.4〜18.0 | 2157 トークン 26.7〜30.5 秒 | |
| gpt-oss-20b、M2 16 GB (MacBook Air)、メモリに余裕 | 既定の予算 (上限 3.1 GB) 13.9、全部固定 14.2〜14.4、固定なし 13.6〜13.7 | — | |
| gpt-oss-20b、M2 16 GB、ほかのアプリはふだんどおり | 先読みありで予算 3〜6 GB のどれも 12.4〜12.6 | — | |
| gpt-oss-20b、M2 16 GB、メモリが苦しい状態 (page-ins 1 回 23〜58 GB) | 既定の予算で英語 10.1、コード 8.8 | 77〜89 トークン 2.3〜3.3 秒 | |
| LFM2-8B-A1B、M3 16 GB | 15.0〜16.1 | 1503 トークン 8.6〜10.9 秒 | 8.0 GB |
| LFM2-8B-A1B、M2 | 12.0〜13.7 | 1624 トークン 13〜14.5 秒 | 8.0 GB |

- Qwen3.6 の 1 ステップ (10 トークン/秒のとき 106 ms): 専門家 51 ms、Neural Engine 約 55 ms (GDN の部品 1.3 ms、出力層 約 8 ms)。その後、専門家が全部メモリにある層は 0.57 → 0.36〜0.42 ms、読み込みのある層 (約 3 割) は 1.6 ms のまま。別のプロセスが 3 GB を取ると 9.8〜11.5 → 8.4 トークン/秒。
- Qwen3.6 の 2602 トークンのプロンプト: 専門家 約 17.5 秒 (14.6 GB の読み 約 4 秒を含む)、Neural Engine の部品と注意 約 3.5 秒。
- gpt-oss-20b の M2 の 1 ステップ (メモリが苦しい回、96 ms): 専門家 24 × 2.39 = 57 ms、Neural Engine の呼び出し 37 回 約 32 ms (1 回 約 0.85 ms)、ホストの注意 12 × 0.53 = 6.4 ms。余裕がある回 (80 ms) は専門家が 41 ms。37 個の部品は 1 トークンに 1.09 GB の重みを読み (出力層 436 MB)、約 34 GB/秒: 呼び出しの固定費より重みの読み出し。
- gpt-oss-20b の M2 の先読み (ほかのアプリはふだんどおり): 6 GB で +2 %、4 GB で +4 %。先読みがあれば 3 GB でも 6 GB と同じ速さ。外れの予測のぶん page-ins が 1 回 2〜3 GB 増える。
- gpt-oss-20b の M2 の `reader.need` (メモリが苦しい状態、`moe.need=0` と比べて): 英語 9.3 → 10.1、コード 7.9 → 8.8 トークン/秒。メモリに無い専門家に当たった層 18.5 → 8.6 ms。77〜89 トークンのプロンプト 4.8〜6.8 → 2.3〜3.3 秒。速さはメモリに無い専門家の数で決まる (英語は層の 4.6〜4.8 %、コードは 7.2〜7.8 %)。
- 電力 (M2 16 GB、gpt-oss-20b): 固定によらず約 7.0 W。メモリに余裕があれば 1 トークン 0.50 J、専門家をディスクから読んでいる間は 0.71 J。M3 は 8.96 W、0.52 J。

## Qualcomm: 部品は HTP、専門家は CPU (LFM2-8B-A1B)

- 標準のドライバ (HNRD 2.41) 経由の Hexagon NPU は、どの方法でも実行時の専門家の重みをグラフに持った重みの速さで読めない。共有メモリの入力、`Gather`、predication、switched ops を測った ([qualcomm.md](qualcomm.ja.md) の 4 節)。公開されている速い方法 (EStream、llama.cpp の Hexagon バックエンド) は自前の DSP コードで動き、HNRD はそれを受け付けない
- そこで部品 (畳み込み、注意、ルーター、密な層) は Core ML のプログラムを QNN のグラフに下ろして HTP で動かし、Core AI と同じく MoE 層と注意の層ごとに切る (`llm.PlanRouted`。LFM2-8B-A1B は 29 部品)。専門家は Mac の gpt-oss と Qwen3.6 と同じく CPU で、`experts.Host` が MXFP4 で回す
- 専門家は変換のときにチェックポイントの bf16 から書く (`experts.WriteMXFP4File`、`llm.ConvertRoutedGraph`)。`qnn/lfm2moe-experts-mxfp4.safetensors`、3.83 GiB を 94 秒、2 つのプログラムで 1 ファイル。派生のチェックポイントは作らない。`ConvertTiers` は MoE のモデルをバックエンドの `GraphNPU.ConvertRouted` に渡す (`internal/llm/backends.go`)
- LFM2-MoE の `expert_bias` (選ぶときのバイアス) も一緒に読む (`MXFP4.ChoiceBias`、`Host.ChoiceBias`)。CPU の経路はこれまで渡していなかった
- Windows: `safetensors.File.Map` は Unix と同じくファイルを写す (`MapViewOfFile`)。ヒープに読むと専門家の 4.1 GB のせいで、長いプロンプトの間に GC がエンジンを private 16 GB (ピーク 20.5 GB) まで育てた。写すと private 0.94 GB。Windows でも I8MM (SMMLA) を見つける (`IsProcessorFeaturePresent` の 66)。128 行の 1 層 21〜27 → 10.5〜11.9 ms

| LFM2-8B-A1B、Snapdragon X2 Plus (2026-12-03) | |
|---|---|
| 短い答え (400 トークン) | 42.7〜48.1 トークン/秒 (部品 fp16: 30.9〜32.7) |
| 5753 トークンのプロンプト | 17.5〜17.9 秒 (部品 fp16 16.3〜16.5。I8MM なし 26.0〜26.3) |
| その後 | 32.7〜35.3 トークン/秒 (部品 fp16 27.0〜27.3) |
| 1 歩 (q 1) | 36.9 ms: CPU の専門家 22 × 0.48 ms、HTP の部品 29 回と注意 6 回 |
| 長いプロンプトの後のエンジン | private 0.94 GB、ワーキングセット 2.7 GB、ピーク 9.3 GB (専門家のファイルのページ) |
| 初回の準備 | 3 分 48 秒 (変換、専門家のファイル、コンパイル 1 分 44 秒)。2 回目からの読み込み 12〜14 秒 |

- 部品は int8 と 16 ビットの活性化 (model-recipes.yaml の `qualcomm.convert`)、ルーター (`feed_forward.gate`) は fp16。範囲は、専門家で切った部品 (キャッシュは中) を CPU で回し、間で専門家を回して測る (`calib.MeasureRouted`): 線形層 89 個すべて、1 分 38 秒
- 2 つの文章 (README、Go) の 128 トークンの 1 トークンあたりの KL。同じ MXFP4 の専門家を使う CPU の float32 に対して (`calib.RoutedCPU`、`TestQNNKL`): HTP fp16 0.199 / 0.049 (1 位の一致 81 / 94 %)、int8 0.150 / 0.069 (82 / 92 %)。int8 と fp16 どうしでは 0.23 / 0.09 で、線形層の種類を 1 つずつ fp16 に残しても (埋め込みと出力層、`conv.in_proj`、`conv.out_proj`、密な MLP、注意) 変わらない: 行が選ぶ専門家が小さな差で入れ替わる (fp16 どうしをもう一度: 0)
- プロンプトの専門家を HTP で: 測ったが採らない ([qualcomm.md](qualcomm.ja.md) の 4 節)
- まだのもの: 1 歩の呼び出しを減らす (部品 29 回と注意 6 回)、qnn-ARCH のパッケージ (MoE のモデルを断る)

### Qualcomm の gpt-oss-20b (2026-12-04)

- 同じ形: HTP の部品 37 個 (fp16)、専門家は Apple と同じくチェックポイントの MXFP4 のまま CPU で (`HostRouted`、書き出しなし。取得元の専門家のパック)。読み込み 24〜27 秒
- HTP の fp16 の不具合を 2 つ直して、英語と日本語で正しく答える (思考のあと final channel) ([qualcomm.md](qualcomm.ja.md) の 3 節)
- はじめ 12.1〜12.4 トークン/秒: 1 歩 84 ms、専門家 24 × 約 1.0 ms (単体で続けて回すと 0.70: NPU の呼び出しの間にワーカーが眠る)、全体の注意 12 × 1.6〜2.0 ms を 8192 のチャンクで (Hexagon NPU の短いチャンクの形 `paged.Single` は m と l を返さず sink を足せない)、出力層 11.9 ms (fp16、1.16 GB)
- sink のあるモデルにはモデルの形で 512〜4096 の短いチャンク (`*.attnN-sinks.mlpackage`、manifest の横の `*.sinks.json` に、`llm.ReadSinkSmaller`。manifest の項目は Core AI の版がハッシュする): 17.7〜18.3 トークン/秒、79 トークンのプロンプト 1.2〜1.4 秒
- `BONSAIAI_DEV=mxfp4.spin=US`: 手の空いたワーカーが眠る前にその間待つ。3000 で 20.1〜20.2 トークン/秒 (専門家の p99 10 → 3 ms)、1000 で 18.5〜20.0。電力を測っていないので既定にはしていない

| gpt-oss-20b、Snapdragon X2 Plus (2026-12-04) | |
|---|---|
| 生成、短い会話 | 17.7〜18.3 トークン/秒 (`mxfp4.spin=3000` で 20.1〜20.2) |
| 5534 トークンの後の生成 | 14.5 トークン/秒 |
| 1363 トークンのプロンプト | 12.9 秒 (106 トークン/秒): 128 トークンの 1 回 1122 ms、専門家は 1 行 1 層 約 0.33 ms (M2: 0.139)、注意 12 × 19 ms |
| 5534 トークンのプロンプト | 98.9 秒 (56 トークン/秒) |

- 5534 トークンのあと 2 つ目の長いプロンプトで読み込みに失敗した: "Failed to map buffer"、"Could not allocate persistent weights buffer"、エンジンが終了 (0xc00000aa)。未解決
- Windows: `mem.Physical` が 0 だった (今は `GlobalMemoryStatusEx`) ので専門家を固定していなかった: 1 層 2.0 ms、p99 10 ms。固定 (`VirtualLock` と最小ワーキングセットの引き上げ) で 1.0 ms
- まだ: 長い会話の後の NPU への割り当て (上)、プロンプトの専門家 (Mac の波のように数回分の行をまとめる、Oryon の I8MM)、長い文脈の注意、出力層の int8、部品の較正 (gpt-oss は注意で分けないとキャッシュ付きで組めず、CPU の参照が作れない)、機械ごとのメモリ

## AMD: IRON (Ryzen AI 9 365)

NPU が読めるのは固定したバッファ (バンク) だけ。専門家の表の中の位置は呼び出しのときに決まる: コマンドのスクラッチパッドの語 (32 語まで) がシム DMA のアドレスに足される (`Affine`) ので、演算子は選ばれた専門家をコピーせずその場で読む。

### Qwen3.6 のデコード

- 1 層は 2 コマンドで、間に空のホストステップを置く (1 ステップ 81 コマンド):
  - **A**: mixer、残差、post-attention norm、経路の GEMV (256 行と共有のゲートの 1 行)、`MoERoute`。
  - **B**: 専門家。1 つの演算子 `MoEExperts` (gate/up と down を 1 つのプログラムで。gpt-oss の `MX4Experts` と同じ形で、活性は DRAM を回る)。表は経路が選ぶ専門家と、最後の項目として共有の専門家。silu × up × 経路の重みを gate/up の出口で (`moe_glu`)、残差を down の出口で足す。
- **`MoERoute`** (`kernels/moe_route.cc`、1 コア、ベクトル化、0.1 ms): 上位 8 個 (同値は番号の小さい方)、選んだ中の softmax (transformers と同じく bf16)、共有の sigmoid。コマンド B のスクラッチパッドの語 (`番号 × 専門家のバイト数`) を書く。どの語を書くかは、書き出しで IRON の lowering の結果 (`params.txt`、`Qwen35Moe.program_rows`) から埋めた表で決める。
  - 出力は feedback のバッファで、B の ctrl スクラッチパッドにする (manifest の `fed`、`Run.UseScratchpad`)。ホストはロジットを読まない。
  - feedback のバッファはデバイスのヒープ (`BufferInstructions`) に置く: ふつうの BO をスクラッチパッドにすると `ERT_CMD_STATE_ERROR`。コマンドの処理系はデバイスのアドレスで読むが、シムの DMA はプロセスの仮想アドレス (PASID) を使うので、ヒープのバッファの再配置には仮想アドレスを入れる (`buffer.dmaAddr`)。
- **Gated DeltaNet の演算子** (`tools/amd/iron_gdn.py`、`kernels/gdn.cc`): 8 列 × 2 コア、再帰は mlir-aie の `gated_delta_rule.cc` から。短い畳み込み (`gdn_conv`、履歴は状態の列ごとの先頭の組) とゲートつきの norm (`gdn_norm`、y/rms(y)·silu(z) を float32 で、norm の重みは `out_proj` に掛けておく) を演算子の中で。チェックポイントの枠を演算子が直接読み書きする (`gdn_operator(slots=)`)。q と k の silu はキーのヘッドごとに 1 回 (`gdn_gather_conv_v`)。in_proj (8704 行) と z (4096 行) は 1 つの表 (12800 行 = 200 列ブロック、8 列に 25 ずつ)。
- 注意の層: q、k、v、ゲートを 1 つの表 (9216 行) に。q と k の norm を 1 つの状態に書いて RoPE を 1 回に。残差は out_proj / o_proj の GEMV で足す (`into_linear`)。
- **`stepBarrier`**: 各デコードのステップの前に、デコードの ELF の空のインスタンスを別のハードウェアのコンテキストで流す (0.3 ms)。無いと、畳み込みを GDN に入れた形で、最後の層の B の後のコマンド 0 が止まる (`ERT_CMD_STATE_TIMEOUT`)。原因は分からない。同じコンテキストで流しても止まる。
- 書式: 専門家と出力層は q4 (q4nx)、mixer は q8。

### Qwen3.6 のプロンプト (256 トークンの塊)

- スクラッチパッドには 2048 個の位置が入らず、データで決まる番号でトークンを集める DMA もない。そこでプロンプトは:
  - **A**: mixer、残差 h (状態 `moe_h` に写す)、norm した hn、経路のロジット (C × 320)。
  - **ホストの route** (`moe_route`、選び出しの `topK`): トークンごとに上位 8 個、行を専門家ごとに並べ、専門家ごとの行数 (512 語: 256 個の数と埋め草の数)、本物の行だけを書く。
  - **B**: 共有の専門家 (q4 の Linear)、`MoEGroupGateUp`、`MoEGroupDown` (`tools/amd/iron_moep.py`、`kernels/moe_rows.cc`)。重みの流れは静的で、パスごとに全部の専門家の重みが 1 回ずつ流れ、コアはデータから読んだ専門家の行数だけ回る。埋め草の行は最後に置き、読み流して 0 を出す。
  - **ホストの combine** (`moeHostCombine`、トークンごとに CPU に分ける): out = h + 共有のゲート × 共有 + Σ 重み × 専門家の行 (float32 で足して bf16 に 1 回)。
- パスごとの専門家の行の上限 `MOE_CAP` = 256 (= 塊) で、塊は常に 1 パス。gate/up と down を列の 4 コアに配り、各コアは block の半分 (16 出力、q4nx の strip 1 つ) だけを持つ。それで 256 行の累算が 32 KB に入る。
- Go は manifest の `cap` を読むので、古い書き出しも動く。
- 塊が何回かのパスになるときは、後の B の前にホストが hn を書き戻す (`moeRoute.hn`)。IRON の領域の割り当てが B の出力を hn の上に置いていた。
- プロンプトの畳み込み: IRON の `CausalConv1d` と自分の状態。GDN の演算子は組の枠を飛ばす (`pairs=True`)。BonsaiAI が塊の前後で畳み込みの状態と GDN の組の間の履歴を写す (`internal/llm/iron/convpairs.go`、manifest の `conv_pairs`)。
- ホストの手順は manifest (`host`) に書かれ、Go がコマンドの間に回す (`internal/llm/iron/moe.go`)。

### AMD の gpt-oss-20b

- **mx4 の専門家** (`tools/amd/iron_gptoss_moe.py`、`kernels/moe_mx4.cc`): q8 と同じブロック (出力 32 × 入力 320)、e2m1 の 4 ビット、スケールは MXFP4 の指数のバイトのまま (カーネルで bf16 の指数の欄に入れる)、ブロックの bias。1 重み 4.3 ビット。符号 × max(m, 2m − 4, 4m − 16) で戻す。2880 = 9 × 320 なので入力は埋めない。gate と up の出力は 3072 に埋める。
- **sink** (`tools/amd/iron_sinks.py`、`kernels/mha_sinks.cc`): P×V のコアが最後の割り算の前に、行の和 l に 2^(sink·log2e − m·scale·log2e) を足す。softmax の状態を sink で始める形は誤った: 装置の exp2 は 0 より大きく下で最大 2 倍高い。IRON の MHA の P×V の worker のプログラムだけを差し替える。IRON のコンパイルのキャッシュは演算子の引数で引くので、`sink_form` を引数に足した。
- 残差を 3072 に埋める (norm の重み × sqrt(2880/3072)、eps × 2880/3072)。出力層の行は 201216 に埋め、BonsaiAI は先頭の 201088 個を読む。注意の射影は q8、出力層は q4 (GPTQ の符号は `--q4-codes` で)、router は bf16、埋め込みはホスト。窓の層は窓の中だけ読む。
- **デコードを常駐の 1 配列に** (`GptOssStep`、`tools/amd/iron_gptoss_layer.py`、`kernels/gptoss_layer.cc`): 層の演算がすべて 1 つの配列の段。1 コマンド = 前の層の専門家 (E) → q/k/v と RMSNorm、bias、RoPE (Q) → 注意 (A) → o_proj と bias と残差 (O) → router (R) → 経路 (T: 次のコマンドのスクラッチパッドの語を書く)。最後のコマンドは [E、出力層 (H)]。1 トークン 25 コマンド、PDI の読み込みは 1 回 (`unexpanded_loads`)、ステップのバリアなし (`no_step_barrier`。`BONSAIAI_DEV=iron.barrier=1/0` で逆に)。
  - 射影は 5504 バイトの q8x ブロック (mx4 のブロックと同じ大きさ)。プロンプトも同じ q8x の表を戻して使う (`Q8XDequant`) ので表は 1 つ。
  - 出力層は q4 の表をそのまま、5120 バイトずつ進む 5504 バイトの窓として読む。1 行の 2 つの部分和は BonsaiAI が足す (`logit_parts`)。
  - デコードの KV は 1 つの配列 (`cache.kv`)。BonsaiAI がプロンプトのキーと値の配列と行き来させる (`joinKV`、`splitKV`)。窓の層は 128 行の輪 (位置 % 128)、巻き戻しの後は `ringsTo` で入れ直す。`TestKVRingRewindOnDevice` で確かめる。
  - 指数関数は 1 つの `gl_exp32` (32 レーン、2^k·p(f)、bf16 の 2 リム) で softmax、glu、経路の重みに。
- **プロンプトの専門家** (`MX4GroupGateUp`、`MX4GroupDown`): 経路はホスト (`moeHostRouteMX4`)。ブロックを直接 bfp16ebs8 に組み (仮数 = 2·e2m1、指数 = E + 5。重みは正確、活性は 8 ビットの仮数に丸まる)、bfp16 の行列命令 `mac_8x8_8x8T` で掛ける。AIE2P の bf16 の `mmul<4,8,8>` は放送 mac の真似。
  - スロット: `SLOTS = 40`、`CAP = 56`。スロット e < 32 は専門家 e の最初の行、残りの 8 は行の多い専門家の続きの行 (位置は呼び出しごとの語、`slot<i>`)。重みの塊は 1 回だけコアに戻してスロットの行で使い回す。入らない塊は 2 パス。
- ホストはロジットを AVX2 で読み (`vecops.BF16ToF32`、`f32.Axpy`)、トップ k は 256 個ずつの塊を飛ばす (`vecops.MinMax`)。

### 専門家の置き場 (`--expert-places P`)

- 書き出しは層ごとにバンクに P 個の置き場と、Qwen3.6 ではその後ろに共有の専門家を持つ。置き場はバンクではゼロで、像のファイルでは穴 (疎なファイル)。全部の専門家の表は `experts.bin` (層ごとに全専門家の gate-up、続けて全専門家の down)。manifest の `experts_pool`。Qwen3.6 の演算子はどれも共有の専門家を番号 256 でなく「表の最後」として読む。
- 読み込み (`PlaceExperts`、bonsaiai-chat が `experts.Placement` を渡す): 芯、アプリの統計、番号の順に置き場を埋める。bonsaiai-chat が `experts_core` とアプリの統計を渡すのは名前で呼んだときだけ (`chat.LookupFor`)。書き出しのディレクトリで呼ぶと定義が無い。
- **デコード、デバイスの経路** (gpt-oss-20b の全部と置き場 24、Qwen3.6): コマンドを 1 つずつ出して待つ。fed のコマンドの前に、ホストが位置の語を読み戻し、置き場にない選ばれた専門家を最近使われていない置き場 (このトークンで選ばれていないもの、芯は最後) にコピーし、語を置き場の位置に書き直す (`route`、`placeChoices`)。カーネルは変えない。待つ費用は 1 トークン約 1.2 ms (gpt-oss、24 コマンド)。
- 点数: 使うたびに +1、1 トークンごとに × 0.995 (半減は約 140 トークン)。最初は統計の定常の点数を入れる。
- **デコード、ホストの経路** (`--host-route`、`internal/llm/iron/route.go`。gpt-oss の 16 GB の書き出しと 120b): 層のコマンドを注意で終える。ホストが残差 (`yo`) を読み、RMSNorm と router を CPU で (`router.bin`、転置した float32)、上位 4 個と softmax を取り、次のコマンドの位置の語と経路の重み (`moe_rw<l>`) を書く。続けて層 l+1 の上位 4 個を予測し、無いものを l+1 の置き場へ裏で読む (`guessNext`、`expertPool.inflight`)。デバイスの経路に対して (20b): コサインの中央値 0.99998、KL 0.0095。1 ステップ 50.3 → 51.9 ms。
- **プロンプト** (`poolPasses` / Qwen3.6 の `poolRowPasses`、`rowsPass`): 置き場にある専門家を最初のパスに、ない専門家は後のパスで要らない専門家の置き場へそのパスの前にコピーする。`TestPoolRowPasses` で確かめる。LFM2-MoE のプロンプトは 1 回に少数の専門家だけを動かすので (行の形は 8 個、集める形は 4 個: [amd-llm](amd-llm.ja.md))、各回の専門家にデコードと同じやり方で置き場を与える (`placePass`、プロンプトの読み込みとして数える)。MoE でない層は `experts_pool` に空の欄を持つ。
- **コピー**: 4 つの goroutine がページキャッシュの写像から写して clflush (`SyncToDevice`)。`directReads` (専門家のファイルが物理メモリの半分以上。`BONSAIAI_DEV=iron.moe.direct=0/1`) のときは O_DIRECT で、goroutine ごとの中継のバッファを通して読む (バンクの写像は O_DIRECT を EFAULT で断る)。1 専門家を 8 つに分ける。測った費用: gpt-oss の 1 専門家 (14.3 MB) はページキャッシュから 1.1 ms、O_DIRECT で 2.6 ms (フォールトでは 9.4 ms)。Qwen3.6 の 1 専門家 (1.97 MB) は O_DIRECT で 0.4〜0.7 ms、キャッシュから 0.1〜0.3 ms。
- `BONSAIAI_DEV=iron.moe.check` は詰めた後と閉じる時に全部の置き場を `experts.bin` と比べる。置き場の書き出しのロジットは全部の書き出しとビット単位で同じ (重みは同じで、置く場所だけが違う)。

### 値 (AMD、Ryzen AI 9 365)

| モデル、書き出し | 固定 / 最大 | デコード | 選択のうちコピー | プロンプト |
|---|---|---|---|---|
| gpt-oss-20b、全部 | 12.22 GiB + RSS 0.3 | 20.2 トークン/秒 (49.4 ms、文脈 4096 で 52.3、7680 で 56.1) | — | 256 トークン 1.8〜1.9 秒、2248 トークン 15.5 秒 |
| gpt-oss-20b、P = 24 | 9.44 GiB | 19.0 | 2.4〜2.6 % | 2248 トークン 17.1 秒 |
| gpt-oss-20b、P = 16、ホストの経路、O_DIRECT (16 GB) | 最大 7.7 GiB | 14.4 | 3.5 % | 1217 トークン 10.5 秒 |
| Qwen3.6、全部 (48 GB) | 24.4〜25.2 GiB | 8.8〜8.9 トークン/秒 (112 ms) | — | 1173 トークン 14.1 秒、256 トークンの塊 約 2.5 秒 |
| Qwen3.6、P = 128 (24 GB) | 14.9〜16.0 GiB | 7.5〜7.6 | 6〜7 % | 1173 トークン 19.1 秒 |
| Qwen3.6、P = 32 (16 GB、O_DIRECT) | 7.2〜7.6 GiB | 5.8〜6.0 | 33〜38 % | 1173 トークン 29.7〜29.8 秒 |
| gpt-oss-120b、P = 56、ホストの経路、O_DIRECT、先読み (64 GB) | 32.05 GiB + 1.0 | 9.7〜9.9 | 3.2 % | 74 トークン 6.1 秒 |
| LFM2-8B-A1B、全部 | 5.31 GiB + 0.1 | 19.3 tok/s (51.7 ms) | — | 33 トークン 0.9 秒、1024 トークン 2.3 秒 |
| LFM2-8B-A1B、P = 16 (AMD の 16 GB 未満) | 3.06 GiB + 0.1 | 15.0〜15.9 (62.8〜66.9 ms) | 11〜22 % | 33 トークン 1.1 秒、1024 トークン 2.5 秒 |
| LFM2-8B-A1B、P = 16、O_DIRECT | 3.06 GiB + 0.1 | 12.3〜14.5 (69〜81 ms) | 11〜22 % | 33 トークン 1.8 秒、1024 トークン 3.0 秒 |

- gpt-oss-20b の精度: HF の float32 と最上位 4/4、コサイン 0.9968〜0.9997。5 つの文の KL の平均 約 0.03。電力量: プロンプトを含めて 1 トークン 0.92 J (動いている間 15.6 W)。
- Qwen3.6 の精度 (丸めた q4、models.yaml の書き出し): HF の float32 とコサイン 0.989〜0.995 (32 トークンのプロンプトと貪欲法の 8 ステップ)、最上位 9/9。`ironlm` の閾値 0.99 に 2 つの呼び出しが届かない。GPTQ の符号 (`qwen36_gptq.py`、`--q4-codes`) では 0.989〜0.997、CPU の KL 0.0243 → 0.0185。置き場の書き出しは全部の書き出しとビット単位で同じ。
- Qwen3.6 の書き出し: 29〜37 分、最大 RSS は P によって 36〜50 GiB。16 GB の機械は書き出せないので取得元から取る。`experts.bin` 20.1 GB、1 専門家 1.97 MB。
- gpt-oss-20b の書き出し: 3 分 16 秒、最大 RSS 38 GB。
- gpt-oss-120b (64 GB の機械、OS から 59 GiB): HF との照合は 32 トークンと 3 ステップでコサイン 0.9978〜0.9992、最上位 3/4 (外れた 1 つは参照の 1 位と 2 位が p 0.052 と 0.036 の僅差で、2 位を選んだ)。次の層の先読み (上位 4 個) で外れ 9.8 → 3.1 %、9.2 → 9.7〜9.9 トークン/秒。110 プロンプトの使用統計 (`~/.cache/bonsaiai/moeusage/gpt-oss-120b-amd`): よく使う 56 個で選択の約 84 % (20b の 32 個中 16 個は 81 %)。芯 (515 個、1 層 14.3 個) を `experts_core` として渡すとコピー 3.1 → 2.8 %、10.0 トークン/秒。

### 文の符号器としての Ling (Ming-Image)

- Ming-Image-0.2-Design の言語モデル (`bailing_moe_v2`、Ling-mini-2.0 の形: 2048 x 512 の専門家 256、トークンごとに sigmoid + バイアスで 8 グループのうち 4 つの中から 8 つ、共有の専門家 1 つ) を画像モデルの文の符号器にした (`iron_bailing.py`)。プロンプトだけを通し、隠れ状態を出し、出力層はない。デコードは Qwen3.6 の MoEExperts に、グループつきで作った MoERouteSigmoid (`moe_route_sigmoid.cc` の ROUTE_GROUPS、ROUTE_SHARED)。プロンプトのチャンクは LFM2-MoE の集めた枠だけ (画像モデルのプロンプトは長い) で、共有の専門家は全行の枠 (重みは一回だけ置く)。
- 共有の置き場 (`--shared-places`、`ExpertsPool.SharedPlaces`): MoE の全層が P 個の置き場を一組だけ読む (プロンプトは層を一つずつ進む)。置き場に写すとほかの層ではそこを空にする。全部で 4 つ: NPU のバッファ 832 → 472 MiB、速さは同じ。デコードはしない。
- Ming のプロンプト (38 / 227 / 1407 トークン、専門家は O_DIRECT で読む): 3.0 / 5.2 / 13.2 秒。画像モデルの条件の Ming の float32 との差 (中心化した相対誤差): q、k、v が q8 で 0.08〜0.11、射影を全部 q4 で 0.10〜0.16。GPTQ の符号 (`ming_ling_gptq.py`、56 分) で 4 % 減。残差の回転は誤差が増えた (下と [quantization](quantization.ja.md))。

## 何が速さを決めているか

| 経路 | 今の上限 |
|---|---|
| AMD の gpt-oss-20b のデコード | DMA: 1 トークン 2.53 GB を 55 GB/s で 46 ms、実際は 49.4 ms (93 %)。残りはコマンドの境 (1 つ 0.1 ms、ファームウェアがコマンドを始める処理。1 トークン 24 個) と段の固定の時間 (A、R、T で 1 層 約 70 µs) |
| AMD の Qwen3.6 のデコード | 演算が続くたびにコアに読み込み直す (`GptOssStep` のような常駐の 1 配列でない)。GDN の演算子 1.06 ms の大半は読み込みと流れの組み立て |
| AMD の Qwen3.6 のプロンプト | 専門家のカーネルが q4nx を bf16 に戻して 16 レーンのベクトルの MAC で掛け、計算で決まる (重みを流すだけなら約 40 GB/s)。置き場ではパスごとに共有の専門家と P 個の置き場の全部を流し、256 トークンの塊は 1 層に約 200 個の専門家を選ぶ |
| AMD の置き場 | 外れのコピー (P = 32 で 1 トークン約 50 ms)。デバイスの経路では先読みの時間がない |
| gpt-oss-120b | SSD の帯域 (1 トークン約 300 MB を読む) |
| Mac の Qwen3.6 の生成 | メモリに無い専門家 (層の約 3 割、1 専門家 1.5 MB)、Neural Engine の部品 (約 55 ms)、部品の間に眠ったあとの遅いコア |
| Mac の Qwen3.6 のプロンプト | 専門家の計算: 1 専門家に 16 行以上でも 1 行 1 層 0.085 ms。4 ビットを int8 に開く命令が行ごとにかかる |
| 16 GB の Mac の gpt-oss | ページキャッシュの取り分: メモリに無く SSD から読む専門家。M2 のカーネルは 1 層 1.05 ms (約 50 GB/s、8 スレッドの単純な読み出しの 83 %。`BenchmarkGenLayer`) で、M3 の 0.9 とほぼ同じ。chat の中では 1.64〜1.76 ms で、残りは外れと部品の後に起きるコア。前の 1.85 ms (29 GB/s) はページの読み込み、眠ったコア、熱だった |

## 落とし穴

- **Neural Engine**: `matmul (1×1)·(1×N)` (内側の次元 1) を M3 の Core AI で誤る: broadcast の mul にする。
- **IRON の領域の割り当てはホストの手順の読み出しを使用に数えない**: ホストが読むバッファが後の演算に上書きされうる。ホストが読むのは、ホストの手順の直前の演算の出力か、状態に写したものだけにする。hn の上書き (NaN、後のパスの共有の専門家の破損) と、gpt-oss の hn が 2 層では正しく 24 層で崩れた件の原因。
- **シムのチャネルのタスクキューは 4 段**: チャネルごとに積むのは 3 本まで。続けて 2 回止めると SMU が戻らず (`aie2_smu_init: Access power failed`)、再起動が要った。`MoEExperts` は down の 9 本の流れを先に積んで止まった: `iron_moeprobe.AHEAD` = 2。
- DMA: 1 次元の大きさは 1023 語まで、記述子の繰り返しは 64 回まで、コマンドのスクラッチパッドは 32 語まで。スクラッチパッドの読み込みは runtime sequence の先頭に巻き上げられる (コマンドの途中でデバイスが書いた語は読まれない)。
- 層によって違う値を配列の鍵の引数にすると (gpt-oss の `kvn`)、別の配列になってコマンドごとに読み込み直す (1 層 1.80 → 4.27 ms)。照合は通るので時間を見る。
- コアのプログラムメモリは 16 KB、データメモリもあふれる。読み込むベクトルは 64 バイト境界に。実行時の添字の `vector.extract<8>` は違う値を返す。llvm-aie はある種のループや配置で落ちる。
- `--command-per-step` の書き出しでは Qwen3.6 のプロンプトのロジットが当てにならない (コサイン 0.32)。2 層に切り詰めたチェックポイントは、層 0 のほとんどのトークンが同じ 8 専門家を選び、全体のモデルと違う。
- 書き出しの `--check` は `qwen35moe --q4` で落ちる (ホストの参照の GEMM に q4 の表が渡る)。照合は `ironlm -record` と `iron_qwen35_check.py ref --stream` で。
- モデルの読み込み中に別のプロセスから `bonsaiai status` を 0.5 秒ごとに呼んだ直後に、ファームウェアのメールボックスがタイムアウトして SMU が起動しなくなったことがある (原因とは確かめていない)。測るとき、ほかのプロセスが NPU を使うと 1 コマンドずつ待つデコードは大きく遅くなる。
- **M2 の MacBook Air で測る** (しないと設定の差が揺れに埋もれる):
  - ファンのない Air は 1〜2 回続けて回すと `thermal pressure` (`bonsaiai status`) が heavy になり、同じ設定が 12.8 → 8.7 トークン/秒に落ちる。毎回 nominal に戻ってから (約 60 秒) さらに 45〜60 秒待つ。
  - `vm_stat` の Pageins を前後で比べる。Safari などのアプリを開いたままだと、生成中もシステム全体で 100〜450 MB/秒読み、1 回 7〜36 GB。
  - 設定は 1 回ずつ交互に回す (3 回ずつ)。1 つの設定を続けて回さない。
  - Core AI のコンパイル済みのキャッシュが消えると、最初の回はコンパイルし直す (約 40 秒)。比べるのは 2 回目から。
- AMD の固定の量は smaps の `/dev/accel/accel0` の写像の大きさ。`bonsaiai status` は Linux では resident を出す。
- **Mac**: bonsaiai-chat は考え中の文を標準エラーに出す: 標準エラーの「ready」の行から「[prompt」までを比べる。Core AI のキャッシュはプロセスの名前ごとで、名前を変えたテスト用のバイナリはそれぞれ 1.8 GB を足す。`--experts-key off` で測らないとアプリの統計が当たりを偏らせる。

## 採らなかったもの

Apple:
- Inkling 2 の専門家を MXFP4 に丸め直して既存のカーネルで: NVFP4 から重みの誤差 11 % (コサイン 0.994、層 8 の専門家 0)、MXFP8 から 12 % (層 21)。gpt-oss の 6.6 % の丸め直しでも KL が 2〜3 倍になった。NVFP4 は配布のまま回す (`mxfp4.RowsNV`)。

AMD:
- 専門家を小刻みに入れ替える: gpt-oss の経路記録では、450 トークンごとの更新で当たり 81.8 % (1000 トークンごとに 0.83 GB 読み直す)、16 トークンごとに 8 個で 85.3 % (6.5 GB)、外れるたびで 89.0 % (140 GB)。当たりの増加が小さい一方、読み直しは 3〜8 倍で、既存の先読みがあれば外れの費用も小さい。
- 手元にない専門家を飛ばす、または選ばれにくくする (float32 の参照だけ): gpt-oss の上位 4 個の最下位を落とすと外れは 29 % 減るが、生成した答えの KL は 0.014、wikitext 調の文では 0.095。Qwen3.6 の上位 8 個から 1 個落とすと KL 0.0095。答えが変わり、NPU では未検証。
- 選んだ専門家を作業用の状態に写してから GEMV: バイトを 3 回動かし、`Copy` は最大でも読み 26 GB/s。呼び出しごとの位置でその場で読む形に替えた。
- down を「1 列 = 1 専門家」に: 和に加算 7 回が要り、`MoEDown` の 1.7 倍。転置した down を 1 行の GEMM で: GEMV より遅い。
- gpt-oss の専門家を q4nx に丸め直す: 重みの誤差 6.6 %、KL 2〜3 倍。mx4 のまま。
- gpt-oss の注意を q6 に: KL 2〜3 倍 (CPU)。gpt-oss を全部 GPTQ に: wiki-ja が悪くなる (0.027 → 0.066)。GPTQ の符号は出力層だけ。
- プロンプトの GEMM を本物の行だけで: `valid` は 256 行単位で速くならず、行ごとの GEMV は遅い。
- Qwen3.6 のプロンプトの専門家を前もって戻しておく (bfp16): 固定のメモリが増える。
- Qwen3.6 のプロンプトの gate/up を bf16 の `mmul` 8×8×4 で: 速くならない (`filter_even` / `filter_odd` での符号の並べ替えが 1 呼び出し約 29 万サイクル、行ごとのスケールと最小値で差が消える)。
- Qwen3.6 の B と次の層の A を 1 コマンドに (81 → 41 コマンド): 17.6 → 17.6 ms。
- GDN の状態の物を二重に: データメモリがあふれる。入力だけ二重でも効かない。
- gpt-oss を 1 トークン 1 コマンドに: デバイスが書いたスクラッチパッドの語はコマンドの中で読み直されない (コサイン 0.877)。`ERT_CMD_CHAIN`: 同じかやや遅い (19.3〜19.6 対 19.6〜19.7 トークン/秒)。
- gpt-oss: 専門家のコアのプログラムを小さく (IRON が ObjectFifo の深さで展開する)、KV への書き込みを GEMV / RoPE / `QGEMVQKV` から直接 (切り替えが 1 回増える)、norm の重みを表に畳む (q8 の誤差で最上位が変わる)、glu を tanh で (PDI が 6 KB 減るだけで bf16 の精度)、router の GEMV を `MoERoute` に (切り替えと同じくらいかかる)、`MX4Experts` を列 2 コアに (計算で 2.39 ms)、x を memtile に 1 回置く (`repeat_count`) や出力を 8 行の物に (効かない)、注意のスコアを bfp16 に (誤差 3.6 %)、bf16 だけの指数関数 (経路の重みが 1.3 % ずれる)、キャッシュを続けて読む形 (止まった)。
- 置き場 32 の Qwen3.6 に芯を置く: コピーが 34.4 → 36.7 % に増えた。置き場の半分を超える芯は外し、models.yaml の Qwen3.6 の芯は Mac 用。
- **gpt-oss-120b を models.yaml に**: NPU に 32 GiB を固定し、SSD の帯域で約 10 トークン/秒に留まる。このサイズは GPU 向き。80 TOPS を超える NPU とメモリが安くなってから考える。書き出しは `iron_export_lm.py iron_gptoss_lm:GptOss CKPT OUT --max-seq-len 8192 --prefill-chunk 256 --expert-places 56`。
- `not_on` に NPU の会社を書く仕組み: 取り込んでいない (catalog とぶつかる)。Qwen3.6 が Apple でも動くので要らなくなった。

Apple:
- 経路の `gather` を Neural Engine で、Intel の形: どちらの NPU も回せない。
- Core AI の MX の型: GPU だけ (M3〜M5)。Neural Engine で MXFP4 を正確に引くと 1 専門家 49 ms。なので専門家は CPU。
- MoE のモデルの下書き: 専門家は行ごとに回るので、7 個の下書きは 8 行分の専門家 (LFM2-8B-A1B で 2.3 対 14.1 トークン/秒)。キャッシュの tier: tier ごとに専門家を全部持つ書き出しになる。
- メモリの 3/4 を超える専門家の固定 (16 GB の Qwen3.6): どの予算でも遅い。
- Qwen3.6 で 16 個の先読み (7.3 トークン/秒、外れが SSD の読みを食う)、gpt-oss で 8 個 (4 個より速くない、メモリが苦しいと遅い)、2 層前からの予測 (上位 4 個に 80〜85 %、読む量が増える)。
- 働き手を回し続ける (`mxfp4.Hold`、spinners): 0.55 → 1.0 ms で、Neural Engine の部品も同じだけ遅くなる。スレッドの QoS `USER_INTERACTIVE`: 効かない。
- SMMLA の閾値 (6 以外): 差なし。2 行 × 4 ベクトルの SMMLA: SDOT より遅い。
- 固定した専門家のほかの入れ替え方式: どれも平均の当たり 72〜74 %。
- gpt-oss の注意: ただの lut8 (KL 0.284)、int8 (Neural Engine で遅い)。`lut8r` の注意と lut6 の出力層の GPTQ の符号は既定にしない (どの文でも良くはならず、符号は配らない)。
- 生成で芯の専門家を定数の `lut4` で Neural Engine に常駐させ、外れだけ CPU と並べて回す (M1): 続けて呼べば CPU 時間は 1.18〜1.34 分の 1 になるが、部品の 1.2 ms の間が入ると Core AI の呼び出しの立ち上がりで壁時計が `gpt-oss` 1.52 → 3.79〜7.05 ms、`Qwen3.6` 0.33 → 2.66〜3.39 ms (CPU 時間も悪化) になり、コサインも 0.9916〜0.9934 に下がり、1.4〜1.9 GB の wired メモリと層ごとのプログラム数を食う。生成は CPU のままにする。
- プロンプトの専門家を Accelerate の `cblas_sgemm` (AMX) で回す (M1): 単一スレッド AMX で `gpt-oss` 512 行 596.7 ms (CPU 時間 600.4 ms) となり、上の Neural Engine オフロード (160.1 ms、CPU 時間 484〜522 ms) に速さでも CPU 時間でも劣る。
- 経路の下位の専門家を比率で切る (`BONSAIAI_DEV=moe.min-ratio=R`): 固定で 1 個落とすより KL は大幅に小さい (`R=0.12` で平均 KL 0.00077 対 0.034 / 0.0022、削減 6.6〜7.3 %) が、出力が変わるため既定では切らない。
- プロンプトの動的ウェイトの `int8 + cast` 化・重複展開排除・書き戻し並列化 (`internal/llm/experts/prefill.go`, `internal/mxfp4.DequantizeInt8` NEON カーネル): MXFP4 の 32 要素ブロックを行ごとの `int8`（`[-96, 96]`）＋行スケールに展開し、動的ウェイトのメモリと DRAM 転送量を半減した。さらに同一スロット／同一バッチ内の重複展開排除と `F16ToF32` + `Axpy` 書き戻しの別 goroutine 並列化を加えた結果、Apple M2 の `BenchmarkHostPrefillNPU`（512 行）で Qwen 相当 (`2048×1024`) が 46.30 → 36.25 ms (**-21.7 %**、276 → 353 tok/s)、gpt-oss 相当 (`2880×2880`) が 87.63 → 81.99 ms (**-6.4 %**、243 → 260 tok/s)、`Dequantize` 単体も 98.5 → 74.5 µs (**-24.4 %**) に短縮された。`gpt-oss-20b` 実モデル（M2 / 16 GB、203 トークン）でも出力は CPU 基準と完全一致し、Prefill 26.0 → 27.1 tok/s、Decode 3.3 tok/s を確認した。
- コールド専門家への `F_NOCACHE` 直接読み (`internal/llm/experts/host.go`, `nocache_darwin.go`, `BONSAIAI_DEV=moe.nocache=N` 既定 `2`, `0` で無効): 1 トークン生成時にメモリ非駐在かつ使用回数 `<= N` のコールド専門家を `F_NOCACHE` 付き fd からプール済みスクラッチバッファへ直接読み、`runRow` に渡すことでホットな専門家のページキャッシュ追い出しを抑える。`TestHostColdNoCache` で通常 mmap 読みとのビット完全一致を確認済み。
- Shared Expert（ANE）と Routed Experts（CPU）の並列実行 (`internal/llm/chain/chain.go` の `canOverlapNext`, `internal/llm/qwen35/moe.go`, `BONSAIAI_DEV=moe.parallel-shared=1` 既定オフ): `moe_o_<layer>` に依存しない独立 ANE パート（切り出した Shared Expert）を CPU の `runExperts` と並列実行する仕組みを実装した。Apple M2 / 16 GB の `Qwen3.6-35B-A3B`（67 トークン Prefill + 64 トークン Decode）で実測したところ、出力は通常版と完全一致した一方、通常版（51 parts）の Prefill 19.7 tok/s・Decode 7.2〜8.6 tok/s に対し、並列版（91 parts）は Prefill 18.1 tok/s・Decode 5.7 tok/s となった。`Qwen3.6-35B-A3B` の Shared Expert は `H=2048, I=512`（約 3.1M/層）と極小のため、+40 回の ANE ディスパッチ固定費・同期・帯域競合が隠蔽効果を上回る。Shared Expert が大きいモデル（Llama 4、Qwen2-57B-A14B、DeepSeek-V2/V3 等、1 層あたり 15〜20 MB 以上）では有効なため、機能自体はスイッチ付きで残し既定オフとする。
- CPU ワーカーの P コア数限定・ANE 完了直前の先行起床 (`BONSAIAI_DEV=mxfp4.workers=N`, `mxfp4.prewake=US` 既定オフ): Apple M2 / 16 GB の `Qwen3.6-35B-A3B`（67 トークン Prefill + 64 トークン Decode）で実測したところ、既定（8 ワーカー・prewake なし）5.1 tok/s に対し、`workers=4` は 5.0 tok/s、`prewake=200` は 5.1 tok/s、`workers=4+prewake=200` は 4.9 tok/s となり改善しなかった。`runRow` は既に動的ワークスティーリングかつ未起床ワーカーを待たない設計のため E コア除外の利点がなく、空の先行起床も実効速度を押し上げないため既定オフとする。

## 未解決

- Mac の Qwen3.6: プロンプトの専門家の計算 (21 秒のうち読みを除いて約 13 秒)、生成の外れた専門家の読み、眠ったあとのコア (1 コアを回し続けると Neural Engine の部品が遅くなる)、24 GB 以上の Mac は未測定 (予算までの固定、`experts_core`)、KL は未測定、内側の次元 1 の直しが密な Qwen3.5 を変えたか。
- Mac の gpt-oss: ほかのアプリが忙しい M3 での先読み 2 個と 4 個 (そこで 2 個が遅ければ `fewWhenShort` を 4 に戻す)。層の間が空いた後の立ち上がり (全部固定でも 1 層 0.15〜0.3 ms): ワーカーの起こし方を変えても縮まなかった。
- AMD の Qwen3.6: 置き場のプロンプト (P = 32 は全部の 2.2 倍。外れの専門家だけ CPU で、プロンプトの間だけ置き場を広げる、などは試していない)、デコードの先読み (ホストの経路が要る)、GPTQ の符号 (`qwen36_gptq.py`、4.3 時間、18 GB) は models.yaml の書き出しに入っていない、デコードのステップを常駐の 1 配列に、プロンプトの専門家を行列演算器に (q4nx のグループのスケールは 2 の冪でないので部分和に掛ける形に組み直す)。
- AMD の gpt-oss: 56 個を超える置き場 (プロンプトのスロット `COUNT_WORDS` 64)、層ごとに違う置き場の数 (配列の鍵が同じ大きさを要る)、GPTQ と合わせて q8 より小さい注意 (層の転送の 36 %)、長い文脈のための KV の [グループ][位置][キー、値] の並び、MoE の下書きの検証。
- AMD で外れた専門家をコピーせずホストの CPU で計算する形: 試していない。`internal/mxfp4` は NEON だけで (amd64 は Go の遅い道、`mxfp4_other.go`)、AVX-512 VNNI (VPDPBUSD) のカーネルが要り、層ごとに NPU の配列と CPU を往復する。
- gpt-oss-120b: 書き出し (70 GB) を取得元 (NAS) へ (`bonsaiai-dev models push`)。
- AMD の ONNX Runtime GenAI の gpt-oss-20b の値 (関連研究) を同じ機械で: 環境が無く測っていない。

## 関連する研究

| 研究 | 関係 |
|---|---|
| NPUMoE (arXiv 2604.18788、Core ML、プロンプトだけ) | 一致: Neural Engine で gather をしない |
| EStream (2609.06551、Hexagon) | 呼び出しごとのスロットの位置は AMD のスクラッチパッドの語と同じ考え。O_DIRECT の読みは `directReads` と同じ |
| MoE-CORE (2610.01950)、Fate (2502.12224)、Mixtral の offloading (2312.17238) | 両方の会社で使う次の層の router による予測 |
| 2505.16056、2609.04895 | 選ばれる専門家の約 2 倍のキャッシュで足りる。BonsaiAI の減衰する点数は LRFU に近い |
| 2412.00099 (キャッシュに寄せる経路)、HOBBIT (2411.01433) | 出力が変わる: KL の確認の後ろでだけ。していない |
| AMD の ONNX Runtime GenAI の gpt-oss-20b (INT4、経路は CPU) | 全部常駐 13.7 GB で 13.4 トークン/秒、24 層を動的に 2.7 GB で 2.4。BonsaiAI は 12.2 GiB で 20.2、置き場 16 の 6.9 GiB で 17.2 (同じ機械ではない) |
| FastFlowLM の gpt-oss-20b (Q4_1、閉じたカーネル) | XDNA2 で 18.2〜19 トークン/秒 |
| llama.cpp の Hexagon | NPU のカーネルで MXFP4 の専門家を戻す、18.4 トークン/秒 |
