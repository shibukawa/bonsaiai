# Qualcomm: Hexagon バックエンド (GenieX / llama.cpp)

[English](qualcomm-hexagon.md)

Qualcomm の GenieX にある Microsoft 署名つきの DSP のバンドルを使い、一部のモデルを llama.cpp の ggml-hexagon バックエンドで動かす計画。QNN ([Qualcomm](qualcomm.ja.md)) と並べて使う。2026-12-13 に書いた。下の「Hexagon バックエンド」はこの経路のこと。

## 目的と方針

- **まず Qualcomm 自身の速さに届かせる。** Qualcomm の Qwen3.5-4B は GenieX で、Snapdragon X2 Elite でプリフィル 2122 tok/s、生成 30.6 tok/s。BonsaiAI の FrogNano-4B は QNN で 390 と 22〜26。品質の確認 (KL、agentbench) は速さに届いてから。
- **利用者が追加で入れるものはなし。** NPU ドライバにある `libcdsprpc.dll` 以外は、すべて BonsaiAI に同梱する。
- **QNN は残す。** 実行系はモデルごとに model-recipes.yaml で選ぶ (AMD の IRON と FastFlowLM と同じ)。Hexagon バックエンドが使えないときは QNN に戻る。
- **測らずに切り替えない。** 各モデルは QNN との A/B のあとでだけ移す。

## なぜ署名つきのバンドルか

Windows は DSP のコードを Microsoft 署名のカタログを通してしか読み込まない (Code Integrity、FastRPC を通して確かめる)。QNN は DSP のコードが署名つきの NPU ドライバに入っていて、QNN のコンテキストはデータなので、これは要らない。自前の DSP カーネルには EV 証明書を使った Hardware Dev Center の attestation 署名が要る。SignPath や Artifact Signing では足りない。そこで BonsaiAI は GenieX の署名つきのファイルをそのまま使う。Linux では署名は要らない (unsigned PD)。

## 層

```
BonsaiAI のエンジン (Go)
  └ ggml のモデルグラフの組み立て (新規: 既存のアーキテクチャごとのコードを移す)
      └ ggml + ggml-hexagon のホスト DLL (GenieX が固定している llama.cpp のコミットから自前でビルド、purego で呼ぶ)
          └ libcdsprpc.dll (FastRPC、利用者の NPU ドライバにある)
              └ DSP のファイル 6 つ: libggml-htp-v73/75/79/81/85.so + libggml-htp.cat (GenieX の署名つきバンドルからそのまま)
モデル: GGUF、全 NPU 世代で 1 つのパッケージ (BonsaiAI 自身の変換、NAS/HF に置く)
```

## 段階

### P0: 実現できるかの確認

1. GenieX v0.13.0 の SDK の zip を新しい空のフォルダに展開する。署名つきのバンドルがテスト署名なしで読み込めるかを確かめる。次に、書き換えた `.so` が拒まれることを確かめ、どこで検査されるかを見る。
2. 公開の Qwen3.5-4B の GGUF と GenieX 自身の道具で、この機械 (v81) で Qualcomm の数字を再現する。
3. FrogNano-4B を自分で GGUF の Q4_0 に変換し、プリフィルと生成を QNN (6.4 秒と 22〜26 tok/s) と比べ、メモリも測る。Q8_0 も測る。
4. どの演算が DSP で動くかを確かめる。知る限り行列のカーネルが取るのは Q4_0、Q8_0、MXFP4 (と F16/F32) で、ほかの型は CPU に落ちる。FrogNano のデルタ則の層と MTP の頭も CPU に落ちてはいけない。落ちるとプリフィルの得が消える。
5. ライセンス: GenieX (BSD-3)、llama.cpp (MIT)、ホスト側のビルドに要る Hexagon SDK (生成されるスタブとヘッダの条件)、NOTICE の中身。

**進む条件:** バンドルがテスト署名なしで読み込め、FrogNano が QNN よりプリフィルで 2 倍以上か、生成で 20 % 以上速いこと。品質はあとで、どのモデルも出す前に測る。

### P1: 実行系への組み込み

- 経路 ② (自前の ggml グラフ) は BonsaiAI の MTP の下書き、プロンプトの保存、長い文脈の扱いを残せる。経路 ① (llama.cpp の高水準 API) は早く出せるが、それらが置き換わる。間の道として、FrogNano をまず ① で出し、あとで ② に移す手もある。P0 のあとで決める。
- ホスト DLL (windows/arm64) を CI でビルドし、GenieX のリリースの llama.cpp の SHA に固定する。
- **ネイティブのファイルの同梱 (2026-12-13 に決定):** リリースのバイナリはイメージの後ろに zip を付ける (PE の overlay か ELF の末尾で、メモリにはマップされない)。中身はホストの DLL、DSP のファイル 6 つ (無変更)、bao の翻訳の代わりに QnnHtp.dll も入れるかもしれない。GitHub Actions が Authenticode 署名の前に付ける。署名がその後ろに付くので、読む側は PE の証明書テーブルから zip の終わりを知る。初めて使うときに SHA-256 ごとに `%LOCALAPPDATA%\bonsaiai\native\<sha256>\` へ取り出し (一時ファイルから rename)、DLL は purego で読み、そのフォルダーを `ADSP_LIBRARY_PATH` にする。
- **出荷 (2026-12-16):** リリースのワークフローは、windows/arm64 のアーカイブの bonsaiaid.exe (モデルを動かすバイナリ) だけに zip を付ける (8 MB。`go run ./tools/ggml/bundle -append`)。
  - 中身は GenieX v0.14.0 のビルド済みのホスト DLL で、CI ではビルドしない: ggml-base、ggml、それに ggml.dll がリンクする ggml-cpu、ggml-hexagon、ggml-opencl。DSP 側 (`libggml-htp-v73`〜`v85.so` と署名済みの `libggml-htp.cat`。無変更) と、GenieX (BSD-3-Clause) と llama.cpp (MIT) のライセンスも入れる。ライセンスは `internal/ggml` にも置き、アーカイブの `licenses/` に入る。
  - SDK の zip はツールの中で SHA-256 に固定する。
  - zip はコメントで見分ける。オフセットはファイルの中の位置なので、`archive/zip` がバイナリのまま読める。
  - `ggml.Load("")` は `BONSAIAI_GGML_LIB` を使い、なければ自分の実行ファイルの後ろの zip、それもなければ隣の bonsaiaid の後ろの zip を使う。取り出し先はキャッシュのルート (`BONSAIAI_CACHE` がなければ `%LOCALAPPDATA%onsaiai`) の `native/<key>` で、key は各エントリーの名前、サイズ、CRC-32 の SHA-256。一時フォルダーに取り出してから rename し、2 つめのプロセスはそのフォルダーを使い回す。
  - `ADSP_LIBRARY_PATH` は要らない: ggml-hexagon は自分のフォルダーの絶対パスで `.so` を開く。
  - リリースはまだ Authenticode 署名していない。署名するときは zip を署名の前に置き、読む側は証明書テーブルから zip の終わりを知る。
  - `chat.GGMLHere` はプロセスごとに一度ライブラリを読む。読めなければ QNN で動かす。ライブラリは Visual C++ ランタイム (MSVCP140.dll)、NPU ドライバーの libcdsprpc.dll、OpenCL.dll を必要とする。署名がないので、Smart App Control の強制モードでは止められることがある。
- **開発:** go gettable はもう条件にしない (GitHub Actions がリリースをビルドする前にだけ意味があった)。`go run ./tools/ggml/bundle -dir DIR` が同じファイルを SDK の zip (SHA-256 を確かめる) からフォルダーに取り出す。それを `BONSAIAI_GGML_LIB` で指す。
- macOS には使わない: codesign は後ろにデータの付いた Mach-O を通さない。署名のない DLL は Smart App Control の強制モードで止められることがあるので、CI でビルドするホストの DLL には署名する。
- Go のバインディング (purego)、NPU 世代の判別 (v73〜v85 の選択)、バッファの管理、足りない演算の CPU への退避。

#### FrogNano の P1 の手順 (経路 ②、2026-12-13 に決定)

つなぐ所 (origin/main 3dae1a1f): チャットのループ (`internal/chat` の `Engine.Generate`、`prefill`、`step`、`speculate`) がセッションに求めるのは語彙全体のロジットだけ。手本は `flmdec.F35` (AMD の FastFlowLM) の上の `chat.flmSession` (`internal/chat/flm35.go`) で、`session` + `tokenSession` + `rowSource` を持つ (`internal/chat/session.go`、`store.go`)。状態は位置ごとの KV の行。印は位置と Gated DeltaNet の畳み込みの窓と再帰の状態すべて。下書きの確かめのあとの `Commit(n)` は n 行を残して再帰の状態を作り直す。`markTurns = true` (再帰の状態は印にしか戻れない)。今の MTP の下書き (`chat/mtp.go`) は `*decode.Session` を要るので、下書きはセッション自身が出す (`ironSession.mtpDraft` と同じ)。

グラフは固定したコミットの llama.cpp 自身の `qwen35` のグラフ (`src/models/qwen35.cpp`、`delta-net-base.cpp`) を Go に演算ごとに移す。演算はすべて HTP で動く (P0 で `splits = 1`): `get_rows`、`rms_norm` + `mul`、`mul_mat`、view と reshape、`concat`、`ssm_conv`、`silu`、`sigmoid`、`softplus`、`gated_delta_net_ext`、`rope_multi` (交互の M-RoPE、位置は区画ごとに `[p, p, p, 0]`)、`flash_attn_ext` (K と V は f16、累積は f32)、`swiglu_split`、キャッシュへの `set_rows`/`cpy`。q と k の l2 ノルムは `scale(rms_norm(x, eps/n), 1/sqrt(n))`。`gated_delta_net_ext` に保留の行と `keep` を渡すと、下書きの確かめのあと残した前半まで再帰の状態をやり直せる (llama.cpp の `rs_replay`)。

| 段 | 中身 | 済みの条件 |
|---|---|---|
| M0 | `internal/ggml`: purego のバインディング、HTP0 で Q4_0 の行列積 | 済み (aaace62d): 誤差 0.5〜1.2 %、重みの読み 58.8 GB/s |
| M1a | 上の演算を `internal/ggml` に、`ggml_tensor` の欄 (ne、nb はオフセット 16 と 48) | 済み: 各演算を HTP0 と CPU のデバイスで比べ、相対誤差 0〜0.4 % (`TestOpsHexagon`) |
| M1b | `internal/llm/ggmldec.Q35`: GGUF (結合なしで変換) を HTP のバッファに (トークンの埋め込みはホストのバッファ)、f16 の KV キャッシュと畳み込み/再帰の状態のテンソル、N 行のグラフ、最後の行か全行 (下書きの確かめ) のロジット | 済み: 自前のグラフで FrogNano が HTP0 で動く。プロンプトは 1024 行ずつ (2048 行は ggml-hexagon の `htp_kparams_solve` で失敗)、読み込み時に予熱 (最初の 1024 行のグラフは 2.4 秒) |
| M1c | 数値 | 貪欲のトークンが CPU の llama.cpp b13041 と同じ (24/24)。HTP0 と CPU のデバイス (同じグラフ、75 行): KL の平均 0.040 (スケジューラーの融合の前は 0.023)、1 位の一致 72/75。残り: `qwen35` の fp64 の参照との KL |
| M1d | 速さと電力 | 生成 32.1〜32.3 tok/s (同じ時間の GenieX は 34.7)、NPU のレールで 1 トークン 112〜116 mJ、機械全体 740 mJ (GenieX は 734): グラフは `ggml_backend_sched` を通す (Hexagon の graph_optimize: 詰め直しと融合)、最後のグラフを使い回す (注意は 256 行に揃え、KV のバッファは 0 に)。プリフィルは 2048 で 3450〜3900 tok/s (GenieX は 4793): HTP0 で 1024 行のグラフが 244 ms、行列積 133 ms、`ssm_conv` 34 ms (1 層 1.4 ms)、Gated DeltaNet 24 ms。GenieX 自身のプロファイルは出ず、差はまだ見つからない |
| M2a | `chat.hexSession` (session、tokenSession、rowSource)、`loadFLM35` のような `chat.Load` の分岐、Qualcomm の実行系をレシピで選ぶ | 開発用は済み: Snapdragon で `BONSAIAI_DEV=ggml=DIR` (model.gguf と tokenizer.json のフォルダー) が QNN のプログラムの代わりに読まれる。`ggmldec.Q35` は `flmLM` で、FastFlowLM の `flmSession` がそのまま回す。bonsaiai-chat で下書きなし 34.1 tok/s (QNN は MTP の下書きつきで 25.0)、8.4 秒で準備完了。残り: レシピでの選択とパッケージ (P2) |
| M2b | 印 (位置 + 畳み込み/再帰の状態)、`Save`/`Resume`、プロンプトの保存 | 戻したプロンプトで同じトークンが出る |
| M2c | セッションが出す MTP の下書き (`graph_mtp`)、4 行の確かめ、状態のやり直し | 4 行の確かめは済み (`Q35.Check`/`Commit`: 状態はデバイスの上で脇に写し、一部だけ残すときは戻して残す行を読み直す)。プロンプトの下書きでコードの編集が 49.4 tok/s (なしで 33.2)、369 のうち 328 を採用、出力は同じ。一部だけ残すときは、確かめで保存した入力から残す行の再帰だけをやり直す (Gated DeltaNet の演算だけのグラフ): コードの編集 53.7 tok/s。MTP の層 (`graph_mtp`、自分のキャッシュ、毎回読ませる) の当たりは良い (貪欲、コード: 最初の下書き 90 %、1 ステップ 2.18 個採用) が、まだ得にならない: HTP0 では 2 行の呼び出し 41 ms、4 行 53 ms、8 行 59 ms (1 行は 29 ms。4 行までの行列積は HVX)、下書き 1 つ 5.4 ms (521 MB の出力層を毎回読む)。チャットで MTP ありは 28.5〜33.4 tok/s、なしは 33.5 なので既定では切る (`ggml.mtp=1`)。同じファイルで GenieX 自身の MTP は下書き 2 つで 34.8 → 38.9 tok/s (採用率 85 %)。残り: 層への供給を確かめの外に、下書きの語彙だけの頭、下書き 1 つでも通すゲート |
| M2d | QNN との A/B (速さ、電力、品質: KL、agentbench) | 速さと電力は済み (2026-12-13、実行系ごとに 1 つの bonsaiaid を通した bonsaiai-chat、2 巡を交互に、電力は実行の差: 300 トークンの答えから 1 トークンの答え、2460 トークンのプロンプトから 33 トークンのもの)。生成: ggml 33.8〜33.9 tok/s、NPU のレールで 1 トークン 109〜110 mJ、機械全体 777〜786 mJ。QNN (MTP の下書き) 24.9〜25.6 tok/s、58〜60 と 712〜716。プリフィル: ggml 1895 tok/s、2.0 と 8.5 mJ。QNN 328〜347 tok/s、4.6〜4.7 と 48〜49。品質 (2026-12-14): agentbench の dev の Go 22 問、`check`: ggml は 30.4 分で 19 問 (1 問 83 秒、機械全体で 1 問 2.24 kJ、読み込み込みの実行全体)、QNN は 38.4 分で 20 問 (105 秒、2.05 kJ)、どちらも偽りの完了なし。違うのは go/word-count だけ (ggml は 31 ラウンドで確かめが通らない)、go/pov と go/simple-linked-list は両方とも失敗 (AMD の FastFlowLM は 19)。BF16 の GGUF との KL (llama.cpp の `llama-perplexity --kl-divergence` を CPU で、この文書と Go と日本語の 512 トークン × 8): Q4_0 で 0.079 (中央値 0.054、99 % は 0.41)、パープレキシティ +6.3 %。その上に HTP0 と CPU のデバイスの差が 0.040。そのあとレシピを切り替える |

### P2: パッケージ

- `bonsaiai-dev models package MODEL/ggml-hexagon`: HF のチェックポイント → GGUF (固定したコミットの llama.cpp の `convert_hf_to_gguf.py`、Qwen3.5 の結合は切る) → `llama-quantize` (b13041) → `converted/MODEL/ggml-hexagon/chat/vN` (model.gguf とトークナイザー) → NAS → HF (`bonsaiai/MODEL` の hub のキー `ggml-hexagon`)。AMD の `flm_prepare.py` と同じく開発者の機械で動かし、利用者はパッケージを取ってくる。Python はあとで Go の GGUF の書き出しに置き換えられる。
- 1 つのパッケージで全 NPU 世代に使え、QAIRT もアーキテクチャごとのコンパイルも要らない。
- 量子化 (型、テンソルごとの型、importance matrix) はレシピが決める: 品質の改善はレシピの変更と版上げと変換 1 回で済み、P2 の残りはそのまま。
- 段取り (2026-12-14 に決定、ユーザー: 先に切り替え、品質はあと):
  1. 名前: 対象 `ggml-hexagon` (`cache`、`npuspec`、`chat.HubTarget`。`qnn-*` は前方一致で QNN のアーキテクチャに取られるので使わない)。
  2. レシピ: `models.MODEL.qualcomm.ggml` (版、変換器のコミット、量子化)。Qualcomm では実行時に読む。その指紋と版のファイル。
  3. 作る: `models package MODEL/ggml-hexagon` (変換器の Python は `ironPython` と同じように探し、固定した llama.cpp のソースと `llama-quantize` は SHA-256 で取る)、エントリーのキーと `entry.json`、NAS への書き戻し。
  4. 出す: `bonsaiai-dev models hf` の行、カード、大きさ。models.yaml の hub の固定。
  5. 動かす: Qualcomm の `prepareEngine` はレシピが ggml を選ぶときパッケージを取る (手元、なければ取得元と hub から)、QNN のフックは飛ばす。models.yaml の Qualcomm のメモリと大きさはパッケージのもの。
  6. ネイティブのファイル: リリースの bonsaiaid.exe の後ろの zip (ホストの DLL、DSP のファイル、ライセンス)、開発用の `tools/ggml/bundle` (2026-12-16 に完了)。

### P3: モデルを波に分けて移す

各波で QNN と A/B (速さ、メモリ、そのあと品質) をしてから、レシピを切り替える。

| 波 | モデル | メモ |
|---|---|---|
| 1 | FrogNano-4B、LFM3-1.7B、Gemma 4 E2B、PLaMo 3 Translate (0.8B / 2B / 8B)、d1-2B | llama.cpp がアーキテクチャを知っていて、カーネルが演算をまかなう |
| 2 | gpt-oss-20b、PLaMo-Embedding-1B、SigLIP2、Whisper | attention sink (gpt-oss) と双方向の注意 (埋め込み) を確かめる |
| 3 | LFM3-VL / Audio / Omni と d1-Omni のエンコーダ、Cohere Transcribe、RTMDet/RTMO、PP-OCR、画像の DiT、深度のモデル | 足りない演算 (転置畳み込み、GroupNorm、SIN/COS、HARDSWISH) は分解するか CPU で |
| 3 (2026-12-15) | 32 GB 以上の Qwen4-35B-A3B (専門家は Q3_K、6 層は CPU: HTP のセッションが割り当てられるのは 16 GiB まで) | 自前のグラフ (ggmldec.Qwen4)。32 GB 未満は QNN |
| 当面なし | YuNet / swift-f0 / basic-pitch (小さすぎて得がない)、bekko (CPU) | QNN か CPU のまま |

### P4: 運用

- GenieX のリリースに追従する: SDK の zip の固定とホスト DLL を同じコミットに上げ、回帰のセット (Hexagon バックエンドのモデルの速さと品質) を流し直す。
- バンドルが Microsoft 署名でないリリース (GenieX は `-selfsigned` と付ける) には上げない。
- Linux はあとで: 署名が要らないので、同じバンドルをそのまま使える。

## 危険

- **版の固定:** ホスト側は署名つきの DSP ライブラリと同じ llama.cpp のコミットでなければならず、両者の間のメッセージの形式は llama.cpp の内部のもの。
- **カーネルは変えられない。** 変えるには自前の Microsoft 署名が要る。
- **v73 (Snapdragon X) は未確認:** ここにはその機械がなく、今の `qnn-v73` のパッケージもどれも動かしていない。
- **ホストのビルドに Hexagon SDK が要る:** 条件は P0 で確かめる。
- **この機械の測定の揺れ:** 再起動、最高のパフォーマンスの電源モード、A/B を交互に。

## HTP のセッションの容量 (ハードリミット)

2026-12-17 に、31.6 GB の Snapdragon X2 Plus (v81、GenieX b13041) で gpt-oss-20b を使って測った (`TestGptOssLongContext`、`GPTOSS_CTX`。リングなしのキャッシュは `GPTOSS_RINGS=0`)。

- **プロセスの HTP のセッションがマップできるのは、機械のメモリにかかわらず合計で約 16 GiB。** HTP が詰め直した重み、KV キャッシュ、グラフの計算バッファがすべてここに入る。超えると `fastrpc_mmap` が 0x200 で失敗し、ggml-hexagon は `buffer mapping failed ... possibly out of IOVA space` と出す。最初に当たったのは Qwen4 の 22.7 GB (P0、その予算 `Qwen4HTPBytes`)。
- **セッションは 1 つだけ:** 仮想セッションを 2 つにすると (`GGML_HEXAGON_DEVICES=2`) HTP1 の `dspqueue_write` が失敗した (Qwen4、波 3)。この方法では容量を倍にできない。
- **失敗するのはマップで、メモリではない。** システムのコミットの最大は 30〜33 GB (他のプロセスが 13 GB) で、失敗したときもまだ余裕があった。キャッシュ自体は確保もマップもできている。失敗するのは、最初のグラフ (`warmUp`) でスケジューラーがマップする計算バッファで、キャッシュに応じて大きくなる (98304 位置で 807 MB、131072 で 992 MB)。

### gpt-oss-20b のキャッシュ

gpt-oss-20b の重みのうち 10.9 GiB が HTP0 に載る。24 層それぞれが f16 のキーと値を、1 位置あたりそれぞれ 1 KB 持つ。

- **スライディングウィンドウの層はリング** (`shape.SWARing`、2026-12-17 から): 12 のスライディングウィンドウの層は、全位置ではなく 1280 行のリングを持つ (`ringRows`: 1 回の呼び出しの 1024 行と、その最初の行の前の 127 行を、256 刻みで)。
  - 位置は `pos mod 1280` の行に入る (`inIdxS`)。注意はリング全体を読み、各行をそこに入っている位置でマスクする (`ringMask`)。
  - `Commit` が捨てた検証の行はリングに残る。それらは 1280 前の位置として扱われ、どの窓にも入らないので、上書きされるまで読まれない。
  - リングの最後の 127 行は、畳み込みの窓と同じく状態に入る (`State`、`SetState`)。プロンプトの保存と mark への巻き戻しはこれを残す。`ExportRows` は 12 の full attention の層だけになる。保存のキーに行の大きさを入れたので、リング以前に保存したものは読まない。
  - キャッシュは 1 位置 48 KB ではなく 24 KB になった。
- **確かめたこと** (`TestGptOssRing`: リングと全位置を同じトークンで比べる。`TestRingMask`: 呼び出し、検証、巻き戻しを通してリングの中身を追う):
  - CPU のデバイス、600 トークン (一周しない): 平均 KL 0.018。同じモデルである「全キャッシュを従来の範囲指定で読む」との差は 0.016。デコードの注意は行を足す順番が変わり (CPU は値を f16 で足し、マスクした行を飛ばす)、ルーターの上位 4 がときどき入れ替わる。
  - HTP0、3944 トークン (リングが一周する): 平均 KL 0.065。全キャッシュを読む場合は 0.102。どちらも mark に戻って読み直すと同じロジット (KL 0)。
- **どこまで読み込めるか** (リング: テストのプロセス。bonsaiaid のエンジンは Enumerate が QNN のバックエンドを手放すようになってから):

  | キャッシュ (位置) | 全位置 | リング |
  |---|---|---|
  | 65536 | できる | できる |
  | 81920 | できる | できる |
  | 98304 | できない: 807 MB のバッファをマップできない | できる。80007 トークンを読んだ |
  | 114688 | できない: 992 MB をマップできない | できる |
  | 131072 | できない: 992 MB をマップできない | できる。126771 トークンを読んだ (エンジンでは 126161 トークンを 460 秒) |
  | 163840 | – | できる |
  | 196608 | – | できない: 807 MB をマップできない |

- **QNN のバックエンドも DSP の容量を使う。** QNN の `Enumerate` は HTP のバックエンドを作って保持していて、デバイスを探したプロセスはすべてそうなっていた: bonsaiai-dev、bonsaiaid serve、エンジン (どれも `QnnHtpV81StubDrv.dll` と `HtpUsrDrv.dll` を読み込んでいる)。キャッシュが 131072 のとき、エンジンは最初のグラフの計算の途中 (グラフの確保は済んだあと) で DSP のセッションが終わった (`dspqueue_read` 0xd、3 回中 3 回)。テストのプロセスで、開発用デーモンのプロセス群と同じように QNN のバックエンドを持たせて試した (2026-12-17):

  | ggml のプロセスの QNN | 他のプロセスの QNN | 131072 |
  |---|---|---|
  | なし | 0 | 読み込める |
  | あり | 0 | 読み込める |
  | あり | 1 | 読み込める |
  | あり | 2 | DSP のセッションが終わる (0xd)、2 回中 2 回 |
  | なし | 3 または 4 | 読み込める |

  エンジンのプロセスだけ、または他のプロセスだけでは終わらなかった。エンジンのコードを 1 つのプロセスで動かしても (`BONSAIAI_DAEMON=off`)、新しいプロセスグループでも、出力をパイプで受けても終わらなかった。2026-12-17 から、`Enumerate` はデバイスを一度だけ探し、デバイスもグラフも使っていなければバックエンドを閉じる (`BONSAIAI_DEV=qnn.enumfree=off` で従来どおり保持)。デバイスの `Open` が作り直す。こうしてから、bonsaiaid のエンジンは 131072 を 3 回中 3 回読み込み、126161 トークンを読んだ。
- **まだ終わりうる場合:** エンジンで gpt-oss-20b の横で QNN のモデルが動き、かつ他の 2 つのプロセスでも QNN のモデルが動いているとき。上の表で終わった行と同じ条件になる。98304 は、エンジンと他の 2 つのプロセスが QNN のバックエンドを持った状態でも読み込めた。
- **LFM3-Omni-2B のキャッシュは 98304 位置** (2026-12-20、X2 Plus 32 GB。128000 から下げた): 読み上げのモデル (LFM3-Audio-2B-TTS) と一緒に読み込んだエンジンは、128000 では最初のチャットの答えで DSP のセッションが終わった (`dspqueue_read` 0xd。bonsaiai-server で `-m LFM3-Omni-2B,LFM3-Audio-2B-TTS`。main でも 3 回中 3 回)。
  - Omni だけなら 128000 でも動く。一緒でも 65536、81920、98304、114688 は動いた。エンコーダーが 1 つの LFM3-Audio-2B と LFM3-VL-2B は、128000 のまま読み上げのモデルと動いた。Omni は QNN のエンコーダーを 2 つ持つので空きが足りなくなる、と見ている (使用量は測っていない)。
  - 98304 では、サーバーの音声の答え (画像、クリップ、58507 トークンのプロンプトも) が通った。LFM3-Audio-2B と読み上げつきで交互に読み込む 8 周も落ちなかった (128000 では 4 周のうち 1〜2 回、`0xc00000aa` か `0xc0000409` で終わった)。
- **設定** (2026-12-18。16 GB 向けのパッケージは後の節): 24 GB は 65536 位置 (variant 24、15.3 GB)、32 GB からはモデル本来の 131072 位置 (variant 32、17.2 GB)。どちらも `settings: {ggml-context: {qualcomm: "N"}}` と `chat.Config.GGMLContext` 経由。レシピの 32768 は variant のない機種向けに残す。キャッシュを長くして増えるのはメモリだけで、速さは実際に読んだプロンプトの長さで決まる (下の表)。
- **他を除いたシステムのコミットの増分** (モデルと、読んだプロンプト):

  | キャッシュ | 全位置 | リング |
  |---|---|---|
  | 32768 | 14.9 GB | 14.1〜14.5 GB |
  | 65536 | 16.6〜16.8 GB | 15.3 GB |
  | 98304 | – | 16.1 GB |
  | 131072 | – | 17.2 GB |

- **速度** (HTP0、greedy)。同じ機械でリングと全位置を交互に (28467 トークン、32768 位置、各 2 回): プロンプト 557〜559 対 550〜552 tok/s、その後の答え 14.3〜14.4 対 13.1〜13.4 tok/s。リングでの奥での速度:

  | プロンプト | 読む速さ | その後の答え |
  |---|---|---|
  | 7140 | 811 tok/s | 26.1 tok/s |
  | 28467 | 557 tok/s | 13.3〜14.4 tok/s |
  | 60936 | 397 tok/s | 7.7 tok/s |
  | 80007 | 348 tok/s | 6.4 tok/s |
  | 126771 | 275 tok/s | 4.2 tok/s |

  これはリングなしで最初に測ったとき (7140: 1073 tok/s、60936: 505) より後の時間帯で、機械全体が遅くなっていた。比べるには上の交互の測定を見る。
- **奥での品質はモデルのもので、HTP のせいではない。** docs/design の文章に 1 行 (「秘密の合言葉は…」) を隠し、推論の深さ low で聞いた:
  - 見つけた: 7K 中の 3.5K、28K 中の 14K、45K 中の 34K。
  - 126K 中の 63K: bonsaiaid のエンジン経由 (temperature 0.6) では見つけた。テストの greedy では、45K 中の 1.3K と同じく、その行には触れたが 200 トークンのうちに答えを決めなかった。
  - 見つけられなかった: 60.9K 中の 28.7K、80K 中の 37.5K。どちらも、51816 トークン目の行を文章の最初の行だと思っていた。
  - 同じグラフ・同じ 60936 トークンで CPU のデバイスでも同じ答えになった。そちらではプロンプトを読むのに 53 分かかった (19 tok/s)。
- **リングでのプロンプトの保存** (bonsaiaid のエンジン、98304 位置、Enumerate が QNN のバックエンドを手放す前): 79699 トークンのプロンプトをもう一度送ると保存から戻り、読み直しは 0 トークン、1.3 秒だった。

### 16 GB 機の gpt-oss-20b: エキスパートを Q2_K に (2026-12-18)

MXFP4 のパッケージは 32768 位置でコミットが 14.1–14.5 GB あり、16 GB 機では動かさなかった。2026-12-18 から、全エキスパートを Q2_K にした専用のパッケージ `chat-q2k` を使う。

- **型ごとに HTP が持つ大きさ** (1 層の `ffn_*_exps`、32 × 2880 × 2880。K-quant の 256 のブロックに合わせて行を 3072 に詰める。`ggml_pad` は HTP で動く):

  | 型 | HTP0 上 |
  |---|---|
  | MXFP4 | 142 MB |
  | Q3_K | 142.5 MB: MXFP4 の大きさに詰め直され、減らない |
  | Q2_K | 93 MB: そのまま持つ |

  HTP の `MUL_MAT_ID` は MXFP4、Q4_0、IQ4_NL、Q4_K、Q3_K、Q2_K を受ける。HTP 上で小さくなるのは Q2_K だけ。
- **エキスパートをファイルから map して CPU に置くのは逆効果。** コミットは減る (8 層のエキスパートをホストに置くと 10.5 GB、24 層で 3.6 GB) が、16 GB の状態 (32 GB 機の残りをプロセスでロック) ではページングが起き、8 層で 55 / 5.5 tok/s (プロンプト / 回答)、12 層で 38 / 4.3。同じ 16 GB の状態で MXFP4 のパッケージを丸ごと HTP0 に載せると 713 / 22.5 tok/s (ロード 79 秒) で、14 GB を使った。また、HTP の `argsort_top_k` (I32) のビューを CPU デバイスで読むと多行の呼び出しが壊れる (KL 4.55)。ルーターの上位 4 はエキスパートのある側で計算する必要がある。
- **パッケージ** (`model-recipes.yaml` の `qualcomm.ggml.requant.q2k`、`ggmlPlaceFor`、`makeGGMLRequant`): MXFP4 のパッケージから作る (MXFP4 → f32 → Q2_K、`WriteGptOssSmall`)。importance matrix は `tools/ggml/calib` (日本語と英語の文書、Go のソース) を HTP0 で読んで測る (エキスパートごとに、そこへ回されたトークンの入力の二乗平均)。8.65 GB (元は 12.11 GB)。fingerprint は元のパッケージ、レシピ、校正テキストから作り、置き場所は `ggml-hexagon/gpt-oss-20b/chat-q2k/vN`。
- **どの機種が使うか:** `requant.q2k.below: 24`。24 GB 未満の機種 (`MachineMemory`、テストでは `BONSAIAI_MEMORY`) は `chat-q2k`、それ以外は `chat` をロードする。models.yaml の variant は `machine` より上でなければならないため、この選択はレシピで行う。models.yaml は `machine: {qualcomm: 16}`、メモリ 10.7 GB。
- **品質** (MXFP4 のパッケージに対する平均 KL、日本語の文書 300 トークン。同じファイルで HTP 対 CPU は 0.027):

  | Q2_K にしたエキスパート | importance matrix | KL | top-1 |
  |---|---|---|---|
  | 全部 | なし | 0.61 | 170/300 |
  | gate、up | なし | 0.46 | – |
  | down | なし | 0.36 | – |
  | 全部 | あり | 0.43 | 195/300 |
  | gate、up | あり | 0.35 | 223/300 |
  | 層 0–11 | あり | 0.23 | 233/300 |
  | 層 12–23 | あり | 0.27 | 208/300 |

  agentbench (Go の 22 問、check モード、32768 位置): MXFP4 は 14 問解決 (誤った完了報告 2、1 問 99 秒)、全部 Q2_K は 12 (1、113 秒)、層 0–11 を Q2_K は 11 (0、106 秒)。実行ごとに 13 問の結果が入れ替わっており、12 対 14 はノイズの範囲。
- **速さとメモリ** (全部 Q2_K、16384 位置、7140 トークンのプロンプト): コミット 10.3 GB (MXFP4 は 14.1)、プロンプト 656 tok/s、回答 27–33 tok/s。隠した行は見つけた。greedy デコードでは 1 つの質問でループした。

## 結果

### P0 (2026-12-13、Snapdragon X2 Plus、v81、GenieX v0.13.0 = llama.cpp 56354d9 / b13041)

- **署名:** テスト署名を切ったまま、バンドルの `libggml-htp.cat` (署名者 Microsoft Windows Hardware Compatibility Publisher) で、ドライバの `libcdsprpc.dll` が `libggml-htp-v81.so` から v81 のセッションを開いた。ただのユーザーのフォルダーに置いたまま (カタログのインストールなし)。`.so` そのものには署名がない。ホストの DLL (`ggml*.dll`、`llama.dll`) は署名なし。
- **速さ** (`geniex-bench`、`--device npu`、burst、乱数のプロンプト 2048 トークン、生成 128、3 回。`n_batch` = 2048 を超えるプロンプトはこのベンチでは黙って終わる):

| モデル | プリフィル | 生成 |
|---|---|---|
| Qwen3.5-4B Q4_0 (unsloth) | 4753〜4807 tok/s | 33.5〜33.8 tok/s |
| FrogNano-4B Q4_0、56354d9 で変換 | 3627〜3687 tok/s | 33.6〜33.9 tok/s |
| FrogNano-4B Q4_0、結合なしで変換 (下) | **4793 tok/s** | **33.7 tok/s** |
| Qualcomm の数字 (Qwen3.5-4B、X2 Elite) | 2122 tok/s | 30.6 tok/s |
| QNN の FrogNano-4B (2512 トークン) | 約 390 tok/s | 22〜26 tok/s |

- どのファイルもグラフ全体が HTP0 (`splits = 1`)。FrogNano の MTP の層 (`blk.32.nextn`) はファイルにあるが計算されない。
- **変換器の結合でプリフィルが 24 % 落ちる。** 56354d9 の `convert_hf_to_gguf.py` は Qwen3.5 の `attn_qkv` + `attn_gate` を 1 つの `attn_qkv_gate` に、`ssm_beta` + `ssm_alpha` を 1 つの `ssm_beta_alpha` に書く (`conversion/qwen.py` の `_SHARED_INPUT_MERGES`)。読み込み側は分かれたままでも読め、HTP ではその方が速い。`main()` の前に `_SHARED_INPUT_MERGES = ()` にすると分かれた形になる。テンソルの型 (Q8_0 の `ssm_alpha`/`ssm_beta`、Q5_K の `ssm_out`、Q6_K の `token_embd`) は効かなかった。
- 変換には torch が要るが windows/arm64 の wheel がない: x64 の Python (3.12) をエミュレーションで動かせばよい。
- 進む条件は満たした: プリフィルは QNN の約 12 倍、生成は約 1.4 倍。品質はまだ測っていない。

### P3 の波 1: LFM3-1.7B (2026-12-14、Snapdragon X2 Plus)

- **グラフ:** `ggmldec.LFM3` は llama.cpp の `lfm3` のグラフ (`src/models/lfm3.cpp`、`lfm-base.cpp`) を移したもの。短い畳み込みの層が 13 (`in_proj` で b、c、x に分け、b·x の窓を `ssm_conv` (7 タップ) で畳み込み、c を掛けて `out_proj`)、全体の注意が 6 層、スライド窓 (256 位置) の注意が 5 層。q と k はヘッドごとに正規化し、NeoX の rope をかける (全体の層の部分回転は `rope_freqs` で表し、基数は 1e6。スライド窓の層は 1e4)。各ヘッドは層の入力のシグモイドでゲートする。サンドイッチノルムと SwiGLU を持つ。新しい演算は `ggml_rope_ext` だけ。すべて HTP0 で動く (`splits = 1`、866 ノード)。
- **状態:** すべての注意の層で全位置の f16 の K と V を持つ (1 位置 22.5 KB、32768 で 0.7 GiB)。スライド窓の層は窓に要る最後の行だけを読む。これはグラフごとに固定したビュー (`LFM3.swaRows`) なので、32K でも 512 のときと費用は変わらない。再帰の状態は畳み込みの各層の 6 行の窓 (0.6 MB)。下書きの確かめは入力を残すので、`Commit(n)` は n 行目の前の窓を写すだけで、やり直しは要らない。
- **chat:** `loadGGML` は GGUF の `general.architecture` (`qwen35`、`lfm3`) でグラフとチャットの形式を選ぶ。残り (flmSession、プロンプトの下書き、印、プロンプトの保存) は FrogNano と同じ。
- **同じ Q4_0 のファイルでの GenieX 自身の数字** (`geniex-bench`、2048 + 128、3 回): プリフィル 11146 tok/s、生成 73.9 tok/s。こちらの Q4_0 はプリフィル 7500〜9900 tok/s、生成 70〜74 tok/s。
- **ggml-hexagon は生成で小さい活性を 0 にする。** 4 行までの行列積 (HVX。生成のすべての 1 歩と下書きの確かめ) は活性を Q8_0 に量子化し、そのスケールを fp16 で持つ。スケールが fp16 の正規の範囲を下回ると 0 になる (ブロックの最大値がおよそ 8e-3 未満のとき)。乱数の活性 ×1e-3 を Q4_0 の 2048 × 2048 に掛けると、1 行では CPU のデバイスとの相対誤差が 1.0、8 行 (HMX) では 0.014。LFM3 の `out_proj` の入力は RMS が 0.001〜0.01 で、`attn_output` と `ffn_down` の入力もその境目に近い。320 トークンの文章を 1 トークンずつ読むと、BF16 の GGUF に対する KL の平均は 0.61 だった (まとめて読むと 0.24、Q4_0)。Q8_0 でも 0.25 (まとめて 0.009)。考えないチャットなのに考え始めた。DSP のカーネルは署名つきなので、直すのはグラフの側。その 3 つの入力に 64 を掛け、そのあとのサンドイッチノルムの ε を ε·64² にする。これは厳密に同じ計算 (`inScale`、Neural Engine の post-scale と同じ考え)。直したあとの 1 歩ずつの KL は 0.25 (Q4_0) と 0.002 (Q8_0) で、CPU のデバイスと同じ。
- **量子化 (BF16 の GGUF に対する KL、HTP0 で 320 トークンを生成の形で読む):** Q4_0 0.250 (1 位の一致 285/320)。Q4_0 でミキサーを Q8_0 にすると 0.160、`ffn_down` を Q8_0 にすると 0.174、埋め込みと出力層を Q8_0 にすると 0.220。Q8_0 で `ffn_up`/`ffn_gate` を Q4_0 にすると 0.064 (301/320)。Q8_0 は 0.002 (312/320)。誤差はモデル全体に散らばっている (Intel の int4 と同じ傾向、docs/intel-npu-models.md)。生成は Q4_0 が 70〜73 tok/s、混ぜた形がおよそ 55、Q8_0 が 45〜47。**パッケージは混ぜた形** (ユーザーの選択、2026-12-14): 1.47 GB で、NAS にある (`converted/LFM3-1.7B/ggml-hexagon/chat/v1`)。Liquid AI の QAD Q4_0 の GGUF (Q4_0 向けに学習したもの) はまだ試していない。
- プロンプトの行列積 (HMX、既定は W8A8) では LFM3 は落ちない。まとめて読むと CPU のデバイスと同じ (Q4_0 で 0.245 と 0.243)。FP16 の HMX (`GGML_HEXAGON_MM_SELECT=2`) はさらに近いが、FrogNano ではプリフィルが半分になる。
- **QNN との A/B** (2026-12-14。実行系ごとに 1 つの bonsaiaid を通した bonsaiai-chat、2 巡を交互に、HTP0 にほかの負荷なし。電力は FrogNano と同じく実行の差): 生成は ggml が 300 トークンの答えで 57.6〜59.3 tok/s (プロンプトの下書きつき)、1 トークンあたり機械全体 359〜401 mJ、NPU のレール 51〜54 mJ。QNN (qnn-v81、版 3) は 36.1〜36.2 tok/s、479〜490 と 54〜55 mJ。2375 トークンのプロンプトは ggml が 0.8 秒で 1 トークン 4.7 mJ (NPU 0.8〜0.9)、QNN が 3.1 秒で 10.6〜11.3 (1.8)。そのプロンプトと答えの間のシステムのコミットの最大は ggml が 3.3 GB (キャッシュ 32768 位置)、QNN が 7.9 GB。ダウンロードは 1.49 GB と 8.1 GB。
- **agentbench** (dev の Go 22 問、`check`、実行系ごとに 1 つの bonsaiaid、2026-12-14): ggml は 34.6 分で 14 問 (1 問 92 秒、読み込み込みで機械全体 1 問 2.06 kJ)、QNN は 54.1 分で 15 問 (144 秒、2.41 kJ)。どちらも偽りの完了なし。違うのは 5 問で、ggml だけが hamming と nucleotide-count、QNN だけが clock、list-ops、scrabble-score を解いた。両方とも失敗が 5 問 (anagram、word-count、twelve-days、pov、simple-linked-list)。

### P3 の波 1: PLaMo 3 Translate 0.8B / 2B / 8B (2026-12-14、Snapdragon X2 Plus)

- **グラフ:** `ggmldec.PLaMo3` は llama.cpp の `plamo3` のグラフ (`src/models/plamo3.cpp`) を移したもの。融合した `attn_qkv`、ヘッドごとの q と k の正規化、NeoX の rope (全体の層は YaRN: 基数 1e6、4096 位置の 256 倍、ext_factor 1。スライド窓の層は基数 1e4 でスケールなし。llama.cpp は `yarn_truncate` を読まない)、2048 のスライド窓 (8 層ごとに 1 層が全体)、サンドイッチノルム、up と gate を 1 つにした SwiGLU (`ggml_swiglu`)。LFM3 の仕組みは `ggmldec.decoder` になった (KV キャッシュとスライド窓のビュー、グラフ、状態、下書きの確かめ)。アーキテクチャごとにはグラフだけを持つ。
- **パッケージ:** チェックポイントに `tokenizer.json` がないときは、PLaMo の `tokenizer.jsonl` と `tokenizer_config.json` を入れる。
- **MLP の `inScale` で HTP0 が NaN に:** PLaMo 3 の SwiGLU の出力は大きく、64 を掛けると ggml-hexagon で fp16 があふれた。HTP0 ではすべてのロジットが NaN になり、CPU のデバイスでは正しかった。`ffn_down` の入力には掛けない (`plamoFFNScale`)。注意の出力には掛ける。これで 60 トークンを 1 歩ずつ読むと CPU のデバイスと合う (KL 0.015)。
- **注意の `inScale` で HTP0 が NaN** (2027-01-02): 翻訳のプロンプトで 0.8B の注意の出力が千ほどになり、64 倍するとプロンプトの HMX の積で fp16 があふれた (プロンプトの終わりでロジットがすべて NaN: 「位置 25 でモデルの状態が失われた」。32 倍なら正しい)。`attn_output` の入力を 64 倍するのは 4 行までの呼び出し (HVX、`inScale` の理由) だけにし、それより長い呼び出しでは 8 倍にした (`plamoAttnScale`)。プロンプトのロジットは 64 倍のときと変わらない (320 行、CPU のデバイスとの KL の平均: 0.8B 0.0213、2B 0.0157 でどちらも同じ。1 倍は 0.0234 と 0.0177)。ステップは変わらない。
- **量子化** (BF16 の GGUF に対する KL、HTP0 で 320 トークンを生成の形で読む): 0.8B は Q8_0 が 0.004 (1 位の一致 316/320)、Q4_0 が 0.38。2B は Q8_0 が 0.004 (318/320)、Q4_0 が 0.27。8B は Q8_0 が CPU のデバイスで 0.027 だが、ggml-hexagon はこの大きさの `ffn_down` (行が隠れ層の 4 倍) を Q8_0 では受けない。9.07 GB のファイルは 65 個に分かれ、down の射影が CPU で動いて 4.0 tok/s。Q4_0 は 1.15 (18.5 tok/s)、MLP の up と down を Q4_0 にすると 0.68、`ffn_up` だけで 0.78、**`ffn_down` だけで 0.12** (12.1 tok/s、8.0 GB、HTP0 に全部載る)。パッケージは 0.8B と 2B が Q8_0、8B が Q8_0 で `ffn_down` だけ Q4_0。NAS にある (`converted/plamo-3-translate-*/ggml-hexagon/chat/v1`)。
- **QNN との A/B** (2026-12-14。実行系ごとに 1 つの bonsaiaid を通した bonsaiai-chat、2 巡を交互に。77 トークンの翻訳と、約 1660 トークンの文章の読み込み): 0.8B は 105〜109 と 88〜89 tok/s (機械全体で 1 トークン 227〜255 と 285〜296 mJ)、文章は 0.3 秒と 2.6 秒、コミットの最大は 2.0 GB と 3.2 GB (キャッシュは 8192 位置。レシピの `qualcomm.ggml.context` で、AMD と Apple と同じ。32768 では 2B で 1.2 GB 多かった)。2B は 33.4〜33.8 と 27.3〜28.3 tok/s (756〜788 と 653〜686 mJ。Q8_0 は QNN の int8 より読むバイトが多い)、0.8 秒と 4.9 秒、4.8 GB と 8.4 GB。8B は 12.4〜12.6 と 5.7〜5.9 tok/s (1.66〜1.72 と 2.6〜3.2 J)、1.2 秒と 39 秒 (1 トークン 13〜14 と約 300 mJ)、10.5 GB と 11.3 GB。ダウンロードは 0.95、3.07、8.00 GB と、1.83、5.86、9.05 GB。

### P3 の波 1: Gemma 4 E2B (2026-12-14、Snapdragon X2 Plus)

- **グラフ:** `ggmldec.Gemma4` は llama.cpp の `gemma4` のグラフ (`src/models/gemma4.cpp`) の密な層を移したもの。
  - 35 層。スライド窓 (512) の層はヘッド 256、全体の層は 512。K と V のヘッドは 1 つ。
  - q と k は重みつきでヘッドごとに正規化し、v は重みなしで正規化する。
  - NeoX の rope。全体の層は比例回転を `rope_freqs` で表し、基数 1e6。スライド窓の層は基数 1e4。
  - スコアはスケールしない。GeGLU。各層の出力にスカラーを掛ける。ロジットは 30 で tanh のソフトキャップ。
- **共有される K と V:** 最後の 20 層は、同じ種類で自分の K と V を持つ最後の層のキャッシュを読み (llama.cpp の `kv_source`)、自分では書かない (`shape.KVFrom`)。読む層は、同じグラフの書く層の `set_rows` の結果を使う。その層の K と V の射影は読み込まない。14 層より後は、ロジットを返す行だけを計算する (llama.cpp の `prune_shared`。プロンプトでは最後の行だけ)。
- **層ごとの埋め込み:** 表 (262144 × 35 × 256、Q8_0 で 2.3 GB) はファイルに置いたままにする。呼び出しごとにトークンの行をホストで読み (`rowInputs`)、グラフの中で射影と正規化をする (`project_per_layer_inputs`)。
- **同じ Q8_0 のファイルでの GenieX:** プリフィル 13692 tok/s、生成 37.2。
  - こちら: プリフィル 5500〜6600 tok/s、生成 34.9〜36.5。
  - プリフィルの内訳 (2048 トークン): 計算は 1024 行のグラフ 2 つで 233 ms、2 つの表の行をホストで読むのに 127 ms。
  - グラフは全部 HTP0 に載る (`splits = 1`)。60 トークンを 1 歩ずつ読むと、CPU のデバイスとの KL は 0.013 (1 位の一致 60/60)。
- **量子化** (BF16 の GGUF に対する KL、HTP0 で 320 トークンを生成の形で読む): Q8_0 は 0.006 (317/320、35 tok/s)。MLP の up と gate を Q4_0 にすると 0.10 (43)。Q4_0 は 0.46 (55)。QNN の int8 は fp16 のプログラムに対して 0.049 (32.9 tok/s)。パッケージは Q8_0 にした (QNN より BF16 に近いのはこれだけ)。
- **QNN との A/B** (2026-12-14。実行系ごとに 1 つの bonsaiaid を通した bonsaiai-chat、2 巡を交互に):
  - 生成: 35.3〜35.8 と 33.3〜33.4 tok/s。ただし 1 トークンあたりの機械全体の電力は 675〜740 と 615〜638 mJ (NPU のレールは 71 と 48。Q8_0 は QNN の int8 より読む量が多い)。
  - 2630 トークンのプロンプト: 1.1〜1.2 秒と 2.6 秒 (1 トークン 6〜8 と 8.2 mJ)。
  - コミットの最大: 4.6 GB と 8.5 GB。ダウンロード: 4.99 GB と 6.08 GB。
  - まとめ: Gemma 4 は品質、メモリ、プロンプトでは得をするが、生成ではほとんど得がなく、生成 1 トークンあたりの電力は少し多い。

### P3 の波 3: Gemma 4 E4B、量子化を考えて学習した版を Q4_0 で (2026-12-26、Snapdragon X2 Plus)

- **グラフ:** E2B のもの (`ggmldec.Gemma4`) をそのまま使う。42 層、K と V のヘッドは 2 つ、最後の 18 層はほかの層のキャッシュを読む。チェックポイントは Google の量子化を考えて学習した版 (`google/gemma-4-E4B-it-qat-q4_0-unquantized`、models.yaml のもの)。
- **重みは q4_0 の格子に乗っている。** トークンの表、層ごとの表、その射影も含めて、すべての重みがそう。32 個ずつのブロックで、各値は q × d、q は −8〜7。ただし約 10 ブロックに 4 つは、絶対値が最大の値が +7d になっている。llama-quantize の Q4_0 はいつも d = 最大値 / −8 とするので、そのブロックを別の格子に置いてしまう (BF16 の GGUF に対する KL 0.063、top-1 302/320)。
  - レシピの `qat: q4_0` (`recipe.QualcommGGML.QAT`) は、llama-quantize の後に Q4_0 のテンソルを BF16 の GGUF から量子化し直す (`chat.refitQ4_0Grid`、`ggml.QuantizeQ4_0Grid`)。各ブロックで d = 最大値 / −8 と 最大値 / 7 (fp16 に丸めたもの) のうち、値に近い方を取る。
  - 二乗誤差は値の 3.5e−6 (d を fp16 に丸めた分)。
- **量子化** (BF16 の GGUF に対する KL。HTP0 で 320 トークンを 1 つずつ。速さは 2048 トークンのプロンプトの後に 128 トークン):

  | | KL | top-1 | tokens/s | プロンプト 2048 | ファイル |
  |---|---|---|---|---|---|
  | Q8_0 | 0.0111 | 314/320 | 18.8 | 0.61 秒 | 7.97 GB |
  | llama-quantize の Q4_0 (トークンの表は Q6_K) | 0.070 | 301/320 | 29.8 | 0.55 秒 | 5.15 GB |
  | 格子に戻した Q4_0、トークンの表は Q8_0 | 0.0032 | 317/320 | 27.9 | 0.58 秒 | 6.00 GB |
  | **格子に戻した Q4_0、すべて (パッケージ)** | **0.0048** | 315/320 | **30.3** | 0.54 秒 | **4.26 GB** |

  - トークンの表を Q6_K にすると、HTP で大きくずれる (CPU のデバイスと 1 つずつ比べて KL 0.17、54/60)。そのため、パッケージはすべての表を Q4_0 で持つ。CPU のデバイスとの KL は 0.018 (57/60)。
  - 320 行のロジットを一度に読むと、BF16 との KL は 0.14 になる。出力層の 320 行が HTP の W8A8 のカーネルを通るため。プロンプトの呼び出しは最後の行のロジットだけを取り、1 行のカーネルを通る (プロンプトの最後の行の KL 0.037、`TestGemma4RowKL`)。
- **decoder のバッファは warm-up で取っておく** (`decoder.reserve`、`Qwen4.warmUp` と同じ)。
  - チャットでは 3304 トークンのプロンプトに 3.4〜8 秒かかっていた (`TestGemma4Speed` では 0.9 秒)。1024 行の塊はふつう 0.25 秒だが、それまでよりキャッシュの先まで読むたびに 2.5 秒かかっていた。scheduler のバッファが大きくなるため (マスクは 1024 × キャッシュの行数)。
  - 今は、読み込みのときにキャッシュの末尾を読む塊の分を取る (`TestGemma4Reserve`)。増える分は、32768 位置で HTP 64 MiB とホスト 64 MiB (312 と 120 MiB)。98304 の LFM3-Omni-2B ではそれぞれ 191 MiB (309 と 203)。LFM3-Omni は 98304 と 131072 で開けて、2048 トークンを読めた。
  - これは `decoder` のすべてのモデル (LFM3、PLaMo 3、Gemma 4) に効く。E2B のチャットで 2630 トークンが 1.1〜1.2 秒だったのも、おそらく同じ止まり。
- **bonsaiai-chat で** (2 回ずつ、文脈 32768、プロンプトからの下書きあり):
  - 300 トークンの Go のプログラムは 31.4 / 31.7 tokens/s、日本語の答えは 31.0 / 30.3。
  - 3310 トークンの文書の要約は、プロンプトを 1.2 / 1.1 秒で読み (取っておく前は 3.4〜8 秒)、その後 29.4 / 29.9。
  - システムのコミットチャージは、チャットの間に 6.05〜6.06 GB 増えた。パッケージはトークナイザーとあわせて 4.28 GB。
  - Hugging Face にはまだ置いていない (NAS だけ)。なので `hub` のピンはなく、置き場を読むだけの機械は取れない。

### P3 の波 1: d1-2B (System One、2026-12-14、Snapdragon X2 Plus)

- **グラフ:** d1 は LFM3 そのもの (GGUF の `lfm3`、`attention.causal` は false) なので、`ggmldec.LFM3` の `Decide` で動かす。
  - 1 回の呼び出しで、質問の行を位置 0 から読む (トークンの埋め込みで、画像の行もその中に入る)。
  - 全体の注意の層は両向きに読み (`decMask`、llama.cpp の `LLAMA_NON_CAUSAL_TYPE_DENSE_ONLY`)、スライド窓と短い畳み込みの層は因果的に読む。
  - 最後の行の、正規化した最終の隠れ状態を返す。`internal/systemone` はそれに答えのラベルの出力層の行を掛ける (これまでどおり)。行は GGUF から読む (`TokenRow`、`HeadRow`)。
  - 質問は `UBatch` (1024) トークンまで。
- **ビジョンのエンコーダーは QNN のまま:**
  - `systemone.LoadGGML` でテキストのモデルを ggml で動かし、エンコーダーはこれまでどおり QNN で動かす。
  - エンジンは、エンコーダーとトークナイザーをモデルの QNN のパッケージから取る (`chat.QNNPackageFiles`)。このため `aroundQNN` は、レシピが ggml で動かすモデルではロールの Prepare に任せる。パッケージがなければ、QNN と同じく準備する。d1 の Apple と QNN のプログラムを書くコードは変えていない (版はそのまま)。
  - decide のロールの記録は、テキストのモデルがレシピの指す場所になくなったら使わない (`decideUsable`)。
  - 判断のモデルの ggml-hexagon のパッケージには、`config.json` と `calibration.json` も入れる。
- **品質:** CPU のデバイスの BF16 の GGUF に対して、44〜62 トークンのプロンプト 4 つで比べた。
  - 隠れ状態の相対誤差は 0.035〜0.040、次のトークンの KL は最大 0.0005、1 位は同じ。
  - リクエストの答え (choice、score、noul 2 つ) と、画像の答え (エンコーダーの行を差し込んだもの) は、QNN と 0.01 以内で一致した。
- **QNN との A/B** (4 問、258 トークンのリクエストを 5 回ずつ 2 巡):
  - モデルの時間: 1 リクエスト 0.1 秒と 2.1〜2.2 秒 (リクエスト全体では 0.32〜0.35 秒と 2.35〜2.40 秒)。
  - 電力: 機械全体で 1 リクエスト 4.7〜8.2 J と 22〜35 J (NPU のレールは 0.17〜0.67 J と 3.6〜3.7 J)。
  - コミットの最大: 2.9 GB と 2.2 GB。
  - ダウンロード: ggml-hexagon のパッケージ (1.86 GB) と、エンコーダーのための QNN のパッケージ (2.43 GB)。エンコーダーだけのパッケージを作れば、テキストのプログラムの 2 GB が要らなくなる。

### P3 の波 2: Whisper large-v3-turbo (2026-12-14、Snapdragon X2 Plus)

- **GGUF は Go で書く:** llama.cpp の変換器は Whisper を扱わない (SigLIP2 と PLaMo-Embedding も同じ)。そこで `ggmldec.WriteWhisperGGUF` がチェックポイントを自分で書く (`internal/gguf` の新しい `Writer` と `ggml.QuantizeQ8_0`)。
  - テンソルの名前はチェックポイントのまま。
  - 型: 線形層の重みとトークンの埋め込み (出力層も兼ねる) は Q8_0、畳み込みのカーネルは F16、残りは F32。`config.json` をメタデータに入れる。
  - `models package` は Whisper のチェックポイントでは llama.cpp の道具の代わりにこれを使う (Python は要らない)。`config.json`、`generation_config.json`、`tokenizer.json` を横に置き、大きさは 0.88 GB (QNN は 1.79 GB)。
- **グラフ** (`ggmldec.Whisper`):
  - エンコーダー: `ggml_conv_1d` を 2 回 (GELU、2 回目はストライド 2)、位置の埋め込み、プレノルムの 32 層 (双方向の注意と GELU の MLP)、最後の LayerNorm。デコーダーの各層のクロス注意の K と V も、f16 のキャッシュに書く。
  - デコーダー: 1 回に 1 トークンを読む (自分の f16 のキャッシュへの自己注意、クロス注意、共有した出力層)。グラフは 64 位置ごとに作り直す。
  - どちらも全部 HTP0 に載る (`splits = 1`)。読み込みのときに無音の窓と 1 歩を流し、最初のグラフの 1.9 秒をそこで払う。
  - `transcribe.LoadGGML` がこれを書き起こしの `programs` の裏で動かす。transcribe のロールはレシピ (`qualcomm.ggml`) が言うときにパッケージを取り、記録は `chat.GGMLRecordUsable` で移る (そのため、QNN のパッケージの記録にモデルの名前を入れるようにした)。
- **品質:** 同じファイルの CPU のデバイスのグラフと比べた。2.8 秒の質問の 9 歩で KL 0.0002 (9/9)、53.2 秒のクリップの 49 歩で 0.0005 (48/49)。書き起こしは QNN の fp16 のプログラムと同じ。
- **QNN との A/B** (クリップごとに 3 回を 2 巡、コマンド全体):
  - 2.8 秒の質問: 0.36〜0.39 秒と 1.00〜1.03 秒。
  - 53.2 秒の音声: 0.80〜0.82 秒と 2.14〜2.19 秒 (実時間の 66 倍と 24 倍)。
  - 電力 (機械全体): 8.8〜12.0 J と 14.0〜15.6 J、24.0〜26.0 J と 31.9〜35.7 J。
  - コミットの最大: 1.4 GB と 2.4 GB。
  - テストでは、窓 1 つのエンコーダーが 268 ms (QNN は 352〜381)、デコードが 376 tok/s (QNN は 199〜207)。

### P3 の波 2: SigLIP 2 base と large (2026-12-14、Snapdragon X2 Plus)

- **GGUF は Go で書く** (`ggmldec.WriteSiglipGGUF`)。Whisper と同じ。
  - テンソルの名前はチェックポイントのまま。ただしパッチの埋め込みは、畳み込みのカーネルをパッチの値 (チャネル、行、列) の行列にした。ホストのパッチの行を 1 回の行列積で通すため。
  - プーリングのヘッドは、torch の `in_proj` を `k_proj` と `v_proj` に分け、プローブをクエリの射影に通したものを `query` として 1 度だけ計算しておく。
  - `logit_scale` と `logit_bias` はメタデータに入れる。
  - 行列は Q8_0 (テキスト側のトークンの表も。表はホストが読む)、残りは F32。パッケージは 0.43 GB と 0.97 GB (QNN は 0.78 GB と 1.80 GB)。
- **グラフ** (`ggmldec.Siglip`):
  - 画像側: パッチの行の行列積、位置の埋め込み、プレノルムの層 (注意と GELU (tanh) の MLP)、最後のノルム、プーリングのヘッド (クエリの注意、`out_proj`、残差の MLP)。
  - テキスト側: 1 回に 8 テキスト (各 64 トークン、マスクなし)。各テキストの最後の行を最後のノルムとヘッドに通す。
  - 注意は `ggml_flash_attn_ext` (K と V は f16)。どちらも全部 HTP0 に載る (`splits = 1`)。読み込みのときに白い画像と空のテキストを流し、最初の呼び出しの 0.3 秒をそこで払う。
  - `siglip.GGML` がこれを `siglip.Model` の `Image` と `Texts` の裏で動かす (トークンの ID は自分で作るので `embed.bin` は要らない)。テキストのキャッシュはほかのバックエンドと分ける。label のロールはレシピが言うときにパッケージを取る。
- **ロールがモデルの名前を記録に入れる前の記録** (以前の QNN の label、transcribe、decide の記録) は、記録のモデルで確かめるようにした (`ai.Store.find`)。これまではそのまま通っていたので、ggml に移したモデルが QNN で動き続けていた。label のロールは QNN の形式のエクスポートを QNN のパッケージとして扱う (`usableLabel`)。
- **品質:** 同じファイルの CPU のデバイスのグラフと比べた。画像の埋め込みのコサインは 0.9990 (base) と 0.9995 (large)、既定の 444 ラベルの文は最悪で 0.9983 と 0.9945。テストの画像の上位 5 ラベルは、どちらも QNN と同じものが同じ順に並ぶ。
- **QNN との A/B** (各 3 回を 2 巡、`bonsaiai-image label`、電力は NPU のレール):
  - 既定の 444 ラベルの埋め込み: base は 1.46〜1.48 秒と 2.1〜5.0 秒 (NPU 3.5〜3.8 J と 4.0〜4.5 J)、large は 3.76〜3.79 秒と 6.6〜7.7 秒 (9.7〜10.1 J と 12.9〜14.3 J)。
  - 画像 1 枚 (最初の後の 20 回の平均): base は 14.6〜15.4 ms と 21〜26 ms、large は 33.8〜34.5 ms と 57〜78 ms。
  - コミットの最大: base は 0.8〜1.0 GB と 1.0 GB、large は 1.0 GB と 1.9 GB。
  - QNN の large は最初の読み込みに 129 秒かかった (プログラムを機械の上で下ろすため)。ggml は 1 秒かからない。

### P3 の波 2: PLaMo-Embedding-1B (2026-12-14、Snapdragon X2 Plus)

- **GGUF は Go で書く** (`ggmldec.WritePlamoEmbedGGUF`。llama.cpp の変換器は `PlamoBiModel` を扱わない)。
  - 名前はチェックポイントのまま。行列は Q8_0 (トークンの表も。表はホストが読む)、ノルムの重み (ヘッドごとの `q_weight` と `k_weight` も) は F32。config の大きさをメタデータに入れる。
  - パッケージは 1.12 GB (QNN は 4.04 GB)。
- **グラフ** (`ggmldec.PlamoEmbed`):
  - プレノルムの 16 層。まとめた `qkv_proj` をクエリ、1 つの K のヘッド、1 つの V のヘッドに分けて見る。各ヘッドを RMS ノルム (ε 1e-6) して重みを掛け、NeoX の RoPE (底 1e4)。テキストの行どうしで双方向の注意 (`ggml_flash_attn_ext`、パディングはマスク)。`gate_up_proj` の SwiGLU、最後のノルム。
  - テキストは 32〜4096 行のバケットに詰める。グラフは呼び出しのバケットで作り、バケットが変わらない間は使い回す。
  - ほかのグラフの後に割り当て直したグラフは、テンソルの前の場所を持ったままで、スケジューラはそれを固定の場所と見てしまう (`pre-allocated tensor … cannot run the operation`)。そのため今のバケットのグラフだけを持つ。
  - 全部 HTP0 に載る (`splits = 1`)。`chat.LoadEmbedderGGML` がこれを `chat.Embedder` の裏で動かす (ホストのプーリングはそのまま)。4096 トークンまでのテキストを読める (QNN のプログラムは 1024)。
- **ヘッドのスケールは要らない:** Neural Engine のプログラムは最後の層の流れを 64 で割っている (MLP が 5e4 に達し fp16 を超えるため)。ggml の活性は F32。
- **品質:** QNN の fp16 のプログラムと比べて、各テキストの埋め込みのコサインは 0.9988〜0.9991 (9〜682 トークン)。同じファイルの CPU のデバイスと比べても同じ程度 (0.9988〜0.9992、HTP の W8A8 の行列積の分)。200 文書を 10 の問い合わせで検索して、1 位は 10 件とも QNN と同じ、上位 5 件は 50 件中 43 件が同じ (僅差の入れ替わり)。
- **QNN との A/B** (`bonsaiai-chat search`。docs/design の日本語 200 文書 (19.6K 文字) と 10 の問い合わせ。各 3 回を 2 巡):
  - 5.5〜5.8 秒と 26.4〜26.5 秒 (QNN は 128 トークンを超えるテキストを 1024 のプログラムで読む)。
  - 電力: 機械全体 174〜188 J と 542〜565 J、NPU のレール 22.7〜22.9 J と 51.8〜55.0 J。
  - コミットの最大: 1.2 GB と 4.1 GB。
  - テキスト 1 つ: 25〜40 ms と 41〜46 ms (9〜29 トークン)、115 ms と 218 ms (682 トークン)。

### P3 の波 2: gpt-oss-20b (2026-12-14、Snapdragon X2 Plus)

- **P0:** GenieX のベンチで ggml-org の MXFP4 の GGUF (12.1 GB) が丸ごと HTP0 に載った (モデルのバッファ 10.9 GiB、トークンの表はホスト)。
  - プリフィル 1295 tok/s (512 トークン)、1650 tok/s (2048)。デコード 29.1〜30.8 tok/s。
  - Qwen4 の 22.7 GB は載らなかった (`fastrpc_mmap` 0x200) が、12 GB は載る。
  - gpt-oss には Qualcomm の形がなかった (QNN のパッケージなし)。AMD の NPU では 14.4〜19.4 tok/s。
- **グラフ** (`ggmldec.GptOss`、llama.cpp の `openai-moe`):
  - 注意: バイアスつき、NeoX の YaRN の RoPE (4096 の 32 倍、底 150000)、ヘッドごとの学習されたシンク (`ggml_flash_attn_ext_set_sinks`)、偶数の層は 128 のスライディングウィンドウ。
  - エキスパートの混合は llama.cpp の `build_moe_ffn` と同じ: ルーターの 32 から上位 4 (`ggml_argsort_top_k`)、そのロジットのソフトマックスを重みに、MXFP4 のエキスパートに `ggml_mul_mat_id` とバイアス (`ggml_add_id`)、`ggml_swiglu_oai` (α 1.702、上限 7)。
  - 新しい演算は `internal/ggml` に、MXFP4 は `internal/gguf` に足した。全部 HTP0 に載る (`splits = 1`、1347 ノード)。
- **パッケージ:** llama.cpp の変換器 (チェックポイントの MXFP4 のエキスパートをそのまま詰め直す) を `llama-quantize MXFP4_MOE` (残りは Q8_0) で量子化。12.11 GB で ggml-org のファイルと同じ。変換には torch が要る (`BONSAIAI_GGUF_PYTHON`)。
- **速度:**
  - テスト (2048 + 128): プリフィル 1567 tok/s、デコード 28.9 tok/s (機械全体 0.77 J/トークン、NPU 0.10)。GenieX の数字と同じ。
  - bonsaiai-chat: 300 トークンの答えで 28.7 tok/s (0.87 J/トークン)、2313 トークンのプロンプトを 3.2 秒、読み込み 43 秒。コミットの最大は 15.0 GB (32768 位置のキャッシュ、1 位置 48 KB)。
- **品質** (同じファイルの CPU のデバイスのグラフと比べた、160 トークン):
  - 1 トークンずつ読むと平均 KL 0.027 (上位 1 が 150/160)。まとめて読むと 0.184 (136/160)。プロンプトの行列積が HTP の W8A8 のため。
  - FP16 の HMX (`GGML_HEXAGON_MM_SELECT=2`) では、まとめて読む KL が 0.035 (149/160)、プリフィル 1112 tok/s、デコードは同じ。この設定はプロセス全体 (すべてのモデル) にかかるので、別に決める (FrogNano と同じく既定のまま)。
- **コンテキスト** (2026-12-18): 24 GB では 65536 位置、32 GB からはモデル本来の 131072 位置。スライディングウィンドウの層のキャッシュはリング (「HTP のセッションの容量」を参照)。24 GB 未満の機種は全エキスパートを Q2_K にしたパッケージを使う (「16 GB 機の gpt-oss-20b」を参照)。

### P3 の波 3: LFM3-VL-2B、テキストモデルを ggml で (2026-12-14、Snapdragon X2 Plus)

- **テキストモデルは ggml のグラフ、エンコーダーは QNN:**
  - LFM3-VL / Audio / Omni のテキストモデルは LFM3 と同じ。llama.cpp の変換器がそれぞれのチェックポイントから書く (エンコーダーのテンソルは除く。トークナイザーの設定を読むのに transformers 5 が要る)。
  - これを `ggmldec.LFM3` で動かす。量子化は LFM3-1.7B と同じ。
  - エンコーダーは QNN のプログラムのまま。モデルの QNN パッケージから取る (`chat.QNNEncoders`。何も変換しない)。d1 の画像側と同じ形。
  - `loadGGML` がグラフの横にエンコーダーを読み込む。デコーダーは、画像や音声の負の ID の行をエンジンから受け取り (`SetRowSource`)、それ以外はトークンの表から読む。
- **記録:** レシピが ggml で動かすモデルで、ggml-hexagon のパッケージがなくて QNN のパッケージで準備したとき、記録が ggml のレシピで書かれていた。そのため準備し直されなかった。今は QNN のレシピを書き (`chat.ProgramsFingerprint`)、古い形で書かれた記録は `CurrentRecipe` が断る。
- **QNN との A/B** (3 回を 2 巡、`bonsaiai-chat --image`。512x512 の画像の説明、プロンプト 276 トークン、答えは約 40 トークン):
  - 0.9〜1.1 秒と 1.6〜2.2 秒。58〜60 tok/s と 28.6〜28.7 tok/s。
  - 電力: 機械全体 19〜27 J と 28〜35 J (NPU 1.8〜2.7 J と 2.4〜3.7 J)。
  - コミットの最大: 3.3〜4.1 GB と 7.9〜8.2 GB。説明の中身は同じ。
  - QNN のパッケージは、エンコーダーのために丸ごと落とす (4.2 GB。ggml のパッケージは 1.49 GB)。エンコーダーだけのパッケージは後で。

### P3 の波 3: LFM3-Audio-2B、テキストモデルを ggml で (2026-12-14、Snapdragon X2 Plus)

- LFM3-VL-2B と同じ形。テキストモデルは ggml のグラフ (量子化は LFM3-1.7B と同じ、パッケージ 1.49 GB)、音声のエンコーダーはモデルの QNN パッケージ (4.1 GB、丸ごと) から取る。
- **QNN との A/B** (3 回を 2 巡、`bonsaiai-chat --audio`。2.8 秒の音声の質問に答える。プロンプト 57 トークン、答え 12 トークン):
  - 0.42〜0.65 秒と 0.63〜0.99 秒。57〜61 tok/s と 26.9〜27.9 tok/s。
  - 電力 (機械全体): 6.9〜12.2 J と 10.2〜12.6 J。
  - コミットの最大: 3.2〜3.3 GB と 8.1〜8.2 GB。
  - 答えは同じ ("The tallest mountain in Japan is Mount Fuji.")。

### P3 の波 3: LFM3-Omni-2B、テキストモデルを ggml で (2026-12-14、Snapdragon X2 Plus)

- LFM3-VL-2B と LFM3-Audio-2B と同じ形。テキストモデルは ggml のグラフ (パッケージ 1.49 GB)、両方のエンコーダーはモデルの QNN パッケージ (4.59 GB、丸ごと) から取る。
- **QNN との A/B** (それぞれ 3 回を 2 巡、`bonsaiai-chat`):
  - 2.8 秒の音声の質問に答える: 0.44〜0.61 秒と 0.75〜0.93 秒 (機械全体 7.3〜10.7 J と 9.3〜14.5 J)。
  - 画像を説明する: 1.35〜1.56 秒と 2.4〜3.1 秒 (29〜38 J と 42〜63 J)。
  - デコード: 58〜60 tok/s と 26.8〜28.9 tok/s。
  - コミットの最大: 3.6〜3.8 GB と 8.6〜8.8 GB。
  - 質問への答えは同じ。画像の説明は言い回しが違う。

### P3 の波 3: d1-Omni-2B (2026-12-14、Snapdragon X2 Plus)

- d1-2B と同じ形。テキストモデルは ggml のグラフ (Q8_0、1.86 GB、config.json と calibration.json つき)、画像と音声のエンコーダーはモデルの QNN パッケージ (2.68 GB、丸ごと) から取る。
- **QNN との A/B** (5 回を 2 巡、`bonsaiai-chat systemone`):
  - 顧客のメッセージについての 4 つの質問: 0.1 秒と 2.1〜2.2 秒 (機械全体 4.8〜8.5 J と 18.5〜20.3 J)。
  - 2.8 秒の音声についての 4 つの質問: 0.2〜0.3 秒と 2.3 秒 (5.8〜10.7 J と 21〜22 J)。
  - 答えは同じ (確率の差は 0.015 以内)。
  - コミットの最大は 3.4〜3.9 GB で、QNN の 2.7 GB より多い。

### P3 の波 3: Cohere Transcribe 2.0 と nano (2026-12-14、Snapdragon X2 Plus)

- **GGUF は Go で書く** (`ggmldec.WriteCohereGGUF`)。
  - 名前はチェックポイントのまま。線形層とポイントワイズの畳み込みは行列にして Q8_0 (トークンの埋め込みも。出力層を兼ねる)。サブサンプリングの 3x3 のカーネルとノルムは F32。
  - 畳み込みモジュールのデプスワイズのカーネルには、バッチノルムの統計を畳み込んでおく。単語のタイムスタンプのヘッドは除く。
  - 大きさは 2.27 GB (2.0) と 0.47 GB (nano)。
- **グラフ** (`ggmldec.Cohere`):
  - エンコーダー: 変換したプログラムと同じく 3500 メルフレームのチャンク。クリップより後のフレームはマスクする。
    - サブサンプリング: `ggml_conv_2d_direct`、`ggml_conv_2d_dw_direct` とポイントワイズの行列積を 2 回。各段の出力はクリップより後を 0 にする。
    - 射影の後、マカロン型の Conformer ブロック: SwiGLU の FFN の半分ずつ、注意 (q と k をヘッドごとに RMS ノルム、NeoX の RoPE、クリップの位置だけ)、畳み込みモジュール (GLU、0 の詰め物の上の `ggml_ssm_conv` によるデプスワイズの畳み込み、SiLU)。
    - 最後のノルムとブリッジの後、デコーダーの各層のクロス注意の K (ヘッドごとにノルム) と V を f16 のキャッシュに書く。
  - デコーダー: 1 回に 1 トークン (RoPE つきのグループ化クエリの自己注意、クリップの位置へのクロス注意、SwiGLU、共有した出力層)。グラフは 64 位置ごとに作り直す。
  - どちらも全部 HTP0 に載る。
  - エンコーダーのグラフの入力のうち、作ったときに一度だけ設定したもの (RoPE の位置、詰め物の 0) が、CPU のデバイスでは呼び出しの間に上書きされていた。今はすべての入力を呼び出しごとに設定する。
- **品質:** 2.8 秒の質問と 53.2 秒の音声の書き起こしは、どちらの大きさでも QNN と同じ。2.0 は長いクリップの 5 つの質問を 2 つに読む (QNN のプログラムも同じ)。nano は 5 つとも読む。CPU のデバイスのグラフも同じ文になる。
- **QNN の int8 のプログラムとの A/B** (3 回を 2 巡、`bonsaiai-audio transcribe`):
  - 2.0: 質問 0.27〜0.30 秒と 1.19〜1.32 秒、長いクリップ 0.64〜0.72 秒と 2.48〜2.69 秒 (実時間の 74〜83 倍と 20〜22 倍。NPU 1.8〜2.2 J と 3.9〜4.2 J)。コミットの最大 2.6〜3.1 GB と 3.7〜4.5 GB。
  - nano: 0.13〜0.14 秒と 0.49〜0.53 秒、0.53〜0.70 秒と 1.50〜1.57 秒 (NPU 1.0〜1.2 J と 2.0〜2.2 J)。コミットはどちらも 1.1〜1.2 GB。
  - QNN の 2.0 は取れるパッケージがなく、最初の 1 回は機械の上でコンパイルした (17 分)。

### P3 の波 3: Depth Anything 3 (DA3-SMALL、DA3MONO-LARGE)、ViT を ggml で (2026-12-15、Snapdragon X2 Plus)

- **P0:** SigLIP のグラフにランダムな重みの ViT を載せて測った。
  - 1024 幅 24 層で 1297 トークン (DA3MONO-LARGE の 504x504): HTP0 で 139 ms。QNN の ViT のプログラムは 330〜400 ms。
  - 384 幅 12 層 (DA3-SMALL): 25 ms。QNN は 110〜130 ms。
- **GGUF** (`ggmldec.WriteDinoGGUF`): チェックポイントの DINOv2 のバックボーン。
  - パッチの埋め込みのカーネルは、パッチの値 (640 に詰める) の行列にする。
  - ブロックの行列は Q8_0。各レイヤースケールは、その前の射影に畳み込んでおく。
  - pos_embed はチェックポイントのまま。画像の大きさごとの補間はホストがする (depth の `mil.PosEmbed`)。
  - 25 MB (SMALL) と 328 MB (LARGE)。
- **グラフ** (`ggmldec.DinoViT`、depth の `mil.FeatList` と同じ):
  - レイヤーノルム、まとめた qkv、正確な GELU (`ggml_gelu_erf`)。
  - DA3-SMALL の any-view の設定: ブロック 4 から、カメラのトークンをクラストークンの行に入れる。q と k をヘッドごとにレイヤーノルム。2 次元の RoPE を、行と列それぞれ 32 次元の NeoX の回転 (底 100) として掛ける。奇数のブロックは「グローバル」で、すべてのパッチを (1, 1) に置く。
  - 出力の層をそれぞれノルムし、CatToken では最後のローカルの出力を横に並べる。特徴は、変換した ViT と同じくトークン順に横に並べる。
  - 全部 HTP0 に載る。
- **ヘッドはエクスポートのプログラムのまま** (`depth.EstimateGGML`、ハッシュに入らないファイル)。大きさごとの ViT のプログラムは読み込まない。ヘッドはモデルの QNN パッケージから取る (準備がそれを取り、ここでは何もコンパイルしない。最初の版はすべての大きさのプログラムをコンパイルしていて、LARGE で 25 分かかった)。
- **品質:** QNN の ViT のプログラムと比べて、特徴のコサインは 0.9994 (SMALL) と 0.9995 (LARGE)、深度の地図は 0.99995 と 0.9999。
- **QNN との A/B** (3 回を 2 巡、`bonsaiai-image depth`、504x504 の画像):
  - SMALL: 0.37〜0.43 秒と 0.49〜0.53 秒 (ViT 0.06 秒と 0.15〜0.17 秒)。機械全体 4.3〜6.9 J と 5.2〜6.6 J。
  - LARGE: 0.57〜0.67 秒と 0.81〜0.89 秒 (ViT 0.20〜0.24 秒と 0.36〜0.39 秒)。7.7〜11.1 J と 8.5〜15.7 J。コミットの最大 1.2〜1.5 GB と 1.7 GB。
  - 1 つのプロセスで QNN の ViT を最初に読み込むと、コンパイルに 5 分かかった (LARGE)。ggml は数秒で読み込む。

### P3 の波 3: MoGe-2 (vits、vitl)、エンコーダーを ggml で (2026-12-15、Snapdragon X2 Plus)

- DA3 と同じく、DINOv2 のバックボーンは ggml のグラフ (`ggmldec.DinoViT`)。ここではその後ろに MoGe-2 のエンコーダー (moge の `mil.Vit`) が続く。
  - 出力の各層の特徴をそれぞれの出力射影に通し、足し合わせる。
  - クラストークンの行には、最後の特徴のクラストークンからスケールのヘッド (Linear、ReLU) の出力を入れる。
- `ggmldec.WriteMoGeGGUF` が model.pt (torchzip) から書き、設定は GGUF のメタデータに入れる (26 MB と 335 MB)。ネックとヘッドはエクスポートのプログラムのまま (`moge.EstimateGGML`、ハッシュに入らないファイル) で、QNN パッケージから取る。
- **品質** (QNN のプログラムと比べた、700x700 の画像):
  - 深度のコサイン 0.99994 (vits) と 0.99993 (vitl)。
  - マスクは画素の 99.97% と 99.99% で同じ。
  - 視野角は 53.3 度と 53.7 度、51.0 度と 51.6 度。
- **QNN との A/B** (`bonsaiai-image depth`):
  - vits: 1.40〜1.55 秒と 1.62〜1.72 秒 (エンコーダー 0.09〜0.11 秒と 0.13 秒。時間の大半は、どちらでも QNN のネックとヘッド)。
  - vitl: 1.88〜1.95 秒と 2.24〜2.27 秒 (0.43 秒と 0.89〜0.92 秒)。コミットの最大は 1.1 GB。
  - QNN は vitl の ViT を、プロセスごとの最初の読み込みでコンパイルする (12 分)。ggml は 14 秒で読み込む。
- **見つけたバグ:** MoGe-2 の QNN のエクスポートの記録が、手で渡したものとして扱われていた (depth の Usable は DA3 のエクスポートしか見ていなかった)。`moge.FormatOf` で直した。

### P3 の波 3: LFM3-Audio-2B-TTS、テキストモデルとデプスフォーマーを ggml で (2026-12-15、Snapdragon X2 Plus)

- **テキストモデルだけでは得がなかった:**
  - ggml のグラフ (`ggmldec` の `StepRows`。行を読み、最後の行の最後の隠れ状態を返す、因果) で、1 クリップに 0.9〜1.0 秒かかった (QNN は 2.1〜2.2 秒)。
  - ところが、その歩の間に呼ぶ QNN のデプスフォーマーが、横で 0.8 秒から 1.7〜1.9 秒に遅くなった。ggml の呼び出しの間に QNN のプログラムを呼ぶと、1 回あたり約 4.6 ms かかる (HTP のセッションの切り替え)。
  - 1 フレームはどちらも 43 ms だった。
- **デプスフォーマーも ggml のグラフに** (`ggmldec.Depthformer`。`WriteDepthformerGGUF` の depth.gguf をパッケージに入れる、89 MB):
  - テキストモデルの隠れ状態の射影を各コードブックの入力に足す。12 のコードブックに双方向の 3 層 (QK ノルム、底 1e6 の NeoX の RoPE、ヘッドごとのシグモイドのゲート、SwiGLU)。
  - 最後のノルム、コードブックごとのノルム、ヘッドとしてのコード表 (`codebook_heads` にまとめ、1 回のバッチの行列積)。
  - テキストモデルのバックエンドで動かす。コーデックのデコーダー (64 フレームのチャンクに 1 回) は QNN のまま。
- **QNN との A/B** (3 回を 2 巡、`bonsaiai-audio tts`、シード 7 の文):
  - 7.04 秒の音声を 2.08〜2.14 秒 (実時間の 3.3〜3.4 倍。テキストモデル 1.16〜1.21 秒、デプスフォーマー 0.66〜0.72 秒)。QNN は 6.24 秒を 3.31〜3.43 秒 (1.8〜1.9 倍)。
  - 1 フレームは 24 ms と 43 ms。電力は音声 1 秒あたり、どちらも機械全体で約 7 J。
  - コミットの最大: 3.1〜3.5 GB と 4.3 GB。
  - Whisper はどちらも元の文に書き起こす。

### P3 の波 3: EfficientSAM (Ti、S)、画像エンコーダーを ggml で (2026-12-15、Snapdragon X2 Plus)

- **エンコーダーを ggml のグラフに** (`ggmldec.ESAMEncoder`):
  - ViT (1024x1024 の 16x16 のパッチ、64x64 のトークン、12 層。幅は Ti 192、S 384) と、ネック (1x1 の畳み込み、LayerNorm2d、3x3 の畳み込み、LayerNorm2d) で 256x64x64 の埋め込みまで。
  - `ggmldec.WriteEfficientSAMGGUF` が作者のエンコーダーの ONNX ファイルから書く (q8_0、11 MB と 32 MB)。行列はノードの名前で取り、14x14 の位置埋め込みは ONNX のグラフと同じく 64x64 にバイキュービックで拡大する。
  - プロンプトのマスクのデコーダーはホストのまま (ONNX ファイルを bonsaiai の評価器で、プロンプトごと)。パッチはホストで切る (`segment.OpenGGML`)。
- **品質:**
  - 埋め込みの ONNX ファイルとのコサイン 0.99933 (Ti) と 0.99971 (S)。
  - QNN とのマスク (犬の上の点、箱): IoU 0.983〜0.999。スコアも同じ。
- **QNN との A/B** (3 回を 2 巡、`bonsaiai-image segment`、512x512、点):
  - Ti: 1 枚 386〜470 ms と 386〜499 ms (エンコーダー 90〜124 ms と 128〜153 ms)。
  - S: 477〜519 ms と 583〜836 ms (160〜178 ms と 304〜339 ms)。
  - ホストのデコーダーはどちらも 250〜350 ms で、Ti の時間の大半。
  - 1 枚あたりの NPU の電力: Ti 0.42〜0.44 J と 0.19〜0.20 J、S 0.73〜0.77 J と 0.59〜0.61 J (機械全体はどちらも約 10 J)。
  - アイドルからのコミットの増え方: 0.42〜0.52 GB と 0.19〜0.67 GB。
  - QNN は準備で Core ML パッケージをコンパイルする (約 30 秒)。ggml のパッケージはすぐ読み込む。

### P3 の波 3: FLUX.2 klein 4B、テキストエンコーダーと DiT を ggml で (2026-12-15、Snapdragon X2 Plus)

- **P0:** DiT と同じ大きさの ViT (3072 の 34 層、4608 行) は、ヘッド 64 で 5.9 秒、FLUX と同じヘッド 128 で 4.06 秒。QNN は 1 ステップ 4.9〜5.3 秒。
- **グラフ** (`ggmldec.Flux2`、`ggmldec.WriteFlux2GGUF`、q8_0 で 6.8 GB):
  - Qwen3-4B の最初の 27 層 (テキストのプログラムのグループごと。タップは 9、18、27 層の後)、context_embedder、DiT の 1 ステップを 1 つのグラフで (2 つのストリームのダブルブロック、シングルブロック、norm_out と proj_out)。
  - `flux2klein.OpenGGML` が、エクスポートのプログラムの代わりに名前で差し込む。DiT の最初のグループは入力を取っておき、間のグループは入力をそのまま渡し、最後のグループが 1 ステップを走らせる。
  - VAE は QNN のプログラムのまま。2 つのステージを両方保持する (エクスポートのローダーは片方を読むともう片方を捨てていて、1 枚に 23〜44 秒かかっていた)。
- **4 軸の RoPE:** `ggml_rope_multi` の MRoPE モード (NeoX のペア、軸ごとに 16 ペアのセクション) に、各セクションの周波数を FLUX と同じく 1 から始める周波数係数 (`RopeMultiFactors`) を渡す。重みの行は RopePerm の順 (`mil.Weights`)。位置はエクスポートの回転の表から取る (各軸の一番低い周波数)。
- **最初につまずいたこと:**
  - 1 つのスケジューラーで形の違うグラフを使うと、切り替えのたびに約 2.2 秒かかった (1 ステップ 14.7 秒)。今は 1 ステップを 1 つのグラフにし、テキストには別のスケジューラーを使う。1 ステップ 2.9〜3.5 秒。
  - 2 ステップ目から NaN: HTP の積と和は fp16 の範囲に縛られていて、FLUX の残差ストリームは 7 ブロック目で 65504 を超えていた。MIL のグラフと同じく、ストリームを 32 で (テキストは 8 で) 割って持ち、そこに書き込む射影は入力をそれで割ってから掛ける。
- **品質** (QNN と同じプロンプトとシード): テキストの行のコサイン 0.994、最初のステップの速度 0.978 (CPU デバイスでは 0.977)。絵は同じ狐。
- **QNN のパッケージとの A/B** (3 枚を 2 巡、`bonsaiai-image generate`、1024 x 1024、シード 7):
  - 1 枚 20.1〜22.1 秒と 177〜191 秒 (QNN は 1 枚ごとにテキストのプログラムを 66 秒、VAE の 2 段目を 44 秒かけて読み込む)。
  - 1 ステップ 2.9〜3.5 秒と 5.4〜5.7 秒。電力は機械全体で 281〜357 J と 2084〜2329 J。
  - プロセスの最初の 1 枚は 74〜88 秒 (重みの読み込み)。前の、手元で変換したエクスポートは 99〜109 秒だった。
- **メモリー:** コミットの増え方は 13.7 GB (QNN は 3.5 GB)。重み 6.8 GB、ステップのバッファー 0.7 GB、VAE の 2 ステージ約 2.3 GB。そのため ggml で動かすのは 32 GB 以上の機械だけにし (レシピの `memory: 32`、`chat.GGMLRecipeOf`)、それより少ない機械は QNN のプログラムのまま (ユーザーの判断、2026-12-15)。

### P3 の波 3: Anima (Turbo、Aesthetic)、DiT を ggml で (2026-12-15、Snapdragon X2 Plus)

- **グラフ** (`ggmldec.Anima`。`ggmldec.WriteAnimaGGUF` がモデルの ComfyUI のファイルから書く。q8_0 で 2.1 GB):
  - 1 ステップを 1 つのグラフで。時刻の埋め込み (t_embedder、t_embedding_norm)、パッチの埋め込み、Cosmos-Predict2 の 28 ブロック (ブロックごとの adaLN-LoRA の変調、3 軸の RoPE の自己注意、テキストの 512 行への交差注意、GELU の MLP)、最後の層。
  - RoPE はまた `RopeMultiFactors`。MRoPE のセクションは 22、21、21 ペア (フレーム、行、列) で、周波数係数で各軸の NTK でずらした theta にする。
  - テキストエンコーダーと VAE はエクスポートの (QNN の) プログラムのまま、両方保持する。DiT のプログラムは読み込まないので、コンパイルもしない (`anima.OpenGGML` はそれ抜きでエンジンを作る。Core AI の版がハッシュするエクスポートの `openPrograms` は、それを読み込み始めてしまう)。
- **残差ストリームは 32 で割って持つ** (FLUX.2 と同じ)。さらに注意の値を注意の前に割る: 最後のブロックの自己注意が HTP で fp16 の範囲を超え、速度の 5 分の 1 が NaN になった (CPU デバイスでは 1e3 以内)。これで速度は CPU デバイスと合う (コサイン 0.9965)。CPU デバイスでも同じグラフで同じ狐を描く。
- **QNN との A/B** (3 枚を 2 巡、`bonsaiai-image generate`、Anima-Turbo、1024 x 1024、シード 7):
  - 1 枚 18.8〜19.1 秒と 63.5〜65.2 秒。1 ステップ 2.2 秒と 7.0 秒。機械全体 272〜289 J と 613〜721 J。コミットの増え方 6.2〜6.4 GB と 7.4 GB。
  - 512 x 512 は 3.6 秒 (1 ステップ 0.4 秒)、3:2 (1248 x 832) は 18.0 秒。
  - Anima-Aesthetic (25 ステップ、ガイダンスはそのシグマで): 1 枚 90 秒、1 ステップ 3.5 秒、1.35〜1.39 kJ (QNN はここでは測っていない。Turbo の約 4.5 倍、docs/design/image-models.md)。
  - プロセスの最初の 1 枚は DiT を読み込む (Turbo で 43〜47 秒)。

### P3 の波 3: FLUX.3 klein、テキストエンコーダーと DiT を ggml で (2026-12-15、Snapdragon X2 Plus)

- **グラフ** (`ggmldec.Flux3`、`ggmldec.WriteFlux3GGUF`、q8_0 で 8.5 GB):
  - Qwen3-VL の言語モデルを最後のタップまで (0〜31 層、テキストのプログラムの 4 層ずつのグループ。パッドの位置はパイプラインと同じく 1)、8 つのタップの context_embedder、1 ステップを 1 つのグラフで (各ストリームの 5 つのモードブロックは自分自身に、28 のシングルブロックは両方に、norm_out と proj_out)。
  - Qwen3 の層は `qwenLayers` にまとめ、FLUX.2 と共有する。
  - `flux3klein.OpenGGML` は FLUX.2 と同じく、エクスポートのプログラムを名前で置き換える。モードブロックのプログラムは入力を取っておいて形どおりのゼロを返し、最後のシングルグループが 1 ステップを走らせる。VAE は QNN のプログラムのまま、保持する。
- **ストリームごとのスケール:** 画像は 32 で、テキストは 1024 で割る (最後のシングルブロックで 9.7e6 に達する、`mil.TextStreamScale`)。シングルブロックでは、注意と FFN の各ストリームの行を、そのストリームのスケールで割って出力の射影に通す。画像の位置は半分 (`mil.ImageRopeScale`): 整数のまま渡し、その軸の周波数係数を半分にする。
- **QNN との A/B** (3 枚を 2 巡、`bonsaiai-image generate`、1024 x 1024、シード 7):
  - 1 枚 62.7〜72.2 秒と 414〜457 秒。テキスト 2.3 秒と 34.6 秒。1 ステップ 3.4〜3.9 秒と 21.7 秒。VAE 8 秒と 42 秒。機械全体 0.95〜1.03 kJ と 5.0〜7.4 kJ。
  - コミットの増え方は 14.9〜15.0 GB と 3.0〜4.2 GB なので、FLUX.2 と同じくレシピに `memory: 32`。
  - 絵は QNN とほぼ同じ。

### P3 の波 3: Ming-Image-0.2-Design、DiT を ggml で (2026-12-15、Snapdragon X2 Plus)

- **グラフ** (`ggmldec.Ming`、`ggmldec.WriteMingGGUF`、q8_0 で 6.4 GB):
  - 1 枚に 1 回のキャプション (cap_embedder、キャプションへのコンテキストリファイナー、パッドはキーとしてマスク) と、1 ステップを 1 つのグラフで (x_embedder、フレームへのノイズリファイナー、フレームとキャプションへの 30 層、最後の層)。
  - 3 軸の RoPE は `RopeMultiFactors` (MRoPE のセクション 16、24、24 ペア、theta 256)。
  - `ming.NEModel.UseGGML` が `NEPipeline.GenerateEdit` (ハッシュに入らない `pipeline.go`) で動かす。Ling (専門家は CPU)、コネクター、ビジョンタワー、VAE はエクスポートのプログラムのまま。DiT のプログラムは読み込まない。
- **HTP の fp16:** 残差ストリームは 8 で割り (`mil.DitScale`)、出力の射影は入力を 1/64 にしてから掛ける (後のノルムはそれを見ない)。さらに 2 つ見つけた:
  - 変調した行の注意の値が fp16 の範囲を超えた (最初のブロックからほとんどの行が NaN)。注意の前に割るようにした。
  - 本物のキャプション (コネクターの行は 984 に達する) では、FFN の silu(gate) · up が超えた。up の射影の入力を割るようにした。
  - この 2 つで、ランダムな 1 ステップは CPU デバイスと合い (コサイン 0.977)、絵も CPU デバイスや QNN と同じ。
- **QNN との A/B** (`bonsaiai-image generate`、1024 x 1024、シード 7、それぞれ 3 枚):
  - 1 枚 91.7〜92.5 秒と 675〜678 秒。プロンプト 12.9 秒と 27 秒。1 ステップ 4.9〜5.7 秒と 46 秒 (QNN は 11 グループのうち、ほかと並べて入らない 4 つを毎ステップ 8 秒ずつかけて読み直す)。VAE 17 秒と 31 秒。
  - 機械全体 1.30〜1.32 kJ と 7.9〜8.2 kJ。
  - コミットの増え方は 9.1 GB と 2.5 GB なので、レシピに `memory: 32`。QNN はパッケージの最初の 1 枚で 38 分コンパイルした。

### P3 の波 3: MOSS-SoundEffect v2.0、DiT とテキストエンコーダーを ggml で (2026-12-15、Snapdragon X2 Plus)

- **グラフ** (`ggmldec.Wan`、`ggmldec.WriteWanGGUF`、q8_0。パッケージのバージョン 2 は、バージョン 1 の DiT にテキストエンコーダーの層を加えた):
  - プロンプトへの Qwen3-1.7B の層 (`Wan.Text`)。スケジューラーは別。
  - DiT の 1 回の呼び出しを 1 つのグラフで (`Wan.Velocity`): パッチ埋め込み、30 の Wan ブロック (フレームへの RoPE つきの自己注意、テキストの 512 行への交差注意、GELU の FFN)、ヘッド。
  - `sfx.LoadGGML` と `EncodeGGML` (ハッシュに入らない `internal/sfx/ggml.go`) がプログラムの代わりに使う。コンテキストのプログラムと DAC デコーダーの段は QNN パッケージのまま。
- **HTP の fp16:** 残差ストリームは 4 で割り (`sfx.DitScale`)、射影の入力は行列積の前に 64 で割る (`wanVScale`。q と k の RMS ノルムはそれを見ない)。ゲートが出力を掛け戻す。
- **flash attention のスコア:** HTP の flash attention はスコアに log2(e) を掛けた値を fp16 で持つので、65504 / log2(e) ≈ 45400 を超えるスコアはあふれる。グラフによって NaN にも、有限の誤った値にもなるので、後から見つけられない。
  - ブロック 3 の自己注意は、q と k のノルムの重みが 22.7 に達する (ほかのブロックは 13.2 以下)。100 ステップの 95 ステップ目でスコアは 47600 に達し、そこでの速度は誤った (CPU デバイスとのコサイン 0.01)。
  - q と k は 1536 の特徴すべてで RMS ノルムをとるので、重みがスコアを抑える: 1536 × (ペアごとの q と k の |重み| の最大どうしの積の最大) / sqrt(128) (RoPE は各ペアを回す)。
  - `Wan.scoreDivisor` は読み込み時に注意ごとにこの上限を計算する。32768 を超える注意は、スコアを 2 のべき乗で割った行列積、それを掛け戻す f32 の softmax、fp16 の V との行列積で計算する。ほかは flash attention。
  - 明示的な形になるのはブロック 3 の自己注意だけ (上限 70000、除数 4)。0.70 秒の呼び出しに 0.07 秒が加わる。すべてをこの形にすると 1 回 1.9 秒。
- **QNN との A/B** (`bonsaiai-audio generate`、「a dog barking in a park」を 10 秒、シード 7、100 ステップ、それぞれ 3 回):
  - 1 回 175〜188 秒と 474〜505 秒。1 ステップ 1.7〜1.8 秒と 4.3〜4.4 秒 (1 ステップに DiT を 2 回呼ぶ)。プロンプト 4.0 秒と 35 秒。
  - 機械全体 2.54〜2.70 kJ と 4.81〜5.76 kJ (14.3〜14.7 W と 10.1〜11.5 W)。
  - コミットの増え方は 5.2 GB と 3.9 GB。メモリーでの制限はしない。
  - 音は QNN と同じ (エンベロープの相関 0.952、スペクトログラム 0.923)。RMS で 1 割ほど小さい (0.131 と 0.146)。8 ステップの音でも CPU デバイスより小さかった (0.059 と 0.072、QNN は 0.071)。HTP の W8A8 の行列積 (HMX の int8 の活性) によるものだろう。

### P3 の波 3: QNN のままのもの (2026-12-15、Snapdragon X2 Plus)

- **畳み込みのモデル** (RTMDet-tiny 21 ミリ秒、RTMO-s 30 ミリ秒、PP-OCRv6 small、実時間の 10〜13 倍の Supertonic 3): HTP での ggml の畳み込み (`ggml_conv_2d_direct`、`ggml_conv_2d_dw_direct`。カーネルは F32 でも F16 でも同じ) は、RTMDet-tiny の形 (48〜192 チャンネル、160² から 40²) の密な 3 x 3 と 1 x 1 で 97〜165 GFLOPS、5 x 5 の depthwise で 13 GFLOPS (80² の 96 チャンネルで 1 層 2.4 ミリ秒) だった。RTMDet-tiny の 8 GFLOPs は 65 ミリ秒以上かかり、モデル全体で 21 ミリ秒の QNN に負けるので、QNN のプログラムのまま。
- **画像のモデルの VAE** (FLUX.2、FLUX.3、Anima、Ming): im2col と q8_0 の重みの行列積で (`ggml_im2col` は F32 へ。F16 へだと行列積が VTCM の見積もりに失敗して止まる)、3 x 3 の層は 128² の 512 チャンネルで 484 GFLOPS、256² の 256 で 371、512² の 128 で 237 (F16 の重みは 170)。FLUX の形のデコーダーは 1024² で約 10 TFLOP なので約 36 秒かかり、保持した QNN のプログラムの約 8 秒に負ける。1024² の層の im2col だけで 4.8 GB。QNN のまま (エクスポートがコンパイルする 8 つのアスペクト比)。
- **Magenta RealTime 2 small:** QNN で 10 秒の音楽を 5.3 秒 (実時間の 1.9 倍)。うち 2.8 秒は SpectroStream のデコーダーで、これは畳み込みなので QNN のまま。言語モデルを ggml にしても最大 1 秒ほどしか縮まないので、QNN のまま。

### P3 の波 3: 32 GB 以上の Qwen4-35B-A3B を ggml で (2026-12-15、Snapdragon X2 Plus)

- **P0** (GenieX のベンチ、512 トークンのプロンプトと 64 トークンの生成): llama.cpp の `qwen4exp`。専門家は Q4_0 (unsloth の Q8_0 の専門家を ~/hexagon-p0/scripts/ggufmix で Q4_0 に変換。unsloth の UD 量子化はどれも専門家に IQ4_XS か IQ3_S を含み、HTP はそれを扱えない)。HTP0 に 24 層でプロンプト 156 トークン/秒・生成 20.3、32 層で 239・21.6、36 層は載らなかった (`fastrpc_mmap`: 「possibly out of IOVA space」)。QNN は 68〜80・6.3〜7.7 (docs/design/qualcomm.ja.md 17)。
- **グラフ** (`ggmldec.Qwen4`。ほかの言語モデルと同じく BonsaiAI 自前):
  - 4 本の残差ストリーム (ハイパーコネクション) の混合と注入は HTP の演算 (`ggml_dsv4_hc_pre_gated`、`ggml_dsv4_hc_post`) で行う。
  - 1 層目の n-gram 埋め込み: 1 トークン 16 行の位置はホストでハッシュし (llama.cpp の `llm_graph_input_qwen4exp_ple`)、メモリーにマップした GGUF から読む (`mappedTable`。11.5 GB の表は読み込まない)。Windows では 1 つのハンドルの `ReadAt` が行を 1 つずつ読み (1 トークン 15〜50 ミリ秒)、マップすると並列に読める (13 ミリ秒)。
  - 30 の Gated DeltaNet 層は Qwen3.5 のもの (`Q35.linear`) で、射影をまとめ、出力ゲートは sigmoid。10 のゲートつき注意層は密: インデクサーの 2051 トークンまでは同じで、それを超えると近似 (文脈は 8192)。
  - 256 の専門家は上位 8 本の softmax を正規化し、sigmoid のゲートをかけた共有専門家を足す。
- **HTP のセッションが割り当てられるのは全部で約 16 GiB** (重み、キャッシュ、グラフのバッファー)。重みが DMA64 の拡張マッピングでも同じなので、1 セッションにはモデルの一部しか載らない:
  - 専門家を Q4_0 にすると 18.1 GB。Q3_K にすると (`ggmldec.WriteQwen4GGUF`: unsloth の Q8_0 を範囲取得し、専門家ごとに ggml の `ggml_quantize_chunk` と unsloth の importance matrix で量子化)、層 6〜39 の 13.4 GB が載る。HTP は Q3_K をファイルより大きく再配置し、14.6 GB は失敗した。
  - 最初の 6 層は丸ごと CPU で動かし、その Q4_0/Q8_0 の行列は CPU の `CPU_REPACK` バッファー型に置く。1 回の呼び出しでデバイスの切り替えは 1 回。専門家だけを CPU にすると 1 層に 2 回で、遅かった。CPU の 1 層は約 4.5 ミリ秒、HTP は 1.2 ミリ秒。
  - CPU のスレッドを 8 (既定 4 の倍) にすると、HTP のポーリングとぶつかって極端に遅くなった。
  - 2 つの仮想セッション (`GGML_HEXAGON_DEVICES=2`、HTP0 と HTP1 に層を分ける) は HTP1 の `dspqueue_write` が失敗し (0xe)、GenieX のベンチも HTP0 だけを使った。
  - 読み込み時に、最大のグラフ (キャッシュの末尾のマイクロバッチ) でスケジューラーを予約する。それまでより大きなグラフはバッファーを広げていて (HTP で約 25 秒)、マッピングに入らない大きさのキャッシュはチャット中ではなく読み込み時に失敗するようになる。
- **速度** (`TestQwen4Speed`、2048 トークンのプロンプトと 128 トークンの生成、温まった状態): プロンプト 151〜277 トークン/秒、生成 18.8〜20.0 (生成中の機械全体は 33〜38 W、うち CPU クラスター 13〜15 W)。
- **チャットでの QNN との A/B** (`bonsaiai-chat`、それぞれのデーモン):
  - 生成: 読み込み直後 13.1 tok/s、温まると 15.8〜17.4。QNN は 10.7 (下書きの検証つき)。
  - 2472 トークンのプロンプト: 18.9 秒 (131 トークン/秒) と 145 秒 (17)。機械全体 0.60 kJ と 4.1 kJ。
  - 300 トークンの回答: 機械全体 753 J と 647 J。CPU の 6 層の分だけ多い。
  - コミットの増え方は 20.9 GB と QNN の 19.3 GB なので、レシピに `memory: 32`。32 GB 未満は QNN のまま。
- **下書きの検証と MTP 層** (2026-12-16、`qwen4check.go`、`qwen4mtp.go`):
  - 最大 4 行の検証で、各 Gated DeltaNet 層の再帰と n-gram の畳み込みが読んだ行を保存する。一部だけ残すコミットでは状態を戻し、残す行の分だけやり直す。検証の行も、4 行中 2 行を残したあとの 1 ステップも、1 トークンずつ進めた結果と完全に一致した (KL 0.000)。
  - MTP 層 (llama.cpp の `graph_mtp`: 幹の最後のストリームを正規化したものと次のトークンの埋め込みを射影し、混合器にはさんだ 40 層目の注意と専門家、自前の出力混合器) は、HTP のマッピングに空きがないので CPU で動かす。1 つ目の下書きは 91% 当たり、下書き 2 つで 1 ステップ平均 1.58 個が採用される。
  - 時間: 1 ステップ 54.5 ミリ秒、下書き 1 つ 8.4、2 行の検証 87.7、4 行の検証 91.8、4 行中 2 行を残すコミットはさらに約 18。行ごとに専門家 8 本が異なるので、検証は 1 ステップの約 1.7 倍かかる (密なモデルなら 1 ステップ程度)。
  - チャット (Go のコード 200 トークン、温まった状態): 下書き 3 つで 17.1〜19.8 トークン/秒、2 つで 16.7〜17.5、プロンプト由来の下書きだけ (`ggml.mtp=0`) で 16.6〜17.5。チャットの既定は 3。
- **疎な注意のインデクサー** (2026-12-16、llama.cpp の `build_qsa_sel`、`internal/llm/qwen4` の `indexer.go`):
  - 各注意層は、行ごとのインデクサー用の生のキーを専用のキャッシュ (f16、1 位置 128) に書く。2048 位置 (キャッシュの長さを 256 に切り上げたもの) を超えると、4 セルのブロックのキーを、生のキーの平均を正規化して先頭の位置で回転したものとする。これは毎回そのキャッシュから作り直すので、検証後に戻したりプロンプトと一緒に取り込んだりする状態はない。
  - スコアは HTP の `ggml_lightning_indexer` で計算する (ヘッドの relu(q·k) の和を √128 で割り、その行から見えないブロックは -inf)。`ggml_top_k` で上位 512 ブロックを選び、`ggml_top_k_mask` でそれと行の未完のブロックを注意のマスクにする (下に因果マスクを重ねる)。
  - 密な範囲でインデクサーを強制しても、ロジットは密な注意と同じ (KL 0.000)。
  - プロンプトの冒頭にあるパスワードを、8K トークン (読み込み 213 トークン/秒、生成 12.6) でも 24K トークン (136、11.5) でも答えた。QNN は 2.5K トークンを 17 トークン/秒で読んでいた。
  - キャッシュは 32768 位置 (`context: 32768`)。8192 位置を超えるキャッシュは HTP 上で重みの場所を使うので (`Qwen4HTPBytes`)、CPU の層は 6 から 7 に増える。

### 少ない行の呼び出し: 下書きの検証が 2 ステップかかる理由と、FP16 の HMX (2026-12-23、Snapdragon X2 Plus)

GenieX の署名つきバンドル (b13041) と `GGML_HEXAGON_PROFILE` で測った (`internal/llm/ggmldec` の `TestLFM3RowCost`、`TestGemma4RowCost`: プロンプトの後に k 行の呼び出し、全行のロジット、20 回の中央値。`TestLFM3RowKL`、`TestGemma4RowKL`: `tools/ggml/calib` の 96〜470 トークンのプロンプトと、その後の 8 行の、CPU デバイスに対する KL)。

- **ggml-hexagon の行列積は 5 行でカーネルが変わる** (`HTP_MM_HMX_MIN_NROWS` 4)。4 行までは HVX (`hvx-tiled`) で、32 行の重みのタイルに活性化を 2 行ずつかける (`vec_dot_32x2`)。1 行ごとに約 4 分の 1 ステップ増える (LFM3-1.7B: 1 行 15.9 ミリ秒、2 行 21.1、4 行 27.1)。5 行からは HMX の W8A8 で、呼び出しのたびに重みのブロックをすべて int8 に再スケールする (`hmx_w8a8_rescale_weight_*`、Q8_0 は FWHT も)。トレースでは時間の大半が `HVX_W_DEQUANT` で、`HMX_COMP` はその 40 分の 1。行数によらず約 2 ステップ (LFM3 の 5〜16 行 30.5〜33.5 ミリ秒、Gemma 4 E2B の 8 行 54〜56 に対して 1 行 26.2)。出力層は一部だけ (LFM3 の 8 行で全行のロジット 32.0 ミリ秒、最後の行だけ 29.1)。
- **バンドルのままで切り替えられるもの:** `GGML_HEXAGON_MM_FWHT=0` で Gemma 4 の 8 行は 42 ミリ秒になるが、KL は 0.021 から 0.051 に悪化する (LFM3)。`GGML_HEXAGON_MM_SELECT=2` (すべての積を FP16 の HMX に) では 8 行が LFM3 で 30.2、Gemma 4 で 46.7 ミリ秒になり、ロジットもずっと近い (検証の行の KL が LFM3 で 0.021 → 0.003、Gemma 4 で 0.091 → 0.022)。ただし 2048 トークンのプロンプトが遅くなる (LFM3 0.24 → 0.44 秒、Gemma 4 0.26 → 0.33)。上流の master (2026-12-22) もカーネルと閾値は同じ。
- **呼び出しごとに、自前のグラフから:** ggml-hexagon は f32 の累積を求める積には W8A8 を使わない (`htp-kparams.cpp`: `ggml_prec_get_acc(dst) != GGML_PREC_F32`)。`ggml.Ctx.MatPrec` がグラフのすべての `MulMat` と `MulMatID` にそれを設定し、`decoder.graph` は 5〜16 行の呼び出しに設定する (`smallRowsF32`、`BONSAIAI_DEV=ggml.f16rows=N`。0 で無効)。プロンプトは W8A8 のまま。

  | | 8 行 | 16 行 | 2048 トークンのプロンプト | 検証の行の KL | top-1 |
  |---|---|---|---|---|---|
  | LFM3-1.7B、W8A8 | 32.0 ミリ秒 (1.97 ステップ) | 33.5 | 238 ミリ秒 | 0.0214 | 83/96 |
  | LFM3-1.7B、5〜16 行は FP16 | 28.6 ミリ秒 (1.76) | 31.4 | 237 ミリ秒 | 0.0175 | 89/96 |
  | Gemma 4 E2B、W8A8 | 54.1 ミリ秒 (2.03) | 58.7 | 262 ミリ秒 | 0.0914 | 91/96 |
  | Gemma 4 E2B、5〜16 行は FP16 | 44.5 ミリ秒 (1.67) | 49.0 | 266 ミリ秒 | 0.0448 | 91/96 |
  | PLaMo 3 Translate 0.8B、W8A8 | 17.2 ミリ秒 (1.88) | 18.1 | | 0.0486 | 89/96 |
  | PLaMo 3 Translate 0.8B、FP16 | 14.2 ミリ秒 (1.55) | 15.4 | | 0.0324 | 93/96 |
  | gpt-oss-20b、W8A8 | 135.7 ミリ秒 (4.32) | 184.1 | | 0.0327 | 83/96 |
  | gpt-oss-20b、FP16 | 120.0 ミリ秒 (3.80) | 162.6 | | 0.0267 | 85/96 |

- **8 行の検証:** これで 8 行が 4 行と同じコストになるので、`decoder` のグラフの密なモデルは 1 回の呼び出しで下書きを最大 7 個検証する (`decoderCheckRowsN`、`BONSAIAI_DEV=ggml.checkrows=N`)。gpt-oss は 4 のまま (`shape.CheckRows`: 行ごとに専門家が異なる)。`TestLFM3Check8` と `TestGemma4Check8`: 5 行目に誤った下書きを置いた検証で、それより前の行は 1 ステップずつ進めた結果と一致し、5 行を残したコミットの後の 1 ステップも一致する。`TestLFM3LookupReplay` と `TestGemma4LookupReplay` は、プロンプトに 1 ステップずつ答えた後、同じ 400 トークンをプロンプト由来の下書き (`chat.LookupDraft`) でもう一度作る。どの設定でも同じ仕事になる (2 回の差は 1 % 以内):

  | トークン/秒 | LFM3、コードの書き換え | Gemma 4、コードの書き換え | LFM3、要約 | Gemma 4、要約 |
  |---|---|---|---|---|
  | ステップだけ | 60.3 | 37.0 | 58.9 | 36.8 |
  | 4 行の検証、W8A8 (これまで) | 76.7 | 75.2 | 55.5 | 35.3 |
  | 8 行の検証、W8A8 | 82.3 | 117.7 | 50.4 | 31.5 |
  | 8 行の検証、5〜16 行は FP16 (今) | 88.8 | 148.0 | 53.7 | 35.3 |

  リプレイはすべての下書きを検証する。チャットの `draftPolicy` は割に合わない下書きを外すので、bonsaiai-chat (LFM3-1.7B、貪欲、2 回) では要約、Go のプログラム、日本語の答えが 3 つの設定のどれでも 59〜65 トークン/秒だった。コードの書き換えは回ごとにばらついた (64〜152 トークン/秒: 答えそのものが変わる) ので、リプレイを尺度にした。
- **変えていないもの:** W8A8 のプロンプトは、ファイル自体の量子化よりも CPU から離れる (Gemma 4 のプロンプトの KL は 0.055、FP16 なら 0.009。gpt-oss の 160 行の `TestGptOssAgainstCPU` は、この変更の前も後も KL 0.19 で落ちる)。プロンプトを FP16 にすると Gemma 4 で 4 分の 1、LFM3 で 5 分の 4 時間が増えるので、速度を取ってプロンプトは W8A8 のままにする (2026-12-23 に決定)。FrogNano と Qwen4 (`Q35`、`Qwen4`: 独自のグラフ) は別に測った (下)。
- **FrogNano と Qwen4** (`TestQ35RowCostK`、`TestQwen4RowCost`。全行のロジット、ms):

  | | 1 行 | 2 | 4 | 6 | 8 | 12 | 16 |
  |---|---|---|---|---|---|---|---|
  | FrogNano-4B、W8A8 | 28.9 | 43.4 | 60.7 | 62.0 | 60.0 (2.07 ステップ) | 63.0 | 63.7 |
  | FrogNano-4B、5〜16 行を FP16 | 29.6 | 43.3 | 60.6 | 65.6 | 64.2 | 67.6 | 69.2 |
  | Qwen4-35B-A3B、W8A8 | 45.9 | 74.0 | 93.2 (2.03) | 147.5 | 150.9 (3.29) | | |
  | Qwen4-35B-A3B、5〜16 行を FP16 | 44.5 | 84.2 | 102.5 | 210.2 | 234.3 (5.26) | | |

  - どちらも FP16 では得をしないので、どちらも FP16 を求めない (`smallRowsF32` は decoder だけ)。FrogNano は W8A8 でも FP16 でも、4 行ですでに 8 行や 16 行と同じ時間がかかる。Qwen4 は行ごとに専門家が違うので、行が増えると読む専門家も増える。しかも `MUL_MAT_ID` は FP16 のほうが W8A8 より遅い。
  - **FrogNano は 8 行を確かめる** (`q35CheckRowsN`。再帰の保存行 `pendRows` もこの大きさ)。W8A8 のまま。400 トークンのプロンプト参照の再生 (ステップだけなら 34 トークン/秒): 編集は 57.7 → 111.5 トークン/秒 (1 回あたり 3.76 → 7.53 トークン)。要約は 26.4 → 28.4 で、チャットの方針なしでは以前と同じくステップより遅い。`TestQ35Check8`、`TestQ35Check`、`TestQ35MTP`、`TestQ35Chunks`、`TestQ35Greedy` は通る。MTP の下書きは最大 3 のまま (`MaxMTPDrafts`)。
  - **Qwen4 は 4 行のまま** (`CheckRowsN`): 8 行は 3.3 ステップかかる。どちらも decoder のモデルと同じく `BONSAIAI_DEV=ggml.checkrows=N` を読む。
- **8 行を超える確認** (`ggml.checkrows` は 32 まで: `maxCheckRows`。`ggml.f16rows=32` で 32 行まで FP16)。8 / 16 / 32 行の呼び出しのステップ数: LFM3 1.69 / 1.86 / 2.04、Gemma 4 1.58 / 1.76 / 1.98、FrogNano 2.11 / 2.18 / 2.32。400 トークンのプロンプト参照の再生 (トークン/秒、8 / 16 / 32 行):

  | | 編集 | 要約 | 生成 |
  |---|---|---|---|
  | LFM3-1.7B | 89.9 / 94.8 / 94.3 (24 行: 98.2) | 55.2 / 53.7 / 50.4 | 58.4 / 57.9 / 55.9 |
  | Gemma 4 E2B | 154.3 / 244.6 / 366.9 | 35.9 / 35.3 / 33.5 | 32.2 / 31.6 / 30.5 |
  | FrogNano-4B | 116.5 / 207.6 / 382.3 | 28.7 / 29.1 / 28.7 | 27.2 / 27.0 / 26.6 (24 行) |

  `bonsaiai-chat` (LFM3、下書きの方針あり、2 回) では、写さないプロンプトは 8、16、32 行のどれでも 60〜66 トークン/秒 (要約は 8 行で 63〜65、32 行で 60〜61)。編集は回ごとに答えが違う (8 行で 84.6、79.8。32 行で 69.8、153.0)。長い確認は答えがプロンプトを写すところで得をする。それ以外では毎回すべての行を読むので 5 % ほど損をする。受け入れられた長さに下書きの長さを合わせるまでは、既定は 8 のまま。
- **ggml-hexagon の 2〜4 行の HVX カーネル** (2026-12-23。llama.cpp 56354d9 にパッチを当ててビルドし、HTP のスケルを自前の証明書でテスト署名した: `bcdedit /set testsigning on`。出荷はしていない)。プロファイル (`GGML_HEXAGON_PROFILE=3`) を見ると、2〜4 行の行列積 (`hvx_mm_2d_tiled` と、gate と up を融合した `hvx_mm_nx_2d_tiled`) は重みのタイルを 1 枚ずつ DMA し、届くのを待ってから計算していた。行列ベクトルの経路は `n_prefetch` 枚 (16) を先読みしている。パッチでは、ここでも最大 `n_prefetch` 枚を先読みする。4 KB の出力の置き場は、先読み中のタイル 1 枚に 1 つずつの区画 (`32 / 行数`) に分け、キューは積んだ順に取り出す。k 行の呼び出しのステップ数 (全行のロジット):

  | | 2 行 | 3 | 4 | 8 (FP16 HMX、変更なし) |
  |---|---|---|---|---|
  | LFM3-1.7B | 1.31 → 1.03 | 1.54 → 1.12 | 1.69 → 1.21 | 1.78 |
  | Gemma 4 E2B | | | 1.71 → 1.24 | 1.68 |
  | FrogNano-4B | 1.50 → 1.10 | | 2.10 → 1.66 | 2.24 |

  デバイスのテストはこのビルドでも通る (LFM3、Gemma 4、FrogNano、PLaMo 3: Check、Check8、AgainstCPU、StepsAgainstCPU、Chunks、MTP)。CPU との KL も変わらない。400 トークンのプロンプト参照の再生 (確認 4 / 8 行。括弧内はステップだけ): LFM3 は編集 98.8 / 90.2 (60)、要約 72.2 / 55.0 (59)、生成 70.3 / 58.0 (62)。Gemma 4 は編集 98.1 / 149.1 (37)、要約 42.1 / 38.0、生成 36.5 / 32.4 (37.6)。FrogNano は編集 73.3 / 111.3 (34)、要約 31.5 / 28.1、生成 30.9 / 27.1 (34.7)。LFM3 では、方針がなくても 4 行の確認で得をするようになった。答えがプロンプトを写すところでは 8 行以上が得。
  - **得にならなかったもの:** 5 行以上を HVX で計算すること (パッチの設定 `GGML_HEXAGON_MM_HMX_MIN_NROWS`)。時間は行数に比例して増える (LFM3 で 8 行 2.20 ステップ、16 行 4.15。4 行から 8 行で `HVX_COMP` は 2 倍、DMA は変わらない)。積和 (`vrmpy`) が上限を決めている。重みのタイル 1 枚に 4 行を当てるカーネル (`vec_dot_32x4`。タイルの展開を 4 行で 1 回に減らす) も効果がなかった。FP16 HMX のコストは、HVX で重みを FP16 に変換する部分 (`HVX_W_DEQUANT`) にある。出力層では変換が 2000 万サイクルで、DMA の 960 万、HMX の 130 万より大きい。速さはスレッドあたり毎サイクル約 13 重みで、8 行でも 16 行でも同じ。なくすには、ロード時に一度だけ HMX が読める形の重みを作る必要がある。カーネルを速くしても解決しない。
  - **出荷するには** HTP のスケルに正式な署名が必要 (GenieX のバンドルには付いている)。そのため修正は上流に入れる。ggml-org/llama.cpp の issue #35500 (2026-12-22) が同じ退行 (hexagon 2.0 のリファクタリング #32582 で先読みが消えた) を同じ直し方で報告しており、PR はその作者が出す予定。こちらは v81 の測定結果をコメントし、PR はその作者に任せた (llama.cpp の AGENTS.md: 重複した PR は出さない)。バンドルに入ったら、行のコストと下の既定を測り直す。
- **自前のカーネル:** HTP 側 (`libggml-htp-v81.so`) は 56354d9 から Hexagon SDK 6.7 (`HEXAGON_TOOLS_ROOT` …/21.0.04、Visual Studio 2026 の arm64 ツール、LLVM) でここでビルドできる。署名がないとドライバーが拒む (`0x80000406`)。テスト署名を有効にし、カタログ (`inf2cat`、`signtool`) を自前の証明書 (この機械の Root と TrustedPublisher に入れたもの) で署名すれば読み込まれる。同じコミットの自前のホスト DLL は GenieX の署名つき `.so` で動く (速度も KL も同じ)。
- **下書きに合わせて長さが変わる確認** (`chat.draftGrow`、2026-12-24): プロンプトの下書きの確認は 8 行 (`ggml.draftgrow`) で読む。下書きを全部残した確認の次は 32 行 (`ggml.checkrows`。decoder のモデルと FrogNano は 32 にした。FP16 HMX も 32 行まで)、残さなかった確認の次は 8 行に戻す。400 トークンの再生 (公式バンドル、トークン/秒。Gemma 4 と FrogNano は、ほかに HTP を使うものがない状態で測った):

  | | 8 行 | 32 行 | 8 から倍々 | 8 の次に 32 |
  |---|---|---|---|---|
  | Gemma 4 E2B: 編集 | 147.9 | 350.3 | 273.6 | 304.7 |
  | 要約 / 生成 / 日本語 | 35.0 / 32.0 / 29.2 | 33.0 / 30.2 / 27.3 | 35.6 / 31.9 / 29.0 | 35.7 / 31.8 / 29.1 |
  | FrogNano-4B: 編集 | 110.9 | 344.3 | 295.3 | 341.4 |
  | 要約 / 生成 / 日本語 | 28.1 / 26.9 / 25.0 | 27.2 / 25.8 / 23.9 | 28.5 / 26.9 / 25.1 | 29.5 / 26.7 / 25.1 |
  | LFM3-1.7B (コストのモデル*): 編集 | 92.0 | 97.2 | 103.5 | 103.1 |
  | 要約 / 生成 / 日本語 | 55.3 / 57.6 / 55.9 | 49.4 / 54.8 / 52.4 | 55.2 / 57.5 / 55.8 | 55.1 / 57.4 / 55.7 |

  \* LFM3 の回は、ほかのエージェントのテストと HTP を取り合っていた (そのステップは 17〜62 トークン/秒)。そのため LFM3 の列は、再生の呼び出し (行数と残した行数: `BONSAIAI_TEST_REPLAY_TRACE`。どの回でも同じ) に、単独で測った行のコストを当てはめて計算した値。残す行が少ない確認ごとに 5 ms を足す (単独の回に合わせた値。足す前は 10〜13 % 高く出ていた)。8 の次にすぐ 32 にすると、答えがプロンプトを写すところで 32 行の得のほとんどが残り、それ以外では損をしない。`bonsaiai-chat` (LFM3、下書きの方針あり、2 回) では、要約、生成、日本語は 61.8〜65.1 トークン/秒で以前と同じ (8 行では 62.1〜65.9)。編集は回ごとに答えが変わる (設定をまたいで 69.6〜169.5 トークン/秒) ので、順位はつけられない。方針は 32 行より 8 行の確認を多く見送る (ある編集で 176 回と 122 回) が、見送った下書きの当たりは 7 % で、損はない。`TestLFM3Check32`、`TestGemma4Check32`、`TestQ35Check32` (20 行目に間違った下書き、20 行を残す) は通る。FrogNano の再帰の保存行は、32 行で Gated DeltaNet の層ごとに約 2 MB。

- **#35500 の修正があるとき: ビルドタグ `llamacpp35500`** (2026-12-24): 修正の入った ggml-hexagon に合わせたコードは、実行時に見分けずビルド時に差し替える (ライブラリの版からは修正の有無がわからず、実行時の切り替えは後で取り除くデッドコードになる)。`tools/ggml/hexpatch` に、56354d9 に当てる修正のパッチと、それをビルドしてスケルにテスト署名するスクリプトを置いた。`BONSAIAI_GGML_LIB` をそのライブラリに向けて `go build -tags llamacpp35500` で使う。今のところタグで変わるのは `ggmlDraftGrowRows` (`internal/chat/ggml_draftgrow*.go`) だけで、確認を 8 行でなく 2 行から始める (2 行が 1.03 ステップになるため)。同じ再生の呼び出しを、修正したライブラリの行のコストで計算した値 (残す行が少ない確認ごとに 5 ms、トークン/秒):

  | | ステップ | 2 から | 4 から | 8 から |
  |---|---|---|---|---|
  | LFM3-1.7B: 編集 / 要約 / 生成 / 日本語 | 62.1 | 123.2 / 66.1 / 65.8 / 63.2 | 124.2 / 66.7 / 67.5 / 65.6 | 101.9 / 54.2 / 57.1 / 55.3 |
  | Gemma 4 E2B | 37.9 | 395.1 / 50.3 / 42.0 / 38.2 | 340.9 / 48.2 / 43.1 / 37.8 | 395.2 / 43.1 / 37.7 / 33.7 |
  | FrogNano-4B | 34.8 | 425.5 / 46.9 / 36.4 / 35.1 | 411.1 / 38.6 / 33.8 / 31.0 | 400.4 / 32.8 / 29.7 / 27.5 |

  GenieX のバンドルに修正が入ったら、それを固定し、2 行がほぼ 1 ステップになっていることを確かめ (`TestLFM3RowCost`)、タグ付きのファイルをタグなしで残して対のファイルと `tools/ggml/hexpatch` を消す (`grep -rn llamacpp35500`)。

### GenieX v0.14.0 = llama.cpp 223a76a1f (2027-01-02、Snapdragon X2 Plus、v81)

実行時のライブラリ (`tools/ggml/bundle`) を v0.13.0 から v0.14.0 に上げた。パッケージを作る道具 (`internal/llamacpp`、レシピの `qualcomm.ggml`) は b13041 のままなので、`GGMLFingerprint` もパッケージも変わらない。

- **バインディング:** 56354d9 から 223a76a のヘッダーの差は足されたものだけ (`ggml_gallocr_new_child`、`ggml_backend_sched_new_child` とその `can_reuse`、`PTQ1_0` 型、`set_compute_type`)。`struct ggml_tensor` の先頭と、`internal/ggml` が結ぶ関数のシグネチャは同じ。バンドルのファイルも同じで (`libggml-htp.inf` が増えたが要らない)、Microsoft の署名のまま、libomp を読み込む DLL もない。
- **確認:** `go test ./internal/ggml ./internal/llm/ggmldec` が通る (HTP0 の小さなテストも)。カタログの ggml のパッケージすべてに、v0.13.0 と v0.14.0 でデーモン越しに同じ要求を送った: 通るものと落ちるものは同じ。チャットの答えは同等で、翻訳は同一。書き起こしは同一。d1 の yes の確率 0.9775 / 0.9772 (2B)、0.9011 / 0.9003 (Omni)。深度は PSNR 48〜57 dB、SAM のマスクは 40〜46 dB。FLUX.2 は 25.2 dB、Ming は 28.8 dB (見た目は同じ絵)。MOSS の波形の相関は 0.9934。TTS の音声は 52 / 60 フレームと長さが違うが、Whisper の書き起こしはどちらも同じ。Anima の Turbo と Aesthetic (DiT は HTP0) と FLUX.3 klein (QNN) は、バイト単位で同じ絵。Anima の 1 ステップは 2.9 → 2.1 秒 (Turbo)、3.8 → 3.4 秒 (Aesthetic)。PLaMo 3 Translate 0.8B はどちらの版でも状態が壊れた (位置 25 でロジットが数でなくなる): 前からのグラフの不具合で、この変更で直した (上の節、`plamoAttnScale`)。
- **デコード** (tok/s、要求 1 つずつ、チャットと同じく下書きあり):

  | モデル | v0.13.0 | v0.14.0 |
  |---|---|---|
  | LFM3-1.7B | 57.3 | 69.3 |
  | LFM3-VL-2B | 60.7 | 77.8 |
  | LFM3-Audio-2B | 71.8 | 84.1 |
  | LFM3-Omni-2B | 55.4 | 66.0 |
  | FrogNano-4B | 34.7 | 41.0 |
  | Gemma 4 E2B | 33.0 | 41.6 |
  | Gemma 4 E4B | 28.6 | 37.8 |
  | PLaMo 3 Translate 2B | 35.3 | 42.4 |
  | PLaMo 3 Translate 8B | 12.4 | 16.1 |
  | gpt-oss-20b | 27.3 | 31.6 |
  | Qwen4-35B-A3B | 16.8 | 18.0 |

  ほかはほぼ同じ: Whisper は実時間の 10.9 → 11.4 倍、Cohere Transcribe は 13.1 → 14.1 倍と 25.2 → 29.2 倍、MOSS は 1 ステップ 1.7 → 1.6 秒、FLUX.2 は 1 ステップ 3.3 → 3.6 秒。
- **少ない行の呼び出し** (`TestLFM3RowCost` など。1 行は ms、2 行と 4 行はその倍数): LFM3 16.1 / 1.33 / 1.72 → 13.0 / 1.37 / 1.95、Gemma 4 E4B 31.6 / 1.44 / 1.94 → 26.0 / 1.47 / 2.31、Qwen4 55 / 1.42 / 1.89 → 48 / 1.63 / 2.07。1 ステップは速くなったが、2〜4 行の呼び出しにかかる時間は前とほぼ同じなので、v0.14.0 には #35500 の修正は入っていない: `llamacpp35500` タグと下書きの既定値はそのまま。
