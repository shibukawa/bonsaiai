---
title: Snapdragon と Hexagon NPU
description: Snapdragon X の Hexagon NPU のつくり、ほかの NPU と違うところ、Bonsai AI Engine が使う 2 つの道 (QNN と ggml-hexagon)。
sidebar:
  label: Snapdragon と Hexagon
  order: 3
---

Snapdragon X の NPU は Hexagon です。Bonsai AI Engine はそこへ 2 つの道でモデルを流します。Qualcomm の QNN (ドライバーが入れるグラフの実行機) と、llama.cpp の ggml-hexagon (Hexagon の上で直接動くカーネル) です。このページは、Hexagon がどんな計算機か、それが速さと精度にどう効くか、2 つの道がどう違うかを説明します。

使うときの注意だけなら [NPU ごとの注意](/bonsaiai/ja/npus/#qualcomm-snapdragon-x-windows-on-arm) で足ります。

## Hexagon は CPU の横のもう 1 つのプロセッサー

Snapdragon X の SoC には、Oryon の CPU、Adreno の GPU、Hexagon の NPU が同じメモリにつながっています。Hexagon は GPU のような「CPU から命令を流し込む装置」ではなく、自分の OS (QuRT) で動く独立したプロセッサーです。

| 部品 | 何をするか |
|---|---|
| スカラーのコア | VLIW の命令を複数のハードウェアスレッドで回す。ループや番地の計算、カーネルの段取り |
| HVX | 1024 ビットのベクトル演算。要素ごとの演算、softmax、量子化の展開など |
| HMX | 行列演算の専用器。行列積と畳み込みの大部分はここ |
| VTCM | NPU の中の速い作業メモリ (X2 Plus の V81 で 8 MB)。HMX と HVX はここに置いたタイルを読む。DRAM から DMA で運ぶ |
| DRAM | CPU と共有。重みと KV キャッシュはここにあり、毎回 VTCM へ運ばれる |

QNN の中では Hexagon の計算部分を **HTP** (Hexagon Tensor Processor) と呼び、世代を V73 (最初の Snapdragon X: X Elite、X Plus)、V81 (Snapdragon X2) のように呼びます。世代ごとに命令と VTCM が違うので、コンパイル済みのプログラムは世代ごとに要ります。

### CPU からの呼び方: FastRPC と署名

Windows のプロセスは Hexagon のコードを直接呼べません。**FastRPC** (ドライバーの `libcdsprpc.dll`) が、Hexagon の上に呼び出し元ごとの **プロセス領域 (PD)** を作り、そこへ DSP 側のライブラリを読み込んで、関数呼び出しを NPU に送ります。

- **Windows は Microsoft の署名つきの DSP コードしか読み込まない。** Code Integrity が FastRPC を通して確かめます。自前の DSP カーネルを配るには Hardware Dev Center の attestation 署名 (EV 証明書) が要ります。Linux にはこの制限がありません。
- **PD の大きさには上限がある。** X2 Plus では 1 つの PD に約 2.8 GB で、埋まると次の PD が作られます。共有メモリはそれを使うグラフの PD に写され、1 トークンの処理が PD をまたぐと 1 回に約 3 ms かかります。大きなモデルでは、何をどの PD に入れるかが速さに効きます。
- **呼び出しごとに固定費がある。** 終わりの通知を待つと 1 回に約 1.5 ms 遅れます (小さな注意のプログラムで 2.26 ms)。Bonsai AI Engine は終わりを CPU のコア 1 つで最長 4 ms ポーリングして、これを 0.35 ms にします。

## Hexagon で速いもの、遅いもの

Bonsai AI Engine が Snapdragon X2 Plus で測って分かったことです。ほかの NPU と違うところが多くあります。

### 1 トークンは重みを読む速さで決まる

生成の 1 トークンは、重みを全部 DRAM から VTCM へ運ぶ時間がほぼすべてです。fp16 の重みで 87〜95 GB/s。だから重みのバイトを減らすほど速くなります。ただし減らし方に向き不向きがあります。

| 重みと活性化 | 速さ (fp16 を 1 とする) | なぜ |
|---|---|---|
| fp16 の重み、fp16 の活性化 | 1 | 読みの速さで決まる |
| int8 の重み、fp16 の活性化 | 1 以下 | 読む量は半分だが、fp16 への展開が律速。既定のコンパイルでは fp16 より遅い |
| **int8 の重み、16 ビット整数の活性化 (A16W8)** | **約 2** | 展開せずに整数のまま HMX へ。半分のバイトを読みの速さで |

QNN の道では、チャットのモデルの多くを A16W8 で動かします。活性化を整数にするので、変換のときに各線形層の入出力の範囲を CPU で較正します。範囲の大きい活性化 (Qwen3-0.6B の 6388 など) は整数にすると崩れるので、そのモデルは fp16 のままです。

### 重みの量子化は行ごとのスケールだけ (QNN の道)

QNN の HTP が受け付ける量子化の重みは、1 行 (出力 1 つ) に 1 つのスケールの int8 と int4 だけです。llama.cpp の Q4_0 のような 32 個ごとのスケール、ブロックごとの形式は、HTP の演算の文書に載っていても、ドライバーが `NOT_SUPPORTED` を返します。行ごとの int4 は小さなモデルには粗すぎ (LFM3-1.7B で KL 1.99)、実際に使うのは int8 です。

ggml-hexagon はここが違います。自前の HVX/HMX のカーネルが Q4_0 や Q8_0 のブロック (32 個ごとのスケール) を直接読むので、モデルごとに 4 ビットと 8 ビットを層単位で混ぜられます (FrogNano-4B は Q4_0、LFM3-1.7B は Q8_0 で MLP の up と gate だけ Q4_0、Gemma 4 E2B は Q8_0)。

### 形と回数が効く

- **グラフはコンパイルするもので、形は固定。** 1 回に読む行数 (1、4、8、128 など) ごとに別のプログラムになります。
- **グラフどうしで重みを分け合えない。** プロンプトを読むプログラムと 1 トークンずつのプログラムが、同じ重みをそれぞれ持ちます。画像の大きさの組ごとのプログラムも同じです。
- **VTCM に収まらないとコンパイルできない。** PLaMo 3 Translate 8B の 4096 × 4096 の線形層は、整数の経路で 1 回 16 行にすると 9 MiB 要り、8 MB の VTCM に入りません。
- **行の向こうにわたる集約が高い。** `ReduceMax` や `LogSoftmax` を長いキーの列にかけると 20 ms を超えます。注意は 1 つの `Softmax` で済む形に組み直します。
- **要素ごとの演算は 1 回のパスごとに払う。** 行の多い演算は (1, R, C) より (1, a, b, C) の 4 次元にすると、前の線形層に融合されて数倍から 10 倍速くなります。

### 数値の落とし穴

- HTP の `exp` は e^7 を超えると 5 % ずれ、入力がおよそ -1e4 以下だと 0 でなく NaN か Inf を返します。マスクした注意のスコアがそこに入るので、Bonsai AI Engine は exp(max(x, -64)) に下ろします。SiLU も x · Sigmoid(x) にします。
- fp16 の正規数より小さい値 (6e-6 ほど) で RMSNorm がずれます。QNN の `RmsNorm` を使います。
- gpt-oss-20b の残差は 41540 に達し、1/x が fp16 の範囲を下回って NaN になります。
- ggml-hexagon の 4 行までの行列積 (HVX、生成の 1 歩) は活性を Q8_0 にし、そのスケールを fp16 で持ちます。ブロックの最大がおよそ 8e-3 未満だとスケールが fp16 の正規数を下回って 0 になり、活性が消えます。LFM3-1.7B ではこれで 1 歩ずつの KL が 0.002 から 0.25 に悪化しました。DSP のカーネルは署名つきで直せないので、グラフの側でその入力に 64 を掛け、後のノルムの ε を合わせます (計算としては同じ)。
- ggml-hexagon のプロンプトの行列積 (HMX) は既定で重みも活性も 8 ビット (W8A8) です。gpt-oss-20b ではまとめて読むと KL が 0.027 から 0.184 になります。FP16 の HMX にすると近くなりますが、プリフィルが遅くなり、設定はプロセス全体にかかります。

### 混合専門家 (MoE) は苦手

トークンごとに選ぶ専門家の重みを、QNN の標準の HTP はグラフに持った重みの速さで読めません (実行時に渡すと 2.5〜6 倍遅い)。公開されている速い Hexagon の MoE は、どれも自前の DSP コードで専門家のタイルを VTCM へ運んでいます。QNN の道では、Bonsai AI Engine は専門家を CPU で MXFP4 のまま動かし、注意やルーターなどほかの部品を HTP で動かします。

ggml-hexagon にはその DSP コードがあります (`mul_mat_id`)。gpt-oss-20b は MXFP4 の専門家ごと 12.1 GB がすべて NPU に載り、毎秒 28.7 トークンで答えます。

## 2 つの道: QNN と ggml-hexagon

```
QNN の道                                    ggml-hexagon の道
──────────                                  ─────────────────
Bonsai AI Engine (Go)                       Bonsai AI Engine (Go)
 └ Core ML の MIL から QNN の                 └ ggml のグラフを Go で組む
   グラフに下ろす (qnnlower)                     └ ggml + ggml-hexagon のホスト DLL (purego)
    └ QnnHtp.dll (purego、バイナリに内蔵)            └ libcdsprpc.dll (FastRPC、ドライバー)
       └ HtpUsrDrv.dll (HNRD、ドライバー)               └ DSP のライブラリ libggml-htp-v73〜v85.so
          └ libcdsprpc.dll (FastRPC)                      (GenieX の Microsoft 署名つきのもの)
             └ ドライバーの中の署名つきの DSP コード
```

### QNN: ドライバーの入れるグラフの実行機

NPU のドライバーと一緒に **Hexagon NPU Runtime Driver (HNRD)** が入ります。Bonsai AI Engine は QNN の C API の窓口 `QnnHtp.dll` をバイナリに埋め込み、それが HNRD に仕事を渡します。利用者が入れるものはドライバーだけです。

- プログラムは QNN の演算 (`FullyConnected`、`Softmax`、`RmsNorm` など) のグラフです。Bonsai AI Engine は Core ML の MIL (Apple と同じプログラム) を QNN のグラフに下ろします。
- HNRD は自前の演算 (op package) を断るので、カーネルは書けません。Qualcomm が用意した演算の組み合わせだけで、上の「速いもの、遅いもの」に合わせてグラフの形を工夫します。
- コンパイル済みのグラフは **context binary** です。Bonsai AI Engine は x86-64 の QAIRT (2.41) を Prism のエミュレーションで動かし、V73 と V81 向けに前もってコンパイルしたパッケージ (`qnn-v73`、`qnn-v81`) を配ります。
- ドライバーが読める context binary の版には上限があります (HNRD 2.41 は blob 3.3.3 まで)。読めないときは、その機械で変換してコンパイルします (LFM3-1.7B で約 1 分、画像のモデルでは数十分〜数時間)。

### ggml-hexagon: Hexagon の上で直接動くカーネル

llama.cpp には Hexagon のバックエンド (ggml-hexagon) があり、HVX と HMX を直接使う手書きのカーネルを持ちます。Qualcomm 自身の GenieX は、その DSP 側を Microsoft の署名つきで配っています。Bonsai AI Engine はその署名つきのファイルを変えずに使い、グラフは自分で Go で組みます。

- **署名の問題を避ける。** DSP のファイルは GenieX のものをそのまま使い、ホストの DLL は GenieX が固定した llama.cpp のコミットから作ります。両者の間のメッセージの形は llama.cpp の内部のものなので、コミットを合わせて固定します。
- **1 つの GGUF で全世代。** DSP のライブラリが世代ごと (V73〜V85) にあり、実行時に選ばれます。モデルは Q4_0 の GGUF 1 つで、世代ごとのコンパイルは要りません (FrogNano-4B で 2.62 GB。QNN のパッケージは世代ごとに 5〜11 GB)。
- **グラフは Bonsai AI Engine のもの。** llama.cpp の高水準の API でなく、ggml の演算でモデルのグラフを組むので、プロンプトの保存、下書きの確かめ、Gated DeltaNet の状態の巻き戻しを Bonsai AI Engine のチャットのループのまま使えます。
- **ブロックごとの量子化とプリフィルが速い。** Q4_0 を直接読み、プロンプトの行を大きな塊で HMX に流せます。

### 比べると (Snapdragon X2 Plus)

FrogNano-4B で詳しく:

| | QNN (`qnn-v81`、int8 の A16W8、MTP の下書きつき) | ggml-hexagon (Q4_0、下書きなし) |
|---|---|---|
| 生成 | 24.9〜25.6 トークン/秒 | **33.8〜33.9 トークン/秒** |
| 2460 トークンのプロンプト | 7.3 秒 | **1.3 秒** |
| NPU のレールのエネルギー (1 トークン、生成) | 58〜60 mJ | 109〜110 mJ |
| 機械全体のエネルギー (1 トークン、生成) | 712〜716 mJ | 777〜786 mJ |
| プロンプトのエネルギー (機械全体、1 トークン) | 48〜49 mJ | **8.5 mJ** |
| メモリ (システムのコミット) | 9.2〜15.3 GB | **5.7 GB** |
| パッケージ | 世代ごと (5.1〜10.7 GB) | 1 つ (2.62 GB) |
| agentbench (Go 22 問) | 20 問、38.4 分 | 19 問、30.4 分 |

生成は ggml-hexagon が 3 割速く、プロンプトは 5 倍以上速く、メモリは半分以下です。1 トークンを出すエネルギーは QNN の方が少し少ない (int8 の整数の経路が効く) ですが、プロンプトのエネルギーは ggml-hexagon が 6 分の 1 です。QNN の側で残っている差は、主にプロンプト (演算を組み合わせるだけでは HMX を使い切れない) と、2 つのプログラムが重みを 2 重に持つことです。

ほかの言語モデル (bonsaiai-chat、実行系を交互に 2 巡):

| モデル | 生成 ggml-hexagon / QNN | プロンプト ggml-hexagon / QNN | メモリ ggml-hexagon / QNN |
|---|---|---|---|
| LFM3-1.7B | 57.6〜59.3 / 36.1〜36.2 トークン/秒 | 2375 トークンを 0.8 / 3.1 秒 | 3.3 / 7.9 GB |
| Gemma 4 E2B | 35.3〜35.8 / 33.3〜33.4 | 2630 トークンを 1.1〜1.2 / 2.6 秒 | 4.6 / 8.5 GB |
| PLaMo 3 Translate 0.8B | 105〜109 / 88〜89 | 約 1660 トークンを 0.3 / 2.6 秒 | 2.0 / 3.2 GB |
| PLaMo 3 Translate 2B | 33.4〜33.8 / 27.3〜28.3 | 0.8 / 4.9 秒 | 4.8 / 8.4 GB |
| PLaMo 3 Translate 8B | 12.4〜12.6 / 5.7〜5.9 | 1.2 / 39 秒 | 10.5 / 11.3 GB |

8 ビット (Q8_0) にしたモデルは、QNN の int8 より読むバイトが少し多く、1 トークンのエネルギーは QNN の方が少ないことがあります (Gemma 4 E2B、PLaMo 3 Translate 2B)。

## 今どちらで動くか

- モデルごとにレシピが選び、QNN と速さ・品質を比べてから移します。今 ggml-hexagon を選ぶのは、FrogNano-4B、LFM3-1.7B、Gemma 4 E2B、PLaMo 3 Translate (0.8B、2B、8B)、d1-2B のテキストのモデル、gpt-oss-20b、Whisper large-v3-turbo、SigLIP 2、PLaMo-Embedding-1B です。
- 画像の生成と編集、音声、画像認識の小さなモデル、Qwen4-35B-A3B は QNN (一部は CPU) のままです。画像や音声の符号器は、足りない演算を補ってから移します。
- ggml-hexagon が使えないときは QNN に戻ります。ggml-hexagon のネイティブのファイル (ホストの DLL と DSP のライブラリ) をリリースのバイナリに同梱する作業はまだ途中なので、それまではリリースでも上のモデルは QNN で動きます。

## まだ確かめていないこと

- 確かめたのは Snapdragon X2 Plus (V81) だけです。最初の Snapdragon X (V73) 向けのパッケージも配っていますが、実機では動かしていません。
- Linux では動かしていません。HNRD は Windows だけで、QNN の道には QAIRT のランタイム一式が要ります。ggml-hexagon の道は Linux では署名が要らないので、同じファイルがそのまま使える見込みです。

開発者向けの詳しい記録 (通る演算と通らない演算の一覧、演算ごとの時間、較正、電力の測り方) は、リポジトリの [docs/design/qualcomm.ja.md](https://github.com/shibukawa/bonsaiai/blob/main/docs/design/qualcomm.ja.md) と [docs/design/qualcomm-hexagon.ja.md](https://github.com/shibukawa/bonsaiai/blob/main/docs/design/qualcomm-hexagon.ja.md) にあります。
