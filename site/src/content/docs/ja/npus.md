---
title: NPU ごとの注意
description: NPU ごとの計算の型、Bonsai AI Engine が使う重みの形式、まだうまくいかないこと。
---

NPU はそれぞれ違います。何で計算するか、どの圧縮した重みを全速で読めるか、どこが弱いか。Bonsai AI Engine はモデルを NPU ごとに一番速く読める形に変換します。

| | Apple Neural Engine | AMD XDNA | Intel NPU | Qualcomm Hexagon |
|---|---|---|---|---|
| 計算の型 | fp16 | int8、int16、bf16。XDNA2 は BFP16 も | fp16 (量子化モデルは int8) | fp16。16 ビットの活性化に int8 の重み |
| Bonsai AI Engine が使う重み | 4・6・8 ビットの表、int8 | 4・6・8 ビット、MXFP4、BFP16 | int4、int8 | int8、fp16 |
| Bonsai AI Engine が渡すもの | Go で書いた Core AI のプログラム | AMD の IRON で作ったカーネル。Qwen4-35B-A3B (48 GB から) と FrogNano-4B は AMD FastFlowLM のオーバーレイ | Go で書いた OpenVINO IR | Go で下ろした QNN のグラフ。言語モデルの多くは ggml-hexagon (llama.cpp のカーネル) に移行中 |
| コンパイル | Mac の上で、初回の読み込み時 | 前もって、変換する機械で | ドライバーが、初回の読み込み時 | ドライバーが初回の読み込み時。チャットのモデルは前もって |

## Apple (M1 以降)

**重み。** 出力 16 行ごとに 16・64・256 個の値の表 (パレット): `lut4`、`lut6`、`lut8`。速さはバイト数に比例します。1 行に 1 つのスケールの `int8` も動きます。ブロックごとのスケールの int4 (llama.cpp の Q4_0) は CPU に回るので使えません。

| モデル | 形式 |
|---|---|
| LFM3-1.7B、Gemma 4 E2B | lut6 |
| LFM3-VL/Audio/Omni、PLaMo 3 Translate 0.8B と 2B、埋め込み、Cohere Transcribe 2.0、Whisper | lut8 (4 ビットでは答えや埋め込みが崩れる) |
| PLaMo 3 Translate 8B | lut4 |
| FLUX.2 / FLUX.3 klein | 文の符号器と DiT は lut8、VAE は fp16 |
| MoE の専門家: gpt-oss-20b (MXFP4)、Qwen4-35B-A3B (16 GB で 2 ビット、24 と 32 GB で 3、48 GB から MXFP4) | CPU で。ほかは Neural Engine |

**ヒント**
- Neural Engine のメモリはドライバーのもので、アクティビティモニタのプロセスには出ません。コマンドが読み込みのあとに表示します。
- 小さな計算は結局 CPU に回ります。1 回 200 MFLOP くらいより小さいと、Neural Engine の 1 回ごとの固定費の方が大きくなります。
- それより大きければ、CPU の 2〜3 倍速く、エネルギーは 4 分の 1 です (M3)。

**まだうまくいかないこと**
- **初回は Mac の上でコンパイルするので長い。** FLUX.2 klein は初回に約 40 分、FLUX.3 klein は約 50 分。M1 はもっとかかります。前もってコンパイルしたプログラム (prebuilt) を配る仕組みはありますが、今は止めています。Apple のオフラインのコンパイラーが一部のチップ (M1 Pro/Max/Ultra、M2 Pro/Ultra、M3 Pro/Max/Ultra) で落ち、M6 でも通らず、prebuilt のプログラムが端末で遅くなったり仕上がらなかったりするためです。Apple の側で直れば、初回の待ちはダウンロードの時間だけになる予定です。
- macOS は機械全体でプログラムを 1 本ずつコンパイルし、仕上げのサービスは 1 本ごとに 10 秒以上待ちます。小さなプログラムが多いと積み上がります。
- ディスクの空きが約 25 GB を切ると、macOS がコンパイル済みのプログラムを消し、次の起動でまたコンパイルします。
- チャット・画像・音声は macOS 27 (Core AI) が必要です。iOS 向けのビルドはありません。
- M1 では、編集の 1024 × 1024 の参照画像を 512 × 512 で読みます (M1 のコンパイラーがそのプログラムを誤るため)。

Apple に報告した問題と回避策: [docs/known-issues.md](https://github.com/shibukawa/bonsaiai/blob/main/docs/known-issues.md)

## AMD Ryzen AI (XDNA)

**重み。** チャットのモデルは既定で `q4`: MLP と出力の行列が 4 ビット、attention が 8 ビット。gpt-oss-20b は MXFP4 の専門家をそのまま使い、Qwen4-35B-A3B の専門家は 16 GB で 2 ビット、24 GB で 3、48 GB から 4 ビットです。Anima の DiT は 8 ビット、FLUX.3 klein の DiT は BFP16。

**ヒント**
- バッファーは固定され、スワップできません。チャットのコマンドとサーバーは、リクエストが `--idle` (5 分) 来ないと NPU のメモリを返し、次のリクエストで 1〜2 秒かけて読み直します。
- MoE のモデルは専門家の一部だけを NPU に置き (`--expert-places`)、選ばれたほかの専門家はディスクから読みます。gpt-oss-20b は 12.2 GiB のところ 6.9 GiB で動き、Qwen4-35B-A3B は 16 GB では各層 256 のうち 48 を置きます。
- 48 GB からの Qwen4-35B-A3B と FrogNano-4B は AMD FastFlowLM のオーバーレイで動きます (Powered by [FastFlowLM](https://github.com/ROCm/FastFlowLM))。ステップの間でアレイを組み替えないので、Qwen4-35B-A3B は毎秒 6.4 → 12.7 トークン、1442 トークンのプロンプトは 17.9 → 6.6 秒。FrogNano-4B は毎秒 21.5〜31.8 トークン (下書きつきのコードの編集で 62)、1560 トークンのプロンプトが 1.4 秒 (Ryzen AI 9 365)。
- この NPU は演算の切り替えが重いので、ごく小さなモデルは CPU の方が速く、顔検出、小さな物体検出、OCR、音高、音符は CPU で動かします。ONNX Runtime があれば (`BONSAIAI_ONNXRUNTIME`) さらに速くなります。

**まだうまくいかないこと**
- モデルは Hugging Face の Bonsai AI Engine のリポジトリから変換済みで来ます。変換済みが公開されていないモデルはその機械で変換し、AMD の IRON (Python、mlir-aie) が一度要ります。結果はネットワーク内のキャッシュ (`BONSAIAI_MODEL_SOURCE`) で分け合ってください。
- 確認したのは Strix Point (XDNA2) だけです。Windows は実装済みですが未確認です。

:::caution[XDNA1 (Phoenix、Hawk Point) は未検証です。試して報告をお願いします]
XDNA1 は NPU で動くプログラムの形が違います (full ELF がなく、4 列で演算ごとの xclbin)。XDNA1 向けに前もって作って配っているのは LFM3-1.7B だけで、XDNA1 の機械ではコマンドが機種を見てこちらを取ってきます。同じ形のものは XDNA2 で正しく答えますが、XDNA1 の実機では一度も動かしていません。ほかのモデルは、8 列を前提にした部分が残っていて、XDNA1 向けにはまだ作れません。試し方と報告の仕方は[インストール](/bonsaiai/ja/install/#amd-ryzen-ai-linux)にあります。
:::
- Linux 本体のドライバーには NPU の電力のセンサーがなく、電力はパッケージ全体で測ります。

## Intel Core Ultra

**重み。** `int4` (対称、1 行に 1 つか 128 入力ごとのスケール) と `int8`。埋め込みのモデルは int8 のまま (4 ビットでは文の埋め込みが崩れる)。

**ヒント**
- 読み込みのときにドライバーが IR をコンパイルし、結果はキャッシュに残るので、2 回目からは速く起動します。

**まだうまくいかないこと**
- 実機で動かしたのは Core Ultra 5 135U (Meteor Lake) の Windows 11 1 台だけで、`bonsaiai-dev report`、チャット (LFM3-1.7B)、エージェント、翻訳 (PLaMo 3 Translate 0.8B) です。Linux の実機、ほかの世代 (Lunar Lake、Arrow Lake、Panther Lake など)、ほかのモデル (画像生成を含む) は、模擬のドライバーと OpenVINO の CPU で確かめただけです。報告を歓迎します ([インストール](/bonsaiai/ja/install/#intel-core-ultra-linuxwindows))。

## Qualcomm Snapdragon X (Windows on Arm)

Hexagon NPU のしくみと、2 つの道 (QNN と ggml-hexagon) を使い分ける理由: [Snapdragon と Hexagon](/bonsaiai/ja/architecture/qualcomm/)。

**重み。** HTP が受け付けるのは、1 行に 1 つのスケールの int8 と int4 の重み (ブロックごとのスケールは不可)。チャット、翻訳、音声合成の文のモデル、画像生成の文の符号器と DiT は、16 ビットの活性化に int8 の重みで、活性化の範囲は変換のときに較正します。Cohere Transcribe は重みだけ int8。画像認識、音声の符号器、VAE、音楽、音高、音符、効果音は fp16 です。int4 は小さなモデルには粗すぎます。

**ヒント**
- チャットのモデルは HTP ごとに前もってコンパイルしたパッケージ (`qnn-v81`、`qnn-v73`) で来ます。取得元にあれば、その機械ではコンパイルしません。ほかのモデルは初回の読み込みでコンパイルし、結果を残します。
- チャットが速い: Snapdragon X2 Plus で LFM3-1.7B は毎秒約 46 トークン、Gemma 4 E2B は 31、PLaMo 3 Translate 0.8B は 57〜66 で、M1 より速く答えます。FrogNano-4B はコードで 22〜26。
- HTP はグラフどうしで重みを分け合えません: 画像の大きさの組、編集の組、効果音の 60 秒の窓がそれぞれ別のプログラムになり、書き出しは Mac より大きくなります。

**まだうまくいかないこと**
- Windows on Arm だけ (Linux には Qualcomm のランタイム一式が要ります)。Windows には `bonsaiaid` のサービスがまだなく、`bonsaiaid serve` を手で動かします。
- 確かめたのは Snapdragon X2 Plus (V81) だけです。

:::caution[最初の Snapdragon X (V73) は未検証です。試して報告をお願いします]
最初の世代の Snapdragon X (X Elite、X Plus、Hexagon V73) 向けにも、前もってコンパイルしたパッケージを作って配っていますが、V73 の実機では一度も動かしていません。その機械のドライバーが読めるかもわかっていません (読めなければ、その機械でコンパイルするので時間がかかります)。試し方と報告の仕方は[インストール](/bonsaiai/ja/install/#snapdragon-x-windows-on-arm)にあります。
:::
- 画像生成は初回のコンパイルが長く (FLUX.2 klein は約 45 分、編集はさらに約 2 時間半。Ming-Image は約 1 時間、編集は約 11 時間)、AMD より遅い (1024 × 1024 の FLUX.2 klein で 45 秒、AMD は 29 秒)。
- Gemma 4 の画像と音声は HTP では動きません。32K トークンを超える会話はまだです。

## どこでも

- **WSL2 からは NPU が見えません。** Windows そのものか、Linux を直接使ってください。
- **モデルの初回はダウンロード。** この NPU 向けの変換済みのものを Hugging Face の Bonsai AI Engine のリポジトリから落とします (AMD の FLUX.2 klein で 12.5 GB)。ネットワーク内のキャッシュがあれば、全部の機械で 1 回で済みます。
- **Go のライブラリの API はまだ固まっていません** ([ライブラリ](/bonsaiai/ja/library/))。
