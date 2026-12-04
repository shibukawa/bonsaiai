---
title: NPU ごとの注意
description: NPU ごとの計算の型、Bonsai AI Engine が使う重みの形式、まだうまくいかないこと。
---

NPU はそれぞれ違います。何で計算するか、どの圧縮した重みを全速で読めるか、どこが弱いか。Bonsai AI Engine はモデルを NPU ごとに一番速く読める形に変換します。

| | Apple Neural Engine | AMD XDNA | Intel NPU | Qualcomm Hexagon |
|---|---|---|---|---|
| 計算の型 | fp16 | int8、int16、bf16。XDNA2 は BFP16 も | fp16 (量子化モデルは int8) | fp16 |
| Bonsai AI Engine が使う重み | 4・6・8 ビットの表、int8 | 4・6・8 ビット、MXFP4、BFP16 | int4、int8 | fp16、int8、int4 |
| Bonsai AI Engine が渡すもの | Go で書いた Core AI のプログラム | AMD の IRON で作ったカーネル | Go で書いた OpenVINO IR | QNN のグラフ |
| コンパイル | Mac の上で、初回の読み込み時 | 前もって、変換する機械で | ドライバーが、初回の読み込み時 | ドライバーが、初回の読み込み時 |

## Apple (M1 以降)

**重み。** 出力 16 行ごとに 16・64・256 個の値の表 (パレット): `lut4`、`lut6`、`lut8`。速さはバイト数に比例します。1 行に 1 つのスケールの `int8` も動きます。ブロックごとのスケールの int4 (llama.cpp の Q4_0) は CPU に回るので使えません。

| モデル | 形式 |
|---|---|
| LFM3-1.7B、Gemma 4、Qwen3.5-2B | lut6 |
| LFM3-VL/Audio/Omni、PLaMo 3 Translate 0.8B と 2B、Qwen3、埋め込み | lut8 (4 ビットでは答えや埋め込みが崩れる) |
| PLaMo 3 Translate 8B | lut4 |
| FLUX.2 / FLUX.3 klein | 文の符号器と DiT は lut8、VAE は fp16 |
| MoE の専門家 (gpt-oss-20b、Qwen3.6-35B-A3B) | MXFP4 で CPU。ほかは Neural Engine |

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

**重み。** チャットのモデルは既定で `q4`: MLP と出力の行列が 4 ビット、attention が 8 ビット。Qwen3.5 0.8B と 2B は `q6` (4 ビットでは長い英文が崩れる)。gpt-oss-20b は MXFP4 の専門家をそのまま使います。Anima の DiT は 8 ビット、FLUX.3 klein の DiT は BFP16。

**ヒント**
- バッファーは固定され、スワップできません。チャットのコマンドとサーバーは、リクエストが `--idle` (5 分) 来ないと NPU のメモリを返し、次のリクエストで 1〜2 秒かけて読み直します。
- MoE のモデルは専門家の一部だけを NPU に置き (`--expert-places`)、選ばれたほかの専門家はディスクから読みます。gpt-oss-20b は 12.2 GiB のところ 6.9 GiB で動きます。
- この NPU は演算の切り替えが重いので、ごく小さなモデルは CPU の方が速く、顔検出、小さな物体検出、OCR、音高、音符は CPU で動かします。ONNX Runtime があれば (`BONSAIAI_ONNXRUNTIME`) さらに速くなります。

**まだうまくいかないこと**
- モデルは Hugging Face の Bonsai AI Engine のリポジトリから変換済みで来ます。変換済みが公開されていないモデルはその機械で変換し、AMD の IRON (Python、mlir-aie) が一度要ります。結果はネットワーク内のキャッシュ (`BONSAIAI_MODEL_SOURCE`) で分け合ってください。
- 確認したのは Strix Point (XDNA2) だけです。Phoenix と Hawk Point (XDNA1)、Windows は実装済みですが未確認です。
- AMD では文脈が 4096 のチャットのモデルがあります (Qwen3、Qwen3.6-35B-A3B)。
- Linux 本体のドライバーには NPU の電力のセンサーがなく、電力はパッケージ全体で測ります。

## Intel Core Ultra

**重み。** `int4` (対称、1 行に 1 つか 128 入力ごとのスケール) と `int8`。埋め込みのモデルは int8 のまま (4 ビットでは文の埋め込みが崩れる)。

**ヒント**
- 読み込みのときにドライバーが IR をコンパイルし、結果はキャッシュに残るので、2 回目からは速く起動します。

**まだうまくいかないこと**
- 確認は主に、模擬のドライバーと OpenVINO の CPU でしたものです。実機で動いたのは一部のモデルで、画像生成は未確認です。報告を歓迎します ([インストール](/bonsaiai/ja/install/#intel-core-ultra-linuxwindows))。

## Qualcomm Snapdragon X (Windows on Arm)

**重み。** fp16 のプログラム。1 行に 1 つのスケールの int8 と int4。int4 は小さなモデル (Qwen3-0.6B) には粗すぎます。

**ヒント**
- コンパイルした context を保存するので、起動は 1 分から 12 秒になります。

**まだうまくいかないこと**
- 対応を進めています。今動くのはチャット、Windows on Arm だけ (Linux には Qualcomm のランタイム一式が要ります)。

## どこでも

- **WSL2 からは NPU が見えません。** Windows そのものか、Linux を直接使ってください。
- **モデルの初回はダウンロード。** この NPU 向けの変換済みのものを Hugging Face の Bonsai AI Engine のリポジトリから落とします (AMD の FLUX.2 klein で 12.5 GB)。ネットワーク内のキャッシュがあれば、全部の機械で 1 回で済みます。
- **Go のライブラリの API はまだ固まっていません** ([ライブラリ](/bonsaiai/ja/library/))。
