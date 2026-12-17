---
title: 性能の参考値
description: Bonsai AI Engine v0.5.1 の速さとメモリの参考値。モデルと機械ごとに。
---

ここの数値は v0.5.1 の時点の参考値です。2026 年 11〜12 月に下の機械で測りました。速さは機械のメモリ、冷却と電源の設定、プロンプトと答えの長さ、同時に NPU を使うほかのプログラムで変わります。初回のダウンロードとコンパイルの時間は含みません ([初回](#初回) を参照)。空欄はまだ測っていません。

機械: Apple M1、M2、M3 (どれも 16 GB)。AMD Ryzen AI 9 365 (64 GB)。Qualcomm Snapdragon X2 Plus (32 GB)。16 GB、48 GB と書いた行は、そのメモリの機械として動かしたものです (`--memory`)。

Snapdragon X2 Plus の列は v0.5.1 の後の開発版 (2026-12-13〜16) です。そこではほとんどのモデルが llama.cpp の Hexagon バックエンド (ggml-hexagon) で動き、かっこの中は同じ日の QNN の値です。FLUX.2 klein、FLUX.3 klein、Ming-Image、Qwen4-35B-A3B は 32 GB 以上の機械で ggml-hexagon、それより少ない機械で QNN です (下のメモリを参照)。

Ryzen AI 9 365 の 2026-12-16 の値 (gpt-oss-20b、PLaMo 3 Translate 2B と 8B、Anima、FLUX.3 klein の 1024 × 1024、認識、音声と音、メモリの多く) も v0.5.1 の後の開発版で、変換済みのモデルを NAS から落とし、bonsaiaid でモデルを読み込んだあとに測りました。

## チャット

prefill はプロンプトを読むこと、decode は答えを書くことです。どちらも毎秒のトークン数。

### decode

| モデル | M1 | M2 / M3 | Ryzen AI 9 365 | Snapdragon X2 Plus |
|---|---|---|---|---|
| LFM3-1.7B | 約 40 | M3 で平均 64 (48〜69) | 31 | 58〜59 (QNN 36) |
| Gemma 4 E2B | 24.0〜24.5 | M3 で平均 47 (33〜55) | 10.8 | 35〜36 (QNN 33) |
| PLaMo 3 Translate 0.8B | 38〜44 | M3 で 76〜83 | 27 | 105〜109 (QNN 88〜89) |
| FrogNano-4B (コード) | 18.1〜18.5 | M2 で 21.6〜25.9、M3 で 22.9〜28.7 | 21.5〜31.8 (プロンプトからの下書きが効く編集では 62) | 34 (QNN 25〜26) |
| Qwen4-35B-A3B、16 GB | 9.8〜10.7 | M3 で 6.7〜7.6 | 5.8〜6.0 | |
| Qwen4-35B-A3B、48 GB | | | 12.7 | |
| Qwen4-35B-A3B、32 GB | | | | 17.1〜19.8 (QNN 10.7) |
| gpt-oss-20b | 8.3〜11.4 | | 20.0〜20.3 | 28.7 (QNN の形はない) |

- M3 の列 (2026-12-14、FrogNano-4B の M2 を除く): bonsaiai-chat の既定 (考えあり、温度 0.1) で、日本語、英語、コードの頼みに 150 トークンを 2〜4 巡 (PLaMo 3 Translate 0.8B は日本語と英語の段落の翻訳を 3 巡)。LFM3-1.7B と Gemma 4 E2B はブロックのドラフタ (DFlash 型)、FrogNano-4B と Qwen4-35B-A3B は多トークン予測の層が下書きするので、答えによって速さが変わります。テスト用の道具で貪欲法、考えなしで測ると、日本語、英語、コードの平均が LFM3-1.7B 65 (ドラフタなしで 52)、Gemma 4 E2B 53 (35) です。M3 の Qwen4-35B-A3B は、ほかのアプリでスワップを 5.6 GB 使っている状態で測りました。
- M1 の gpt-oss-20b (2026-12-16): M3 と同じ頼みに 150 トークンを 2 巡 (定義の温度 0.6)。
- Ryzen AI 9 365 の列 (2026-12-14): bonsaiai-chat でプロンプトのキャッシュを切り、日本語、英語、コードの頼みに 150 トークン答えさせました (PLaMo 3 Translate 0.8B は日本語と英語の段落の翻訳)。FrogNano-4B の幅は日本語の 21.5 から英語の 31.8。Qwen4-35B-A3B の 16 GB の行は 12 GB のメモリ制限の下で、毎回専門家のファイルをページキャッシュから追い出して測りました。gpt-oss-20b (2026-12-16) は同じ 3 つの頼みに既定の温度 0.6 で。PLaMo 3 Translate 2B は 13.0〜13.1、8B は 5.9〜6.0 (2026-12-16、日本語と英語の段落の翻訳)。
- Snapdragon X2 Plus の列: bonsaiai-chat で、バックエンドごとに別の bonsaiaid、2 巡を交互に。LFM3-1.7B は 300 トークンの答え (プロンプトからの下書きあり)、PLaMo 3 Translate は 77 トークンの翻訳。PLaMo 3 Translate 2B は 33.4〜33.8 (QNN 27.3〜28.3)、8B は 12.4〜12.6 (QNN 5.7〜5.9)。LFM3-VL-2B、LFM3-Audio-2B、LFM3-Omni-2B は 57〜61 (QNN 27〜29)。Qwen4-35B-A3B (2026-12-16) は、モデルを読み込んだあとに Go のコードを 200 トークン、MTP 層の下書き 3 つあり (なしで 15.8〜17.4。QNN は 300 トークンの答え)。そこでは専門家が 3 bit で、最初の 7 層は CPU で動きます: Snapdragon の NPU の 1 セッションが割り当てられるのは 16 GB までです。

### prefill

かっこの中はプロンプトの長さと時間。

| モデル | M1 | M2 / M3 | Ryzen AI 9 365 | Snapdragon X2 Plus |
|---|---|---|---|---|
| LFM3-1.7B | 約 1300 (5508 トークン、4.2 秒) | M3 で約 1800 (1627 トークン、0.9〜1.0 秒) | 約 930 (1620 トークン、1.7〜1.8 秒) | 約 3000 (2375 トークン、0.8 秒。QNN は 3.1 秒) |
| Gemma 4 E2B | 約 1700 (4249 トークン、2.4〜2.7 秒) | M3 で約 4200 (1664 トークン、0.4 秒) | 約 1600 (1649 トークン、1.0〜1.1 秒) | 約 2300 (2630 トークン、1.1〜1.2 秒。QNN は 2.6 秒) |
| PLaMo 3 Translate 0.8B | 約 1900 (1686 トークン、0.8〜0.9 秒) | M3 で約 3300 (1663 トークン、0.5 秒) | 約 2000 (1649 トークン、0.8 秒) | 約 5500 (約 1660 トークン、0.3 秒。QNN は 2.6 秒) |
| FrogNano-4B | 約 110 (2080 トークン、18.7 秒) | M2 で約 540 (2041 トークン、3.8 秒)、M3 で約 570 (1576 トークン、2.7〜2.8 秒) | 約 1100 (1560 トークン、1.4 秒) | 約 1900 (2460 トークン、1.3 秒。QNN は約 390) |
| Qwen4-35B-A3B、16 GB | 約 35 (840 トークン、24 秒) | M3 で約 90 (1588 トークン、17.6〜18.0 秒) | 約 38 (1572 トークン、41〜42 秒) | |
| Qwen4-35B-A3B、48 GB | | | 約 210 (1572 トークン、7.4〜7.5 秒) | |
| Qwen4-35B-A3B、32 GB | | | | 約 130 (2472 トークン、18.9 秒。QNN は 145 秒)、約 210 (8000 トークン、37 秒)、約 140 (24000 トークン、2 分 56 秒) |
| gpt-oss-20b | 約 36 (1626 トークン、44〜47 秒) | | 約 150 (1528 トークン、10.2 秒) | 約 720 (2313 トークン、3.2 秒) |

- Ryzen AI 9 365、M3 と M1 (PLaMo 3 Translate 0.8B と gpt-oss-20b、2026-12-16) のプロンプト: リポジトリの README の先頭 9000 文字 (英語) と、その要約の頼み (PLaMo 3 Translate 0.8B は本文だけを翻訳)。
- M1 の FrogNano-4B はプロンプト用のプログラムを持たず (生成用と並べると入らない)、生成用のプログラムで読みます。
- Mac の Qwen4-35B-A3B と gpt-oss-20b は専門家を CPU で動かすので、プロンプトは CPU の速さで決まります。
- AMD では 48 GB からの Qwen4-35B-A3B と FrogNano-4B は AMD FastFlowLM のオーバーレイで動きます (Powered by [FastFlowLM](https://github.com/ROCm/FastFlowLM))。

## 画像

1 枚の秒数。

| モデル、大きさ | M1 | M3 | Ryzen AI 9 365 | Snapdragon X2 Plus |
|---|---|---|---|---|
| FLUX.2 klein 4B、512 × 512 | 16〜20 | 10〜11 | 11 | 5.6 (32 GB 以上) |
| FLUX.2 klein 4B、1024 × 1024 | 52 | 33〜34 | 29 | 20〜22 (32 GB 以上)。32 GB 未満は QNN で約 100〜190 |
| FLUX.3 klein、512 × 512 | 74 | 29 | 32 | |
| FLUX.3 klein、1024 × 1024 | 285 | 122 | 102〜103 | 63〜72 (32 GB 以上。QNN 414〜457) |
| Ming-Image-0.2-Design、1024 × 1024 | | | 111〜113 | 92 (32 GB 以上。QNN 675〜678) |
| Anima-Turbo、512 × 512 | ステップ 7.5 | | 9.4 | 3.6 |
| Anima-Turbo、1024 × 1024 | 48〜49 | | 31 | 19 (QNN 64〜65) |
| Anima-Aesthetic、1024 × 1024 | ステップ 231〜237 | | 142 | 90 |

M3 は 2026-12-14 にコマンドの開始から終わりまで (読み込みを含む、コンパイルのあと)。M1 の FLUX.2 klein は 2026-12-17 に、M3 と同じ数え方で (書き出し v9。1 ステップ 1024 × 1024 で 11.3 秒、512 × 512 で 3.3 秒)。M1 と M3 の FLUX.3 klein、M1 の Anima は 2026-11 の開発版の記録です (FLUX.3 klein の M1 は 2026-11-25)。Anima-Turbo の 1024 × 1024 はステップと VAE の秒数、Anima の「ステップ」の値はステップだけの秒数で、どちらもコマンド全体より数秒短くなります。

Ryzen AI 9 365 の Anima、FLUX.3 klein の 1024 × 1024、Ming-Image は 2026-12-16 に、モデルを読み込んだあとのコマンドの開始から終わりまで (2 枚目以降)。1 ステップは Anima-Turbo で 0.8 秒 (512 × 512) と 3.3 秒 (1024 × 1024)、FLUX.3 klein で 1.7 秒と 5.8 秒、Ming-Image で 9.5 秒。Anima-Aesthetic は 25 ステップのうち 17 ステップで DiT を 2 回動かします (6.5 秒、ほかは 3.3 秒)。

Snapdragon X2 Plus は 2026-12-15 に、モデルを読み込んだあとのコマンドの開始から終わりまで (2 枚目以降。プロセスの最初の 1 枚は ggml-hexagon で 74〜88 秒)。ggml-hexagon ではテキストエンコーダーと DiT がそこで、VAE が QNN で動き、どれも保持します。テキスト 0.2 秒、1 ステップ 2.9〜3.5 秒、VAE 8 秒。QNN は 1 枚ごとにテキストエンコーダーのプログラムと VAE の 2 段目を読み直します。機械で変換したプログラムから 1 枚 99〜109 秒、QNN のパッケージから 177〜191 秒。Anima、FLUX.3 klein、Ming-Image (2026-12-15) も同じように DiT を ggml-hexagon で動かし、FLUX.3 klein はテキストエンコーダーも ggml-hexagon です。Ming-Image の Ling は専門家を CPU で動かし、そのほかの部分とどの VAE も QNN のままです。3:2 (1248 × 832) の 1 枚は FLUX.2 klein で 22.9 秒、Anima-Turbo で 18.0 秒 (Ryzen AI 9 365 は 31〜32 秒)。

### 認識

1 枚の秒数。モデルを読み込んだあとの 2 回目以降。M1 と Ryzen AI 9 365 は 2026-12-16、Snapdragon X2 Plus は ggml-hexagon で 2026-12-14〜15 (かっこの中は QNN)。

| モデル | M1 | Ryzen AI 9 365 | Snapdragon X2 Plus |
|---|---|---|---|
| SigLIP 2 base、1 枚のラベル | 0.014 | 0.09 | 0.015 (QNN 0.021〜0.026) |
| SigLIP 2 large | 0.047 | 0.21 | 0.034 (QNN 0.057〜0.078) |
| Depth Anything 3 SMALL | 動かない (ViT の一部が GPU に置かれる) | 0.3 | 0.37〜0.43 (QNN 0.49〜0.53) |
| Depth Anything 3 MONO-LARGE | 0.46〜0.50 | 1.0 | 0.57〜0.67 (QNN 0.81〜0.89) |
| MoGe-2 ViT-S | 0.43〜0.45 | 2.5 | 1.40〜1.55 (QNN 1.62〜1.72) |
| MoGe-2 ViT-L | 1.5〜1.6 | 3.4 | 1.88〜1.95 (QNN 2.24〜2.27) |
| EfficientSAM-Ti、1 枚と点 1 つ | 0.57〜0.59 | 0.73〜0.77 | 0.39〜0.47 (QNN 0.39〜0.50) |
| EfficientSAM-S | 0.85〜0.90 | 0.86〜0.91 | 0.48〜0.52 (QNN 0.58〜0.84) |

SigLIP 2 の既定の 444 ラベルの埋め込みは Snapdragon X2 Plus の base で 1.5 秒、large で 3.8 秒 (QNN は 2.1〜5.0 秒と 6.6〜7.7 秒)、Ryzen AI 9 365 で 7.4 秒と 19 秒、M1 で 1.3 秒と 3.9 秒。PLaMo-Embedding-1B の 200 文書 (docs/design の日本語、約 2 万字) と 10 の問いの検索は Snapdragon X2 Plus で 5.5〜5.8 秒 (QNN は 26.4〜26.5 秒)、Ryzen AI 9 365 で 36 秒 (1 文書 0.18 秒)、M1 で 10.5 秒 (約 1 万 7 千字の文書)。Ryzen AI 9 365 の MoGe-2 は 700 × 700 で動き、時間の半分ほどは頭の部分です。

[layers](/bonsaiai/ja/samples/layers/) のサンプルのレイヤー 1 枚 (隠れていた部分を FLUX.2 klein が描く) は、AMD で 1024 × 1024 が約 1 分、M3 で 512 × 512 が 39 秒、1024 × 1024 が 89 秒です。

## 音声と音

実時間の何倍の速さか。

| 処理 | M1 | M3 | Ryzen AI 9 365 | Snapdragon X2 Plus |
|---|---|---|---|---|
| 書き起こし | 17 (2B)、35 (nano)、17.5 (Whisper large-v3-turbo) | 32 (2B)、62 (nano) | 8.7〜8.8 (2B)、17.5〜17.7 (nano)、14.3 (Whisper large-v3-turbo) | 74〜83 (2B)、76〜100 (nano)、66 (Whisper large-v3-turbo) |
| 音楽 (ストリームで) | 1.4 | 2.1〜2.2 | 1.0 | 2.7 |
| 音声合成、LFM3-Audio | 1.6 | | 0.8 | 3.3〜3.4 (QNN 1.8〜1.9) |
| 音声合成、Supertonic 3 | 77〜79 | | 7.5 | 20 |

- M3 の書き起こしは Cohere Transcribe 2.0 で 133 秒の英語 (README を macOS の `say` で読んだもの) を、2B が 4.1〜4.2 秒、nano が 2.1〜2.2 秒。音楽は 30 秒を 13〜14 秒 (2026-12-14)。
- M1 (2026-12-16): Cohere Transcribe 2.0 で 157 秒の英語 (README を `say` で読んだもの) を、2B が 9.3〜9.5 秒、nano が 4.5 秒、Whisper large-v3-turbo が 9.0 秒。LFM3-Audio は 6.6〜7.0 秒を 4.1〜4.4 秒で、Supertonic 3 は 6.3 秒を 0.08 秒で話します。
- Ryzen AI 9 365 (2026-12-16): Cohere Transcribe 2.0 で 47.7 秒の英語 (Supertonic 3 で読ませたもの) を、2B が 5.4〜5.5 秒、nano が 2.7 秒。Whisper large-v3-turbo は 3.3 秒。音楽は言語モデルが CPU、デコーダーが NPU で、30 秒を 28〜29 秒。LFM3-Audio は 6.1 秒を 7.6〜8.1 秒で話します (テキストのモデル 5.2 秒、depthformer 2.2〜2.6 秒)。Supertonic 3 は 47.7 秒を 6.4 秒。効果音は 10 秒が 100 ステップで 3 分 11 秒 (1 ステップ 1.9 秒)。
- 効果音: 30 秒が M3 で 100 ステップ 3 分 7 秒 (1 ステップ 1.9 秒、2026-12-14)。10 秒が M1 で 100 ステップ 5 分 15 秒 (1 ステップ 3.2 秒、2026-12-16)。
- Snapdragon X2 Plus の効果音 (ggml-hexagon、2026-12-15): 10 秒が 100 ステップで 175〜188 秒 (QNN 474〜505 秒)、プロンプトは 4 秒 (QNN 35 秒)。
- Snapdragon X2 Plus の書き起こし (ggml-hexagon、2026-12-14): Cohere Transcribe 2.0 で 53 秒の英語を、2B が 0.64〜0.72 秒 (QNN 2.48〜2.69 秒)、nano が 0.53〜0.70 秒 (QNN 1.50〜1.57 秒)。Whisper large-v3-turbo は 0.80〜0.82 秒 (QNN 2.14〜2.19 秒)。LFM3-Audio は 7.0 秒を 2.1 秒で話します (1 フレーム 24 ms、QNN は 43 ms)。音楽と Supertonic 3 は QNN です。

## メモリ

| モデル | Apple | AMD | Snapdragon X2 Plus |
|---|---|---|---|
| LFM3-1.7B のチャット | 1.7 GB | 2.2 GB | 3.3 GB (QNN 7.9 GB) |
| Gemma 4 E2B のチャット | 2.7 GB (M1) | 4.6 GB | 4.6 GB (QNN 8.5 GB) |
| Qwen4-35B-A3B、16 GB | 8.6 GB (M1、測定) | 7.4 GB。ほかにディスクから読む専門家のページキャッシュ 5.5 GB | |
| Qwen4-35B-A3B、48 GB | | 28.4 GB | |
| Qwen4-35B-A3B、32 GB | | | ggml-hexagon で 20.9 GB (QNN 19.3 GB) |
| gpt-oss-20b | 6.6 GB (M1) | 16 GB の機械で 13.9 GiB のところ 8.6 GiB。64 GB の機械では全部を NPU に置いて約 15.1 GB (2026-12-17 から文脈 32768: 固定が 1.7 GiB 増) | 15.0 GB (全部を NPU に) |
| FLUX.2 klein 4B (重み 16 GB)、512 × 512 | 3.1 GB (M1) | 1.9 GB | |
| FLUX.2 klein 4B、1024 × 1024 の最大 | 4.5 GB (M1) | 3.9 GB | ggml-hexagon で 13.7 GB (32 GB 以上)。QNN で 3.5 GB |
| FLUX.3 klein (重み 20 GB)、512 × 512 | | 2.7 GB | |
| FLUX.3 klein、1024 × 1024 | | 4.1 GB | ggml-hexagon で 14.9〜15.0 GB (32 GB 以上)。QNN で 3.0〜4.2 GB |
| Ming-Image-0.2-Design、1024 × 1024 | | 5.1 GB | ggml-hexagon で 9.1 GB (32 GB 以上)。QNN で 2.5 GB |
| Anima-Turbo、1024 × 1024 | 4.8 GB (M1) | 1.7 GB | 6.2〜6.4 GB (QNN 7.4 GB) |
| 効果音、10 秒 | 4.8 GB (M1) | 9.1 GB | 5.2 GB (QNN 3.9 GB) |
| PLaMo-Embedding-1B | | 2.2 GB | 1.2 GB (QNN 4.1 GB) |

AMD の 2026-12-16 の値は、bonsaiaid のプロセスの常駐メモリと、NPU のために固定したメモリ (`/proc/meminfo` の Unevictable の増え方) の最大の和です。重みのファイルのページキャッシュは含みません (Anima と Ming-Image は 1 ステップごとに重みをページキャッシュから読み直します)。Qwen4-35B-A3B の 16 GB の行は 12 GB のメモリ制限の下で測りました。Apple の列はプロセスと Neural Engine の分の合計のピークです (M1 の Gemma 4 E2B、gpt-oss-20b、FLUX.2 klein の 1024 × 1024、効果音は 2026-12-16〜17 に、Anima-Turbo は 2026-11 の記録)。Snapdragon X2 Plus の列はシステムのコミットの増え方です (チャットのキャッシュは 32768 位置)。FLUX.2 klein の ggml-hexagon の 13.7 GB (重み 6.8 GB、VAE の 2 ステージの保持に約 2.3 GB) は 16 GB の機械に乗らないので、32 GB 未満の機械は QNN で動かします。FLUX.3 klein、Ming-Image、Qwen4-35B-A3B も同じです。

16 GB の機械で Gemma 4 E2B、PLaMo-Embedding-1B、PLaMo 3 Translate 2B をいっしょに動かして 6.3〜6.7 GB。

## 電力

- M3 で NPU は 1 ジュールあたり約 1 TFLOP、CPU は 0.25。
- Gemma 4 E2B は Ryzen AI のノートで 1 トークン 1.9 J。
- Ryzen AI 9 365 (パッケージ全体、アイドルの 6〜9 W を含む、2026-12-16): 1024 × 1024 の 1 枚は Anima-Turbo 0.56 kJ、FLUX.3 klein 1.95 kJ、Ming-Image 2.05 kJ、Anima-Aesthetic 2.7 kJ。効果音 10 秒は 3.3 kJ。gpt-oss-20b は 150 トークンの答えで 0.9〜1.2 J、LFM3-1.7B は 0.44 J (1 トークン、プロンプトを含む)。
- Snapdragon X2 Plus (機械全体、ggml-hexagon。かっこの中は QNN): LFM3-1.7B は 1 トークン 0.36〜0.40 J (0.48〜0.49)。FLUX.2 klein の 1024 × 1024 は 1 枚 0.28〜0.36 kJ (2.1〜2.3 kJ)。PLaMo-Embedding-1B での 200 文書の検索は 174〜188 J (542〜565 J)。
- Snapdragon X2 Plus の 1024 × 1024 の 1 枚: Anima-Turbo 0.27〜0.29 kJ (0.61〜0.72 kJ)、FLUX.3 klein 0.95〜1.03 kJ (5.0〜7.4 kJ)、Ming-Image 1.30〜1.32 kJ (7.9〜8.2 kJ)。効果音 10 秒は 2.5〜2.7 kJ (4.8〜5.8 kJ)。Qwen4-35B-A3B は 2472 トークンのプロンプトを 0.60 kJ (4.1 kJ)、300 トークンの答えを 0.75 kJ (0.65 kJ: CPU で動かす層の分だけ多い) で処理しました。

## 複数のクライアントを同時に

Ryzen AI 9 365 で LFM3-1.7B が文章を作っている間、2.6 秒の音声の書き起こし 3 回はそれぞれ 1.0 秒が 2.2 秒になり、チャットは毎秒 16.6 トークンのままでした ([bonsaiaid](/bonsaiai/ja/architecture/bonsaiaid/))。

## 初回

モデルと機械ごとに 1 回だけで、あとは残ります。

| | Mac | Snapdragon X2 Plus |
|---|---|---|
| LFM3-1.7B | 数分 | |
| FLUX.2 klein | M1 で約 6 時間 (DiT 13 本と VAE を端末でコンパイル) | パッケージを落とせないときは約 45 分、編集はさらに約 2 時間半。ggml-hexagon (32 GB 以上) では何もコンパイルしない |
| FLUX.3 klein | 約 50 分 | 約 1 時間。ggml-hexagon (32 GB 以上) では VAE だけ |
| Ming-Image | | 約 1 時間。編集は約 11 時間。ggml-hexagon では DiT をコンパイルしない |
| 効果音 | M1 で約 13 分 (ダウンロードを含む) | 約 1 時間半。ggml-hexagon では DiT をコンパイルしない |
| Qwen4-35B-A3B | | ggml-hexagon (32 GB 以上) では何もコンパイルしない。読み込みは約 75 秒 |
| gpt-oss-20b | M1 で約 3 分半 (ダウンロードを含む) | |

AMD の初回は変換済みのモデルのダウンロード (FLUX.2 klein で 12.5 GB) か、取得元になければ IRON での変換です。リクエストが `--idle` (5 分) 来ないと AMD の NPU のメモリを返し、次のリクエストで 1〜2 秒かけて読み直します。Snapdragon では一度コンパイルしたモデルの起動が 1 分から 12 秒になります。

NPU ごとの得意と不得意は [NPU ごとの注意](/bonsaiai/ja/npus/) にあります。
