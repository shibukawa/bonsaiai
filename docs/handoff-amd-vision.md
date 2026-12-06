# 引き継ぎ: Ryzen AI の画像を読むモデルの速さ、要改善

機械は Ryzen AI 9 365 (XDNA2)。2026-12-06 に Snapdragon X2 Plus で bonsaiai-image の認識のモデルを速くした結果 ([docs/design/qualcomm.md](design/qualcomm.md) 13 節) と比べると、AMD の NPU (IRON の書き出し) はほとんどのモデルで Snapdragon にも Apple にも大きく負けている。AMD の数字は [docs/design/vision-models.md](design/vision-models.md)。ここには、その差と、手を付けていない改善策を残す。

## 今の数字 (1 枚)

| | Ryzen AI 9 365 | Snapdragon X2 Plus | Apple | 要改善 |
| :-- | :-- | :-- | :-- | :-- |
| RTMDet-m | 330 ms (NPU) | 23.5 ms | M1 18 / M3 10 ms | **大** (14 倍) |
| RTMDet-tiny / s | CPU (NPU は精度が足りない) | 16 / 21 ms | M1 7 / 9 ms | 中 |
| RTMO-s | 450 ms | 25 ms | M3 5〜8 ms | **大** (18 倍) |
| PP-OCRv6 small | CPU (IRON の形なし) | 検出器 23 ms、認識器 38 ms | M1 13 ms、M3 4〜5 ms | **大** |
| YuNet | CPU 2.7 ms (NPU 29 ms) | 4.2 ms | M1 3.4 ms | 小 |
| EfficientSAM Ti / S エンコーダー | 340 / 480 ms | 80 ms (Ti) | M3 150〜190 / 350 ms | **大** |
| EfficientSAM デコーダー | 600〜700 ms (ホスト) | 255 ms (CPU) | M3 280 ms | 中 |
| DA3-SMALL / BASE / LARGE | 0.31 / 0.43 / 0.85 s | 0.21 / 0.10 / 0.74 s | M3 BASE 0.12 s | 中 |
| MoGe-2 vits / vitl | 2.5 / 3.4 s | 0.93 / 2.5 s | 0.3〜0.5 s | **大** |
| SigLIP 2 base / large | 84 / 353 ms | 22 / 51 ms | M3 7.5 / 34 ms | **大** |

## 見方 (handoff-amd-audio.md と同じ)

- **AMD の小さなグラフは演算の数で決まる。** 1 演算 0.12〜0.3 ms (アレイの設定のし直し)。CNN の検出器 (RTMDet、RTMO) は 100 を超える畳み込みと要素ごとの演算で、計算量でなく切り替えで 300〜450 ms になっている。まず `--profile` で演算ごとの時間を測る
- **小さなモデルは CPU のほうが速くてエネルギーも少ない** (YuNet: NPU 29 ms / 127 mJ、CPU 2.7 ms / 7.7 mJ)。CPU に戻すのも改善策の一つ
- **既にある速い部品を使う**: `ImageMHA`、`GELUEven`、bfp16 に詰めた重み、1 層 1 プログラムの常駐カーネル (`Lfm3Step`、`DenseStep`)

## 要改善

### 1. RTMDet-m と RTMO の CNN を少ない演算に (優先: 高、規模: 大)

**今**: RTMDet-m 0.33 s (CPU の ONNX Runtime 1 スレッドで 0.54 s)、RTMO-s 0.45 s。`tools/amd/iron_onnxcnn.py` が ONNX の演算をほぼ 1 つずつ IRON の演算にしている。

**案**: (a) conv + BN + SiLU を 1 演算に (YuNet の `ReluGEMM` と同じく、活性化を GEMM の後処理に)。(b) CSP ブロックの 1 × 1 と 3 × 3 を続けて 1 つのコアプログラムで。(c) 小さい解像度の段 (20 × 20、40 × 40) は CPU に渡す。**見込み**: 演算の数が半分なら 0.15〜0.2 s。それでも Snapdragon (23.5 ms) には遠く、CPU (milcpu、ONNX Runtime を多スレッドで) の数字と比べて既定を決める。

### 2. EfficientSAM のエンコーダー (優先: 高)

**今**: Ti 0.34 s、S 0.48 s (Snapdragon Ti 80 ms)。ViT の 4096 トークン × 12 ブロック。

**案**: 注意を `ImageMHA` (QK^T を bfp16、exp2) に、MLP の GELU を `GELUEven` に (MOSS の DiT で 2.7 → 2.4 秒/ステップ)。1 ブロックを 1 プログラムにまとめる。デコーダーもホストで 0.6〜0.7 s かかり (M3 0.28)、milcpu の fp16 パネルで速くできる見込み。

### 3. MoGe-2 のヘッド (優先: 中)

**今**: vits 2.5 s のほとんどが 16 倍解像度のヘッド (3 つのヘッドを重みの切り替えで 1 つのプログラムに: `SwapVariants`)。

**案**: 高解像度の段 (400²、800²、チャンネル 64 / 32) は CPU (milcpu の畳み込み) か、bilinear の拡大を後ろに回して低解像度で計算する。Snapdragon でも同じ所が重い (0.78 秒)。

### 4. SigLIP 2 (優先: 中)

**今**: base 84 ms、large 353 ms (`--precision HIGHEST`、厳密な GELU)。

**案**: GELU を `GELUEven` に、精度は HIGH で足りるかを画像の cosine (0.9998 を保つか) とラベルの確率で確かめる。テキストの 8 文の塔も同じ。

### 5. PP-OCR に AMD の形を (優先: 中)

**今**: CPU のみ。Snapdragon では検出器 23 ms、認識器 38 ms。

**案**: 検出器は `iron_onnxcnn.py` の対象に (pixel_shuffle、平均プーリング、SE の大きな平均が要る)。認識器は小さなテンソル (8, C, 3, 80) なので演算の切り替えが勝ち、CPU のほうが良い可能性が高い: 先に CPU (ONNX Runtime 多スレッド) の時間を測ってから決める。

## 確かめ方

- 絵: `tools/coreai/prebuiltcheck/testdata` の dog.png、person.png、text.png
- 結果は CPU (ONNX Runtime) と比べる: 物とスコア、キーポイント、マスクの IoU、深度の cosine
- エネルギーは `bonsaiai-dev powerbench` (YuNet の判断と同じく、時間だけでなく J で)
