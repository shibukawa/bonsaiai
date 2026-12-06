# 引き継ぎ: Snapdragon の画像を読むモデルの速さ、要改善

機械は Snapdragon X2 Plus (Hexagon V81、HNRD 2.41)。2026-12-06 に bonsaiai-image の認識の 17 モデルを HTP に載せ (PR #517)、AMD と Apple に大きく負けていたものを速くした (PR #519)。済んだものと数字は [docs/design/qualcomm.md](design/qualcomm.md) の 13 節。ここには、まだ Apple に負けているものと、その見込みと確かめ方を残す。画像生成 (FLUX.2 klein、FLUX.3 klein、Ming) は未対応 (変換が Core AI 専用: Anima と同じく QNN の変換経路から)。

## 今の数字 (ネットワーク 1 回)

| | Snapdragon | Apple | Ryzen AI 9 365 | 要改善 |
| :-- | :-- | :-- | :-- | :-- |
| PP-OCR 認識器 (8 × 320) | 38 ms | M3 4〜5 ms | CPU | **大** (8 倍) |
| PP-OCR 検出器 (1280 × 736) | 23 ms | M1 13 ms | CPU | 中 |
| RTMDet-m | 23.5 ms | M1 18 / M3 10 ms | 330 ms | 中 |
| RTMDet-s / tiny | 21 / 16 ms | M1 9 / 7 ms | CPU | 中 |
| RTMO-s | 25 ms | M3 5〜8 ms | 450 ms | 中 |
| SigLIP 2 base / large | 22 / 51 ms | M3 7.5 / 34 ms | 84 / 353 ms | 小〜中 |
| EfficientSAM-Ti (エンコーダー + デコーダー) | 80 + 255 ms (デコーダーは CPU) | M3 150〜190 + 280 ms | 340 + 600〜700 ms | **デコーダー** |
| DA3-BASE vit + head | 60 + 40 ms | M3 106 + 16 ms | 430 ms | 小 |
| MoGe-2 vits (vit + ヘッド) | 150 + 780 ms | 全体 300〜500 ms | 全体 2.7 s | **ヘッド** |
| YuNet | 4.2 ms | M1 3.4 ms | CPU 2.7 ms | 小 |

## 効いた考え方 (次も同じ見方で探す)

- **時間を測ってから直す。** `TestCutTimes` (BONSAIAI_TEST_QNN_PROGRAM、_STEP、_FROM、_TO) で、切った位置ごとの時間の増え方から重い演算を探す。融合で値が前後するので、跳ねた所を STEP 1 で詰める
- **HTP の要素ごとの演算は 3 次元だと遅い。** (1, R, C) は行の形 (rowsForm、(1, a, b, C) や (1, 1, R, C)) に。その対象 (`rowsFormOps`) にない演算が中で要素ごとの演算を並べると、そこだけ遅くなる (erf で EfficientSAM の 1 ブロック 33 ms 中 28 ms)
- **HTP の得意でない形の演算を探す。** 3 × 2 stride (3, 2) の DepthWiseConv2d が 32 ms (`PoolAvg2d` は 75 ms) → 形を変えて ReduceMean で 0 に近い
- **数式が同じでも並びで HTP の融合が値を壊すことがある。** h + h tanh(h) は rtmdet-m で 50 % ずれ、h (1 + tanh(h)) は正しい。変えたら必ず `TestProgramParts` で CPU と比べる (BONSAIAI_TEST_QNN_PARTS)
- **Transpose を減らすのは効かない。** 畳み込みの間を NHWC のまま流した (Transpose 260 → 60) が遅くなった。HTP のコンパイラが畳んでいる
- **下ろし方を変えたら古いコンテキストがキャッシュに残る。** 鍵はパッケージと版だけ。画像の規則を変えたら `ImageRulesVersion` を上げる (Anima も作り直しになる)

## 要改善

### 1. PP-OCR の認識器 (優先: 高)

**今**: 8 × 320 の 1 回 38 ms。CNN 部分 (約 200 演算) が 25 演算ごとに約 3 ms で均等、最後の注意とヘッドで約 7 ms。テンソルが (8, C, 3, 80) と小さく、演算ごとの固定費が勝っている。

**案**: (a) バッチの 8 を幅に寄せて (1, C, 3, 8 × 80) で回す (畳み込みは幅を跨がない pad が要る)。(b) BN の mul / add (`BatchNormalization_0_mul` など) と conv のあとの bias の add を conv の重みとバイアスに畳む (qnnlower の前処理か、`internal/onnx` で)。(c) int8 (A16W8) は小さなテンソルでは効かない見込み。

**確かめ方**: `BONSAIAI_TEST_QNN_PARTS=…/rec-r1-fp16-8x320x48.mlpackage TestProgramParts`、アプリで `bonsaiai-image ocr` の文字列が変わらないこと。

### 2. EfficientSAM のデコーダーを HTP に (優先: 高)

**今**: エンコーダー 80 ms のあと、デコーダーは CPU (bonsaiai の実行器) で 255 ms。Intel はデコーダーもプログラムに持つ (`llm.HoldsParts`、`segment.PrepareProgram`)。

**案**: `llm.HoldsParts(qnn)` を真にし、`segment.PrepareProgram` のデコーダーの部分を Core ML パッケージで書いて HTP に下ろす。点や箱の数で形が変わる入力は、Intel と同じ固定の大きさに。

### 3. MoGe-2 のヘッド (優先: 中)

**今**: dense が 0.78 秒 (vitl でも 0.83)。400² で 64 チャンネル、800² で 32 チャンネルの畳み込みと、replicate の pad (端の切り出しと連結、40 個) と、その間の和。1 回 3 GB のスピル。

**案**: (a) replicate の pad を畳み込みの zero pad と端の補正に分ける、または HTP の Pad の edge を 2 次元で試す (1 次元では NaN、12 節)。(b) 3 つのヘッドの同じ解像度の段を 1 つのグラフで続けて回してスピルを減らす。(c) 800² の段の bilinear (2 つの matmul) を ResizeBilinear に。

### 4. CNN の検出器 (RTMDet、RTMO、PP-OCR の検出器) (優先: 中)

**今**: Apple の 1.5〜3 倍。RTMDet は SiLU の精度対策 (PreciseActivations の tanh 形) が要り、HTP の Sigmoid のままだと 1 回 37 ms でも誤差 44 %。

**案**: (a) BN と bias の畳み込みへの畳み込み (1 と同じ)。(b) SiLU の tanh 形を、conv の出力に融合しやすい並びに (h (1 + tanh(h)) で 60 → 54 ms)。(c) int8 (A16W8) を検出器で: 640² で行が多いので効く見込みだが、較正の絵が要る。

### 5. SigLIP 2 (優先: 低)

**今**: base 22 ms、large 51 ms (M3 7.5 / 34)。tanh 形の GELU は x sigmoid(−z) に下ろしている (`expSigmoid`)。

**案**: 厳密な GELU で変換し直して HTP の Gelu (linear に融合) にする。精度は CPU とのラベルの確率で確かめる。

## 道具

- `TestProgramParts`: 出力を全部 CPU インタープリターと比べる (BONSAIAI_TEST_QNN_PRECISE で PreciseActivations、_RUNS、_NOCPU)
- `TestProgramIntermediates`: すべての値を出力にして最初にずれる値を探す (NaN の元)
- `TestProgramCuts`: 融合したまま切った位置の値を比べる (精度が層とともに落ちるとき)
- `TestCutTimes`: 切った位置ごとの時間
- アプリで: `bonsaiai-dev daemon -- bonsaiai-image …`。準備の記録 (store.json) と、コンパイル済みのキャッシュ (`bonsaiai cache clear --kind compiled NAME`) が古いものを使わせることがある
