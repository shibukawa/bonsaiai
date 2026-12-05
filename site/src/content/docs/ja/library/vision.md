---
title: ビジョン
description: ai/vision — 深度、顔と頭の位置、物体、姿勢、文字 (OCR)、ラベルと画像の埋め込み、切り抜き。
sidebar:
  order: 5
---

`github.com/shibukawa/bonsaiai/ai/vision` は絵を読み取ります。どのモデルも `image.Image` を受け取り、その絵のピクセルで答えます。

| 用途 | 関数 | 返すもの | モデル |
|---|---|---|---|
| 深度 | `vision.Depth("depth")` | `*vision.DepthEstimator` | Depth Anything 3、MoGe-2 |
| 顔 | `vision.Faces("face-detect")` | `*vision.FaceDetector` | YuNet |
| 物体 | `vision.Detect("detect")` | `*vision.Detector` | RTMDet (COCO の 80 種) |
| 姿勢 | `vision.Pose("pose")` | `*vision.PoseEstimator` | RTMO (1 人 17 点) |
| 文字 | `vision.OCR("ocr")` | `*vision.TextReader` | PP-OCRv6 (50 言語) |
| ラベル、埋め込み | `vision.Label("label")` | `*vision.Labeler` | SigLIP 2 |
| 切り抜き | `vision.Segment("segment")` | `*vision.Segmenter` | EfficientSAM |

モデルはほかと同じくメモリで選ばれます。`depth` は 8 GB で Depth Anything 3 Small、16 GB で Base、24 GB から Mono Large。`moge:vits`、`rtmdet:tiny` のような名前で決めることもできます。

## 深度

```go
d, err := depth.Get(ctx, rt) // depth = vision.Depth("depth")
m, err := d.Estimate(ctx, img)
// m.W、m.H、m.Depth (大きいほど遠い。m.Metric ならメートル)
```

MoGe-2 は法線、メートル単位の点、有効な画素のマスクも返します。複数視点向けに書き出した Depth Anything 3 Small と Base (`EstimateViews`) は、同じ尺度の深度とカメラの位置を返します。

## 物体、姿勢、文字

```go
objs, err := det.Detect(ctx, img, vision.DetectOptions{Classes: []string{"person", "car"}})
for _, o := range objs.Objects { fmt.Println(o.Label, o.Score, o.Box) }

people, err := pose.Estimate(ctx, img, vision.PoseOptions{})

text, err := ocr.Read(ctx, img, vision.OCROptions{})
for _, l := range text.Lines { fmt.Println(l.Text) } // 読む順
```

画像を読む言語モデルに聞くよりずっと速く (1 枚数十 ms と数秒)、物体を漏らさず、座標も正確です。AMD では小さなもの (RTMDet の tiny と s、OCR) はそのほうが速い CPU で動きます。どこで動くかは `Where()` でわかります。

## ラベルと画像の検索

SigLIP 2 は絵と文を同じ空間に置きます。どんな言葉でも絵にラベルを付けられ、文で絵を探せます。

```go
l, err := lab.Get(ctx, rt) // lab = vision.Label("label")
cands, err := l.Candidates(ctx, []string{"猫", "犬", "a red car"}, vision.CandidateOptions{})
labels, err := l.Label(ctx, img, cands, vision.RankOptions{Top: 3})

pic, _ := l.EmbedPicture(ctx, img)
txt, _ := l.EmbedTexts(ctx, []string{"a cat on a sofa"})
```

候補を渡さなければ、`vision.DefaultLabels()` の約 440 の物、場所、絵の種類から選びます。候補の埋め込みはキャッシュに残るので、同じ一覧は 1 回しか計算しません。

## 顔と、カメラの前の頭

```go
faces, err := fd.Detect(ctx, frame) // 枠と 5 点: 両目、鼻、口の両端
head, ok := vision.NearestHead(faces, frame.Bounds(), vision.HeadOptions{})
// head.X、head.Y は視野の中で -1〜1、head.Z はメートルでの距離
```

`FacesNode` と `HeadNode` は同じことをカメラの流れに入れます ([Flow](/bonsaiai/ja/library/flow/))。[parallax](/bonsaiai/ja/samples/parallax/) のサンプルはこうして見る人の頭を追っています。

## 切り抜き

```go
masks, err := seg.Segment(ctx, img, vision.Prompt{Points: []vision.Point{{X: 390, Y: 200}}})
best := masks.Masks[masks.Best()]
```

プロンプトは、物の上の点、物の外の点、囲む枠、またはその組み合わせです。1 枚の絵で何度も試すなら、`Encode` を 1 回して、プロンプトごとに `Masks` を呼びます。エンコーダーは NPU で、小さなデコーダーはホストで動きます。

リファレンス: [pkg.go.dev ai/vision](https://pkg.go.dev/github.com/shibukawa/bonsaiai/ai/vision)
