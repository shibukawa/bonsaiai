---
title: Vision
description: ai/vision — depth, faces and head position, objects, poses, text (OCR), labels and picture embeddings, cutouts.
sidebar:
  order: 5
---

`github.com/shibukawa/bonsaiai/ai/vision` reads pictures. Every model takes an `image.Image` and answers in the picture's pixels.

| Use | Function | Returns | Models |
|---|---|---|---|
| Depth | `vision.Depth("depth")` | `*vision.DepthEstimator` | Depth Anything 3, MoGe-2 |
| Faces | `vision.Faces("face-detect")` | `*vision.FaceDetector` | YuNet |
| Objects | `vision.Detect("detect")` | `*vision.Detector` | RTMDet (COCO's 80 classes) |
| Poses | `vision.Pose("pose")` | `*vision.PoseEstimator` | RTMO (17 keypoints a person) |
| Text | `vision.OCR("ocr")` | `*vision.TextReader` | PP-OCRv6 (50 languages) |
| Labels, embeddings | `vision.Label("label")` | `*vision.Labeler` | SigLIP 2 |
| Cutouts | `vision.Segment("segment")` | `*vision.Segmenter` | EfficientSAM |

The model is picked by memory, like the others: `depth` is Depth Anything 3 Small on 8 GB, Base on 16 GB, Mono Large from 24 GB; `-m`-style names (`moge:vits`, `rtmdet:tiny`) choose one.

## Depth

```go
d, err := depth.Get(ctx, rt) // depth = vision.Depth("depth")
m, err := d.Estimate(ctx, img)
// m.W, m.H, m.Depth (larger is farther; meters when m.Metric)
```

MoGe-2 also gives normals, points in meters and a mask of valid pixels. Depth Anything 3 Small and Base exported for several views (`EstimateViews`) give depth on one scale and the cameras.

## Objects, poses, text

```go
objs, err := det.Detect(ctx, img, vision.DetectOptions{Classes: []string{"person", "car"}})
for _, o := range objs.Objects { fmt.Println(o.Label, o.Score, o.Box) }

people, err := pose.Estimate(ctx, img, vision.PoseOptions{})

text, err := ocr.Read(ctx, img, vision.OCROptions{})
for _, l := range text.Lines { fmt.Println(l.Text) } // reading order
```

These are much faster than asking a vision language model (tens of ms against seconds a picture), find every object and give exact coordinates. On AMD, the small ones (RTMDet tiny and s, OCR) run on the CPU, which is faster for them; `Where()` tells where each runs.

## Labels and picture search

SigLIP 2 puts pictures and texts in one space: label a picture with any words, or search pictures by text.

```go
l, err := lab.Get(ctx, rt) // lab = vision.Label("label")
cands, err := l.Candidates(ctx, []string{"cat", "dog", "a red car"}, vision.CandidateOptions{})
labels, err := l.Label(ctx, img, cands, vision.RankOptions{Top: 3})

pic, _ := l.EmbedPicture(ctx, img)
txt, _ := l.EmbedTexts(ctx, []string{"a cat on a sofa"})
```

Without candidates, `vision.DefaultLabels()` has about 440 objects, places and kinds of picture. Candidates' embeddings are kept in the cache, so a list is embedded once.

## Faces and the head before a camera

```go
faces, err := fd.Detect(ctx, frame) // boxes and 5 points: eyes, nose, mouth corners
head, ok := vision.NearestHead(faces, frame.Bounds(), vision.HeadOptions{})
// head.X, head.Y in -1..1 across the view; head.Z, the distance in meters
```

`FacesNode` and `HeadNode` put the same into a camera pipeline ([Flow](/bonsaiai/library/flow/)); the [parallax](/bonsaiai/samples/parallax/) sample follows the viewer's head this way.

## Cutouts

```go
masks, err := seg.Segment(ctx, img, vision.Prompt{Points: []vision.Point{{X: 390, Y: 200}}})
best := masks.Masks[masks.Best()]
```

A prompt is points on the thing, points off it, a box, or any of them. To try many prompts on one picture, `Encode` it once and call `Masks` for each: the encoder runs on the NPU, the small decoder on the host.

Reference: [pkg.go.dev ai/vision](https://pkg.go.dev/github.com/shibukawa/bonsaiai/ai/vision)
