---
title: parallax
description: Shows a picture as if it were deep, turning with your head before the camera.
sidebar:
  order: 3
---

Shows a picture as if it were deep. Its depth is estimated once, your head is followed with the camera, and the picture is drawn from where your head is: far points move a little, near ones more, like a view through a window. Beside it, the picture is parted into layers and the picture model draws what each layer hid, so a near thing moving aside uncovers a picture, not a stretched edge.

```
calls, in turns:          the picture → depth;  a painted picture → what is behind   (Depth Anything 3, FLUX.2 klein)
a network, kept running:  camera → faces → head → steady → view                      (YuNet, and steps of the program)
the window:               60 times a second, with the view the network last gave
```

## Models

| Model | Apple | AMD |
|---|---|---|
| YuNet (faces) | 0.2 MB | 0.2 MB |
| Depth Anything 3 Base (depth) | 0.5 GB | 2.4 GB |
| FLUX.2 klein 4B (what a layer hid) | 16 GB | 12.5 GB |
| **Download** | **16.5 GB** | **14.9 GB** |

For a 16 GB machine. The depth takes a fraction of a second, a face a few milliseconds a frame. A layer takes about a minute on AMD's NPU; on an M3, 39 s at 512 × 512 and 89 s at 1024 × 1024.

## Run

```sh
cd samples
go run ./parallax models prepare                    # download, convert and compile first
go run ./parallax show picture.png                  # the window, following your head
go run ./parallax show picture.png --head pointer   # the mouse stands in for your head
go run ./parallax show picture.png --layers 1       # depth alone: no picture model
go run ./parallax render picture.png -o deep.gif    # no window: a head going around
```

- `--layers N` asks for N layers (up to 3 found by default). `--head sweep` turns by itself.
- `parallax show DIR` shows a picture already in layers (from [layers](/bonsaiai/samples/layers/) `--png DIR`), with no models.
- `parallax track` prints where your head is; `parallax cameras` lists the cameras (`--device 2`).
- Keys: left/right or the wheel change the head's gain, up/down the strength, D shows the depth, Q quits.
- The look: `--strength`, `--focus`, `--relief`, `--round` and more (see the README).

Pictures with clear layers work best: a figure before a landscape, things at several depths.

## In the code

Two kinds of work share one app. The depth and the drawing are calls that run in turns (shared with [layers](/bonsaiai/samples/layers/)); the camera is a network that keeps running. `flow.Newest()` drops stale frames so the face detector always reads the latest one:

```go
depth  = vision.Depth("depth")
artist = imagegen.Edit("image") // it draws from a reference
faces  = vision.Faces("face-detect")

app.From(t.camera).To(frame).To(vision.FacesNode(faces), flow.Newest()).
	To(found).To(vision.HeadNode(o)).To(steady).To(view)
```

## Notes

- On a Mac the layers need FLUX.2 klein's edit programs, compiled at the first edit (up to an hour). `--layers 1` needs none of this.
- The terminal app needs camera permission on a Mac. Without a display, build with `-tags headless` (`render` and `track` still work).
- The window is [Ebitengine](https://ebitengine.org) with a Kage shader; the camera is [hwcamera](https://github.com/shibukawa/hwcamera).

[README](https://github.com/shibukawa/bonsaiai/blob/main/samples/parallax/README.md) · [source](https://github.com/shibukawa/bonsaiai/tree/main/samples/parallax)
