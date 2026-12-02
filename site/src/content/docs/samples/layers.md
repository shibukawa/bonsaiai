---
title: layers
description: Parts a picture into layers by depth, draws what each layer hid, and writes a Photoshop document.
sidebar:
  order: 4
---

Parts a picture into layers by depth and writes them as a Photoshop document (PSD), with what each layer hid drawn in. In the document a layer can be moved, scaled or hidden, and there is a picture behind it.

```
the picture → depth → cut the nearest layer out → paint it over → draw what is behind
    ↑                                                                     |
    └───────────────────── the picture without that layer ←───────────────┘
```

The nearest layer is cut out, its place is painted one plain colour, and FLUX.2 klein is asked to draw the background there (an edit). The depth of that picture gives the next layer, and so on to the farthest.

## Models

| Model | Apple | AMD |
|---|---|---|
| Depth Anything 3 Base (depth) | 0.5 GB | 2.4 GB |
| FLUX.2 klein 4B (what a layer hid) | 16 GB | 12.5 GB |
| **Download** | **16.5 GB** | **14.9 GB** |

For a 16 GB machine. A layer's drawing takes about a minute at 1024 × 1024 on AMD's NPU (three layers: 2 to 3.5 minutes); on an M3, 39 s at 512 × 512 and 89 s at 1024 × 1024.

## Run

```sh
cd samples
go run ./layers models prepare                        # download, convert and compile first
go run ./layers plan picture.png                      # where it would cut, coloured by layer (no drawing)
go run ./layers split picture.png -o picture.psd      # part it into layers
go run ./layers split picture.png --layers 4 --png parts/
```

| Option | What it does |
|---|---|
| `--layers N` | 2 to 8 layers; by default found from the depth, up to 3 |
| `--cuts 0.3,0.7` | Cut at these nearnesses instead (0 the farthest, 1 the nearest) |
| `--png DIR` | Also writes each layer, its nearness and what the model drew ([parallax](/bonsaiai/samples/parallax/) `show DIR` shows them) |
| `--hint "no people"` | Words added to the request to draw what a layer hid |
| `--tries 3` | Draws again from another seed when the model leaves the layer's shape behind |

## In the code

The two models never sit in memory together: `App.InTurns` tells the plan to count only the larger, and each is released before the other is asked:

```go
func Register(app *ai.App, depth ai.Use[*vision.DepthEstimator], artist ai.Use[*imagegen.Generator]) *Calls {
	app.InTurns(depth, artist)
	c := &Calls{depth: depth, artist: artist, drawing: imagegen.GenerateNode(artist, imagegen.Options{})}
	c.depthOf = ai.NewCall[image.Image, *vision.DepthMap](app, "depth of the picture").Then(vision.DepthNode(depth))
	c.behind = ai.NewCall[imagegen.Request, image.Image](app, "what a layer hid").Then(c.drawing)
	return c
}
```

Before the depth is asked, `c.artist.Release(rt)` unloads the picture model; after it, `c.depth.Release(rt)` unloads the depth model. The models are `imagegen.Edit("image")`, not `Generate`: on Apple, drawing from a reference needs programs of its own.

## Notes

- On a Mac, drawing from a reference needs FLUX.2 klein's edit programs, compiled at the first edit (up to an hour).
- The picture is drawn at the model's size nearest its shape and stretched back. The PSD is 8-bit RGB.

[README](https://github.com/shibukawa/bonsaiai/blob/main/samples/layers/README.md) · [source](https://github.com/shibukawa/bonsaiai/tree/main/samples/layers)
