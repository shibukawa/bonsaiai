---
title: Image generation
description: ai/imagegen — draw pictures from a prompt, and edit or compose from reference pictures, with FLUX.2 klein and others.
sidebar:
  order: 2
---

`github.com/shibukawa/bonsaiai/ai/imagegen` draws pictures. The default model is FLUX.2 klein 4B (Apache-2.0, 4 steps), which also edits and composes from up to four reference pictures.

| Use | Function | Returns |
|---|---|---|
| Draw from a prompt | `imagegen.Generate("image")` | `*imagegen.Generator` |
| Draw and edit from references | `imagegen.Edit("image")` | `*imagegen.Generator` |

`Generate` also edits from references on AMD at every size, and on a Mac at 512 × 512. `Edit` prepares the Mac's edits at 1024 × 1024 as well: about 5 GB more, compiled on the Mac when the app is prepared (hours on an M1).

## Draw

```go
var artist = imagegen.Generate("image")
app := ai.NewApp("poster", artist)
// ... plan.Run, then:
g, err := artist.Get(ctx, rt)

img, err := g.Generate(ctx, "A red fox in a snowy forest at dawn, soft light",
	imagegen.Options{Width: 1024, Height: 1024})
f, _ := os.Create("fox.png")
png.Encode(f, img)
```

`Width` and `Height` pick the nearest size the model has in shape (`g.Sizes()`: 1:1, 2:3, 3:4, 9:16 and their turns, and 512 × 512). Unset, the picture takes the first reference's shape, or the first size.

## Edit and compose

```go
var editor = imagegen.Edit("image")
// ...
fox, _ := loadImage("fox.png")
room, _ := loadImage("room.png")
img, err := e.Generate(ctx, "The fox from image 1 is sitting on the sofa in the room from image 2.",
	imagegen.Options{
		References:      []image.Image{fox, room},
		ReferenceScales: []int{1, 2}, // read the room at half the size: faster, less fine detail
	})
```

Name the references in the prompt as image 1, image 2, … Write an edit as what to change and what to keep. Prompts are expected in English.

## Several prompts, progress

- `GenerateAll(ctx, prompts, Options{Batch: 4})` reads the prompts, then runs their steps together: each group of the DiT's weights is read once for all of them.
- `Progress`, `Phase`, `OnStep`, `OnStage` and `Drawn` report each step, each stage of the decoder and each finished picture. The first picture of a size opens its programs, which can take a while: `Phase` lets the app say so. `Warm` opens them ahead.
- `Seed` makes a picture repeatable; `Pictures.Seeds` tells the ones used.

| `Options` field | What it does |
|---|---|
| `Width`, `Height` | The size wanted (the nearest the model has) |
| `References`, `ReferenceScales` | Up to 4 pictures; 2 reads one at half the sides |
| `Steps` | 0 is the model's own (FLUX.2 klein 4, FLUX.3 klein 16) |
| `Seed` | 0: a new one each picture |
| `Negative`, `Guidance` | Classifier-free guidance, for models that take it (Anima); FLUX klein refuses them |
| `Batch` | Pictures drawn together by `GenerateAll` |

## Memory

The generator holds only the part of the model that runs (see [the front page](/bonsaiai/)): FLUX.2 klein peaks at 3.9 GB on AMD and 4.9 GB on Apple at 1024 × 1024. An app that also runs other large models can say they take turns (`app.InTurns(depth, artist)`), so only the larger counts.

Reference: [pkg.go.dev ai/imagegen](https://pkg.go.dev/github.com/shibukawa/bonsaiai/ai/imagegen)
