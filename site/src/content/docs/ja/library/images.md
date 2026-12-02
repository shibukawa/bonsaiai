---
title: 画像生成
description: ai/imagegen — FLUX.2 klein などで、プロンプトから絵を描き、参照画像から編集・合成する。
sidebar:
  order: 2
---

`github.com/shibukawa/bonsaiai/ai/imagegen` は絵を描きます。既定のモデルは FLUX.2 klein 4B (Apache-2.0、4 ステップ) で、参照画像 4 枚までからの編集や合成もできます。

| 用途 | 関数 | 返すもの |
|---|---|---|
| プロンプトから描く | `imagegen.Generate("image")` | `*imagegen.Generator` |
| 参照画像から描く・編集する | `imagegen.Edit("image")` | `*imagegen.Generator` |

`Generate` でも、AMD ではどの大きさでも、Mac では 512 × 512 で参照画像から描けます。`Edit` は Mac の 1024 × 1024 の編集も準備します (約 5 GB 多く、アプリの準備のときに Mac の上でコンパイル。M1 では数時間)。

## 描く

```go
var artist = imagegen.Generate("image")
app := ai.NewApp("poster", artist)
// ... plan.Run のあと:
g, err := artist.Get(ctx, rt)

img, err := g.Generate(ctx, "A red fox in a snowy forest at dawn, soft light",
	imagegen.Options{Width: 1024, Height: 1024})
f, _ := os.Create("fox.png")
png.Encode(f, img)
```

`Width` と `Height` は、モデルの持つ大きさ (`g.Sizes()`: 1:1、2:3、3:4、9:16 とその縦横逆、512 × 512) から形の近いものを選びます。指定しなければ最初の参照画像の形か、最初の大きさになります。

## 編集・合成

```go
var editor = imagegen.Edit("image")
// ...
fox, _ := loadImage("fox.png")
room, _ := loadImage("room.png")
img, err := e.Generate(ctx, "The fox from image 1 is sitting on the sofa in the room from image 2.",
	imagegen.Options{
		References:      []image.Image{fox, room},
		ReferenceScales: []int{1, 2}, // 部屋は半分の大きさで読む: 速いが細部は減る
	})
```

参照画像はプロンプトの中で image 1、image 2 … と呼びます。編集は「何を変え、何を残すか」で書きます。プロンプトは英語を想定しています。

## まとめて描く、進み具合

- `GenerateAll(ctx, prompts, Options{Batch: 4})` はプロンプトを読んでから、ステップをまとめて進めます。DiT の重みの組は全部の絵で 1 回ずつしか読みません。
- `Progress`、`Phase`、`OnStep`、`OnStage`、`Drawn` で、ステップ、デコーダーの段、描けた絵を知らせます。ある大きさの最初の 1 枚はプログラムを開くので時間がかかり、`Phase` でそれを表示できます。`Warm` で先に開けます。
- `Seed` で同じ絵を再現できます。使ったシードは `Pictures.Seeds` にあります。

| `Options` のフィールド | すること |
|---|---|
| `Width`、`Height` | 欲しい大きさ (モデルの持つ近いもの) |
| `References`、`ReferenceScales` | 参照画像 4 枚まで。2 は辺を半分にして読む |
| `Steps` | 0 はモデルの既定 (FLUX.2 klein 4、FLUX.3 klein 16) |
| `Seed` | 0 なら毎回新しい |
| `Negative`、`Guidance` | classifier-free guidance。受け付けるモデル (Anima) だけ。FLUX klein は断る |
| `Batch` | `GenerateAll` でまとめて描く枚数 |

## メモリ

生成器は、いま動いている部分だけを持ちます ([トップページ](/bonsaiai/ja/) の図)。1024 × 1024 の FLUX.2 klein の最大は AMD で 3.9 GB、Apple で 4.9 GB。ほかの大きなモデルも使うアプリは、交代で動くことを伝えれば (`app.InTurns(depth, artist)`) 大きい方だけが数えられます。

リファレンス: [pkg.go.dev ai/imagegen](https://pkg.go.dev/github.com/shibukawa/bonsaiai/ai/imagegen)
