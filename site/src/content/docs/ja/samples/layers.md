---
title: layers
description: 絵を深度でレイヤーに分け、各レイヤーが隠していた部分を描き足して、Photoshop の文書に書く。
sidebar:
  order: 4
---

絵を深度でレイヤーに分け、各レイヤーが隠していた部分を描き足して、Photoshop の文書 (PSD) に書きます。文書の中でレイヤーを動かしても、縮めても、隠しても、後ろに絵があります。

```
the picture → depth → cut the nearest layer out → paint it over → draw what is behind
    ↑                                                                     |
    └───────────────────── the picture without that layer ←───────────────┘
```

一番近いレイヤーを切り抜き、その跡を 1 色で塗り、FLUX.2 klein にそこの背景を描かせます (編集)。その絵の深度から次のレイヤーを、と一番遠いところまで続けます。

## モデル

| モデル | Apple | AMD |
|---|---|---|
| Depth Anything 3 Base (深度) | 0.5 GB | 2.4 GB |
| FLUX.2 klein 4B (レイヤーが隠した部分) | 16 GB | 12.5 GB |
| **ダウンロード** | **16.5 GB** | **14.9 GB** |

16 GB の機械の場合です。レイヤー 1 枚の描画は AMD の NPU で 1024 × 1024 で約 1 分 (3 レイヤーで 2〜3.5 分)、M3 では 512 × 512 で 39 秒、1024 × 1024 で 89 秒です。

## 動かす

```sh
cd samples
go run ./layers models prepare                        # 先に落として、変換して、コンパイルする
go run ./layers plan picture.png                      # どこで切るかを色分けで (描かない)
go run ./layers split picture.png -o picture.psd      # レイヤーに分ける
go run ./layers split picture.png --layers 4 --png parts/
```

| オプション | すること |
|---|---|
| `--layers N` | 2〜8 レイヤー。既定は深度から見つけて最大 3 |
| `--cuts 0.3,0.7` | この近さで切る (0 が一番遠く、1 が一番近い) |
| `--png DIR` | 各レイヤー、その近さ、モデルが描いたものも書く ([parallax](/bonsaiai/ja/samples/parallax/) の `show DIR` で見られます) |
| `--hint "no people"` | 隠れていた部分を描かせる依頼に足す言葉 |
| `--tries 3` | モデルがレイヤーの形を残してしまったら、別の種から描き直す |

## コードで見るところ

2 つのモデルが同時にメモリに載ることはありません。`App.InTurns` で計画は大きい方だけを数え、片方を頼む前にもう片方を下ろします:

```go
func Register(app *ai.App, depth ai.Use[*vision.DepthEstimator], artist ai.Use[*imagegen.Generator]) *Calls {
	app.InTurns(depth, artist)
	c := &Calls{depth: depth, artist: artist, drawing: imagegen.GenerateNode(artist, imagegen.Options{})}
	c.depthOf = ai.NewCall[image.Image, *vision.DepthMap](app, "depth of the picture").Then(vision.DepthNode(depth))
	c.behind = ai.NewCall[imagegen.Request, image.Image](app, "what a layer hid").Then(c.drawing)
	return c
}
```

深度を頼む前に `c.artist.Release(rt)` で画像のモデルを、頼んだあとに `c.depth.Release(rt)` で深度のモデルを下ろします。モデルは `Generate` でなく `imagegen.Edit("image")` です。Apple では参照画像から描くのに専用のプログラムが要るためです。

## 注意

- Mac では参照画像からの描画に FLUX.2 klein の編集のプログラムが要り、最初の編集でコンパイルします (最大 1 時間)。
- 絵はモデルの大きさのうち形の近いもので描いて、元の大きさに戻します。PSD は 8 ビットの RGB です。

[README](https://github.com/shibukawa/bonsaiai/blob/main/samples/layers/README.ja.md) · [ソース](https://github.com/shibukawa/bonsaiai/tree/main/samples/layers)
