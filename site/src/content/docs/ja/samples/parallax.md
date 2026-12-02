---
title: parallax
description: カメラの前で頭を動かすと、奥行きがあるように回る絵。
sidebar:
  order: 3
---

絵を奥行きがあるように見せます。深度を一度推定し、カメラで頭を追い、頭の位置から見た絵を描きます。窓の向こうを見るように、遠いところは少し、近いところは大きく動きます。並行して絵をレイヤーに分け、各レイヤーが隠していた部分を画像のモデルが描くので、近いものがずれたところには引き伸ばした縁ではなく絵があります。

```
calls, in turns:          the picture → depth;  a painted picture → what is behind   (Depth Anything 3, FLUX.2 klein)
a network, kept running:  camera → faces → head → steady → view                      (YuNet, and steps of the program)
the window:               60 times a second, with the view the network last gave
```

## モデル

| モデル | Apple | AMD |
|---|---|---|
| YuNet (顔) | 0.2 MB | 0.2 MB |
| Depth Anything 3 Base (深度) | 0.5 GB | 2.4 GB |
| FLUX.2 klein 4B (レイヤーが隠した部分) | 16 GB | 12.5 GB |
| **ダウンロード** | **16.5 GB** | **14.9 GB** |

16 GB の機械の場合です。深度は 1 秒未満、顔は 1 フレーム数ミリ秒。レイヤー 1 枚は AMD の NPU で約 1 分、M3 では 512 × 512 で 39 秒、1024 × 1024 で 89 秒です。

## 動かす

```sh
cd samples
go run ./parallax models prepare                    # 先に落として、変換して、コンパイルする
go run ./parallax show picture.png                  # 窓を開き、頭を追う
go run ./parallax show picture.png --head pointer   # 頭の代わりにマウス
go run ./parallax show picture.png --layers 1       # 深度だけ (画像のモデルなし)
go run ./parallax render picture.png -o deep.gif    # 窓なし: 頭が回ったときの絵
```

- `--layers N` でレイヤーの数 (既定は深度から最大 3)。`--head sweep` で勝手に回ります。
- `parallax show DIR` は、レイヤーに分けた絵 ([layers](/bonsaiai/ja/samples/layers/) の `--png DIR`) をモデルなしで見せます。
- `parallax track` は頭の位置を表示し、`parallax cameras` でカメラの一覧 (`--device 2`)。
- キー: 左右かホイールで頭への感度、上下で強さ、D で深度、Q で終了。
- 見え方: `--strength`、`--focus`、`--relief`、`--round` など (README を)。

近くのものと遠くの景色がはっきり分かれた絵が向いています。

## コードで見るところ

1 つのアプリに 2 種類の仕事があります。深度と描画は順番に動く呼び出し ([layers](/bonsaiai/ja/samples/layers/) と共通)、カメラは動き続けるネットワークです。`flow.Newest()` で古いフレームを捨て、顔の検出はいつも最新のフレームを読みます:

```go
depth  = vision.Depth("depth")
artist = imagegen.Edit("image") // it draws from a reference
faces  = vision.Faces("face-detect")

app.From(t.camera).To(frame).To(vision.FacesNode(faces), flow.Newest()).
	To(found).To(vision.HeadNode(o)).To(steady).To(view)
```

## 注意

- Mac ではレイヤーに FLUX.2 klein の編集のプログラムが要り、最初の編集でコンパイルします (最大 1 時間)。`--layers 1` なら要りません。
- Mac ではターミナルのアプリにカメラの許可が要ります。画面がなければ `-tags headless` でビルドします (`render` と `track` は動きます)。
- 窓は [Ebitengine](https://ebitengine.org) と Kage のシェーダー、カメラは [hwcamera](https://github.com/shibukawa/hwcamera) です。

[README](https://github.com/shibukawa/bonsaiai/blob/main/samples/parallax/README.ja.md) · [ソース](https://github.com/shibukawa/bonsaiai/tree/main/samples/parallax)
