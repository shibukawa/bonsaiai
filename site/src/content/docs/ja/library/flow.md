---
title: Flow
description: ai/flow — モデルをつなぐ。1 回ずつ、重ねて流すストリーム、拍に合わせて。
sidebar:
  order: 6
---

`github.com/shibukawa/bonsaiai/ai/flow` は、あるモデルの出力を次のモデルに渡します。どのモデルにも 1 回で返す形 (`Transcribe`) とストリームの形 (`TranscribeStream`) があります。ストリームは `iter.Seq2[flow.Chunk[T], error]` で、`range` で読み、`break`、エラー、context の取り消しで止まります。

## 3 つのつなぎ方

| 次の段が動き出すのは | 例 | 道具 |
|---|---|---|
| 前の段が終わってから | 絵を描いてから、その深度 | 1 回ずつの呼び出し、`flow.Last`、`flow.Of` |
| かたまりが届くたび | 1 文ずつ訳して話す、カメラを追う | `flow.Async` (段を重ねる)、`flow.Latest` (古いものは捨てる)、`flow.Hold`、`flow.Tee` |
| 拍に合わせて | プレイヤーに間に合う音、画面のフレーム | `flow.Metronome`、`flow.Pace`、`flow.Live` |

```go
utterances := speech.NewVAD(speech.VADOptions{}).Detect(ctx, mic)
texts := t.TranscribeStream(ctx, utterances, speech.TranscribeOptions{})
en := tr.TranslateStream(ctx, flow.Sentences(texts), text.TranslateOptions{To: "en"})
audio := s.SpeakStream(ctx, flow.Async(ctx, en, 4), speech.SpeakOptions{})
for c, err := range audio { ... }
```

`flow.Async(ctx, en, 4)` で、翻訳は話す処理より 4 文まで先に進めます。1 文を話し終えるころには次の文ができています。

## かたまり (Chunk)

`flow.Chunk[T]` は、`Data`、ストリームの時計の上の位置 (`Start`、`Len`。音はサンプル数で数えるので、マイクが遅れてもずれません)、`Final` からなります。文のストリームでは、final の前のかたまりは区切りの途中の版 (話しているあいだの字幕) で、final が確定した文です。`flow.Finals` で確定したものだけを残せます。

## コードの代わりにネットワークで

同じつなぎ方を構造として書くこともできます。モデルのノードとプログラムのノードを `To` でつないでアプリに渡すと、アプリがモデルを読み込んで動かします。

```go
mic := flow.Source[[]float32]("mic").From(stream)
hear := speech.TranscribeNode(stt, speech.TranscribeOptions{})
trans := text.TranslateNode(tr, text.TranslateOptions{To: "en"})
show := flow.Tap("heard", func(c flow.Chunk[flow.Text]) { fmt.Println(c.Data.Text) })
out := flow.Sink[flow.Text]("out").Do(func(c flow.Chunk[flow.Text]) error { fmt.Println(c.Data.Text); return nil })

app := ai.NewApp("subtitles") // モデルはネットワークから取られる
app.From(mic).To(speech.VADNode(speech.VADOptions{})).To(hear).To(show).To(trans).To(out)
err := app.Run(ctx)
```

プログラムのノードには `flow.Each` (かたまりごとの関数)、`flow.Func` (ストリームの関数)、`flow.Route` (いくつかの出口のどれかへ)、`flow.Tap` (変えずに見る)、2 つのストリームの合流 (`flow.Both`、`flow.With`、`flow.Join2`) があります。`app.Network()` でノードとつながりの一覧が取れます。

ストリームでなく 1 回のリクエストで動くものは呼び出し (`ai.NewCall[In, Out](app, name).Then(node).Then(node)`) で書きます。詳しくは [開発者ガイド](https://github.com/shibukawa/bonsaiai/blob/main/docs/developer-guide.ja.md) の 6.6 と 6.7 節。

## サンプルでの使い方

### 画像の深度を求め、レイヤーごとに隠れていた部分を描く ([layers](/bonsaiai/ja/samples/layers/)、[parallax](/bonsaiai/ja/samples/parallax/))

絵の深度を一度求め、深度で絵をレイヤーに切り分け、各レイヤーが隠していた部分 (裏側の見えないところ) を画像のモデルが描き足します。近いものがずれても、その後ろに絵があるようにするためです。どの段も前の段の結果が要るので、**前の段が終わってから**つなぐ呼び出しにし、大きな 2 つのモデルは**交代で**動かします。`app.InTurns` で計画は大きい方だけを数え、片方を動かす前にもう片方を手放します。

```go
app.InTurns(depth, artist)
depthOf := ai.NewCall[image.Image, *vision.DepthMap](app, "depth of the picture").Then(vision.DepthNode(depth))
behind := ai.NewCall[imagegen.Request, image.Image](app, "what a layer hid").Then(imagegen.GenerateNode(artist, imagegen.Options{}))
```

parallax は、この呼び出しの横で動き続けるもう 1 つの流れを足します: カメラのフレーム → 顔 → 頭の位置 → 見え方。`flow.Newest()` で古いフレームを捨て、顔の検出がいつも最新のフレームを読むようにしています。

### 音声を書き起こし、翻訳し、音声合成する ([interpreter](/bonsaiai/ja/samples/interpreter/))

マイクの音声を発話に切り、書き起こし、翻訳し、別の言語で話します。段は**かたまりが届くたびに**つながっていて、話す処理が前の文を話している間に、次の文の書き起こしと翻訳が進みます。`flow.Keep(4)` で、話す処理は 4 文まで遅れてよく、翻訳を止めません。

```go
app := ai.NewApp("interpreter")
app.From(mic).To(speech.VADNode(speech.VADOptions{})).To(hear).To(heard).To(commands).
	To(trans).To(said).To(say, flow.Keep(4)).To(out)
```

`heard`、`commands`、`said` はプログラムのノード (通ったものを表示する、話したコマンドを拾う) で、ほかはモデルです。[voice-agent](/bonsaiai/ja/samples/voice-agent/) のサンプルは、翻訳の代わりにツールつきのチャットのモデルを置いた同じ形です。

リファレンス: [pkg.go.dev ai/flow](https://pkg.go.dev/github.com/shibukawa/bonsaiai/ai/flow)
