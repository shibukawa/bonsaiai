---
title: Flow
description: ai/flow — join models into a pipeline, as batches, as streams that overlap, or on a beat.
sidebar:
  order: 6
---

`github.com/shibukawa/bonsaiai/ai/flow` passes data from one model to the next. Every model has a batch form (one value in, one out: `Transcribe`) and a stream form (`TranscribeStream`). A stream is an `iter.Seq2[flow.Chunk[T], error]`, read with `range`, that stops at a `break`, an error, or the cancel of its context.

## Three ways to join

| Next stage starts | Example | Tools |
|---|---|---|
| When the one before has finished | A picture, then its depth | the batch calls, `flow.Last`, `flow.Of` |
| As chunks come | Translate and speak each sentence; follow a camera | `flow.Async` (stages overlap), `flow.Latest` (drop stale chunks), `flow.Hold`, `flow.Tee` |
| On the beat | Audio in time for a player, frames for a screen | `flow.Metronome`, `flow.Pace`, `flow.Live` |

```go
utterances := speech.NewVAD(speech.VADOptions{}).Detect(ctx, mic)
texts := t.TranscribeStream(ctx, utterances, speech.TranscribeOptions{})
en := tr.TranslateStream(ctx, flow.Sentences(texts), text.TranslateOptions{To: "en"})
audio := s.SpeakStream(ctx, flow.Async(ctx, en, 4), speech.SpeakOptions{})
for c, err := range audio { ... }
```

`flow.Async(ctx, en, 4)` lets the translator run up to 4 sentences ahead of the speaker, so the next sentence is ready when one is spoken.

## Chunks

A `flow.Chunk[T]` is its `Data`, where it is on the stream's clock (`Start`, `Len`: audio counts in samples, so a late microphone does not move it) and `Final`. In a stream of text, chunks before a final one are provisional versions of a segment (captions while someone speaks); the final one is settled. `flow.Finals` keeps only those.

## A network instead of code

The same joins can be written as a structure: nodes of models and nodes of the program, joined with `To` and given to the app, which loads the models and runs it.

```go
mic := flow.Source[[]float32]("mic").From(stream)
hear := speech.TranscribeNode(stt, speech.TranscribeOptions{})
trans := text.TranslateNode(tr, text.TranslateOptions{To: "en"})
show := flow.Tap("heard", func(c flow.Chunk[flow.Text]) { fmt.Println(c.Data.Text) })
out := flow.Sink[flow.Text]("out").Do(func(c flow.Chunk[flow.Text]) error { fmt.Println(c.Data.Text); return nil })

app := ai.NewApp("subtitles") // its models are taken from the network
app.From(mic).To(speech.VADNode(speech.VADOptions{})).To(hear).To(show).To(trans).To(out)
err := app.Run(ctx)
```

Nodes of the program are `flow.Each` (a function per chunk), `flow.Func` (a function of streams), `flow.Route` (to one of several outputs), `flow.Tap` (look without changing), and joins of two streams (`flow.Both`, `flow.With`, `flow.Join2`). `app.Network()` lists the nodes and their links.

What runs once for a request (not a stream) is a call: `ai.NewCall[In, Out](app, name).Then(node).Then(node)`. Details: sections 6.6 and 6.7 of the [developer guide](https://github.com/shibukawa/bonsaiai/blob/main/docs/developer-guide.md).

## Examples from the samples

### A picture's depth, then what each layer hid ([layers](/bonsaiai/samples/layers/), [parallax](/bonsaiai/samples/parallax/))

The depth of a picture is estimated once; the picture is cut into layers by depth, and the picture model draws what each layer hid, so that a near thing can move aside with a picture behind it. Each step needs the previous one finished, so they are calls joined **when the one before has finished**, and the two large models **take turns**: `app.InTurns` makes the plan count only the larger, and each is released before the other runs.

```go
app.InTurns(depth, artist)
depthOf := ai.NewCall[image.Image, *vision.DepthMap](app, "depth of the picture").Then(vision.DepthNode(depth))
behind := ai.NewCall[imagegen.Request, image.Image](app, "what a layer hid").Then(imagegen.GenerateNode(artist, imagegen.Options{}))
```

parallax adds a second, running part beside these calls: camera frames → faces → the head's position → the view, where `flow.Newest()` drops stale frames so the face detector always reads the latest one.

### Speech to text, translated, spoken ([interpreter](/bonsaiai/samples/interpreter/))

Speech from the microphone is cut into utterances, transcribed, translated and spoken in another language. The stages are joined **as the chunks come**: each starts on the first sentence while the speaker is still busy with the one before, and `flow.Keep(4)` lets the speaker fall up to 4 sentences behind instead of holding up the translator.

```go
app := ai.NewApp("interpreter")
app.From(mic).To(speech.VADNode(speech.VADOptions{})).To(hear).To(heard).To(commands).
	To(trans).To(said).To(say, flow.Keep(4)).To(out)
```

`heard`, `commands` and `said` are nodes of the program (print what passes, catch spoken commands); the rest are models. The [voice-agent](/bonsaiai/samples/voice-agent/) sample is the same shape with a chat model and tools in place of the translator.

Reference: [pkg.go.dev ai/flow](https://pkg.go.dev/github.com/shibukawa/bonsaiai/ai/flow)
