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

Reference: [pkg.go.dev ai/flow](https://pkg.go.dev/github.com/shibukawa/bonsaiai/ai/flow)
