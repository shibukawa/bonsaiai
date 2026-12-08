---
title: Text
description: ai/text — chat with tools and JSON answers, translation, embeddings for search, typed decisions.
sidebar:
  order: 1
---

`github.com/shibukawa/bonsaiai/ai/text` has the models that read and write text.

| Use | Function | Returns | Default model |
|---|---|---|---|
| Chat | `text.Chat("chat")` | `*text.Chatter` | LFM3-1.7B / Gemma 4, by memory |
| Translation | `text.Translate("translate")` | `*text.Translator` | PLaMo 3 Translate |
| Embeddings | `text.Embed("embedding")` | `*text.Embedder` | PLaMo-Embedding-1B; `bekko-static-embedding-v1` by name, on the CPU, about 100 times as fast and less accurate |
| Decisions | `text.Decide("decision")` | `*text.Decider` | d1-2B |

The name can also be a family (`gemma4`), a model (`gemma-4-E2B-it`) or a tag (`chat:e4b`), as in [the commands](/bonsaiai/models/).

## Chat

```go
var chat = text.Chat("chat")
app := ai.NewApp("helper", chat)
// ... plan.Run, then:
c, err := chat.Get(ctx, rt)

msgs := []text.Message{
	{Role: "system", Text: "Answer in one sentence."},
	{Role: "user", Text: "Why is the sky blue?"},
}
answer, err := c.Complete(ctx, msgs, text.ChatOptions{})
```

To show the answer as it is written, use `Reply`: it calls back with each piece of thinking and text, and returns the whole `Answer` (text, thinking, tool calls, statistics).

```go
a, err := c.Reply(ctx, msgs, text.ChatOptions{}, func(d text.Delta) bool {
	fmt.Print(d.Text)
	return true // false stops the answer
})
```

`CompleteStream` gives the same as a `flow.Stream[flow.Text]` to join with other models ([Flow](/bonsaiai/library/flow/)).

### Options worth knowing

| `ChatOptions` field | What it does |
|---|---|
| `MaxTokens` | The longest answer, thinking included (default 1024) |
| `Think`, `ThinkBudget` | Let a thinking model think first, up to a budget |
| `Tools` | Functions the model may call; its calls come back in `Answer.ToolCalls` |
| `Format` | Ask for JSON, optionally matching a JSON Schema; a reply that is not is a `*FormatError` |
| `Stop`, `Sampling`, `Seed` | Stop texts, how tokens are drawn, a repeatable seed |

Images and audio clips go in `Message.Media` (a model with the vision or audio feature: `c.Images()`, `c.Audio()`).

```go
img, _ := os.ReadFile("cat.jpg")
msgs := []text.Message{{Role: "user", Text: "What is this?", Media: []text.Media{{Data: img}}}}
```

For a conversation that calls tools round after round, see [Agents and servers](/bonsaiai/library/agents-and-servers/).

## Translation

```go
t, err := tr.Get(ctx, rt) // tr = text.Translate("translate")
en, err := t.Translate(ctx, "桜が満開です。", text.TranslateOptions{To: "en"})
```

| `TranslateOptions` field | What it does |
|---|---|
| `To`, `From` | Language codes (`en`, `ja`, `zh-hans`, …). Empty `To`: English for Japanese text, else Japanese |
| `Form` | `polite` or `plain` Japanese |
| `Context` | What the text is about, names |
| `History`, `Glossary` | Earlier pairs to follow in style; terms to translate a fixed way |

`TranslateStream` translates a stream of sentences (speech in, for example).

## Embeddings

```go
e, err := emb.Get(ctx, rt) // emb = text.Embed("embedding")
doc, _ := e.Embed(ctx, "Bonsai AI Engine runs models on the NPU.", text.EmbedOptions{})
q, _ := e.Embed(ctx, "Which NPUs does it support?", text.EmbedOptions{Query: true})
score := text.Cosine(q.Vector, doc.Vector)
```

Embed the texts searched without `Query` and the question with it. Vectors are of length 1, so the dot product is the cosine.

## Decisions

A decision model answers typed questions about a state: a choice among labels, a number, yes or no. The request and the answer are JSON in the form of llama.cpp server's System One API (the same as `bonsaiai-chat systemone`).

```go
d, err := dec.Get(ctx, rt) // dec = text.Decide("decision")
res, err := d.Decide(ctx, requestJSON)
fmt.Println(string(res.JSON))
```

Reference: [pkg.go.dev ai/text](https://pkg.go.dev/github.com/shibukawa/bonsaiai/ai/text)
