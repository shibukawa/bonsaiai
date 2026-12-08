---
title: テキスト
description: ai/text — ツールや JSON の答えを使うチャット、翻訳、検索のための埋め込み、型の決まった判断。
sidebar:
  order: 1
---

`github.com/shibukawa/bonsaiai/ai/text` には、文章を読み書きするモデルがあります。

| 用途 | 関数 | 返すもの | 既定のモデル |
|---|---|---|---|
| チャット | `text.Chat("chat")` | `*text.Chatter` | LFM3-1.7B / Gemma 4 (メモリで選ぶ) |
| 翻訳 | `text.Translate("translate")` | `*text.Translator` | PLaMo 3 Translate |
| 埋め込み | `text.Embed("embedding")` | `*text.Embedder` | PLaMo-Embedding-1B。名前で `bekko-static-embedding-v1` (CPU で約 100 倍速く、精度は下がる) |
| 判断 | `text.Decide("decision")` | `*text.Decider` | d1-2B |

名前には系統 (`gemma4`)、モデル (`gemma-4-E2B-it`)、タグ (`chat:e4b`) も書けます ([コマンド](/bonsaiai/ja/models/) と同じ)。

## チャット

```go
var chat = text.Chat("chat")
app := ai.NewApp("helper", chat)
// ... plan.Run のあと:
c, err := chat.Get(ctx, rt)

msgs := []text.Message{
	{Role: "system", Text: "一文で答えてください。"},
	{Role: "user", Text: "空はなぜ青いの？"},
}
answer, err := c.Complete(ctx, msgs, text.ChatOptions{})
```

書かれていく答えを見せるなら `Reply` を使います。考えた中身と本文を少しずつ渡し、最後に `Answer` (本文、考えた中身、ツールの呼び出し、統計) を返します。

```go
a, err := c.Reply(ctx, msgs, text.ChatOptions{}, func(d text.Delta) bool {
	fmt.Print(d.Text)
	return true // false で答えを止める
})
```

`CompleteStream` は同じものを `flow.Stream[flow.Text]` で返し、ほかのモデルとつなげます ([Flow](/bonsaiai/ja/library/flow/))。

### 知っておくと良いオプション

| `ChatOptions` のフィールド | すること |
|---|---|
| `MaxTokens` | 答えの最大の長さ (考える分も含む、既定 1024) |
| `Think`、`ThinkBudget` | 考えるモデルに、上限つきで先に考えさせる |
| `Tools` | モデルが呼べる関数。呼び出しは `Answer.ToolCalls` に入る |
| `Format` | JSON で答えさせる (JSON Schema も可)。合わない答えは `*FormatError` |
| `Stop`、`Sampling`、`Seed` | 止める文字列、トークンの引き方、再現できるシード |

画像や音声は `Message.Media` に入れます (vision や audio の機能を持つモデル: `c.Images()`、`c.Audio()`)。

```go
img, _ := os.ReadFile("cat.jpg")
msgs := []text.Message{{Role: "user", Text: "これは何？", Media: []text.Media{{Data: img}}}}
```

ツールを何回も呼びながら進む会話は [エージェントとサーバー](/bonsaiai/ja/library/agents-and-servers/) へ。

## 翻訳

```go
t, err := tr.Get(ctx, rt) // tr = text.Translate("translate")
en, err := t.Translate(ctx, "桜が満開です。", text.TranslateOptions{To: "en"})
```

| `TranslateOptions` のフィールド | すること |
|---|---|
| `To`、`From` | 言語コード (`en`、`ja`、`zh-hans` など)。`To` が空なら、日本語の文は英語へ、それ以外は日本語へ |
| `Form` | 日本語の `polite` (です・ます) か `plain` (だ・である) |
| `Context` | 何の話か、固有名詞 |
| `History`、`Glossary` | 文体を合わせる前の訳、訳を固定する用語 |

`TranslateStream` は文のストリーム (話した声など) を訳します。

## 埋め込み

```go
e, err := emb.Get(ctx, rt) // emb = text.Embed("embedding")
doc, _ := e.Embed(ctx, "Bonsai AI Engine は NPU でモデルを動かします。", text.EmbedOptions{})
q, _ := e.Embed(ctx, "どの NPU に対応している？", text.EmbedOptions{Query: true})
score := text.Cosine(q.Vector, doc.Vector)
```

検索される文は `Query` なしで、質問は `Query` つきで埋め込みます。ベクトルの長さは 1 なので、内積がそのままコサインです。

## 判断

判断のモデルは、状態についての型の決まった質問 (ラベルからの選択、数、はい・いいえ) に答えます。リクエストと答えは llama.cpp のサーバーの System One API の JSON です (`bonsaiai-chat systemone` と同じ)。

```go
d, err := dec.Get(ctx, rt) // dec = text.Decide("decision")
res, err := d.Decide(ctx, requestJSON)
fmt.Println(string(res.JSON))
```

リファレンス: [pkg.go.dev ai/text](https://pkg.go.dev/github.com/shibukawa/bonsaiai/ai/text)
