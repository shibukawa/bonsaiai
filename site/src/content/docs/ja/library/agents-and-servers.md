---
title: エージェントとサーバー
description: ai/agent — ツールを呼ぶチャット、コーディングエージェント、MCP、記憶、音声アシスタント。ai/server — OpenAI の API、ACP、System One をアプリから。
sidebar:
  order: 7
---

[テキスト](/bonsaiai/ja/library/text/) の上に作られたパッケージです。ツールを呼ぶチャットと、コマンドが出している API を、アプリ自身が出すためのもの。

## ツールを使うエージェント

`ai/agent` は、モデルがツールを何回か呼んでから答える会話を動かします。

```go
clock := agent.Tool{
	Name:        "now",
	Description: "今の日付と時刻。",
	Run: func(ctx context.Context, args agent.Args) (string, error) {
		return time.Now().Format(time.RFC1123), nil
	},
}
c, _ := chat.Get(ctx, rt) // chat = text.Chat("chat")
a := agent.New(c, agent.Config{System: "あなたは親切なアシスタントです。", Tools: []agent.Tool{clock}})
answer, err := a.Turn(ctx, "今日は何曜日？", agent.TurnOptions{Text: func(d string) { fmt.Print(d) }})
```

プロンプトを短く保つため、会話はしばらくリクエストがないと忘れ、古いターンから落とします。システムプロンプトとツールは変わらないので、モデルのキャッシュに残ります (`Prime` で先に読ませられます)。`Slow` と印をつけたツール (ネットワークに出るもの) は動く前に知らされるので、声で「少々お待ちください」と言えます。

| パッケージ | 足すもの |
|---|---|
| `ai/agent/coding` | 4 つのツール (read、edit、write、bash) とウェブや Wikipedia の検索で動くコーディングエージェント。古いツールの結果は畳んで文脈に収める。`bonsaiai-chat agent` が使う |
| `ai/agent/mcp` | stdio の Model Context Protocol のサーバーのツールを、コーディングエージェントに |
| `ai/agent/memory` | 会話をまたいで残すメモ (「〜を覚えておいて」)。置き場所はアプリのもの (ファイル、データベース) |
| `ai/agent/voice` | 名前で呼ぶ音声アシスタント。聞いて、できるだけ早く声で答える ([voice-agent](/bonsaiai/ja/samples/voice-agent/) のサンプル) |

## アプリから API を出す

| パッケージ | 出すもの | 使っているもの |
|---|---|---|
| `ai/server/openai` | OpenAI の API: models、chat completions (ストリーム、ツール、`response_format`)、responses、埋め込み、音声、画像 | `bonsaiai-server` |
| `ai/server/acp` | Agent Client Protocol。Zed などのエディターからコーディングエージェントを動かす | `bonsaiai-chat acp` |
| `ai/server/systemone` | 判断のモデル向けの、llama.cpp のサーバーの System One API | `bonsaiai-chat systemone --listen` |
| `ai/server` | 共通部分: API キー、CORS、`GET /health` | |

どれも `http.Handler` なので、そのまま出すか、自分のサーバーに組み込めます。API キーがなければ、その機械からだけのサーバーになります (`server.Loopback`)。

リファレンス: [pkg.go.dev ai/agent](https://pkg.go.dev/github.com/shibukawa/bonsaiai/ai/agent)、[ai/server](https://pkg.go.dev/github.com/shibukawa/bonsaiai/ai/server)
