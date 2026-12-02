---
title: voice-agent
description: 名前で呼ぶ小さな日本語の音声アシスタント — 時刻、タイマー、天気、ニュース、Wikipedia。
sidebar:
  order: 2
---

名前「コダマ」で呼ぶと声で答える、小さな音声アシスタントです (「コダマ、今何時？」「ねえコダマ、明日の天気は？」)。時刻を答え、タイマーをかけ、天気 ([Open-Meteo](https://open-meteo.com))、NHK のニュースの見出し、Wikipedia を読みます。ほかの質問はチャットのモデルが自分で答えます。日本語で話します。

```
mic → vad → transcribe → name? → shortcut (time, timers) ──────────→ speech → speaker
                                └→ chat model ⇄ tools → sentences ─┘
```

## モデル

| モデル | 用途 |
|---|---|
| Whisper large-v3-turbo | 書き起こし |
| LFM3-1.7B | ツールを呼ぶチャット |
| Supertonic 3 | 音声合成 (OpenRAIL-M) |

Mac でのダウンロードは約 7.5 GB。Apple の Neural Engine で動かしたサンプルです (サンプルの表に AMD のダウンロード量はありません)。

## 動かす

```sh
cd samples
go run ./voice-agent models prepare           # 一度だけ: 落として、変換して、コンパイルする
go run ./voice-agent                          # Ctrl-C までマイクを聞く
go run ./voice-agent --place 大阪 --user 太郎さん --about "経済のニュースに関心がある"
go run ./voice-agent run talk.wav             # 録音をマイクの速さで
go run ./voice-agent ask 明日の天気は？        # 文で 1 つ頼んで、声で答える
go run ./voice-agent ask --text 今日のニュース # 文で答える (チャットのモデルだけ読み込む)
```

- 「コダマ、…」と話しかけます。話し終えてから 8 秒 (`--follow`) は、名前なしで次を頼めます。
- 時刻、日付、タイマー、「会話をリセットして」はモデルを使わずに答えます (`--no-shortcuts` でモデルに回します)。
- 5 分頼まれないと会話を忘れ (`--reset`)、直近の数ターンだけを残します (`--history`)。

## すぐ答えるしくみ

- 250 ms の間 (`--pause`) で、発話が終わる前に書き起こしを始め、チャットのモデルもそれで動き出します (`--speculate`)。話し終わるまで何も言わず、ツールも動かしません。話が続いたらそのターンは取り消します。
- 答えはモデルが書くそばから少しずつ話します。Supertonic 3 は Neural Engine で実時間の約 80 倍の速さです。
- よく言う言葉 (「ちょっと待ってね」) は一度だけ合成してディスクに置きます。システムプロンプトとツールはモデルのキャッシュに残します。

## コードで見るところ

汎用の部分はライブラリにあります。ツールを呼ぶ会話は `ai/agent`、聞いて話すのは `ai/agent/voice`。サンプルが足すのはプロンプト、ツール、近道だけです。チャットのモデルは速さのために 8 GB の機械と同じものを選びます:

```go
var (
	transcribe = speech.Transcribe("transcribe")
	chatModel  = text.Chat("chat").As(8)
	speak      = speech.Speak("supertonic-3")
)

a.agent = agent.New(chat, agent.Config{
	System:      Profile{Name: c.User, Place: c.Place, About: c.About}.prompt(),
	Tools:       a.tools.List(),
	ResetAfter:  c.Reset,
	MaxMessages: c.History,
})
```

## 注意

- Supertonic 3 は OpenRAIL-M です。その使用制限は、作ったものにも及びます。
- 話しているあいだはマイクを聞きません。`--barge-in` で名前を呼べば止められますが、ヘッドホンなしでは自分の声を聞いてしまいます。
- 発話はすべて Whisper を通ります (名前は書き起こしから探します)。
- 天気とニュースにはネットワークが要ります。

[README](https://github.com/shibukawa/bonsaiai/blob/main/samples/voice-agent/README.ja.md) · [ソース](https://github.com/shibukawa/bonsaiai/tree/main/samples/voice-agent)
