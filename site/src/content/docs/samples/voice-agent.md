---
title: voice-agent
description: A small Japanese voice assistant called by its name — the time, timers, the weather, the news and Wikipedia.
sidebar:
  order: 2
---

A small voice assistant that answers aloud when called by its name, 「コダマ」 (「コダマ、今何時？」, 「ねえコダマ、明日の天気は？」). It tells the time, sets timers, reads the weather ([Open-Meteo](https://open-meteo.com)), NHK's news headlines and Wikipedia; other questions the chat model answers itself. It speaks Japanese.

```
mic → vad → transcribe → name? → shortcut (time, timers) ──────────→ speech → speaker
                                └→ chat model ⇄ tools → sentences ─┘
```

## Models

| Model | Use |
|---|---|
| Whisper large-v3-turbo | transcription |
| LFM3-1.7B | chat with tool calls |
| Supertonic 3 | speech (OpenRAIL-M) |

About 7.5 GB to download on a Mac. The sample has been run on Apple's Neural Engine; the samples' table lists no AMD download for it.

## Run

```sh
cd samples
go run ./voice-agent models prepare           # once: download, convert, compile
go run ./voice-agent                          # listen to the microphone until Ctrl-C
go run ./voice-agent --place 大阪 --user 太郎さん --about "経済のニュースに関心がある"
go run ./voice-agent run talk.wav             # a recording, at a microphone's pace
go run ./voice-agent ask 明日の天気は？        # one request as text, answered aloud
go run ./voice-agent ask --text 今日のニュース # answered in text (the chat model alone)
```

- Say 「コダマ、…」. For 8 seconds after it has spoken (`--follow`), the next request needs no name.
- The time, the date, timers and 「会話をリセットして」 are answered without the model (`--no-shortcuts` sends them to it).
- The conversation is forgotten after 5 minutes without a request (`--reset`) and keeps only the last few turns (`--history`).

## How it answers soon

- A pause of 250 ms (`--pause`) starts the transcription before the utterance has ended, and the chat model starts on it too (`--speculate`). Nothing is said and no tool runs until the speaker has finished; if they go on, the turn is cancelled.
- The answer is spoken a piece at a time as the model writes it. Supertonic 3 speaks about 80 times faster than real time on the Neural Engine.
- Phrases said often (「ちょっと待ってね」) are synthesized once and kept on disk. The system prompt and tools stay in the model's cache.

## In the code

The general parts are in the library: the conversation with tool calls is `ai/agent`, listening and speaking `ai/agent/voice`. The sample adds only its prompt, tools and shortcuts. The chat model is picked as an 8 GB machine would, for speed:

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

## Notes

- Supertonic 3 is under OpenRAIL-M: its use restrictions hold for what you make with it.
- The microphone is muted while it speaks. `--barge-in` lets its name stop it, but without headphones it hears itself.
- Every utterance goes through Whisper: the name is found in the transcripts.
- The weather and the news need the network.

[README](https://github.com/shibukawa/bonsaiai/blob/main/samples/voice-agent/README.md) · [source](https://github.com/shibukawa/bonsaiai/tree/main/samples/voice-agent)
