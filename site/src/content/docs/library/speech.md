---
title: Speech
description: ai/speech — transcription with Whisper, speech with LFM3-Audio, a voice activity detector, WAV in and out.
sidebar:
  order: 3
---

`github.com/shibukawa/bonsaiai/ai/speech` turns speech into text and text into speech.

| Use | Function | Returns | Default model |
|---|---|---|---|
| Transcription | `speech.Transcribe("transcribe")` | `*speech.Transcriber` | Whisper large-v3-turbo |
| Speech | `speech.Speak("speech")` | `*speech.Speaker` | LFM3-Audio-2B |

## Transcribe

The transcriber reads 16 kHz mono samples in [-1, 1] (`speech.TranscribeRate`); `ReadWAV` converts a WAV file to that rate.

```go
var stt = speech.Transcribe("transcribe")
// ... plan.Run, app.Open, then:
t, err := stt.Get(ctx, rt)

data, _ := os.ReadFile("talk.wav")
pcm, err := speech.ReadWAV(data, speech.TranscribeRate)
res, err := t.Transcribe(ctx, pcm, speech.TranscribeOptions{Language: "ja"})
fmt.Println(res.Text)
for _, s := range res.Segments { ... } // pieces with their times
```

| `TranscribeOptions` field | What it does |
|---|---|
| `Language` | `ja`, `en`, …; empty finds it in each 30 seconds |
| `Translate` | Write English whatever the language (Whisper's translate task) |
| `MaxTokens` | Most tokens per 30 seconds |

Any length works: it is read 30 seconds at a time (0.6 s a window on an M3).

## Speak

```go
s, err := tts.Get(ctx, rt) // tts = speech.Speak("speech")
a, err := s.Speak(ctx, "こんにちは。今日はいい天気ですね。", speech.SpeakOptions{Language: "ja"})
f, _ := os.Create("hello.wav")
speech.WriteWAV(f, a.Samples, a.Rate)
```

`SpeakOptions` has `Language`, `Voice` (`female`, `male`), `Seed` for a repeatable voice and `Speed` for models that pace their speech.

## Live audio

For a microphone, cut the sound into utterances with the VAD, then stream them through. Each stage starts as soon as the previous one gives a chunk.

```go
utterances := speech.NewVAD(speech.VADOptions{}).Detect(ctx, mic) // mic: flow.Stream[[]float32] at 16 kHz
texts := t.TranscribeStream(ctx, utterances, speech.TranscribeOptions{})
audio := s.SpeakStream(ctx, texts, speech.SpeakOptions{})
for c, err := range audio {
	if err != nil { break }
	play(c.Data) // samples at s.Rate()
}
```

The VAD decides by loudness against the room's noise; `VADOptions` tunes the silence that ends an utterance (`Hangover`, 600 ms), the shortest one kept and the longest. `speech.Chunks` turns a recording into a stream, for testing the same pipeline without a microphone. The microphone itself is not in the library: the samples take it from [hwcamera](https://github.com/shibukawa/hwcamera).

Reference: [pkg.go.dev ai/speech](https://pkg.go.dev/github.com/shibukawa/bonsaiai/ai/speech)
