---
title: Speech
description: ai/speech — transcription with Cohere Transcribe or Whisper, speech with Supertonic or LFM3-Audio, a voice activity detector, WAV in and out.
sidebar:
  order: 3
---

`github.com/shibukawa/bonsaiai/ai/speech` turns speech into text and text into speech.

| Use | Function | Returns | Default model |
|---|---|---|---|
| Transcription | `speech.Transcribe("transcribe")` | `*speech.Transcriber` | Cohere Transcribe 2.0 (nano on 8 GB) |
| Speech | `speech.Speak("speech")` | `*speech.Speaker` | Supertonic 3 on 8 GB, LFM3-Audio-2B from 16 GB |

Whisper large-v3-turbo is there by name (`speech.Transcribe("whisper")`) for what Cohere's model does not do: 99 languages, timestamps, translation into English.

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
| `Language` | `ja`, `en`, …; empty lets the model tell. Cohere Transcribe takes 14 (ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh) and another is an error |
| `Translate` | Write English whatever the language: Whisper only (Cohere's model refuses it; transcribe, then translate) |
| `MaxTokens` | Most tokens per window |

Any length works: Whisper reads 30 seconds at a time, Cohere Transcribe cuts long audio at its quietest points into pieces of up to 35 seconds.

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
