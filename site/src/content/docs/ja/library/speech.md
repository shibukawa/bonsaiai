---
title: 音声
description: ai/speech — Cohere Transcribe か Whisper の書き起こし、Supertonic か LFM3-Audio の音声合成、発話の検出 (VAD)、WAV の読み書き。
sidebar:
  order: 3
---

`github.com/shibukawa/bonsaiai/ai/speech` は、話し声を文字に、文字を話し声にします。

| 用途 | 関数 | 返すもの | 既定のモデル |
|---|---|---|---|
| 書き起こし | `speech.Transcribe("transcribe")` | `*speech.Transcriber` | Cohere Transcribe 2.0 (8 GB では nano) |
| 音声合成 | `speech.Speak("speech")` | `*speech.Speaker` | 8 GB では Supertonic 3、16 GB から LFM3-Audio-2B |

Cohere のモデルにできないこと (99 言語、時刻つきの区切り、英語への翻訳) には、名前で Whisper large-v3-turbo を使えます (`speech.Transcribe("whisper")`)。

## 書き起こす

書き起こしは 16 kHz、モノラル、[-1, 1] の値を読みます (`speech.TranscribeRate`)。`ReadWAV` は WAV ファイルをその形に変えます。

```go
var stt = speech.Transcribe("transcribe")
// ... plan.Run、app.Open のあと:
t, err := stt.Get(ctx, rt)

data, _ := os.ReadFile("talk.wav")
pcm, err := speech.ReadWAV(data, speech.TranscribeRate)
res, err := t.Transcribe(ctx, pcm, speech.TranscribeOptions{Language: "ja"})
fmt.Println(res.Text)
for _, s := range res.Segments { ... } // 時刻つきの区切り
```

| `TranscribeOptions` のフィールド | すること |
|---|---|
| `Language` | `ja`、`en` など。空ならモデルが判断。Cohere Transcribe は 14 言語 (ar、de、el、en、es、fr、it、ja、ko、nl、pl、pt、vi、zh) で、それ以外はエラー |
| `Translate` | 言語によらず英語で書く: Whisper だけ (Cohere のモデルは断る。書き起こしてから翻訳する) |
| `MaxTokens` | 1 つの窓あたりの最大トークン |

長さに制限はありません。Whisper は 30 秒ずつ、Cohere Transcribe は長い音声を一番静かなところで最大 35 秒に切って読みます。

## 話す

```go
s, err := tts.Get(ctx, rt) // tts = speech.Speak("speech")
a, err := s.Speak(ctx, "こんにちは。今日はいい天気ですね。", speech.SpeakOptions{Language: "ja"})
f, _ := os.Create("hello.wav")
speech.WriteWAV(f, a.Samples, a.Rate)
```

`SpeakOptions` には `Language`、`Voice` (`female`、`male`)、声を再現する `Seed`、話す速さを変えられるモデル向けの `Speed` があります。

## マイクから

マイクの音は VAD で発話に切り、ストリームで流します。どの段も、前の段から最初のかたまりが来た時点で動き始めます。

```go
utterances := speech.NewVAD(speech.VADOptions{}).Detect(ctx, mic) // mic: 16 kHz の flow.Stream[[]float32]
texts := t.TranscribeStream(ctx, utterances, speech.TranscribeOptions{})
audio := s.SpeakStream(ctx, texts, speech.SpeakOptions{})
for c, err := range audio {
	if err != nil { break }
	play(c.Data) // s.Rate() のサンプル
}
```

VAD は部屋の雑音に対する大きさで判定します。`VADOptions` で、発話を終える無音の長さ (`Hangover`、600 ms)、残す最短と最長の発話を調整できます。`speech.Chunks` は録音をストリームにするので、マイクなしで同じ流れを試せます。マイクそのものはライブラリに入っておらず、サンプルは [hwcamera](https://github.com/shibukawa/hwcamera) から取っています。

リファレンス: [pkg.go.dev ai/speech](https://pkg.go.dev/github.com/shibukawa/bonsaiai/ai/speech)
