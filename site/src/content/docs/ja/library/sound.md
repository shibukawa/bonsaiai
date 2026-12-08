---
title: 音楽とサウンド
description: ai/sound — 文や音の雰囲気からの音楽、説明からの効果音、音高と音符 (MIDI)。
sidebar:
  order: 4
---

`github.com/shibukawa/bonsaiai/ai/sound` は、音楽や音を作り、読み取ります。

| 用途 | 関数 | 返すもの | モデル |
|---|---|---|---|
| 音楽 | `sound.Music("music")` | `*sound.MusicGenerator` | Magenta RealTime 2 small (48 kHz ステレオ) |
| 効果音 | `sound.Effect("sfx")` | `*sound.EffectGenerator` | MOSS-SoundEffect v2.0 (48 kHz モノラル) |
| 音高 (F0) | `sound.Pitch("pitch")` | `*sound.PitchDetector` | SwiftF0 |
| 音符 | `sound.Notes("notes")` | `*sound.NoteTranscriber` | Basic Pitch |

## 音楽

文や録音から、重みをつけて混ぜたスタイルを作ります。そのスタイルの音楽は、作られるそばからストリームで届きます (M1 で実時間の約 1.4 倍の速さ)。

```go
m, err := music.Get(ctx, rt) // music = sound.Music("music")
style, err := m.Style(ctx,
	sound.Style{Text: "disco funk"},
	sound.Style{Text: "string quartet", Weight: 0.5})
stream, stats := m.Generate(ctx, sound.MusicOptions{Codes: style.Codes, Duration: 30 * time.Second})
for c, err := range stream {
	if err != nil { break }
	play(c.Data) // sound.MusicRate の、左右交互のステレオ
}
```

`MusicOptions` では、MIDI ファイルの音符を弾かせる (`Notes`、`sound.ReadMIDI` で読む)、録音の続きを作る (`Continue`)、`Seed`、`Temperature`、`Fade` も指定できます。重みは CC-BY 4.0 なので、使う場所で "Magenta RealTime 2 by Google DeepMind" と表示してください。

## 効果音

```go
g, err := sfx.Get(ctx, rt) // sfx = sound.Effect("sfx")
s, err := g.Generate(ctx, "Rain on a tin roof.", sound.EffectOptions{Duration: 10 * time.Second})
// s.Samples、s.Rate
```

英語か中国語の説明から、最大 `g.MaxSeconds()` 秒: Mac、AMD の NPU、Snapdragon では 60 秒 (60 秒の窓で作り、その初回の読み込みはしばらくコンパイル)、ほかは 30 秒。`Steps` (既定は 30 秒まで 100、60 秒で 50) で質と時間を引き換えにできます。

## 音高と音符

```go
p, err := pitch.Get(ctx, rt)
track, err := p.Detect(ctx, pcm, sound.PitchOptions{}) // 16 ms ごとの音高と、声のある確からしさ

n, err := notes.Get(ctx, rt)
list, err := n.Transcribe(ctx, pcm, sound.DefaultNotesOptions)
f, _ := os.Create("song.mid")
sound.WriteMIDI(f, list.Notes)
```

どちらもとても小さなモデル (0.1 GB 未満) です。AMD では、この大きさなら速い CPU で動かします。どこで動くかは `Where()` でわかります。

リファレンス: [pkg.go.dev ai/sound](https://pkg.go.dev/github.com/shibukawa/bonsaiai/ai/sound)
