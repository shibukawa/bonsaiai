---
title: Music and sound
description: ai/sound — music from text or audio styles, sound effects from a description, pitch and notes (MIDI).
sidebar:
  order: 4
---

`github.com/shibukawa/bonsaiai/ai/sound` makes and reads music and sounds.

| Use | Function | Returns | Model |
|---|---|---|---|
| Music | `sound.Music("music")` | `*sound.MusicGenerator` | Magenta RealTime 2 small (48 kHz stereo) |
| Sound effects | `sound.Effect("sfx")` | `*sound.EffectGenerator` | MOSS-SoundEffect v2.0 (48 kHz mono) |
| Pitch (F0) | `sound.Pitch("pitch")` | `*sound.PitchDetector` | SwiftF0 |
| Notes | `sound.Notes("notes")` | `*sound.NoteTranscriber` | Basic Pitch |

## Music

A style is made from texts and recordings, mixed by weight; the music of that style then comes as a stream, while it is made (about 1.4 times faster than real time on an M1).

```go
m, err := music.Get(ctx, rt) // music = sound.Music("music")
style, err := m.Style(ctx,
	sound.Style{Text: "disco funk"},
	sound.Style{Text: "string quartet", Weight: 0.5})
stream, stats := m.Generate(ctx, sound.MusicOptions{Codes: style.Codes, Duration: 30 * time.Second})
for c, err := range stream {
	if err != nil { break }
	play(c.Data) // interleaved stereo at sound.MusicRate
}
```

`MusicOptions` also plays a MIDI file's notes (`Notes`, from `sound.ReadMIDI`), goes on from a clip (`Continue`), and has `Seed`, `Temperature` and `Fade`. The weights are CC-BY 4.0: credit "Magenta RealTime 2 by Google DeepMind" where the music is used.

## Sound effects

```go
g, err := sfx.Get(ctx, rt) // sfx = sound.Effect("sfx")
s, err := g.Generate(ctx, "Rain on a tin roof.", sound.EffectOptions{Duration: 10 * time.Second})
// s.Samples, s.Rate
```

From an English or Chinese description, up to `g.MaxSeconds()`: 60 seconds on a Mac, AMD's NPU and Snapdragon (made in a window of 60 seconds, whose first load compiles a while), 30 elsewhere. `Steps` (default 100 over 30 seconds, 50 over 60) trades quality for time.

## Pitch and notes

```go
p, err := pitch.Get(ctx, rt)
track, err := p.Detect(ctx, pcm, sound.PitchOptions{}) // a frame every 16 ms, with a voicing confidence

n, err := notes.Get(ctx, rt)
list, err := n.Transcribe(ctx, pcm, sound.DefaultNotesOptions)
f, _ := os.Create("song.mid")
sound.WriteMIDI(f, list.Notes)
```

Both models are tiny (under 0.1 GB). On AMD they run on the CPU, which is faster for models this small; `Where()` tells where each one runs.

Reference: [pkg.go.dev ai/sound](https://pkg.go.dev/github.com/shibukawa/bonsaiai/ai/sound)
