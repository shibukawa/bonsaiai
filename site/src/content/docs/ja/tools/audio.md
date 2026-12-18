---
title: bonsaiai-audio
description: NPU で書き起こし、音声合成、文からの音楽と効果音、音高と音符 (MIDI)。
sidebar:
  order: 5
---

:::note[最初に動かす前に]
このコマンドは、モデルを **bonsaiaid** の中で動かします。Bonsai AI Engine のすべてのコマンドで共有する、ユーザーごとのサービスで、要るときにコマンドが起動します。コマンドを一度だけ入れてください。Mac と Linux は Homebrew、Windows は [リリース](https://github.com/shibukawa/bonsaiai/releases/latest) のインストーラー (`.msi`)、または Go で:

```sh
brew install shibukawa/tap/bonsaiai                       # Mac、Linux
go install github.com/shibukawa/bonsaiai/cmd/...@latest   # または Go で
```

ほかの入れ方と NPU のドライバーは [インストール](/bonsaiai/ja/install/) に。
:::

音声と音を、聞く方向にも作る方向にも。音声ファイルは WAV、MP3、FLAC、Ogg (Opus と AAC は OS のコーデックで) を、拡張子で選んで読み書きします。

```sh
bonsaiai-audio transcribe talk.wav                    # Cohere Transcribe 2.0、14 言語
bonsaiai-audio transcribe -m whisper --timestamps talk.wav   # Whisper: 99 言語、時刻、--translate
bonsaiai-audio tts --lang ja -o hello.wav "こんにちは"   # 8 GB は Supertonic 3、16 GB から LFM3-Audio-2B
bonsaiai-audio generate "disco funk"                  # 音楽。作りながら鳴らす
bonsaiai-audio generate --notes melody.mid -o song.wav "jazz piano"
bonsaiai-audio generate -m sfx --duration 20s "Rain on a tin roof."   # 効果音
bonsaiai-audio pitch voice.wav                        # 16 ms ごとの F0 を CSV で
bonsaiai-audio notes --midi song.mid song.wav         # どんな楽器の音符も MIDI に
```

## よく使うフラグ

| コマンド | フラグ | すること |
|---|---|---|
| 全部 | `-m NAME` | モデル、用途、系統 (`transcribe`、`whisper`、`speech`、`sfx`) |
| `transcribe` | `-l CODE`、`--translate`、`--timestamps` | 言語。何語でも英語の文に、区切りごとの時刻 (Whisper) |
| `tts` | `--lang`、`--voice female\|male`、`-o FILE` | 話し方と書き出し先 |
| `generate` | `-o FILE`、`--play`、`--duration 10s`、`--seed N` | 書き出し先、長さ、同じものをもう一度 |
| `generate` (音楽) | `--notes MIDI`、`--continue FILE`、`--drums auto\|on\|off` | MIDI の音符を弾く、録音の続きを作る |
| `generate -m sfx` | `--duration 1m`、`--steps N` | Mac、Snapdragon、AMD で 60 秒まで (Intel は 30 秒)。30 秒までは 100 ステップ、それより長いと 50。少ないほど速い |
| `notes` | `--midi FILE.mid`、`--json` | ピッチベンドつきの MIDI か JSON で書く |

音楽のスタイルは文と録音を混ぜられます: `bonsaiai-audio generate "jazz@2" "bossa nova"`、`bonsaiai-audio generate song.wav`。Magenta RealTime の重みは CC-BY 4.0 なので、音楽を使うところに "Magenta RealTime 2 by Google DeepMind" と書きます。

## NPU ごと

- **Mac**: どれも macOS 27 (Core AI)。音楽は M1 で実時間の約 1.4 倍の速さ、効果音 30 秒は M3 で 100 ステップ約 3 分。
- **AMD**: 書き起こし、音声合成、効果音は NPU。音楽はデコーダーが NPU、言語モデルが CPU。音高と音符は CPU (ONNX Runtime があればそれで)。
- **Snapdragon X**: どれも Hexagon NPU で。Snapdragon X2 Plus で、Whisper は 27.7 秒の英語を 0.83 秒で読み、音楽は実時間の 2.7 倍、LFM3-Audio は 3 倍、Supertonic 3 は 20 倍の速さで話します。初回はそれぞれコンパイルします (数分。効果音は約 1 時間半)。
- **Intel**: 未確認。

ほかのすべて: [USAGE_AUDIO.ja.md](https://github.com/shibukawa/bonsaiai/blob/main/USAGE_AUDIO.ja.md)
