---
title: interpreter
description: マイクか録音の音声を、別の言語の音声に通訳する。
sidebar:
  order: 1
---

マイクか録音の音声を、別の言語の音声に通訳します。日本語は英語に、ほかの言語は日本語に (指定した言語にも)。1 文を話しているあいだに、次の文の書き起こしと翻訳が進みます。

```
mic → vad → transcribe → heard → commands → translate → said → speech → out
```

`transcribe`、`translate`、`speech` が NPU のモデルで、ほかは数行の Go です。`vad` は音の大きさで発話を切り分け、`heard` と `said` は通ったものを表示し、`commands` は話しかけたコマンドを拾います。

## モデル

| モデル | Apple | AMD |
|---|---|---|
| Whisper large-v3-turbo (書き起こし) | 1.6 GB | 1.5 GB |
| PLaMo 3 Translate 2B (翻訳) | 5.8 GB | 2.4 GB |
| LFM3-Audio 2B TTS (音声合成) | 4.0 GB | 2.8 GB |
| **ダウンロード** | **11.4 GB** | **6.6 GB** |

16 GB の機械の場合です (`interpreter models` でこの機械の値が出ます)。いっしょに動かすと約 7.5 GB。M3 では、5 秒の日本語の文が 5.3 秒で 4.9 秒の英語の音声になりました。

## 動かす

```sh
cd samples
go run ./interpreter models prepare              # 先に落として、変換して、コンパイルする (約 11 GB)
go run ./interpreter run talk.wav                # 録音を日本語から英語へ、スピーカーで
go run ./interpreter run --mic                   # マイク。Ctrl-C か「終わり」まで
go run ./interpreter say こんにちは               # 1 つの文を翻訳して話す
go run ./interpreter run talk.wav -o english.wav # スピーカーでなく WAV ファイルに
```

- `--to es` で通訳先の言語を、`-l ja` で話す言語を決められます。
- `--speed 1.3` で 30 % 速く (0.5〜2)、`--voice male`、`--no-commands`。
- `run --live` は録音をマイクの速さで流し、各段の遅れを見せます。`interpreter mics` で入力の一覧 (`--device 2`)。
- 話しかけるコマンド: 「変換、スペイン語」/ "switch to Spanish" で言語を変え、「終わり」/ "that's all" で終わります。

## コードで見るところ

モデルはメモリで選ばれる用途です。ほかの 2 つと並べるので、翻訳はアプリが自分で並びを決めています: 16 GB から 2B、32 GB から 8B:

```go
var (
	transcribe = speech.Transcribe("transcribe")
	translate  = text.Translate("translate").
			At(16, "plamo3translate:2b").
			At(32, "plamo3translate:8b")
	speak = speech.Speak("speech")
)
```

流れは `ai/flow` の 1 行です。`flow.Keep(4)` で、話す処理が最大 4 文遅れて追いかけます:

```go
app := ai.NewApp("interpreter")
app.From(n.mic).To(vad).To(n.hear).To(heard).To(commands).To(n.trans).To(said).To(n.say, flow.Keep(4)).To(n.out)
```

`say` は同じモデルを 1 回きりの呼び出しとして使います: `ai.NewCall(...).Then(translate).Then(speak)`。[ライブラリ](/bonsaiai/ja/library/)も見てください。

## 注意

- Mac ではターミナルのアプリにマイクの許可が要ります。最初の `--mic` で macOS が聞きます。
- スピーカーは [oto](https://github.com/ebitengine/oto)、マイクは [hwcamera](https://github.com/shibukawa/hwcamera) で、どちらも cgo を使いません。

[README](https://github.com/shibukawa/bonsaiai/blob/main/samples/interpreter/README.ja.md) · [ソース](https://github.com/shibukawa/bonsaiai/tree/main/samples/interpreter)
