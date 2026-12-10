---
title: ライブラリ
description: Go のパッケージ ai — アプリが使うモデルを宣言し、NPU 向けに準備し、つないで流す。
sidebar:
  label: 概要
  order: 0
---

:::caution[まだ固まっていません]
Go の API は v0 です。名前や引数はまだ変わります。
:::

パッケージ `github.com/shibukawa/bonsaiai/ai` は、モデルを組み合わせるアプリのためのものです。アプリは使うモデルを宣言し、先に準備 (ダウンロード、変換、NPU 向けのコンパイル) しておき、動かすときはネットワークも変換もなしで動かします。キャッシュはコマンドと共有で、片方が準備したモデルはもう片方でもそのまま使えます。

```sh
go get github.com/shibukawa/bonsaiai
```

## 宣言して、準備して、動かす

```go
// 名前は用途、系統、モデル (bonsaiai-chat models と同じ)
var (
	stt = speech.Transcribe("transcribe")
	tr  = text.Translate("translate").
		At(16, "plamo3translate:2b"). // 16 GB 以上の機械では 2B
		At(32, "plamo3translate:8b")  // 32 GB からは 8B
	tts = speech.Speak("speech")

	app = ai.NewApp("interpreter", stt, tr, tts)
)

// 準備: Plan は何も落とさない。Run が実際に準備する
plan, err := app.Plan(ctx)
fmt.Println(plan.DownloadBytes(), plan.MemoryGB(), plan.Licenses())
err = plan.Run(ctx, func(p ai.Progress) { fmt.Println(p.Use, p.Stage, p.Message) })

// 実行: 準備していないモデルは ai.ErrNotPrepared
rt, err := app.Open(ctx)
defer rt.Close()
t, err := stt.Get(ctx, rt)
res, err := t.Transcribe(ctx, pcm16k, speech.TranscribeOptions{})
```

## パッケージ

| パッケージ | 入っているもの | ページ |
|---|---|---|
| `ai/text` | チャット (ツール、JSON の答え、画像)、翻訳、埋め込み、判断 | [テキスト](/bonsaiai/ja/library/text/) |
| `ai/imagegen` | プロンプトからの絵、参照画像からの編集 | [画像生成](/bonsaiai/ja/library/images/) |
| `ai/speech` | 書き起こし、音声合成、VAD、WAV | [音声](/bonsaiai/ja/library/speech/) |
| `ai/sound` | 音楽、効果音、音高、音符 (MIDI) | [音楽とサウンド](/bonsaiai/ja/library/sound/) |
| `ai/vision` | 深度、顔と頭の位置、物体、姿勢、OCR、ラベル、切り抜き | [ビジョン](/bonsaiai/ja/library/vision/) |
| `ai/flow` | モデルのつなぎ方: 1 回ずつ、ストリーム、ネットワーク | [Flow](/bonsaiai/ja/library/flow/) |
| `ai/agent`、`ai/server` | ツールを使うエージェント、音声アシスタント。OpenAI の API、ACP | [エージェントとサーバー](/bonsaiai/ja/library/agents-and-servers/) |
| `ai/cli` | アプリにそのまま足せる `models` (一覧、download、prepare) と `status` のコマンド | 下 |

## メモリを節約する書き方

- **メモリで選ぶ並び。** 用途はその機械で単独で動く一番大きなモデルを選びます。いくつも使うなら、主役は大きく、ほかは小さく (`At(gb, name)`、`As(gb)`)。
- **ひとつずつ。** `use.Release(rt)` でモデルを下ろします。`app.InTurns(a, b)` と書くと、同時には動かない 2 つとして、計画は大きい方だけを数えます。
- **先に準備。** アプリの実行中には何も落とさず、コンパイルもしません。`APP models prepare` で先に済ませ、足りなければ起動時に名前を挙げて止まります。

## アプリのコマンドライン

`ai/cli` は、モデルを準備するコマンドと NPU を見るコマンドをアプリに足します。コマンドラインのライブラリには依存しません (`cli.Run(ctx, app, os.Args[1:])`。kong なら `ai/cli/konghelper`)。

```sh
myapp models            # モデル、いっしょに動かすときの量、この機械にある量
myapp models download   # 落として変換する (NPU は要らない)
myapp models prepare    # NPU 向けのコンパイルまで
myapp status            # NPU と、それを使っているもの
```

## モデルはどこで動くか

macOS と Linux では、モデルは既定で `bonsaiaid` の中で動きます。ユーザーごとのサービスで、その機械の Bonsai AI Engine のプログラムすべてが共有します。アプリのコードは同じで、呼び出しはローカルのソケットを通り、NPU のコンパイル済みプログラムは 1 か所にまとまります。 アプリ自身のプロセスで動かすには、エンジンをインポートして (`import _ "github.com/shibukawa/bonsaiai/ai/engine"`。Mac でバイナリが約 26 MB 大きくなります) `BONSAIAI_DAEMON=off` にします。インポートしていないアプリは `off` でエラーになります ([USAGE_LIBRARY.ja.md](https://github.com/shibukawa/bonsaiai/blob/main/USAGE_LIBRARY.ja.md))。

その下のパッケージ `bonsaiai` は、NPU そのものを開いてコンパイル済みのプログラム (Core ML のパッケージ、OpenVINO IR、AMD のカーネル) を動かします。詳しくは [USAGE_LIBRARY.ja.md](https://github.com/shibukawa/bonsaiai/blob/main/USAGE_LIBRARY.ja.md)、[開発者ガイド](https://github.com/shibukawa/bonsaiai/blob/main/docs/developer-guide.ja.md)
