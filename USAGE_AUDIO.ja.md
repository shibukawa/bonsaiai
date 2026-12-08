# 音声のコマンド (bonsaiai-audio)

[English](USAGE_AUDIO.md)

`bonsaiai-audio` は、音楽と効果音の生成 (`generate`)、読み上げ (`tts`)、書き起こし (`transcribe`)、音高 (`pitch`)、音符 (`notes`) を NPU で行います。どれも初回にモデルを落として自分で変換します。選べるモデルは `bonsaiai-audio models` で出ます。手元にないモデルを落とす前に、ダウンロードとディスクに要る量を出し、ターミナルなら続けるかを聞きます (`-y` で聞かずに進みます。ターミナルでない、スクリプトからの実行では出すだけです)。コマンドはアプリ向けのライブラリ `ai` のデモです ([docs/app-api.md](docs/app-api.md)。音楽、効果音、音高、音符は `ai/sound`、読み上げと書き起こしは `ai/speech`)。動かす前に足りないものだけを準備し、コンパイルしたプログラムは BonsaiAI の利用者のキャッシュに置きます (`--cache` はありません)。モデルの作り方や動かし方を変えるフラグ (`--format`、`--text-format`、`--dit-format`、`--cpu`、`--device`、`--threads`) は、元のモデルとは別に準備する、そのモデルだけのモデルになります。

Mac では Core AI を通して Neural Engine で動かすだけなので、macOS 27 が要ります (macOS 26 以前では、そう書いたエラーで止まります)。モデルは Core AI 向け (モデルのディレクトリの書き出し `NAME.coreai` に `.aimodel`、bonsaiai-chat や bonsaiai-image と同じ) に変換し、コンパイルした結果は Core AI が自分のキャッシュに持つので、2 回目からの読み込みは 0.1 秒です ([docs/design/audio-models.ja.md](docs/design/audio-models.ja.md))。`--cpu` は確かめ用に、Core ML の書き出しを CPU のインタプリタで動かします。

AMD の NPU (Ryzen AI 300 以降) では、どのモデルも IRON の書き出し (`tools/amd`) で動きます。初回は、取得元になければ自分で書き出し (IRON の環境は [INSTALL_AMD.ja.md](INSTALL_AMD.ja.md) のとおり)、書き戻す取得元に置きます。書き起こし、読み上げ、効果音は NPU で、音楽は復号器が NPU、言語モデルが CPU です。`pitch` と `notes` は CPU で動きます。

音声ファイルを読み書きするところ (スタイルの録音、`--continue`、`transcribe`、`pitch`、`notes`、`generate` と `tts` の `-o` は拡張子で) は、次の形式を扱えます。WAV、MP3 (`.mp3`)、FLAC (`.flac`)、読むだけの Ogg Vorbis は Go で読み書きし、ブラウザやスマートフォンの録音である Ogg (`.ogg`、`.opus`) や WebM (`.webm`) の Opus と ADTS (`.aac`) や M4A (`.m4a`) の AAC は、その機械のコーデックを使います (macOS は AudioToolbox、Windows は Media Foundation、Linux は libopus と libavcodec か libfdk-aac。無い機械では、何を入れればよいかを言って止まります)。`-o -` は WAV を標準出力に書きます。音楽と効果音は、WAV ならできたそばから書き、ほかの形式は最後にまとめて符号化します。

## 音楽 (Magenta RealTime 2)

`go run ./cmd/bonsaiai-audio generate "disco funk"` は Magenta RealTime 2 small で、文で指定した曲調の 48 kHz ステレオの音楽を作り、そのままスピーカーで鳴らします (`-o out.wav` でファイルに)。M1 で実時間の約 1.4 倍の速さです。重みは CC-BY 4.0 なので、使うときは「Magenta RealTime 2 by Google DeepMind」と表示してください。

- 録音の曲調: `song.wav`
- 曲調の混ぜ合わせ: `"jazz@2" "bossa nova"`
- MIDI の音符: `--notes melody.mid`
- 録音の続き: `--continue intro.wav`
- 鳴らしながらファイルにも書く: `--play -o out.wav`、標準出力に流す: `-o -`

初回はモデルの全部を準備します。曲調の音声の側と SpectroStream の符号化器 (`--continue` 用) もいっしょなので、あとで録音の曲調や続きを使うときに、ダウンロードも変換も要りません。

AMD の NPU では、SpectroStream の復号器が `tools/amd/iron_magenta.py` のグラフで、言語モデルと MusicCoCa は CPU で動きます。初回は、取得元に書き出し (`magenta-realtime-2-small.amd-npu2`) がなければ IRON で復号器を書き出します (約 15 秒)。Ryzen AI 9 365 で実時間の約 0.9 倍 (12 秒を 12〜13 秒。CPU の言語モデルが 40 ms のフレームに 36 ms、その横で NPU の復号器)、約 2.6 GB (プロセス 1.9 GB、NPU 0.65 GB。8 秒の音楽) です。

## 効果音 (MOSS-SoundEffect)

同じ `generate` に `-m sfx` を付けると MOSS-SoundEffect v2.0 (Apache-2.0) で、英語か中国語の説明から 48 kHz の効果音を作ります。Mac、Snapdragon 機、AMD の NPU では最長 60 秒 (30 秒を超える音は 60 秒の窓で作り、ステップの既定は 50)、Intel の NPU と CPU では最長 30 秒です。文の符号器 (Qwen3-1.7B)、DiT (1.3B)、DAC の復号がすべて NPU で動き、M3 でカードの 100 ステップなら 30 秒以下の音に約 3 分、60 秒の音は 50 ステップで約 4 分です。Mac と Snapdragon 機では、60 秒の窓は初めて使うときにプログラムをコンパイルします (M3 で約 7 分、Snapdragon X2 Plus で約 14 分。X2 Plus では 45 秒の音が 50 ステップで 3 分 30 秒)。マシンのメモリで、16 GB 以上は文の符号器が fp16 のモデル、8 GB は lut8 のモデルを選びます (`-m moss-soundeffect:8gb` や `:16G` で明示)。

```bash
go run ./cmd/bonsaiai-audio generate -m sfx "A dog barking loudly in a park."
go run ./cmd/bonsaiai-audio generate -m sfx --duration 20s --steps 50 "Rain on a tin roof."   # --steps 50 で半分の時間
go run ./cmd/bonsaiai-audio generate -m sfx --duration 1m "Waves on a beach."                  # 60 秒の窓、50 ステップ
```

AMD の NPU では、文の符号器、DiT、DAC の復号器が `tools/amd/iron_moss_sfx.py` と `iron_moss_dac.py` のグラフで動きます (DiT の行列積は bfp16、文の符号器は bf16、`moss-soundeffect:8g` では 8 ビット。復号器の Snake は、Intel の NPU の版と同じく sin を級数で計算する float32 のカーネル)。初回は、取得元に書き出し (`moss-soundeffect-v2.0.amd-npu2`) がなければ IRON で書き出します (IRON のカーネルが揃っていれば約 30 秒)。Ryzen AI 9 365 で 1 ステップ 2.1 秒、復号器は 5 秒の音に 1.7 秒 (5 秒の音を 8 ステップで 16 秒)、約 5 GB です。60 秒の窓を持つ書き出し (`--frames 1500 3000`) なら最長 60 秒で、1 ステップ 4.3 秒 (60 秒の音を 50 ステップで約 3 分半)、初めて使うときのコンパイルはありません。

## 読み上げ (LFM3-Audio-2B)

`go run ./cmd/bonsaiai-audio tts --lang ja -o out.wav こんにちは` は LFM3-Audio-2B (`-m speech`) で文章を読み上げます。詳しくは [CHAT.ja.md](CHAT.ja.md) の 5 節にあります。

AMD の NPU では `tools/amd/iron_lfm3speech.py` の書き出しで動きます。文のモデル (8 ビット、最後の隠れ状態を出す)、depthformer の MaskGIT の 1 回、codec の復号器がそれぞれ NPU のプログラムで、符号の抽選と逆 STFT はホストです。初回は、取得元に書き出し (`lfm3-audio-2b-tts.amd-npu2`) がなければ IRON で書き出します (IRON のカーネルが揃っていれば約 1 分)。Ryzen AI 9 365 で実時間の約 0.8 倍 (英語の 6.4 秒を 8.1 秒。80 ms のフレームごとに文のモデル 68 ms、depthformer の 3 回で 30 ms。書き出しの版 5 からは depthformer を CPU で動かす: `depth-cpu.mlpackage`)、約 2.8 GB です。

## 書き起こし (Cohere Transcribe 2、Whisper)

`go run ./cmd/bonsaiai-audio transcribe speech.wav` は Cohere Transcribe 2.0 (Apache-2.0) で音声を書き起こします。16 GB からは 2B のモデル、8 GB では 450M の nano です (`-m cohere-transcribe:2.0-nano` や `-m cohere-transcribe:2.0` で選べます)。初回にチェックポイントを落として変換します。14 言語 (アラビア語、中国語、オランダ語、英語、フランス語、ドイツ語、ギリシャ語、イタリア語、日本語、韓国語、ポーランド語、ポルトガル語、スペイン語、ベトナム語) を扱い、`-l ja` で言語を指定します (指定しなければモデルに任せます)。M3 で 2B は 24.7 秒の日本語を 0.8 秒、nano は 0.4 秒で書き起こしました。30 秒を超える音声は静かなところで 35 秒以下に切ります。翻訳とタイムスタンプはありません。

`-m whisper` で Whisper large-v3-turbo を使います。99 言語、`--translate` (英語へ)、`--timestamps` が使えます。初回にチェックポイントを落として変換します。M3 で 30 秒の窓を 0.6 秒で読み、65 秒の日本語を 4 秒で書き起こしました。`-l ja`、`--translate`、`--timestamps` が使えます。

AMD の NPU (Ryzen AI 300 以降) では、Whisper は `tools/amd/iron_whisper.py` の 2 つのグラフ (窓ごとの符号器と、1 トークンずつの復号器。復号器の KV キャッシュは NPU に置きます) で動きます。初回は、取得元に書き出し (`whisper-large-v3-turbo.amd-npu2`) がなければ、チェックポイントを落として IRON で書き出します (IRON のカーネルが揃っていれば約 20 秒。IRON の環境は [INSTALL_AMD.ja.md](INSTALL_AMD.ja.md) のとおり、`BONSAIAI_IRON_ENV`)。Ryzen AI 9 365 で、30 秒の窓の符号器が 0.84 秒、復号が 1 秒に 51 トークンで、88 秒の英語を 9 秒で書き起こしました (NPU の固定メモリとプロセスで約 2.1 GB)。`-m DIR` で書き出したディレクトリを動かせます。

Cohere Transcribe も同じように `tools/amd/iron_cohere_asr.py` の 2 つのグラフで動きます。符号器の最初の畳み込み (subsampler) は CPU で回します。NPU ではまだ測っていません (`cohere-transcribe-2.0-nano.amd-npu2`、`cohere-transcribe-2.0.amd-npu2`)。

## 音高と音符 (SwiftF0、Basic Pitch)

`go run ./cmd/bonsaiai-audio pitch voice.wav` は SwiftF0 で声や楽器の音高を 16 ms ごとに、`go run ./cmd/bonsaiai-audio notes --midi song.mid song.wav` は Basic Pitch で音符を MIDI に出します。どちらも ONNX で配られるモデルで、`internal/onnx` が静的な部分を NPU のプログラムにします。AMD の機械では CPU で動きます ([USAGE_IMAGE.ja.md](USAGE_IMAGE.ja.md) の物の検出の節と同じく、ONNX Runtime があればそれを使います)。
