# 音のモデル

[English](audio-models.md)

音のモデルはすべて 1 つのコマンド `bonsaiai-audio` (`generate`、`tts`、`transcribe`、`pitch`、`notes`、`list`) で動く。フラグとサブコマンドは [cli.md](cli.md)。チャットのモデル (LFM3-Audio、d1-Omni) への音声入力は [llm-models.md](llm-models.md) にあり、ここでは符号器だけをまとめる。

## 概要

| モデル (models.yaml) | 用途 | Apple (Core AI) | Intel | AMD (IRON) | メモリ (models.yaml) |
|---|---|---|---|---|---|
| `whisper-large-v3-turbo` (MIT) | 書き起こし | lut8、全部 NE | IR (int8)、OpenVINO の CPU でだけ確認 | 符号器と復号器のグラフ、復号器は q8 | apple 1.9 / amd 2.2 GB |
| `LFM3-Audio-2B-TTS` (LFM Open 1.0) | 読み上げ | 文のモデル lut8、depthformer と codec は fp16 | IR (int8)、CPU でだけ | 文のモデル q8、depthformer と codec はグラフ | apple 2.4 / amd 2.9 GB |
| `magenta-realtime-2-small` (CC-BY 4.0) | 音楽 | 全部 NE | IR、CPU でだけ | SpectroStream の復号器のグラフ。言語モデル、MusicCoCa、符号器は CPU | apple 1.0 / amd 2.7 GB |
| `MOSS-SoundEffect-v2.0` / `-lut8` (Apache-2.0) | 効果音 | 全部 NE (M1 と M3) | IR、CPU でだけ | 文の符号器、DiT、DAC のグラフ | apple 2.3 (2.2) / amd 5.0 GB |
| `swift-f0` (MIT) | 音高 (F0) | 全部 NE | IR、CPU でだけ | CPU (`device: {amd: cpu}`。ONNX Runtime か milcpu) | 0.06 GB |
| `basic-pitch` (Apache-2.0) | 音符、MIDI | 一部が NE の外 | IR、CPU でだけ | CPU (`device: {amd: cpu}`。ONNX Runtime か milcpu) | 0.07 GB |

- 「IR、CPU でだけ」: Intel のプログラムは書く (lut8 は `llm.IntelFormat` で int8 に読み替え) が、通しで確かめたのは OpenVINO の CPU (`BONSAIAI_BACKEND=openvino`) だけで、Intel の NPU の実機では動かしていない。[intel.md](intel.md)
- Magenta RT2 の重みは CC-BY 4.0。音楽を使うところに「Magenta RealTime 2 by Google DeepMind」と表示する
- SwiftF0 と Basic Pitch は ONNX でしか配られていない。公式とバイト単位で同じ Hugging Face のミラーから、リビジョンと sha256 で固定して取る (`internal/pitch` も sha256 を確かめる)

## バックエンド

### Apple: Core AI だけ

- Mac の `bonsaiai-audio` は Core AI だけを使う (macOS 27)。Core AI がなければ `errNoCoreAI` (「macOS 27 が要る」) で止まる。`BONSAIAI_BACKEND` が空、`coreml`、`coreai` のどれでも Core AI (`audioDevice`、`cmd/bonsaiai-audio/backend.go`)。[apple-coreai.md](apple-coreai.md)
- どのモデルもチェックポイントから Core AI のプログラムを直接書く (`.mlpackage` を経ない)。書き出しはチェックポイントの横の `NAME.coreai` (`llm.CoreAIExport`)、Intel の IR は `Dir/intel`
- Core ML は CPU のインタプリタのためだけに残す: `--cpu` と、ONNX Runtime のない機械の pitch と notes
- 読み上げの文のモデルの 1 トークンと 64 トークンのプログラムは、1 本の `.aimodel` の関数 2 つ (`chat.ConvertShared`)。重みはディスクにもキャッシュにも 1 回分 (2 部分で 0.81 + 0.82 GiB。Core ML では 4 本で 3.4 GB)
- Core AI は計算するユニットを選べないので `--decoder-on` はない
- Magenta では Core AI の方が Core ML の NE より CPU の参照に近い (言語モデルの KL 0.0000 と 0.0003 nats、一番ありそうなトークンの一致 300 のうち 297 と 295)

### AMD: モデルごとの IRON のグラフ

- 変換器は AMD のプログラムを書かないので、モデルごとに `tools/amd` の IRON の書き出しがある (`iron_whisper.py`、`iron_lfm3speech.py`、`iron_moss_sfx.py` と `iron_moss_dac.py`、`iron_magenta.py`、`iron_supertonic.py`)。詳細は `../amd-npu-models.md`、共通の IRON の部品は [amd.md](amd.md)
- AMD の NPU があり `BONSAIAI_BACKEND` が空か `amd`/`xdna`/`iron` なら AMD で動く (`onAMD`)。パッケージごとの `PrepareAMD` が、手元、取得元、なければ IRON で書き出して取得元へ書き戻す。鍵には models.yaml の sha256 の固定が要る (`chat.PinnedRecipe`)。`extends` は sha256 を引き継がないので、`MOSS-SoundEffect-v2.0-lut8` にも同じものを書いた
- `iron.GraphProgram` がグラフの書き出しを `runner.Program` にする: meta の `program` がプログラムの形を言い、詰めた行と列は入れるときに 0 で埋め、出すときに外す。そのためホストの道 (抽選、MaskGIT、CFG、チャンク) は Apple と Intel と同じ
- AMD の書き出しのないモデル (pitch、notes) は CPU になる (`chat.ConvertedDevice`)
- 取得元にある書き出し: whisper 1.81 GB、LFM3-Audio の読み上げ 3.13 GB、MOSS 6.3 GB (fp16) / 5.3 GB (lut8)、Magenta の復号器 0.09 GB、Supertonic 3 0.27 GB。[distribution.md](distribution.md)

## Whisper (`internal/llm/whisper`、`internal/transcribe`)

- 既定は `openai/whisper-large-v3-turbo` (809M)。`kotoba-tech/kotoba-whisper-v2.2` (日本語向けの蒸留、復号器 2 層) もリポジトリ名で指定すれば同じコードで動く。models.yaml には入れていない。長い音声で崩れる (HF の長い音声の方式でも同じ) ので、長い音声には turbo ([not-adopted/kotoba-whisper.md](../not-adopted/kotoba-whisper.md))

### プログラム (Apple / Intel)

| arch | 中身 |
|---|---|
| `whisper-encoder` | mel (1, 3000, 128) → 畳み込み 2 つ (kernel 3、2 つ目はストライド 2) を 3 フレームを並べた Linear 1 つで (ストライドは `reshape`) → pre-norm の 32 層 → (1, 1500, 1280) |
| `whisper-cross` | 復号器の全層のクロスの K/V を一度に (1, 160, 1500, 64)。ホストが `xk_N`/`xv_N` に分ける |
| `whisper` | 4 層の復号器。自分の KV キャッシュ (448)、クロスの K/V は入力、学習済みの位置は one-hot の `pos` (1, q, 448) と表の積 (gather なし)。語彙 51866 を lut のため 51872 に詰める (`blocks.LinearPadded`) |

- `decode.Session.SetInputF16`: 一度書いてステップ、印、巻き戻しの間そのままの入力 (クロスの K/V)
- `qchunk` (符号器の注意をクエリで分ける) の既定は 0: 0/300/500/750 行で 520/518/537/555 ms、出力は同じ。90 MB のスコアでも遅くならない

### AMD (`iron_whisper.py`)

- グラフ 2 つ: `encoder` (ログメル、conv1 と conv2、32 層、復号器 4 層のクロスの K/V) と `decoder` (1 トークン。自己注意の KV キャッシュとクロスの `xk{i}`/`xv{i}` はグラフの状態。トークンと位置の埋め込みはホストが足す)
- conv2 のストライド 2: ホストが conv1 の im2col を偶数のフレームを前、奇数を後ろに並べる。フレーム t は偶数の t、奇数の t、奇数の t−1 を読む (最後は状態に 1 行ずらして書く)
- 復号器: 重みは q8 (`--decoder bf16` で bf16。q8 の GEMV を K が 256 の倍数まで広げた)、MHA の `num_pipelines` 4 (cross の MHA が 4 層で 3.9 → 2.0 ms)、QKV を 1 つの GEMV に、残差は `linear_add`。logits の表は 52224 に詰める
- 符号器の行列積は MEDIUM (bfp16): 1 窓 0.84 秒 (HIGHEST 1.71 秒)、文は同じ
- 復号器の 1 トークンは重みを読む時間でなく演算の数で決まる: 演算 1 つに約 0.13〜0.15 ms の固定費

### ホスト

- 特徴 (`whisper.Features`、`FeaturesLong`) は WhisperFeatureExtractor と 2.7e-6 以内。長い音声はメルと下限を全体で取る (HF と同じ)
- トークナイザー: GPT-2 の ByteLevel の前処理。固定の 40 文とランダムな 3040 本で HF と違い 0
- 30 秒以下は `<|notimestamps|>` で 1 回。長い音声は transformers の長い音声の生成と同じタイムスタンプつきの窓 (`timestampRules` = `WhisperTimeStampLogitsProcessor`、`segments` = `_retrieve_segment`)。次の窓は最後に閉じた区切りの終わりから。30 秒で機械的に切ると文が抜けた
- 言語の指定がなければ `<|startoftranscript|>` の後のロジットで選ぶ
- AMD では `transcribe.PrepareAMD`。`programs` の interface が変換したプログラムと IRON を隠す

### 精度

- 符号器の fp16 は fp32 とコサイン 0.9978。層 20〜21 が無音の位置に注意の吸い込み先 (約 300) を作り、入力のわずかな誤差でどの位置がそうなるかが入れ替わる。HF を fp16 で動かしても同じ (0.9978) なので、fp16 そのものの誤差で NE の誤りではない。音声の位置は合っていて書き起こしは変わらない
- NE の数値の確かめ方: `TestEncoderOnDevice` (`internal/transcribe/device_test.go`、`BONSAIAI_TEST_WHISPER_REF`、`BONSAIAI_TEST_WHISPER_ENCODERS`、`BONSAIAI_TEST_WHISPER_LAYER` と `-layers N`)。NE、Core ML の CPU、HF を比べる
- 形式 (turbo、M3): LibriSpeech の dummy (73 本、481 秒) の WER は HF fp32 4.43 %、fp16 4.43 %、lut8 4.43 %、lut6 4.87 %。日本語 (`say` の 48 本) の CER は 3.60 / 3.60 / 3.74 / 3.94 %。**既定は lut8**
- AMD: 乱数の入力で符号器と IRON の参照のコサインは 0.9999 (8 層) → 0.99 (32 層) と広がるが、実際の音声は正しく書き起こす。88.3 秒の英語を 3 つの窓で同じ文と切れ目

### 数字

| 機械 | 結果 |
|---|---|
| M3 16 GB、Core AI | 初回 1 分 44 秒 (ダウンロード 33 秒、変換とコンパイル 1 分 06 秒)、2 回目から読み込み 0.1 秒。30 秒の窓 (符号器と交差) 0.53〜0.56 秒。生成 1 秒 244〜258 トークン。英語の `say` の音声: 5.6 秒を 0.70 秒 (実時間の 8 倍)、71.8 秒を 2.95 秒 (24 倍)。NE に 0.78 GiB |
| Ryzen AI 9 365 | 復号器 1 トークン 13 ms (78 トークン/秒)。符号器 1 窓 0.84 秒。88.3 秒の英語を 6.8 秒。最大 2.0 GiB。IRON の書き出し 19 秒 |

## LFM3-Audio

### 音声入力 (符号器 `lfm3-audio-encoder`、`internal/llm/lfm3audio`、`internal/audio`)

- LFM3-Audio と LFM3-Omni の両方の並びを読む。(時間, メル) 上のストライド 2 の畳み込み 3 つで時間を 1/8 に、Linear、因果的な LFM2 の層 (短い畳み込み、スライディング窓の注意、QK norm、RoPE θ 1e6)、RMSNorm、projector (LayerNorm、Linear、GELU、Linear)
- プログラムは長さ固定 (`-frames`、既定 3000 = 30 秒)。`internal/audio` が入る最短のものを選び、なければ `ErrTooLong`。各段でクリップより後ろの出力を半分ずつ間引いたマスクで 0 にするので、短いクリップを長いプログラムで動かしても同じ埋め込み
- 前処理 (`lfm3audio.Features`) は llama.cpp と同じ: 16 kHz、400 標本の周期的 Hann を 160 ごと、Slaney のメル 128 本、log10、(v + 4) / 4。librosa と 1e-4 以内。WAV (8/16/24/32 ビット PCM、32 ビット浮動小数点、チャネルは平均) を読み、ほかのレートは Hann 窓の sinc で変換
- 生の ASR ("Perform live ASR.") は扱わない

### 読み上げ (`internal/speech`、`internal/llm/lfm3gen`)

- 流れ: 文のモデルが TTS のプロンプト (`Perform TTS in {言語} using a {female|male} voice.` … `<|audio_start|>`。Omni は `<think></think>` を足す) を読み、h (最終 norm の後、`-hidden-out 1`、`decode.Session.Hidden`) を出す。80 ms のフレームごとに depthformer が 12 の符号帳を乱数の順の MaskGIT で決め (4 個ずつ 3 回)、温度、top-k (同点は残す)、繰り返しの罰則で選ぶ。終端コードで止まる。フレームの feedback の埋め込み (`codebook_embedding` の行の和) が文のモデルの次の入力
- `lfm3-depthformer`: MaskGIT の 1 回。h の射影とコードかマスクの埋め込み (表引きはホスト)、双方向の LFM3 の注意層、符号帳ごと