# BonsaiAI

[English](README.md)

CPU 内蔵の NPU を cgo なしで Go から使うためのコマンドです (Go のライブラリは予定)。軽量モデルを低消費電力で動かすことを目的にしています。

- 既定の厳格モードでは、NPU だけで完結しないモデルを実行前にエラーにします。CPU や GPU への黙ったフォールバックはしません
- 依存は [purego](https://github.com/ebitengine/purego) と golang.org/x/sys だけです。利用者の機械に Python は要りません

| プラットフォーム | バックエンド | 状態 |
|---|---|---|
| macOS (Apple Silicon) | Core ML (macOS 27 は Core AI も。bonsaiai-image と bonsaiai-audio は Core AI だけ) | 実装済み。M1 / M3 で確認 |
| Linux / Windows (Intel Core Ultra) | Level Zero (OpenVINO IR) | 実装済み。実機で動かしたのは一部のモデルだけ |
| Linux (AMD Ryzen AI) | amdxdna ioctl (IRON / mlir-aie の書き出し) | 実装済み。Ryzen AI 9 365 (Strix Point) で確認 |
| Windows (AMD Ryzen AI) | XRT (xrtshim) | 実装済み。Windows では未検証 |
| WSL2 | なし | 非対応 (NPU が見えない) |

## 試す

```bash
go run ./cmd/bonsaiai-chat "日本の首都は？"     # 初回にモデルを落として NPU 向けに変換する
go run ./cmd/bonsaiai-chat models               # 選べるモデルと、このマシンで選ばれるもの
go run ./cmd/bonsaiai-dev report -o report.md   # この機械の NPU で bonsaiai が動くかを確かめる
```

導入の手順は [Apple](INSTALL_APPLE.ja.md)、[Intel](INSTALL_INTEL.ja.md)、[AMD](INSTALL_AMD.ja.md) にあります。

## コマンド

| コマンド | できること | 説明 |
|---|---|---|
| `bonsaiai-chat` | 対話、翻訳、コーディングエージェント (`agent`、エディタからは `acp`)、埋め込みの検索 (`search`)、型付きの判定 (`systemone`) | [CHAT.ja.md](CHAT.ja.md)、AMD は [USAGE_LLM_AMD.ja.md](USAGE_LLM_AMD.ja.md) |
| `bonsaiai-server` | OpenAI 互換の API (chat completions、responses、completions、embeddings、音声の書き起こしと読み上げ、画像)。これらの用途のモデルをすべて一覧に出し、使われたら読み込む | [SERVER.ja.md](SERVER.ja.md) |
| `bonsaiai-image` | 画像生成 (FLUX.2 klein、FLUX.3 klein、Anima) と編集 (FLUX.2 klein)、深度、顔、物、姿勢、文字 (OCR)、ラベル付け、切り抜き | [USAGE_IMAGE.ja.md](USAGE_IMAGE.ja.md) |
| `bonsaiai-audio` | 音楽と効果音の生成、読み上げ、書き起こし、音高、音符 | [USAGE_AUDIO.ja.md](USAGE_AUDIO.ja.md) |
| `bonsaiai` | NPU の状態と使っているもの (`status`)、失敗したコマンドの issue の下書き (`issue`)、モデルのキャッシュ: 中身、ディスクの空き、使っていないものを消す (`cache`、`cache prune`、`cache clear`)、モデルを何 GB の機械として動かすか (`me