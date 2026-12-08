# 開発者向けのコマンド (bonsaiai-dev)

[English](USAGE_DEV.md)

動作確認、測定、モデルの変換と照合のコマンドです。

## 動作確認レポート

手元の NPU で BonsaiAI が動くかを確かめ、結果をそのまま貼り付けられる Markdown で出力します。テスト用モデルはプログラムに埋め込んであるので、リポジトリのどこから実行しても動きます。

```bash
go run ./cmd/bonsaiai-dev report -o report.md
```

- 見つかったデバイスごとに、そのバックエンド向けのモデルを厳格モードでコンパイルし、推論結果を fp32 の参照値と比べ、実行時間を測ります
- Level Zero loader の読み込み結果も載るので、Intel NPU が見つからないときの原因が分かります
- `-json report.json` で JSON も出力します。`-n` で計測の回数を、`-power low` などで電力ポリシーを、`-cache DIR` でコンパイルキャッシュを指定できます
- AMD では `-xclbin final.xclbin -insts insts.bin` を渡すと、mlir-aie の `programming_examples/basic/passthrough_dmas` をビルドした設計を実行して出力を照合します (引数の並びは opcode, instr, ninstr, 入力, 未使用, 出力)
- 失敗があると終了コード 2、NPU が見つからないと 1 で終わります

macOS では `go run ./cmd/bonsaiai-dev powerbench` で、Core ML モデルの呼び出し 1 回あたりのエネルギーを powermetrics で測れます。最初に sudo のパスワードを一度だけ聞きます。詳しくは [MODEL_ARCHITECTURE.ja.md](MODEL_ARCHITECTURE.ja.md) を参照してください。

## モデルの変換と照合

`go run ./cmd/bonsaiai-dev convert` は、Hugging Face のチェックポイント (safetensors か GGUF) を Python なしで Neural Engine 用の `.mlpackage` に変換します。対応するのは次のものです。移植の手順は `.claude/skills/port-architecture` に、元モデルの選び方と Neural Engine の制約は [MODEL_ARCHITECTURE.ja.md](MODEL_ARCHITECTURE.ja.md) にあります。

- LFM3 (d1-2B などの判定モデルを含む)、LFM3-VL の視覚エンコーダ、LFM3-Audio / LFM3-Omni の音声エンコーダと音声出力
- Gemma 4 (gemma-4-E2B-it)
- Qwen3.5 (Qwen3.5-4B などのテキスト部分。CPU での照合のみ)、Qwen3 (Qwen3-0.6B と 1.7B。`bonsaiai-chat -m qwen3`)
- Qwen3.5-MoE / Qwen3.6 (`qwen3_5_moe`: Qwen3.6-35B-A3B。Core AI のみ。専門家は `bonsaiai-dev mxfp4` が書くチェックポイントの MXFP4 のまま CPU で回す。カタログからは外れ、Qwen4-35B-A3B (`qwen4_moe`) に代わった)
- BERT 系エンコーダ、PLaMo-Embedding-1B
- PLaMo 3 (PLaMo 3 Translate 2B。CPU と OpenVINO の CPU での照合のみ。`bonsaiai-chat -m plamo-3-translate-2b` で翻訳)
- Whisper (whisper-large-v3-turbo。音声エンコーダは `-arch whisper-encoder`、クロス注意のキーと値は `-arch whisper-cross`)

ほかのコマンド:

- `bonsaiai-dev mxfp4 -o DIR hf:Qwen/Qwen3.6-35B-A3B`: 専門家を 4 ビットの MXFP4 にした Qwen3.5-MoE のチェックポイントを書きます (配布物の bf16 の専門家 64 GB が 17 GB に)。配布物は Range 要求で層ごとに読むので、72 GB をディスクに置きません。ディレクトリも読めます。途中で止まっても続きから書きます
- `bonsaiai-dev check`: 変換したグラフを CPU で fp32 のまま実行し、Hugging Face の実装の参照 (`tools/ref/ref_logits.py`) と層ごとに照合します。Mac は要りません
- `bonsaiai-dev generate`: 変換した因果 LM で文章を生成します (トークナイザーも Go)。`-cache N` で変換すると KV キャッシュ付きになり、長い文章を書けます (M3 の LFM3-1.7B で、キャッシュ 1024 なら 1 トークン 20.6 ms)
- `bonsaiai-dev formats`: 重みの形式 (int8、int4-g128、int4) ごとの精度と速さを NPU の上で比べます

## NPU を測る (probe)

`go run ./cmd/bonsaiai-dev probe` は、生成したモデルで NPU を測ります。LLM が 1 トークンを生成するのと同じ形のモデルを Go で作り、まず 0.5B と 1B の重みで形式ごと (Apple は fp16、int8、lut4、int4、Intel は fp16、int8、int4) の速さを測ります (`bench`)。次にモデルを大きくしながら NPU から外れる境目を二分探索で絞り、境目のすぐ下のモデルを複数同時に読み込んで、上限がモデルごとか合計かを確かめます (`limit`)。Python もモデルのファイルも root も要らず、クローンしなくても次の 1 行で動きます。結果は `npuprobe-<機種>-<日時>.md` に書き出します。

```bash
go run github.com/shibukawa/bonsaiai/cmd/bonsaiai-dev@latest probe
```

`bench` か `limit` を付けると片方だけを行います。Apple で 1 トークンあたりのエネルギーも測るには `go run ./cmd/bonsaiai-dev powerbench -decode 8,16 -gpu` を使います (sudo が要ります)。機種ごとの手順、結果の読み方、これまでの結果は [PROBE.ja.md](PROBE.ja.md) にまとめてあります。

Go の入っていない Windows 機で試すときは、Go のある機械でビルドした実行ファイルを持っていきます。

```bash
GOOS=windows GOARCH=amd64 CGO_ENABLED=0 go build -o bonsaiai-dev.exe ./cmd/bonsaiai-dev
```

## コーディングエージェントを測る (agentbench)

`bonsaiai-dev agentbench` は、`bonsaiai-chat agent` に Exercism の練習問題 (MIT ライセンス) を解かせて採点します。エージェントのループやプロンプトを変えたときに、同じ問題で前後を比べるためのものです。モデルと NPU が要り、1 回に数十分から数時間かかるので、`go test` には入れていません。方式は [parmanu](https://github.com/dadwritestech/parmanu) の評価にならいました。

```sh
go build -o bonsaiai-chat ./cmd/bonsaiai-chat          # 測りたいチェックアウトのもの
go run ./cmd/bonsaiai-dev agentbench fetch             # Go と Python のトラックを固定したコミットで取る (agentbench/tracks)
go run ./cmd/bonsaiai-dev agentbench verify            # モデルなしで問題を確かめる
go run ./cmd/bonsaiai-dev agentbench run -m gemma-4-E2B-it --chat ./bonsaiai-chat
go run ./cmd/bonsaiai-dev agentbench report
```

- 問題は 130 問で、一覧は `cmd/bonsaiai-dev/agentbench/problems.txt` に固定してあります。Go と Python のそれぞれについて、易しい順の 60 問 (`easy`) と、Aider の polyglot ベンチマークに入っている 5 問 (`polyglot`) です。polyglot は最上位のモデルでも 5〜50 % になるよう選ばれた問題なので、上限の目安として混ぜています
- 問題は固定の分け方で、開発用 (`dev`、言語と段ごとに 3 分の 1、計 44 問) と、調整に使わない 86 問 (`heldout`) に分かれます。`run` の既定は `dev` で、`--split heldout` は dev の数字が固まってから 1 度だけ使います。`list` で一覧と分け方が出ます
- `verify` は、問題ごとに、テストが雛形で落ち、トラックの模範解答で通ることを確かめます。言語の版が違って通らない問題がある機械では、その問題で測れません (Go 1.27 と Python 3.15 で 130 問とも通ります)
- エージェントは模範解答と説明を除いた問題のコピーの中で働きます。課題は問題の説明に Aider のベンチマークと同じ結びを足したもので、テストのコマンドは `AGENTS.md` に書いてあります。採点は、エージェントのコピーから解答ファイルだけを新しいコピーに移してテストを走らせます。エージェントがテストやビルドのファイルを書き換えても、結果には効きません
- `--config` でエージェントの動かし方を選びます。`check` (既定) は `--check` にテストのコマンドを渡し、`plain` は道具 4 つだけで確認なし (`--no-check`。付けないとエージェントがディレクトリから確認を見つけます)、`tool` は道具 `check` を足してモデルに登録させます (これも `--no-check`)。`--agent-arg=--no-think` のように `bonsaiai-chat agent` のフラグを足せます (結果の鍵には入らないので、フラグを変えたら `--out` を分けてください)
- 結果は 1 問 1 行で `agentbench/results.jsonl` に足していきます。同じモデルと config の結果がある問題は飛ばすので、途中で止めても続きから走ります。行を消すか `--rerun` を付けるとやり直します。問題ごとのファイルは `agentbench/work/CONFIG/MODEL/LANG/NAME` に残ります (エージェントのコピー `repo`、出力 `agent.log`、要求の記録 `dump`、採点したコピー `score`)
- 1 問の制限時間は `--wall-min` (既定 10 分) で、過ぎるとエージェントを止めて、そこまでの解答を採点します
- `report` は、モデルと config ごとに 2 つの表を出します。1 つ目は解けた数 (95 % の Wilson 区間つき)、段ごとの数、「できた」と答えたのにテストが落ちた数 (false claims)、テストを書き換えた数です。2 つ目は平均の時間・往復・生成トークン、会話が達した最大のトークン数、古い結果を畳んだ回、答えが切れたか文脈に入らなかった回、ループか往復の上限で終わった回、時間切れの回、答えが空だった回、確認が落ちたままの答えを差し戻した回、確認が落ちたまま終わった回 (エージェントは終了コード 1 で知らせます) です
- `rescore` は、モデルを動かさずに、残っているファイルから結果を読み直して採点し直します。「できた」と答えたかどうかの読み方など、実行器の側を変えたときに使います
- エージェントは `--yes` で動きます。Linux ではコマンドが作業ディレクトリに閉じ込められますが (Landlock)、macOS と Windows では外のファイルを変えるコマンドを止めるガードだけです

## 診断

```bash
go run ./cmd/bonsaiai-dev info -model internal/fixtures/coreml/linear_relu_fp16.mlpackage
```
