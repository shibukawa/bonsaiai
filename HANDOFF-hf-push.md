# 引き継ぎ: 変換済みモデルを Hugging Face (bonsaiai/) に上げる

作成: 2026-12-09。ブランチ `hf-push-all` に置いた一時的な資料。PR にする前にこのファイルは消す。

設計は [docs/prebuilt.md](docs/prebuilt.md)。この資料は、今どこまで進んだか、残りをどう上げるか、何に気をつけるかだけを書く。

## 1. 今の状態

| | 状態 |
|---|---|
| 上げたモデル | YuNet (amd-xdna2、apple、coreml)、LFM3-1.7B と LFM3-VL-2B (amd-xdna2、apple、qnn-v73、qnn-v81)。固定はこのブランチの models.yaml にコミット済み |
| 残り | 43 モデル、102 行、約 507 GB。大きいものは Qwen4-35B-A3B の AMD 83 GB と Apple 37 GB、gpt-oss-20b の AMD 34 GB、Ming-Image の AMD 21 GB と Apple 18 GB |
| リポジトリ | 46 モデル全部の `bonsaiai/<モデル>` を公開で作ってある (残りの 43 個は空) |
| 上げないもの | Qwen4-35B-A3B の Qualcomm 版 (まだ作っていない。`hf plan` に行が出ないので `--all` でも上がらない)。`coreai-<チップ>` の prebuilt (NAS に 1 つもない。plan の chips 0/12。Mac が初回にコンパイルするので動く) |
| 止めた理由 | aix1 は Wi-Fi で、NAS からの読み出しが約 20 MB/s、HF への送信も遅い。回線のよい機械 (NAS に有線、上りの速い回線) で続ける |

このブランチのコミット (main の #550 の上):

- `hf upload` を使う: huggingface_hub 2 で `upload-large-folder` がなくなった。あればそれを、なければ `hf upload REPO DIR .` (2 では大きなフォルダをコミットに分け、続きから上げる)
- カードから NSFW の注意書きを外す (#551 と同じ変更。#551 を先にマージしてよい)
- 組み込みの models.yaml に HF の固定が入ると壊れたテストを直した (`TestPinnedAppleRows`、`TestWriteback`、`TestSameFile` は `BONSAIAI_MODEL_HUB=false`、`TestPush` の check はそのモデルだけ)
- YuNet、LFM3-1.7B、LFM3-VL-2B の固定

## 2. 続きの上げ方

### 用意

1. このブランチを取り出し、`bonsaiai-dev` をビルドする (`go build -o ~/hfpush/bdev ./cmd/bonsaiai-dev`)。push はビルドした時点のコードでカードを作る
2. huggingface_hub 2 の `hf` (hf_xet 入り): `uv tool install huggingface_hub`
3. `hf auth login`。トークンは fine-grained で、組織 `bonsaiai` に `repo.write` があること。aix1 で使ったトークンは「Create repos in selected orgs ...」と「Write access to contents/settings of all repos in selected organizations」の両方で、whoami-v2 の権限は `repo.write`、`repo.contribute.write`、`repo.content.read`、`repo.access.read`。「このトークンが作ったリポジトリ」だけの権限では、aix1 で作ったリポジトリに書けない
4. NAS を書き戻す取得元にする: `.env` (Linux は `~/.config/bonsaiai/.env`) の `BONSAIAI_MODEL_SOURCE=https://USER:PASS@ugreen.local:5006/llm?writeback=true&insecure=true`。値は aix1 の `.env` から写す。NAS の証明書は自己署名なので `insecure=true` (か `tls_sha256=`)
5. ディスク: 1 行ごとに、詰めたものと展開したものを作業場所 (`~/.cache/bonsaiai/work/`) に同時に置く。Qwen4 の AMD で 150 GB ほど要る。足りなければ容量の確かめで止まる (キャッシュは消さない)

### 流す

```
cd <checkout>                      # models.yaml に固定が書かれる (ソースの木の中で走らせる)
~/hfpush/bdev models hf plan       # 102 行が push、上げた 11 行が up to date のはず
setsid nohup ~/hfpush/bdev models hf push --all > ~/hfpush/push.log 2>&1 < /dev/null &
```

- モデルごとに: NAS から落として展開 (entry.json の sha256 と照らす) → カード・LICENSE・config.json → `hf upload` → 上がったかを確かめる → models.yaml に固定。失敗したモデルは飛ばして次へ行き、最後に `not put: ...` と出る。同じコマンドをもう一度走らせると、上げ終わったものは飛ばし、途中のものは続きから上げる
- 止めるとき: `pkill -TERM -f "bdev models hf push"`。**`pkill -f` を Bash の 1 回の呼び出しの中で使うと、そのシェル自身のコマンドラインにも当たって自分も止まる** (aix1 で起きた)。止まるのはよいが、続きの処理は走らない
- モデルの切れ目で止めたいときは、ログに `<モデル>/<最後の行>: pinned` が出たのを見てから止める (固定は 1 モデルが全部上がってから書かれる)

### 終わったら

```
go test ./internal/chat -run TestBuiltinHub
~/hfpush/bdev models hf check          # 固定したコミットにすべてあるか
git add models.yaml && git commit      # 固定
git rm HANDOFF-hf-push.md              # この資料
```

PR にする。カードの型や models.yaml の `about`、`memory`、`bytes` を後から直したときは `bonsaiai-dev models hf card [--dry-run]` でカードだけを上げ直せる (固定は動かない)。

## 3. 気をつけること

- **`hf upload` の最後の表示は当てにならない**: YuNet で「0 committed in 0 commit(s)」と出たが、実際には上がっていた。上がったかは push が自分で確かめ、だめなら固定しない
- **リポジトリを作る確認は端末が要る**: push は無いリポジトリを作る前に y/N を聞き、端末がなければ作らずに失敗する。46 個とももう作ってあるので、続きでは聞かれない
- **元が gated のモデル** (flux-3-image-klein) は、push がリポジトリを gated (auto) にする。元のリポジトリの LICENSE が読めないと「the card links ...」と出て、カードにはリンクだけが載る
- **カードの NSFW の扱い**: Anima の 2 つは tags の `not-for-all-audiences` だけで、本文には書かない (このブランチと #551)
- **HF のページで見ておくこと**: 元のモデルのページの Model tree の Quantizations に並ぶか、`config.json` でダウンロード数が数えられるか (docs/prebuilt.md 3 節)。YuNet は `pipeline_tag`、`library_name`、`base_model:quantized:...` が認識されていた
- **NAS の退避先**: 経路のテスト (4 節) で退避した `backup/hfwbtest-20261209/converted/LFM3-1.7B/amd-xdna2/LFM3-1.7B.amd-npu2-q4/v6/` (約 1.7 GB) が残っている。書き戻した `v6` と同じものだと確かめたので消してよい (利用者の確認待ち)

## 4. 経路のテスト (LFM3-1.7B の AMD 版、aix1、2026-12-09)

空の HOME とキャッシュ、HF のトークンなし (利用者と同じ)、テスト用の bonsaiaid、strace で接続先を記録。どれも `bonsaiai models prepare LFM3-1.7B` のあと `bonsaiai-chat chat` で "The capital of France is Paris." と答えた。

| | 取得元 | 取ってきた先 | 準備 | 確かめたこと |
|---|---|---|---|---|
| A | なし (`BONSAIAI_MODEL_SOURCE=`) | HF | 11 分 37 秒 | NAS への接続 0。元の重みも `original/` も落とさない (書き出しがトークナイザーを持つ) |
| B | NAS、書き戻しあり。NAS の `v6` は先に退避 | HF → NAS に書き戻し | 8 分 40 秒 | 書き戻した `v6` の entry.json は退避したものと全項目同じ (9 ファイルの sha256 も)。詰めたものも同じ大きさ。NAS に残る古い `v4` は取らない |
| C | NAS、読むだけ | NAS (B が書き戻したもの) | 1 分 42 秒 | 接続先は NAS だけ |

- 準備の表示で、B (書き戻す機械) に「to build」と出たが、実際には何も作らず HF から落とした。表示だけの問題 (直していない)
- スクリプトは aix1 の `~/hfpush/wbtest.sh` (A / B / C を引数に取る)。結果は `~/hfpush/wb/{A,B,C}/` (prepare.log、chat.txt、connect.strace、cache-files.txt)。環境変数は空でも `.env` より勝つので、`BONSAIAI_MODEL_SOURCE=` で取得元を外せる
- NAS の上でファイルを退避するのに、`internal/store` の WebDAV の `Copy` (サーバーの中で COPY と MOVE) と `Delete` を使う小さなプログラムを作業用に書いた (コミットしていない)。リポジトリには NAS の上でフォルダを移すコマンドはない

残っているテスト: 全部上げ終わったあとに、HF だけで全モデルを動かす確かめ (aix1 は NAS だけの確かめの仕組み `~/.cache/bonsaiverify` を HF を読むように変えて流す予定)、Mac と Windows (Snapdragon) での確かめ (利用者が行う)。
