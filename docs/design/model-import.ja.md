# モデルの取り込み

[English](model-import.md)

bonsaiai がもう動かせる構造 (`internal/llm/archs` のアーキテクチャ、読めるトークナイザ、知っている会話の型) のモデルは、定義だけで足せる。`models.yaml` とそのレシピで、コードは要らない ([model-table](../model-table.md)、[model-recipes](../model-recipes.md))。下の `bonsaiai-dev models` のコマンドは、それを 1 回の流れとして回す。どの段も、次に打つコマンドを出す:

```
inspect ─▶ new ─▶ verify ─▶ build ─▶ try ─▶ pack
重みは     定義の   元のファイル  対象ごとに  作ったもの   定義と固めた
落とさない  項目     のまま検証   書き出す    を NPU で    書き出しを
                                          計測        配れる形に
   │
   └─ コードが要る: ここで止めて port-architecture の skill へ
```

| 段 | コマンド | 状態 |
|---|---|---|
| 使えるかと、似たモデル | `models inspect hf:OWNER/NAME[@REV]` | 実装済み |
| 定義の項目 | `models new hf:OWNER/NAME --extends NAME\|auto` | 実装済み |
| 合成した定義とレシピ | `models check NAME` | 実装済み |
| トークナイザ、会話の型、チェックポイントをそのまま | `models verify NAME` | 実装済み (CPU で答えさせるのはまだ) |
| この機械の対象の変換 | `models build NAME` (`models package`) | `models package` |
| NPU での精度、メモリ、速さと書き戻し | `models try NAME [--write]` | 未実装 |
| 配るフォルダかファイル | `models pack NAME -o DIR [--archive]`、`models add` | 未実装 |
| 各モデルがどこまで進んだか | `models status [NAME]` | 未実装 |

CLI は、決まった検査と計測を毎回同じにする。`add-model` の skill (まだない) は利用者とやり取りし (載せたい機械のメモリ、許す誤差、手元か PR か)、コマンドを打つ。コードの要るモデルは port-architecture の skill へ。

リポジトリは `hf:OWNER/NAME[@REV]` か、ブラウザが出すそのページの URL で書く (`https://huggingface.co/OWNER/NAME`。`/tree/REV`、`/blob/REV/FILE`、`/resolve/REV/FILE` 付きも。`hf.co` と `HF_ENDPOINT` のホストも)。

safetensors と config.json の揃わないリポジトリ (GGUF だけ、LoRA だけ、量子化済み) の扱いは [model-variants](model-variants.ja.md) (設計)。

範囲: config.json で構造が決まるモデル (チャット、埋め込み、書き起こし: `llm.Detect`)。ONNX のモデル (画像、音) は「調べられない」と出す。

## inspect

重みは読まない。読むのは `/api/models/REPO/revision/REV?blobs=true` (コミット、ファイルと大きさと LFS の SHA-256、カードの `license` と `base_model`)、`config.json`、トークナイザのファイル、`tokenizer_config.json` / `chat_template.jinja`、safetensors のヘッダ (範囲指定)。ファイルはキャッシュの `import/hub/OWNER/NAME/COMMIT` に置く。

| 確かめるもの | どう確かめるか | だめなとき |
|---|---|---|
| アーキテクチャ | `llm.Detect` | コードが要る: port-architecture |
| config | `Arch.LoadConfig` (知らない設定はエラー) | コードが要る: port-architecture |
| テンソル | ヘッダと `Model.Tensors` (`llm.Inventory`) | コードが要るか、チェックポイントの並びが違う |
| トークナイザ | `tokenizer.Load` | トークナイザの実装が要る |
| 会話の型 | 継承元のモデルの型と文字列で比べる | 違いを出して止まる |
| 特別なトークン | 足したトークン (id と文字列) を継承元と比べる | 違いを出して止まる |

判定は、定義だけで足せる、コードが要る (どの skill か)、会話の型か特別なトークンが違う (違いを出す)、のどれか。終了コードで分ける (0、2、3)。

**似たモデル**: 定義のうち同じアーキテクチャのモデル (固定したリビジョンの config.json で見る) を、カードの `base_model` がそのリポジトリか、同じトークナイザか (決まった文で同じ id)、同じ会話の型か、同じ幅と層の数か、同じ持ち主か、で並べる。一番上を `new --extends auto` が取る。

**大きさ**: ヘッダのパラメータの数。メモリと落とす量は、継承元の値をパラメータの比で見積もる。

## new

継承元への差分としてモデルの項目を書き、それを入れて定義を読み直し (エラーならファイルを元に戻す)、`models check NAME` を出す:

```yaml
  lfm3-1.7b-ja-distill:
    # bonsaiai-dev models new, hf:acme/lfm3-1.7b-ja-distill (2026-12-02)
    extends: LFM3-1.7B
    from: hf:acme/lfm3-1.7b-ja-distill@<commit>
    sha256: {model.safetensors: ...}
    about: "acme/lfm3-1.7b-ja-distill (extends LFM3-1.7B)"
```

- 書き先は利用者のファイル (`~/.config/bonsaiai/models.yaml`、なければ `version: 1` で作る) か `--to FILE`。`--dry-run` は項目を出すだけ。同じ名前のモデルがあればエラー
- 会話の型か特別なトークンが継承元と違えば止まる (終了コード 3)。`--force` を付けると、違いをコメントに残して書く。bonsaiai はその構造の会話の型で動かす
- `--tag` がなければ `tag` を書かない。tag のあるモデルはファミリーに入り、タグなしのファミリーの選択がそれになりうる。名前ではいつでも動く
- `license` はカードのものが継承元と違うときだけ書く (`class` は SPDX の id から分かるときだけ。分からなければ利用者が書く)。`memory` と `bytes` はパラメータの数が 5% より違うときだけ、見積もりの印を付けて書く
- レシピは継承元のもの (`recipe:` は書かない)。書き出しもそのレシピで作る

## verify

変換の前に、元のファイルのままで: トークナイザのファイルと会話の型 (小さい)、次にチェックポイント (`chat.FetchWeights`、`sha256` で確かめる。`--no-weights` で飛ばす)。

- トークナイザ: 読める。決まった文 (日本語、英語、中国語、コード、絵文字、空白の並び) が、エンコードしてデコードすると元に戻る。継承元のトークナイザと同じ id になる。違えば、最初に違う文と位置
- 特別なトークンと会話の型: inspect と同じ
- チェックポイント: 落としたファイルで `llm.Inventory` (0 missing、0 mismatched)
- まだ: いくつかの問いに CPU で答えさせること。PyTorch のある所では `bonsaiai-dev check` が層ごとに比べる

## build、try、pack (未実装)

- **build** は `models package NAME[/TARGET]`: この機械が作れる対象の、レシピの書き出し
- **try** は作ったものをこの機械の NPU で動かす: 決まった問い、参照 (CPU の fp16) との次のトークンの一致と KL (model-table 5.4 節の目安、`--max-kl`)、メモリ、tokens/s、ここで確かめていない対象。届かなければ試す差分を 1 つ出す (レシピの形式)。`--write` でメモリと落とす量を書き戻し、測った機械、日付、値をコメントに残す
- **pack** は取得元と同じ並びのフォルダを書く。そのまま取得元になる (`BONSAIAI_MODEL_SOURCE=file:///…`):

  ```
  DIR/NAME/
  ├── models.yaml        項目、レシピ、測った値、書き出しの固定 (models pin と同じ形)
  ├── README.md          inspect、verify、try の結果、ライセンス、確かめた NPU
  └── converted/NAME/TARGET/EXPORT/vN/{entry.json, files.tar.zst}
  ```

  `--archive` で 1 つの `NAME.bonsaiai.tar` にする (中は zstd なので外は縮めない)。`models add DIR|FILE|URL` は項目を利用者のファイルに合成し、フォルダを取得元に足す。同じフォルダを共有の取得元 (`models push`) や Hugging Face (`models hf push`) にも置ける
- **status** はキャッシュの `import/NAME/` を読む。各段が見つけたことをそこに書く: どの段が済んだか、どの対象で
