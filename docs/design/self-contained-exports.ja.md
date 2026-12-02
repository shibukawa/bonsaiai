# 書き出しで完結する実行 (設計、未実装)

[English](self-contained-exports.md)

動かすときに要るのは 2 つだけである。モデルを選んで書き出しを取ってくるためのモデルの定義 (`models.yaml`) と、動かすための書き出しそのものだ。レシピ (`model-recipes.yaml`) は読まない。量子化のしかた、プログラムの分け方、プリビルドを使うチップは、作るときに書き出しの中に書いておく。レシピを読むのは書き出しを作る処理だけで、それは `bonsaiai-dev models package`、プリビルド、それに取ってこられる書き出しがないときにこの機械でする変換である。レシピの書き方は [../model-recipes.md](../model-recipes.md)、書き出しの配り方は [distribution.ja.md](distribution.ja.md) にある。

## なぜ

- **持ち運べる。** 書き出しは、どこに置かれても動く。取得元や Hugging Face から取ってきたもの、手で写したもの、`-m DIR` で渡したもの、アプリが `modelstore` で使うもの、どれでも同じである。組み込みのレシピがそのモデルを知らないバイナリや、別の版のレシピを持つバイナリでも動く。
- **版が違っても動き続ける。** レシピを細かくしても (`format_for` の規則、`group`、置き換えを足しても)、新しい書き出しができるだけである。出したバイナリは固定した書き出しを動かし続ける。新しいバイナリも、manifest の形式を読める間は古い書き出しを動かせる。書き出しが動くかどうかは、レシピと書き出しが同じコミットから来たかどうかに左右されなくなる。
- **一つの事実は一か所に。** 今は、動かすときにレシピから書き出しの名前を作り直し (名前の中の `format`)、取ってきたものを読み込むのにもレシピの値を読む (`group`、`qchunk`、`prebuilt`、`archs`)。これだとレシピと中身が食い違いうる。書き出しの後にレシピを変えたとき、利用者の `recipe:` で上書きしたとき、フラグを付けて手で作った書き出しのときがそうだ。書き出しが、自分が実際に何であるかを書いておけばよい。

## 誰が何を持つか

| | 持つもの | 読むもの |
|---|---|---|
| `models.yaml` | 選ぶ: `kind`、`family`/`tag`、`machine`、`memory`、`bytes`、`disk`、`variants`、`not_on`、`license`、`content`。取る: `from`、`sha256`、`exports` (固定)、`hub`、`targets` (版)。利用者が変える動かし方: `context`、`prefill`、`tier`、`paged`、それに書き出しのどれを選ぶかとしての `format` | 動かすときと作るとき |
| `model-recipes.yaml` | 作る: `convert` (`format`、`quant`、`format_for`、`mtp_format`、`group`、`qchunk` …)、`amd` のスクリプトと引数、`finish`、`archs`、`prebuilt`、端末に回す規則 (`do: device`)、置き換え、`jobs`、道具の版 | 作るときだけ |
| 書き出し (manifest と `entry.json`) | 何であるか: 部品の形式、量子化のしかた、テンソルごとの規則、プログラムとその分け方、塊の長さ、組み込んだ置き換え、プリビルドの対象のチップと端末に回すプログラム、manifest の形式の版 | 動かすとき (作るときも確かめに読む) |

「8 GB だからこのモデル」は `models.yaml` に残す。`machine`、`memory`、`variants` が、その機械で使うモデルと設定を選ぶ。選んだ後のことは、そのモデルの書き出しがすべて言う。量子化は書き出しのもので、選ぶ側のものではない。一つのチェックポイントを 2 つの量子化で出すとき (16 GB には lut8、8 GB には lut4) は、`models.yaml` の 2 つのモデルにする。それぞれが自分の `memory` と `bytes` を持つ (2 つの固定した書き出しの一方を `format` で名指す variant にしてもよい)。動かすときは、取ってきた書き出しから形式を読む。レシピからは取らない。

## 動かすときにすること

1. `models.yaml` からモデルを選ぶ (機械のメモリ、チップ、NPU の種類で)。
2. 書き出しを探す。まずこの対象のモデルの固定 (`exports`: フォルダと digest、[../prebuilt.md](../prebuilt.md) 5.3)、なければ `hub` のコミット、なければこの機械が作ったキャッシュのもの (下)。固定は digest で当てるので、書き出しの名前を作らなくてよい。
3. 書き出しの manifest を読む。その形式の版をこのバイナリが読めることを確かめ、そこに並ぶ部品を、そこに書いた形式で読み込む。この道では `recipe.Get` を呼ばない。
4. プリビルド: この機械のチップを書き出し (またはそのプリビルドのエントリ) が挙げていれば、そのチップのものを使う。書き出しが端末に回すとしたプログラムは、ここでコンパイルする。

書き出しが見つからないときは、動かす処理が作る処理に変わる。バイナリに組み込んだレシピ (利用者の `recipe:` を重ねたもの) を読んで変換し、使った値を manifest に書く。できたものはこの機械のキャッシュに残し、その実行も次からの実行も、取ってきたものと同じに manifest で読み込む。利用者の `format` (`models.yaml` の `format`、`settings.format`、`--format`) が、固定したどの書き出しも持たない形式を名指すときも同じで、その形式で変換してキャッシュに残す。レシピの値がバイトになるのは、作るときだけである。

## 書き出しに書くもの

manifest に `build` の節を足し、変換したものが書く。manifest は、アーキテクチャから変換したプログラムなら `llm.Manifest`、画像と音声ならそれぞれの書き出しの manifest、AMD なら `iron.Manifest` である。部品ごとに manifest のある書き出し (Ming-Image、MOSS) は、部品ごとの manifest にそれぞれ `build` の節を書き、その部品のことだけを書く。部品を一つ作り直したり差し替えたりしても、ほかの部品に触れずに済む。

```json
"build": {
  "version": 1,
  "convert": {"format": "lut6", "quant": "kmeans-minmax", "format_for": ["lm_head=lut6r"]},
  "parts": {"dit": {"format": "lut8"}, "vae": {"format": "fp16"}},
  "prebuilt": {"archs": ["h14g", "h15g"], "device": ["text_encoder", "vae_decoder"]},
  "rewrites": {"sin": "series"}
}
```

- `convert` には、使ったレシピの値を書いたまま (利用者のものを重ねたもの) と、レシピが言わなかったときにコードが選んだ値を書く。何をしたかの記録である。動かすときに読むのは、グラフを組むのに要るものだけだ。部品ごとの形式 (表や専門家の行など、ホストのコードがそれに依るもの)、分け方 (`group`、プログラムの並び)、塊の長さ (`qchunk`)、置き換えがそれにあたる。`quant` と `format_for` の規則は動かすときには読まない。書き出しを調べたり、比べたり、作り直したりするために残す。
- `build` が形式を書いていない部品は fp16 とする。形式を選べない部品 (多モーダルのエンコーダー、VAE、TTS の depthformer と codec、MOSS の DAC) は書かず、動かすときは fp16 として読む。
- `prebuilt` は、書き出しかそのプリビルドのエントリを作るときに決める。レシピがプリビルドを信用しないとしたチップには、プリビルドを作らないか、`archs` から外す。`BONSAIAI_COREAI_PREBUILT=any` で上書きできるのは今のまま。
- `entry.json` には今までどおり出どころ (元のファイル、その SHA-256、版、lowering) を書き、manifest は写さない。ファイルの digest に manifest も入るので、固定すれば `build` の節も決まる。
- `build` の節より前に作った書き出しは、今の読み方 (名前とコードの既定) で読む。これは固定済みの書き出しのためだけの道で、固定し直したら消す。

## 版が違っても動くこと

- 動かすときに見る版は 2 つだけである。manifest の形式 (`build.version` と、今もある `AttnVersion`、`lowering`、`AMDExportFormat`) と、固定を通したモデルの `targets` の版だ。新しいバイナリは、知っている形式の manifest はみな読む。知らない形式なら、推し量らずに、別のものを作るか取る。
- レシピを変えても、動いている書き出しは変わらない。「レシピを変えたら版を上げる」([../model-recipes.md](../model-recipes.md)) は残す。作るときに新しい書き出しを作るかどうかはこれで決まるが、動かすときに今ある書き出しを読めるかどうかは、これでは決まらなくなる。
- 書き出しを動かすだけのコードは、値を作り直さずに manifest から読む。動かすコードが新しく何かを求めるとき (新しいプログラム、新しい入力) は、manifest の形式の版を上げ、古い書き出しを作り直す。こうして「今組み込んであるレシピで作った書き出しである」という隠れた前提をなくす。

## 移り方

今、動かすときにレシピを読んでいるところと、その代わり:

| 今 | 代わり |
|---|---|
| 書き出しの名前を作るための `chat.RecipeValue(…, "format")` (`chat/model.go`、`embed.go`、`speech`、`transcribe`、`systemone`、`sfx`、`music`、`supertonic`、`ai/speech/engine`、`ai/sound/engine`) | 書き出しは固定で見つけ、形式は manifest から読む。名前を作るのは作るときだけ |
| プログラムの形のための `chat.RecipeInt` / `RecipeInts`: TTS の `cache`、`seqs`、`codec_frames`、d1 の `seqs`、MOSS の `dit_group` | manifest の `build` (持っているプログラムとその長さ)。AMD は MOSS の `group` を、もう書き出しの `model.json` から読んでいる |
| 同じ関数の中の `quant`、`format_for`、`mtp_format` | 作るときの道 (ないときの変換) だけで読む |
| 画像の `FromRecipe` (`flux2klein`、`flux3klein`、`anima`、`ming`、`ai/imagegen/engine/anima.go`): `group`、`qchunk`、部品ごとの形式 | 画像の manifest の `build`。`FromRecipe` は変換するときだけ呼ぶ |
| `prebuiltTaken` (`apple.prebuilt`、`archs`、`Left`) | 書き出しの `build.prebuilt` |
| `prep/coreai.go` (sfx: チップごとのレシピの置き換え) | 置き換えは名前と `build.rewrites` に入る。動かすときは、このチップの書き出しを固定で選ぶ |
| `sharedexport.go` の `sourceKey`、`qnnprebuilt.go` の鍵に入るレシピの指紋 | 鍵は、作るときと、作ったものを分け合うときのもの。レシピを読んでよい。固定のある実行は鍵を作らない |

進める順は次のとおり。まず Apple の書き出しも固定する (Core AI の `bonsaiai-dev models pin`。実装中)。次に変換が `build` の節を書くようにする。続いて動かす側の読み方を一つのパッケージずつ直し、最後に下のテストを足す。

テスト: `TestRunDoesNotReadRecipes` は、組み込みのレシピを空にして動かす側のパッケージを組み、種類ごとに `testdata` の固定した書き出しを読み込む。動かす側のファイルが `recipe.Get`、`RecipeValue`、`FromRecipe` を呼ばないことは、静的に確かめる (`TestAppleCodeNamesNoOtherNPU` と同じやり方で)。

## 未決

- Core AI の `CodeHash` は、動かすときだけ読むファイルを除いている。動かす側がレシピの値を読まなくなれば、それらのファイルは書き出しを変えられなくなるので、除く一覧を簡単にできる。

## 採らなかったもの

- **レシピの写しを書き出しに入れて、動かすときに読む。** 動かす側がレシピの鍵を解釈し続けることになり、その意味はコードと一緒に変わってしまう。manifest は、結果 (形式、分け方) を自分の版のついた形で書く。
- **量子化を `models.yaml` に書く。** `models.yaml` が 2 つ目のレシピになり、選んだものと作ったものの食い違いが戻ってくる。`models.yaml` は書き出しの中から選び、書き出しは自分が何であるかを言う。
- **書き出しが `build` を持てば固定 (pin) を外す。** 固定は「このリリースがどの書き出しを取って信じるか」を、`build` は「手元の書き出しが何か」を言う。固定がなければ、動かすときにまたレシピから名前を作るか、同じ `build` の書き出し (別の版の道具で作ったもの、作り直したもの) から選ぶことになり、新しいものが置かれると試していないバイトに黙って乗り換える。書き換えられた `vN` のフォルダを外すのも digest で、書き出しの中にある `build` にはできない。`memory`、`bytes`、`disk` も固定した書き出しを測った値である。`build` で要らなくなるのは、動かすときに名前を作ることと、動かすときに `targets` を読むこと (作るときには残る)。固定のフォルダは手がかりになり、決めるのは digest。固定しないのは、`develop: true` のモデルとこの機械が変換したものだけ。
