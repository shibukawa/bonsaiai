# 書き出しで完結する実行 (設計、一部実装)

[English](self-contained-exports.md)

動かすときに要るのは 2 つだけである。モデルを選んで書き出しを取ってくるためのモデルの定義 (`models.yaml`) と、動かすための書き出しそのものだ。レシピ (`model-recipes.yaml`) は読まない。量子化のしかた、プログラムの分け方、プリビルドを使うチップは、作るときに書き出しの中に書いておく (`build.json`)。レシピを読むのは書き出しを作る処理だけで、それは `bonsaiai-dev models package`、プリビルド、それに固定した書き出しがないときにこの機械でする変換である。レシピの書き方は [../model-recipes.md](../model-recipes.md)、書き出しの配り方は [distribution.ja.md](distribution.ja.md) にある。

できているもの: ここで作った Core AI の書き出しと Core ML のパッケージは `build.json` を書き、動かすときはプリビルドを取るかをそれで決める。用途 (slot) による固定は YuNet と Supertonic (Core ML) で動く。残りは「移り方」にある。

## なぜ

- **持ち運べる。** 書き出しは、どこに置かれても動く。取得元や Hugging Face から取ってきたもの、手で写したもの、`-m DIR` で渡したもの、アプリが `modelstore` で使うもの、どれでも同じである。組み込みのレシピがそのモデルを知らないバイナリや、別の版のレシピを持つバイナリでも動く。
- **版が違っても動き続ける。** レシピを細かくしても (`format_for` の規則、`group`、置き換えを足しても)、新しい書き出しができるだけである。出したバイナリは固定した書き出しを動かし続ける。新しいバイナリも、`build.json` の版を読める間は古い書き出しを動かせる。書き出しが動くかどうかは、レシピと書き出しが同じコミットから来たかどうかに左右されなくなる。
- **一つの事実は一か所に。** これまでは、動かすときにレシピから書き出しの名前を作り直し (名前の中の `format`)、取ってきたものを読み込むのにもレシピの値を読んでいた (`group`、`qchunk`、`prebuilt`、`archs`)。これだとレシピと中身が食い違いうる。書き出しの後にレシピを変えたとき、利用者の `recipe:` で上書きしたとき、フラグを付けて手で作った書き出しのときがそうだ。書き出しが、自分が実際に何であるかを書いておけばよい。

## 誰が何を持つか

| | 持つもの | 読むもの |
|---|---|---|
| `models.yaml` | 選ぶ: `kind`、`family`/`tag`、`machine`、`memory`、`bytes`、`disk`、`variants`、`not_on`、`license`、`content`。取る: `from`、`sha256`、`exports` (固定。Core AI と Core ML は slot ごと)、`hub`、`targets` (版)。利用者が変える動かし方: `context`、`prefill`、`tier`、`paged`、それに書き出しのどれを選ぶかとしての `format` | 動かすときと作るとき |
| `model-recipes.yaml` | 作る: `convert` (`format`、`quant`、`format_for`、`mtp_format`、`group`、`qchunk` …)、`amd` のスクリプトと引数、`finish`、`archs`、`prebuilt`、端末に回す規則 (`do: device`)、置き換え、`jobs`、道具の版 | 作るときだけ |
| 書き出し (`build.json`、manifest、`entry.json`) | 何であるか: slot、変換に使った値、部品の形式、プリビルドを取るチップとチップごとに端末に回すプログラム、組み込んだ置き換え、記録の版 | 動かすとき (作るときも確かめに読む) |

「8 GB だからこのモデル」は `models.yaml` に残す。`machine`、`memory`、`variants` が、その機械で使うモデルと設定を選ぶ。選んだ後のことは、そのモデルの書き出しがすべて言う。量子化は書き出しのもので、選ぶ側のものではない。一つのチェックポイントを 2 つの量子化で出すとき (16 GB には lut8、8 GB には lut4) は、2 つの slot (`chat/16g`、`chat/8g`) か、`models.yaml` の 2 つのモデルにする。それぞれが自分の `memory` と `bytes` を持つ。動かすときは、取ってきた書き出しから形式を読む。レシピからは取らない。

## 用途 (slot)

モデルは、一つの対象に書き出しをいくつも持つ。部品ごと、チップごとやメモリの多い機械ごとの形、絵の大きさごとのものである。これまで動かすときは、作るときにレシピから作る名前で、それらを見分けていた。今は書き出しごとに **slot** を持つ。slot は、動かすときに定義と機械だけから作れる。形は `PART[/CHIP][/FORM][/SIZE]` で、たとえば `chat/M1/16g`、`vit/504x504`、`640x480`、`text`。

- `models.yaml` の `exports.coreai` (と `exports.coreml`) は、slot ごとに固定する: `SLOT: EXPORT/vN sha256:DIGEST` (`catalog.Pin.Export`、`Model.Slots`)。名前で引くところのために、書き出しの名前でも引ける (`Pins`)。
- 種類ごとに、slot と、作るときに付ける名前との対応を登録する (`chat.RegisterSlots`)。動かすときは同じ関数で、レシピを読まずに slot を作る。`chat.CheckSlots` は、一つの名前に 2 つの slot が当たるもの、一つの書き出しが 2 つの名前になるものを断る。
- 動かすときは、書き出しの名前を固定から取る (`chat.PinnedExport`、`ExportName`、`CoreAIStem`)。固定がないとき (開発中のモデル、固定のない形式) は作る。今までどおりレシピから名前を作り、作った書き出しに slot を残す (`build.json` の `slot`、取得元に置く `entry.json`)。
- `bonsaiai-dev models pin MODEL/coreai` (または `/coreml`) は、今の版のエントリを slot で固定する ([../prebuilt.md](../prebuilt.md) 5.3)。

## 動かすときにすること

1. `models.yaml` からモデルを選ぶ (機械のメモリ、チップ、NPU の種類で)。
2. 要る slot を作り、それぞれの書き出しを固定 (フォルダと digest) で、この機械のキャッシュ、取得元、`hub` のコミットから取る。固定は digest で当てるので、固定の中の名前はどこを探すかを言うだけである。
3. 書き出しの `build.json` を読み、その版をこのバイナリが読めることを確かめ (`llm.ReadBuild`)、そこに書いた形式で部品を読み込む。この道では `recipe.Get` を呼ばない。
4. プリビルド: `build.json` の `prebuilt.archs` にこの機械のチップがあれば、そのチップのものを使う。そのチップの `prebuilt.device` に並ぶプログラムは、ここでコンパイルする。

固定した書き出しがないときは、動かす処理が作る処理に変わる。バイナリに組み込んだレシピ (利用者の `recipe:` を重ねたもの) を読んで変換し、使った値を `build.json` に書く。できたものはこの機械のキャッシュに残し、その実行も次からの実行も、取ってきたものと同じに `build.json` で読み込む。利用者の `format` (`models.yaml` の `format`、`settings.format`、`--format`) が、固定したどの書き出しも持たない形式を名指すときも同じで、その形式で変換してキャッシュに残す。レシピの値がバイトになるのは、作るときだけである。

## 書き出しに書くもの

`build.json` (`llm.Build`) は、書き出しのフォルダ (`NAME.coreai`。Mac で Core ML のパッケージを動かすモデルは `NAME.mlpackage`) か、取得元がそれだけで持つ書き出しの中のフォルダ (DA3 の大きさ) に置く。読む側は、プログラムから上にたどって一番近いものを読む (`llm.ReadBuildOf`)。だから部品を一つずつ作ったり差し替えたりする書き出し (Ming-Image、MOSS) は、部品ごとに持ち、それぞれその部品のことだけを書く。

```json
{
  "version": 1,
  "slot": "chat/16g",
  "convert": {"format": "lut6", "quant": "kmeans-minmax", "format_for": ["lm_head=lut6r"]},
  "parts": {"dit": {"format": "lut8"}, "vae": {"format": "fp16"}},
  "prebuilt": {"archs": ["h14g", "h15g"], "device": {"h14g": ["vae_decoder"]}},
  "rewrites": {"sin": "series"}
}
```

- 書き方: 変換は、自分だけが知ること (部品の形式、置き換え、コードが選んだ値) を、書き出しに完了の印を書く前に `llm.AddBuild` で書く。印を書くとき (`cache.WriteDone`) に、`llm.BuildOf` (`chat.buildOf`) が残りを埋める。slot、レシピの `apple.prebuilt`、`archs`、端末に回す規則から決めたプリビルド、利用者のものを重ねたレシピの `convert` の値である。取得元から取ったもの (`entry.json` のあるもの) は、来たまま触らない。
- `convert` は、変換が使った値をレシピの名前で書いたものと、レシピが言わなかったときにコードが選んだ値である。動かすときに読むのは、グラフを組むのに要るものだけだ。部品ごとの形式 (表や専門家の行など、ホストのコードがそれに依るもの)、分け方 (`group`、プログラムの並び)、長さ (`qchunk`、`seqs`、`cache`)、置き換えがそれにあたる。`quant` と `format_for` の規則は動かすときには読まない。書き出しを調べたり、比べたり、作り直したりするために残す。
- 部品の形式は、その部品のもの (`parts`)、なければ `convert.format`、それもなければ fp16 (`Build.PartFormat`)。形式を選べない部品 (多モーダルのエンコーダー、VAE、TTS の depthformer と codec、MOSS の DAC) は書かない。
- `prebuilt` は書き出しを作るときに決める。レシピがプリビルドを信用しないとしたチップは `archs` から外す。`prebuilt` がなければ、どのチップも取らない。`BONSAIAI_COREAI_PREBUILT=any` で上書きできるのは今のまま。
- `entry.json` には今までどおり出どころ (元のファイル、その SHA-256、版、lowering) と slot を書く。ファイルの digest に `build.json` も入るので、固定すれば `build.json` も決まる。
- `build.json` より前に作った書き出し (`llm.ErrNoBuild`) は、前の読み方 (名前とレシピ) で読む。これは取得元にある前の書き出しのためだけの道で、`build.json` のあるもので固定し直したら消す。

## 版が違っても動くこと

- 動かすときに見る版は 2 つだけである。記録の版 (`build.json` の `version` と、今もある `AttnVersion`、`lowering`、`AMDExportFormat`) と、固定を通したモデルの `targets` の版だ。新しいバイナリは、知っている版はみな読む。知らない版なら、推し量らずに、別のものを作るか取る。
- レシピを変えても、動いている書き出しは変わらない。「レシピを変えたら版を上げる」([../model-recipes.md](../model-recipes.md)) は残す。作るときに新しい書き出しを作るかどうかはこれで決まるが、動かすときに今ある書き出しを読めるかどうかは、これでは決まらなくなる。
- 書き出しを動かすだけのコードは、値を作り直さずに `build.json` から読む。動かすコードが新しく何かを求めるとき (新しいプログラム、新しい入力) は、記録の版を上げ、古い書き出しを作り直す。こうして「今組み込んであるレシピで作った書き出しである」という隠れた前提をなくす。

## 移り方

動かすときにレシピを読んでいたところと、その代わり:

| 前 | 代わり | 状態 |
|---|---|---|
| `prebuiltTaken` (`apple.prebuilt`、`archs`、`Left`) | `build.json` の `prebuilt` | 済み (`build.json` のない書き出しだけレシピ) |
| レシピから作る書き出しの名前 (YuNet、Supertonic の Core ML) | slot と固定 | 済み |
| 書き出しの名前を作るための `chat.RecipeValue(…, "format")` (`chat/model.go`、`embed.go`、`speech`、`transcribe`、`systemone`、`sfx`、`music`、`ai/speech/engine`、`ai/sound/engine`) | slot と固定。形式は `build.json` から読む。名前を作るのは作るときだけ | まだ |
| プログラムの形のための `chat.RecipeInt` / `RecipeInts`: TTS の `cache`、`seqs`、`codec_frames`、d1 の `seqs`、MOSS の `dit_group` | `build.json` の `convert`。AMD は MOSS の `group` を、もう書き出しの `model.json` から読んでいる | まだ |
| 同じ関数の中の `quant`、`format_for`、`mtp_format` | 作るときの道 (ないときの変換) だけで読む | まだ |
| 画像の `FromRecipe` (`flux2klein`、`flux3klein`、`anima`、`ming`、`ai/imagegen/engine/anima.go`): `group`、`qchunk`、部品ごとの形式 | `build.json`。`FromRecipe` は変換するときだけ呼ぶ | まだ |
| `prep/coreai.go` (sfx: チップごとのレシピの置き換え) | チップの形ごとの slot と、`build.json` の `rewrites` | まだ |
| AMD の書き出し (`iron.Manifest`、AMD のスクリプトの `model.json`) | その横に `build.json`。AMD の固定は、今は書き出しの名前で引く | まだ |
| `sharedexport.go` の `sourceKey`、`qnnprebuilt.go` の鍵に入るレシピの指紋 | 鍵は、作るときと、作ったものを分け合うときのもの。レシピを読んでよい。固定のある実行は鍵を作らない | このまま |

進める順は次のとおり。残りの Core AI の種類を一つずつ (それぞれ `RegisterSlots` を書き、`models.yaml` で固定する)、次に AMD、最後に下のテストを足す。

### 読む側はレシピを読まない (2026-12-04)

ソースに書き戻さない機械 (読む側: 何も変換しない) で、NPU が AMD か Apple のものなら、models.yaml を読むときに `model-recipes.yaml` を読まない (`chat.runsRecipes`)。実行は固定と書き出しだけで決まる。書き戻すソースがある機械 (作る側)、まだ固定のない NPU (Intel、Qualcomm)、`bonsaiai-dev` (`chat.AlwaysRecipes`)、`BONSAIAI_DEV=recipes` は今までどおり読む。

- 動かすときに要るものは models.yaml に移した: Mac のチップの制限 (`chips`、前はレシピの `apple.chips`)。作るときは `chat` がこれをレシピに渡し (`recipe.ModelsChips`)、指紋も同じ値になる
- `BONSAIAI_DEV=norecipe` は組み込みのレシピを読んだ (`recipe.Builtin`) ことも言う。AMD の読む側の実行で 0 回

### AMD (2026-12-03 に実装)

AMD の NPU は、固定した書き出しを名前と固定 (フォルダと digest) だけで探して取り、レシピを読まない。書き出しは今も自分の形を `manifest.json` と `model.json` に持っているので (グラフ、形式、MOSS の `group`、埋め込みの `seqs`)、`build` の節はまだ足していない (足すと `tools/amd` の hash が変わり、全部の版と固定を上げ直すことになる)。

- `chat.AMDPinned` / `AMDPinnedParts`: モデルのその名前の固定を、ここ (固定の digest のもの) から、なければ取得元の固定のフォルダから取る。どの種類の `PrepareAMD` と準備の計画 (parts) も、レシピから鍵や版を作る前にこれを呼ぶ。レシピを読むのは、どの取得元にもないとき (この機械で作るとき) だけ
- 古さ (`cache.ExportStale`): AMD の書き出しは、固定があれば digest が違うものだけが古い。レシピの版や鍵 (`sourceKey`) は見ない。固定と版が合っていることは `TestPinsOfVersion` が作るときに見る
- チャットのモデルの書き出しの名前は、レシピの引数 (`AMDExport` の `-q4`、`-p16`) からではなく固定から取る (`chat.AMDRunName`)。一つの対象に固定がいくつもあるモデルは、models.yaml の `export` (モデルと variant) がどれを動かすかを言う (LFM2-8B-A1B、gpt-oss-20b、Qwen3.6-35B-A3B)。それがレシピの作る名前と同じことは `TestAMDRunNames` が見る
- 確かめ: 組み込みのレシピを空にした AMD の機械で、NAS だけから準備して動かした (チャット、VL、Audio、Omni、翻訳、埋め込み、Whisper、TTS、Supertonic、d1、視覚、DA3、MoGe、MOSS、magenta、Anima、FLUX.2、FLUX.3。LFM2-8B-A1B はメモリに応じて -q8 と -q8-p16)。`TestAMDPinnedWithoutRecipe` も空のレシピで固定を取る
- AMD の機械で CPU で動くモデル (swift-f0、basic-pitch、PP-OCR、YuNet) と magenta の CPU の部分の Core ML パッケージも、`coreml` の slot で固定した (2026-12-03、NAS の v5 は前の版を `bonsaiai-dev sources rebrand` で、magenta は `bonsaiai-dev models package magenta-realtime-2-small/coreml` で作り、前の版は消した)。magenta の MusicCoCa のパッケージを取得元から取ったときは、ホストが読む横のファイル (`.table`、`.patches`) を TensorFlow Lite のモデルから書く。どれも NAS だけでレシピを 0 回読んで動く。models.yaml を読むときにレシピを重ねること (`applyRecipe`) はまだ残る (Apple が使う)

テスト: `TestRunDoesNotReadRecipes` は、組み込みのレシピを空にして動かす側のパッケージを組み、種類ごとに `testdata` の固定した書き出しを読み込む。動かす側のファイルが `recipe.Get`、`RecipeValue`、`FromRecipe` を呼ばないことは、静的に確かめる (`TestAppleCodeNamesNoOtherNPU` と同じやり方で)。

Apple で今あるもの (2026-12-03): `recipe.Reads` がレシピを読んだ回数を数え、種類ごとの固定の経路のテストを `recipetest.NoReads` で包んでいる (音、視覚、画像生成は `Prepare` 全体、チャットは `takePinned`)。`BONSAIAI_DEV=norecipe` は読むたびに呼んだ所を出す。`tools/coreai/norecipe-check.sh` は、画像生成のほかの用途ごとに一番軽いモデルを自分の取得元に作り直し、slot で固定して、重みのない空のキャッシュから準備して動かす。M1 で読み 0 回。動かす側のファイルは、作る経路 (固定がない、利用者の形式) で今もレシピを読むので、静的な確かめはまだ入れていない。

## 未決

- Core AI の `CodeHash` は、動かすときだけ読むファイルを除いている。動かす側がレシピの値を読まなくなれば、それらのファイルは書き出しを変えられなくなるので、除く一覧を簡単にできる。

## 採らなかったもの

- **レシピのファイルの写しを書き出しに入れて、動かすときに読む。** 動かす側がレシピの形 (モデル、世代、`variants`、チップごとの規則) を解釈し続けることになり、それはコードと一緒に変わってしまう。`build.json` は、その書き出しを作った値だけを、その書き出しについて決まった形で、自分の版をつけて持つ。
- **記録をそれぞれの manifest (`llm.Manifest`、画像と音声の manifest) に入れる。** manifest の形はモデルの種類の数だけあり、manifest のない書き出しもある。書き出し (か部品) ごとに一つのファイルなら、どの種類でも同じに読める。
- **量子化を `models.yaml` に書く。** `models.yaml` が 2 つ目のレシピになり、選んだものと作ったものの食い違いが戻ってくる。`models.yaml` は書き出しの中から選び、書き出しは自分が何であるかを言う。
- **書き出しが `build.json` を持てば固定 (pin) を外す。** 固定は「このリリースがどの書き出しを取って信じるか」を、`build.json` は「手元の書き出しが何か」を言う。固定がなければ、動かすときにまたレシピから名前を作るか、同じ `build.json` の書き出し (別の版の道具で作ったもの、作り直したもの) から選ぶことになり、新しいものが置かれると試していないバイトに黙って乗り換える。書き換えられた `vN` のフォルダを外すのも digest で、書き出しの中にある `build.json` にはできない。`memory`、`bytes`、`disk` も固定した書き出しを測った値である。`build.json` で要らなくなるのは、動かすときに名前を作ることと、動かすときに `targets` を読むこと (作るときには残る)。固定のフォルダは手がかりになり、決めるのは digest。固定しないのは、`develop: true` のモデルとこの機械が変換したものだけ。
