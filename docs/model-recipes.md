# モデルのレシピ (`model-recipes.yaml`)

モデルの変換を、誰がどの機械で作っても同じものにするための定義。どう作るかを、ここに書く。どのモデルを選び、どこから取るかは models.yaml に置く。

- **models.yaml**: 選ぶものと取るもの。モデルの取得元、メモリ、サイズ (`npu.*.sizes`)、固定した書き出し (`exports`)
- **model-recipes.yaml**: 作り方。形式と量子化とプログラムの分け方 (`convert`)、どのチップ・世代向けに作るか、何本同時に作るか、通らないプログラムをどうするか、AMD の書き出しのスクリプトと引数、道具の版

どちらもリポジトリの直下にあって、バイナリに組み込まれる (`bonsaiai.ModelsYAML`、`bonsaiai.RecipesYAML`)。読むのは `internal/recipe`。

目指す形は、動かすときにレシピを読まず、作った値を書き出しの `build.json` に残し、書き出しを用途 (slot) で固定すること ([design/self-contained-exports.ja.md](design/self-contained-exports.ja.md))。Core AI の書き出しは `build.json` を書き、プリビルドを取るかはそれで決める。slot での固定は YuNet と Supertonic から。ほかはまだ、動かすときも形式などをレシピから読んでいる (`chat.RecipeValue`、`RecipeInt`、`FromRecipe`)。

## 1. 作るコマンド

```sh
bonsaiai-dev models package FLUX.2-klein-4B
```

- ターゲットを書かなくてよい。Core AI の書き出し (`.aimodel`) を作り、取得元 (`BONSAIAI_MODEL_SOURCE …?writeback=true`) に置く。**チップごとのプリビルドは作らない** (オプトイン、2026-11-29)。端末のコンパイルに寄せる: coreai-build のプログラムは、オフラインのビルドでは分からない形で端末で誤ることがある (チャットの答えの文字化け、絵の縞) ので、Metal Toolchain が直るまでは各 Mac がコンパイルする。`--prebuilt` を付けると、レシピに `prebuilt: true` のあるモデルを、続けてレシピのチップ (`archs`) 向けにプリビルドして置く
- 書き戻す取得元がないときは、作ったものは手元に残る (プリビルトは書き出しの隣の `EXPORT.prebuilt/ARCH`)。エラーにはしない
- 書き出しのフォルダだけを書いたときは、`--prebuilt` (レシピのチップ向け) か `/coreai-ARCH` が要る。`bonsaiai-dev models fetch` も同じく、プリビルドは `MODEL/coreai-ARCH` と書いたときだけ取る
- `MODEL/coreai-h14g` のようにチップを書くと、そのチップだけを作る。並列数と、実機に回すプログラムは、そのときもレシピのとおり
- チップによって書き出しが違うモデル (FLUX.2 klein は M1 だけ別: models.yaml の `npu.apple.generation_edits`) は、M1 として作った書き出しを h13 の種類 (h13g、h13s、…) だけに、M2 として作った書き出しをそのほかの種類だけにプリビルドする (`chat.TakesExportsOf`)。ほかのチップの書き出しのプリビルトは作らない。手元の書き出しを `bonsaiai-dev prebuild EXPORT_DIR` で作るときは、この振り分けがないので `-arch` で種類を名指しする
- 手元の書き出しだけをプリビルドするときは `bonsaiai-dev prebuild -put EXPORT_DIR`。どのモデルのレシピかは、書き出しの `entry.json` の `model` から決める (`-model NAME` で指定もできる)。`-arch` を書かないと、`prebuilt: true` のモデルの書き出しだけをレシピのチップ向けに作り、ほかのモデルの書き出しは一言出して飛ばす。測り直すときは `-arch` (`models package` なら `MODEL/coreai-ARCH`) で名指しすれば、どのモデルでも作る
- `-arch` と `-j` は、レシピより優先する。確かめのとき以外は書かない
- 作り直すとき (版が上がったときなど)、source (`main.hash`) の変わらない部品は、同じモデルのフォルダにある前の書き出しの prebuilt を流用して、コンパイルしない。流用するのは、記録 (`NAME.coreai.prebuilt/ARCH/build.json`) で同じ coreai-build、同じかより少ない同時数、端末に任せる決まりなし、NE に乗っている、端末で落ちた印なし、と分かるものだけ。記録のない prebuilt は、その場所では使うが、ほかの書き出しへは流用しない。端末で落ちた印 (`failedToSpecialize`) は動かしたときに自動で付き、`bonsaiai-dev prebuild -mark` でも付けられる ([prebuilt-reuse](prebuilt-reuse.md))
- AMD のレシピ (`amd`) があるモデルは、Linux と Windows ではターゲットを書かなくても、レシピの世代 (`generations`) の書き出し (`amd-xdna2`) を作る。Mac では AMD の分を、ほかの OS では Core AI のプリビルドの分を、一言出して飛ばす
- `MODEL/amd-xdna2` のように世代のターゲットを書くと、その世代だけを作る。BonsaiAI がまだ動かさない世代 (`amd-xdna1`) と、レシピが `skip` する世代は、理由を出して止まる

## 2. ファイルの形

```yaml
version: 1

tools:
  coreai-build: 3605.6.3        # coreai-build --version。違う版では止まる (--any-tools で作れる)

apple:                          # どのモデルにも効く既定
  archs: [h13g, h14g, h15g]     # プリビルドするチップ (h13g M1、h14g M2、h15g M3)。プリビルドするのは prebuilt: true のモデルだけ
  jobs: 2                       # coreai-build を何本同時に動かすか

models:
  FLUX.2-klein-4B:              # models.yaml のモデルの名前
    apple:                      # archs と jobs は既定より優先し、prebuild は既定のあとに足す
      prebuilt: true            # --prebuilt のビルドで archs 向けにプリビルドする。動かすときも、archs のチップのものだけを使う
      prebuild:
        - arch: h13g                                    # 1 つか並び。省くと全部
          export: "flux.2-klein-4b-8sizes-*"            # 書き出しの名前のパターン。省くと全部
          programs: [dit_single_*]                      # プログラムの名前のパターン (.aimodel なし)
          do: device                                    # プリビルドせず、端末のコンパイラに任せる
          why: "RegAlloc: failed to allocate tensors with fixed L2 hint"   # coreai-build が何をしたか
          checked: 2026-11-22                           # それを見た日
```

置き換え (`rewrite`) は、チップによって通らない演算を、どう書くかを決める:

```yaml
  MOSS-SoundEffect-v2.0:
    apple:
      rewrite:
        - arch: [h15g, h15c, h16g, h16s, h16c, h17g, h17s, h17c, h17d]  # 1 つか並び。省くと全部
          op: sin                       # 演算 (recipe.Ways にあるもの)
          as: native                    # 書き方。sin は series (既定) か native
          why: "..."
          checked: 2026-11-23
```

- 書き方の一覧と既定は `internal/recipe` の `Ways` (sin: `series` 範囲を縮めて級数、`native` 演算そのもの)。規則のないチップは既定
- 置き換えは変換のときに選ぶ (書き出しにはバイトコードしか残らない)。そこで、既定でない置き換えを、その演算を持つ書き出しの名前に入れる (`bonsaiai-dac-r3-fp16-sin-native.coreai`)。チップごとに自分の書き出しを取ってくる
- `bonsaiai-dev models package MODEL` は、置き換えの組ごとに 1 つずつ書き出しを作って置く (`Apple.RewriteArchs`)
- 動かすときは、その Mac のチップ (`coreai.Arch`) の規則で選ぶ。比べるときは `BONSAIAI_DEV=rewrite=sin:series` (または `sin:native`) で、その Mac の分だけ上書きできる
- 置き換えを使うモデルのコードは、`llm.Options.Rewrites` を読んで書き分け、書き出しの名前に `recipe.Suffix` を付ける (MOSS の DAC: `sfx.DACOps`)

チップ (`models.yaml` の `chips`。2026-12-04 にレシピの `apple.chips` から移した: 動かすときも読むので) は、そのチップの Neural Engine がほかより受けられないものを書く。会話のモデルの変換がチップで変わるのはこれによる (`chat.ExportChips` の M1 の書き出し)。動かすときは、いくつのプログラムを一緒に読み込むかをこれで決める:

```yaml
chips:   # models.yaml
  M1:
    hold_mib: 2867   # 一緒に読み込む重みがこれを超えると呼び出しが遅くなる: 生成のプログラムがプロンプトも読む
    whole: false     # 短い会話の分けないプログラムを作らない (注意で分けたものより遅い)
    gather_nd: false # gather_nd で倍率を選ぶ専門家のプログラム (混合専門家) を断る
```

- 書いていないチップは、どれも受けられる (M2 以降)。自分の models.yaml で上書きできる (作るときも、`chat` がレシピに渡す)
- 会話のモデル (`code` に `internal/chat/model.go`) の指紋 (`AppleFingerprint`) に入る: 値を変えたら、そのモデルの版を上げる

- 知らないキー、知らない版、知らないチップの名前、知らない演算と書き方は、読むときに誤りにする
- `why` と `checked` は省けない。あとで Metal Toolchain が上がったときに、その規則がまだ要るかを確かめるため
- パターンは `path.Match` の形 (`*` は何文字でも)

### AMD (`amd`)

AMD の NPU の書き出しは、`tools/amd` のスクリプトを IRON の環境で動かして作る。どのスクリプトを、どの引数で動かすかをレシピに書く。前は models.yaml の `amd_export` (チャットのモデル) と Go のコード (画像、深さ、ラベル、検出など) に分かれていた。

```yaml
amd:                            # どのモデルにも効く既定
  generations: [xdna2]          # 作る世代: xdna1 (Phoenix、Hawk Point: IRON の npu1)、xdna2 (Strix、Krackan: npu2)
  extra:
    xdna1: [--device, npu1]     # その世代で、どのスクリプトにも足す引数 (どれも --device を取り、既定は npu2)

models:
  gpt-oss-20b:
    amd:
      script: iron_export_lm.py                                  # tools/amd のスクリプト
      args: [gptoss, "{in}", "{out}", --max-seq-len, "32768", --prefill-chunk, "256", --expert-places, "16", --host-route]
      variants:                                                  # models.yaml の variants と同じ GB のキー
        24: [gptoss, "{in}", "{out}", --max-seq-len, "32768", --prefill-chunk, "256"]
      extra:
        xdna1: [--cols, "4"]                                     # 既定の extra のあとに足す
  FLUX.2-klein-4B:
    amd:
      script: iron_flux2klein.py
      args: ["{in}", "{out}", --size, "{sizes}"]
      generations: [xdna1, xdna2]                                # 既定より優先
      skip:                                                      # 作らない世代と、その理由
        - generation: xdna1
          why: "..."
          checked: 2026-11-23
```

- 置き場所 (`{...}`) は 1 つの引数まるごとで、動かすコードが入れる: `{in}` コードが用意したもの (チェックポイントのフォルダ、ONNX のファイル、Anima のフォルダ)、`{out}` 書き出しのフォルダ、`{sizes}` 大きさの並び (models.yaml の `npu.amd.sizes`、Anima は `aspect.Of(16)`、Supertonic は `supertonic.Sizes`)、`{size}` (検出と姿勢の入力の大きさ)、`{outputs}` (コードが ONNX から選んだ出力)、`{dit}` (Anima の DiT のファイル)。コードが入れない置き場所を書くと、作るときに止まる
- スクリプトの名前は、動かすコードが読む書き出しのもの (`iron_whisper.py` の書き出しを読むのは Whisper のコード)。違うスクリプトを書くと、作るときに止まる
- `iron_export_lm.py` の args のうち `{in}` と `{out}` を除いたものが、そのまま models.yaml の `amd_export` だったもの。書き出しの名前 (`-q4`、`-q6`、`-p16`) と取得元のキーになる。動かす側もこれを読む (`chat.Model.AMDExport`)
- ほかのスクリプトの書き出しのキーは、前と同じで、コードの版 (`ExportVersion`) と、FLUX.2 klein、FLUX.3 klein、MOSS は args (`{in}` `{out}` を除く) も入る。手で作った書き出し (DA3、MoGe、SigLIP2、YuNet) は名前だけ。キーの中身は前と同じにしたので、取得元の書き出しとピンはそのまま使える。Anima は元のデータもキーに入れる (下の `key`)
- `extends` のモデル (自分の定義ファイルのものも) は、自分のレシピがなければ、継承元のモデルのレシピで作る。自分のレシピがあれば、継承元のレシピの上に重ねたもので作る (8 節)
- 世代ごとに別のターゲット (`amd-xdna1`、`amd-xdna2`) に置く。BonsaiAI が動かすのは今は `amd-xdna2` だけ (`recipe.Built`) なので、xdna1 のレシピは読んで確かめるが、作らない

#### 版 (`version`)

```yaml
  LFM3-1.7B:
    amd:
      version: 1        # レシピを変えたら上げる
      script: iron_export_lm.py
      ...
```

- `version` は、そのレシピが作るものの版。取得元には `vN` のフォルダで置く (`converted/MODEL/amd-xdna2/EXPORT/v1`)。前は models.yaml の `targets: {amd-xdna2: {version: N}}` だった。組み込みの models.yaml には書かない (自分の定義ファイルに書けば、そちらが優先)
- **レシピか道具を変えたら版を上げる**。版の中身は `internal/recipe/testdata/amd-versions.txt` に残してある: レシピの指紋 (`Fingerprint`) と、そのスクリプトが読む `tools/amd` のファイルの hash (`ToolsHash`: スクリプトと、それが import するモジュール、それらが名指しするカーネル。`iron_export_lm.py` はそのアーキの分、`LMHash`)。同じ版のままどちらかが変わると `go test ./internal/recipe` が落ちる。版を上げたら `go test ./internal/recipe -run TestAMDVersions -update` で書き直す
- **ピンはその版のもの**。ピンのフォルダの版 (`vN`) がモデルの版と違うと、そのピンは取らない (`chat.Pin.OfVersion`)。版を上げると、前のピンの書き出しではなく、その版のものを作るか取る。組み込みのピンがどれもその版のものであることは `go test ./internal/chat` (TestPinsOfVersion) が見る。レシピより前にピンした `v0-HASH` は版 1 のものとみなす
- 版を上げたら、作り直して置き、ピンし直す (`bonsaiai-dev models package MODEL/amd-xdna2`、`bonsaiai-dev models pin MODEL`)。手元で確かめるときは、手元の前の書き出し (`~/.cache/bonsaiai/entries/amd-xdna2/EXPORT`) を消してから作り直す
- `vN` は道具の hash によらず取られる (キーの比べから道具を除く)。道具が変わったことは、上の `ToolsHash` で版を上げさせて知らせる
- **作るものが変わらないとわかるなら、版を上げずに `-update` だけでよい** (Apple の `CodeHash` と同じ)。PR にそう書く
- **ハッシュは、そのモデルが読むものだけを見る** (2026-12-02)。一つのモデルのための変更が、ほかのモデルの版を動かさないように:
  - **カーネル**: `ToolsHash` に入るのは、スクリプトとそれが import するモジュールが名指しするカーネル (`kernels/NAME.cc`) と、それらが `#include` する `kernels/` のヘッダーだけ (`amdtools.kernelsOf`)。部品から組み立てる名前 (`f"{fmt}_mv.cc"`) は、合うもの全部 (`q4_mv.cc`、`q6_mv.cc`、`q8_mv.cc`)。どのモジュールも名指ししないカーネルがあると `go test ./tools/amd` (TestKernelsNamed) が落ちる。前は全部のカーネルが全部のモデルに入っていて、どこからも使わない `dwconv3.cc` も消せなかった (消した)
  - **共通の部品**: 画像などのスクリプトが共通に使う部品 (重みの読み込み、bf16、DiT の注意、Qwen-Image の VAE の段、`PREC`、`DIT_FMT`) は `iron_shared.py` にある。前は `iron_anima.py` にあり、23 本のスクリプトがそれを import していたので、Anima の書き出しの引数を一つ変えても AMD のほぼ全部のモデルの `ToolsHash` が変わった。`iron_anima.py` には Anima の書き出しだけが残る
  - **チャットのモデルのアーキテクチャ**: `LMHash` が読むモジュールは、`iron_export_lm.py` の `MODELS` のエントリのモジュールから import をたどる (`amdtools.lmRoot`)。Go の表 (`lmArch`) はなくした。新しいアーキテクチャは Python だけで足せる。ただし `iron_export_lm.py` 自体はどのチャットのモデルも読むので、そこを直せばチャットのモデル全部の `LMHash` が変わる
  - このとき (カーネルの選び方、`iron_shared.py` への移動、`lmArch` をなくす) は作るものが変わらないので、AMD の全部のモデルを `-update` だけにした
- まだ見ないもの: コードや models.yaml から入る値 (`{sizes}` の大きさ、`{size}`、`{outputs}`)。これを変えたときは、手で版を上げる
- 版 1 は、models.yaml の `amd_export` と Go のコードからレシピに移したときのもの (2026-11-23)。作るものは同じ (作り直してバイトまで同じことを見た) なので、作り直さず、取得元のピンした書き出しを `v1` にコピーして版だけ書き換え、ピンを `v1` に移す。2026-11-23 は 12 個 (LFM3 の 4 つ、Gemma 4 の 2 つ、Qwen3.5 の 3 つ、gpt-oss-20b の 2 つ、Qwen3.6-35B-A3B の q4) を移したところで NAS が書き込みを受けなくなった。残りの 34 個のピンは前の `v0-…` のまま (ピンはフォルダの名前によらず中身の digest で取るので、そのままで動く)

#### チャットのモデル (`iron_export_lm.py`) のモデルごとのもの

`iron_export_lm.py` は、どのチャットのモデルの書き出しも読む (`LMHash` の `lmCommon`)。ここにモデルごとのことを書くと、一つのモデルのための変更で全部のチャットのモデルの版が動く。なので、モデルの名前を一つも持たない (2026-12-02、`TestLMArchCoversModels`)。モデルごとのものは次のように置く:

- **値はレシピに**: どのモデルか (`args` の最初の語 `MODULE:NAME`: `iron_qwen3:Qwen2`)、形式 (`--q4`、`--attn`、`--mlp`、`--head`、`--expert-places` など)、プロンプトの塊の行 (`--prefill-chunk`: 既定 1024、Qwen3.5 は 512)、その注意のパイプライン (`--mha-pipelines`: 既定 8、Qwen3.6 は 1)。前は `iron_export_lm.py` の `MODELS` の表とモデルごとの既定だった
- **コードはそのモデルのモジュールに**: `MODULE` の `bonsaiai_arguments(ap, name)` (そのモデルの引数) と `bonsaiai_model(a, name)` (形式の install をしてクラスを返す)。塔のあるモデルは `bonsaiai_multimodal()` (manifest の `multimodal`) と `bonsaiai_grids()` (塔の語の表)。gpt-oss は、読み込むときに場所の数を読むので、入口のモジュール `iron_gptoss_lm.py` が環境を決めてから `iron_gptoss` を読む
- **共通の部品**: `iron_manifest.py` (版の manifest と bank。画像などのグラフの書き出し `iron_graph.py` もこれだけを読む)、`iron_hostple.py` (ホストの表を書く。Gemma 4 の PLE は `iron_gemma4ple.py`)。モデルの名前を持たない
- 新しいモデルは、モジュールとレシピを足すだけ。`iron_export_lm.py` も Go (`amdtools`) も変えない。`LMHash` はモジュールのファイルから import を辿る (`amdtools.lmRoot`)
- 版: 2026-12-02 に全部のチャットのモデルの版を一つ上げた (最初の語が変わり、書き出しのキーが変わったので、作り直して置き、ピンし直す)
- 確かめ方: 前と後の `tools/amd` で、全部のレシピ (variants、Ming の text、LFM3 の TTS も、26 ケース) を乱数の重み (`--random-weights 1`) で書き出し、どのファイルもバイトまで同じだった。チェックポイントは `config.json` と safetensors のヘッダーだけ (中身は疎なファイル)。Qwen3.6-35B は乱数の重みで 60 GB を超えるので 8 層にした。画像などのモデル (`iron_graph.py` の import 先だけが変わった) は ToolsHash を `-update` だけにし、YuNet と Anima-Turbo を作り直してバイトまで同じことを見た

#### 元のデータのキー (`key: source`)

```yaml
  Anima-Aesthetic:
    amd:
      version: 4
      script: iron_anima.py
      args: ["{in}", "{out}", --size, "{sizes}", --dit, "{dit}", --text-encoder, qwen_3_06b_base.safetensors]
      key: source       # 書き出しのキーに、モデルのファイル (models.yaml) と args を入れる
```

- 手で作った書き出し (`iron-import`、名前で探すもの) のキーに、Core AI の書き出しと同じく、モデルの元のデータを入れる: models.yaml の取得元 (`from`)、`file`、`with`、`sha256` (`chat.ImportedRecipe`)。それらの digest (`data`) の頭 8 桁を、取得元のフォルダの名前に付ける (`converted/Anima-Turbo/amd-xdna2/anima-turbo.amd-npu2/v4-1a2b3c4d`)
- **モデルの新しいリリースへの差し替えは models.yaml だけ** (Anima-Turbo v1.1 → v1.2、2026-12-02)。`file` と `sha256` を書き換えると、キーとフォルダが変わるので、前のリリースの書き出しは取らずに、新しいものを取ってくるか作る。レシピも `tools/amd` も変わらないので、版 (`version`) は上げない (`TestAMDVersions` は落ちない)。前のリリースの書き出しは取得元の隣のフォルダに残るので、前の BonsaiAI はそれを使い続ける
- 手元の書き出し (`entries/amd-xdna2/NAME.amd-npu2`) のうち、`entry.json` の元のデータが models.yaml と違うもの (前のリリース、`key` の前に作ったもの) は古いとして飛ばし、取り直すか作り直す (`chat.staleSource`)。`entry.json` のない手作りのもの (`~/models` など) は、`dit_blocks` の manifest の `checkpoint` (書き出したファイルの名前) が models.yaml の `file` と違えば使わない (`chat.OfModelFile`)。違うリリースのものを、新しいリリースとして取得元に置かないように
- `key: source` のモデルは、models.yaml の `sha256` で `file` を固定する (`TestSourceKeyedPinned`)。ファイルの名前が同じまま中身が変わっても、キーが変わるように
- **作り方の選択 (量子化、精度、プログラムの分け方) もレシピの args に書き、スクリプトの既定に任せない**。`key: source` のレシピの args は書き出しのキー (`args`、フォルダの digest) に入り、指紋 (`Fingerprint`) には入らない: args を変えると別の書き出しになり、版は上げない。スクリプトの既定を変えると、そのスクリプトを読む全部のモデルの `ToolsHash` が変わる (`DIT_FMT` は `iron_shared.py` にあり、FLUX なども読む)
- **モデルのファイルの名前を、スクリプトにも Go にも書かない**。リリースが変わるたびに、ハッシュ (`ToolsHash`、`CodeHash`) が変わってしまう。`iron_anima.py` (と `anima_gptq.py`、`tools/ref/ref_anima.py`) の `--dit` と `--text-encoder` には既定がなく、レシピが渡す: `{dit}` は models.yaml の `file`、テキストエンコーダーはレシピの引数
- 落とすファイルは models.yaml の `sha256` が決める (`chat.PinnedFiles`): `ROLE/FILE` は `with` の ROLE のリポジトリのファイル、ほかはモデルのリポジトリのもの。リポジトリの名前も models.yaml (`from`、`with`) から取る (`prep.animaRoot`、`bonsaiai-dev sources import` の Anima のフォルダ)。書き出しがないときのエラーは、レシピから手で作るコマンドを組み立てる
- 新しいリリースのファイルが、取得元やこのマシンの lock のコミットにないとき (リポジトリにあとから足されたとき) は、HF の今のコミットにあって sha256 が models.yaml と同じなら、そこから取る。このマシンの lock はそのコミットに移る。取得元の lock は動かないので、`bonsaiai-dev sources update OWNER/NAME` で動かす (動かすまでは、取得元のある機械は実行のたびに手元のファイルの SHA-256 を確かめ直す)
- `key` を足すのはレシピを変えること (指紋に入る) なので、Anima は版 4 にした (Anima-Turbo は PR #470 で 4 にしたが、まだどこにも置いていなかったので、4 のまま)。キーが変わったので、Anima-Aesthetic (ファイルは v1.1 のまま) も v4 として置き直す。作るものは版 3 と同じなので、手元の書き出しを `bonsaiai-dev sources import ~/.cache/bonsaiai/entries/amd-xdna2/anima-aesthetic.amd-npu2` で置けばよい (キーが違えば記述し直す)。`sources import` は、`dit_blocks` の `checkpoint` が models.yaml の `file` と違う書き出し (前のリリース) を断る
- 新しいリリースを作って置くには `bonsaiai-dev models package Anima-Turbo/amd-xdna2` (書き戻す取得元に置く)。作るものが変わらないかを確かめるのは、そのモデルを使う機械 (Ryzen AI) で

#### 仕上げ (`finish`)

```yaml
  LFM3-1.7B:
    amd:
      version: 2
      finish: [{tokenizer: [tokenizer.json]}]   # 書き出しにした後で、こうする
  Anima-Turbo:
    amd:
      finish: [{tokenizer: [text/qwen_tokenizer.json, text/t5_tokenizer.json]}]
```

- スクリプトや変換が書き出しを作った後、置く (`out.part` を `out` にする、`entry.json` を書く) 前に、ビルドがする手順。順に、一つの手順に一つの種類 (`internal/finish`、`recipe.Step`)
- `tokenizer`: 書き出しの中のトークナイザーのファイル (書き出しの中のパス) を、それぞれ隣のバイナリのファイル (`tokenizer.tok`、`qwen_tokenizer.tok`) にして、元のファイルを消す。実行するときは JSON を読まずに、バイナリのファイルを mmap してそのまま引く (Gemma 4 の 32 MB の tokenizer.json で、読み込み 480 ms・194 MB → 0.6 ms・ほぼ 0)。バイナリのファイルは元と同じに符号化することを、書いた後で確かめる
- `remove`: 書き出しの中の、実行するときに読まないファイル (書き出しの中のパス) を消す。ないものは消えたものとする。スクリプトが自分のために書くものや、前の手順が読むもの (`tokenizer_config.json`: PLaMo の `tokenizer` の手順が読み、バイナリのファイルが値を持つ) に。`iron_export_lm.py` のチャットのモデルは `finish: [{tokenizer: [tokenizer.json]}, {remove: [tokenizer_config.json]}]` (版 3)。スクリプトを変えず (`iron_export_lm.py` はほとんどのスクリプトが読むので、変えると全部の版が上がる) にレシピで決める
- ツールのチェック用のデータ (`manifest.json`・`model.json` の隣の `check/`: `iron_export_lm.py` が必ず書く `check/words.json`、`--check` の入出力) は、エントリに入れない (`store.Describe`)。手元のテストは作ったフォルダから読む
- 書き出しに、`finish` が挙げていないトークナイザーのファイル (`tokenizer.json`、`NAME_tokenizer.json`、`tokenizer.jsonl`) が残っていたら、ビルドは止まる。挙げ忘れたモデルが JSON のまま出ていかないように
- `finish` を変えるのはレシピを変えること: 指紋 (`Fingerprint`) に入るので、版を上げないと `go test ./internal/recipe` が落ちる。手順の種類ごとの版 (`recipe.StepVersions`、tokenizer はバイナリの形の版) も指紋に入る
- 前の版の書き出しを作り直さずに新しい版にするには: 手元の書き出しのフォルダで `bonsaiai-dev sources import --finish DIR` (仕上げをして、今の版として置く)、それから `bonsaiai-dev models pin MODEL`。Core AI の書き出し (`models/MODEL/NAME.coreai`) も同じコマンドで置ける (ピンはない)
- Apple (`models.NAME.apple.finish`) も同じ形。Core AI の書き出しを置く前 (`chat.FinishCoreAI`) にする。AMD と同じに、トークナイザーのテキストが残った Core AI の書き出し (finish のないモデル、モデルの分からないもの) は置かない
- 書き出しにない (元のチェックポイントから読む: Apple、Intel、CPU のチャット、TTS、Whisper、sfx、d1) トークナイザーは、取得元のエントリ `tokenizer` (`converted/NAME/any/tokenizer/v0-HASH`、キーはリポジトリとコミットとファイルとバイナリの形の版) のバイナリのファイルを取ってきて使い、tokenizer.json は落とさない (`chat.PrepareTokenizer`)。取得元にないときは JSON を落としてここでバイナリにし、書き戻す取得元に置く。前もって全部置くには `bonsaiai-dev sources tokenizers`
- それ以外にテキストのまま読んだトークナイザー (手で渡したファイルなど) は、初めに読んだときにキャッシュの根にバイナリのファイル (`KEY.tok`) を残し、次からはそれを mmap する

### Apple の版 (`version`、`code`、`convert`)

Core AI の書き出しは Go のコードが作る。どの値で作るかを `convert` に、どのコードが書くかを `code` に、その版を `version` に書く。AMD の `script`・`args`・`version` と同じ考え。

```yaml
apple:
  code: [internal/mlpackage, internal/coreai/ailower, ...]   # どの変換も書くのに使うコード
models:
  flux-3-image-klein:
    apple:
      version: 1                # convert か code を変えたら上げる
      code: [internal/imagegen/flux3klein, internal/imagegen/flux3klein/mil, ...]
      convert:                  # 前はコードの定数だった値。コードの名前で書く
        text_format: lut8
        dit_format: lut8
        text_group: 4
        single_group: 5
```

- `version` は、そのモデルの Core AI の書き出しの版。取得元には `vN` のフォルダで置く (`converted/MODEL/coreai/EXPORT/v1`)。プリビルドは書き出しのバイト列で引くので、版によらない
- **版 1 は、レシピに移す前と同じもの** (2026-11-24)。書き出しの名前も中身も前と同じ。取得元の前の書き出し (`v0-HASH`) は、同じ鍵なら版 1 として取る (AMD と同じ `Unversioned`)。取ったマシンが `v1` に置き直すので、コピーは要らない
- **convert かコードを変えたら版を上げる**。`internal/recipe/testdata/apple-versions.txt` に、モデル、版、`convert` の指紋 (`AppleFingerprint`)、`code` の hash (`CodeHash`) を残してある。版が同じままどちらかが変わると `go test ./internal/recipe` が落ちる。版を上げたら `go test ./internal/recipe -run TestAppleVersions -update` で書き直す
- `CodeHash` は、`code` の各パッケージの Go のファイル (テストを除く) を、コメントを除いて gofmt の形にしたものの hash。コメントや並べ方を直しただけでは変わらない。`.go` で終わる名前は、そのファイルだけ (変換のほかのこともするパッケージ: `internal/llm` の書き出しの部分、`internal/chat/model.go`)。`!FILE` は、そのパッケージのうち動かすときだけ読むファイルを除く (`internal/llm/experts/host.go`、`internal/llm/lfm3vl/preprocess.go`)。除いたファイルが定めるものを、パッケージのほかのファイルが使ってはいけない (使うと、そのファイルの変更が書き出しを変えても CodeHash が変わらない)。`TestExcludedFilesUnused` が、除いたファイルなしでパッケージを型検査して確かめる
- **作り直してバイトまで同じなら、版を上げなくてよい**。共通のコード (`apple.code`) はどのモデルも使うので、そこを直すと全部のモデルの test が落ちる。`tools/coreai/same-exports.sh BASE MODEL...` で作り直して同じことを見たら (変える前の commit と今の bonsaiai-dev で、別々のキャッシュに `models package MODEL/coreai` を作り、名前と、`metadata.json` の `creationDate` のほかのバイトを比べる)、版はそのままで `-update` だけしてよい。PR にそう書く
- **ほかの NPU のコードは、hash するファイルに書かない**。Intel や Qualcomm (グラフをまるごとコンパイルする NPU) が Neural Engine と違うところは `internal/llm/backends.go` (`GraphNPU`: 名前、既定の形式、いちばん短い塊、形式の確かめ、パートの大きさ) と `internal/chat/backends.go` (`Prepare` の前後のフック)、またはそれぞれのファイルに置く。hash するファイル (`internal/chat/model.go`、`internal/llm/convert.go` など) は `llm.NeuralEngine(backend)` と `llm.GraphNPUOf(backend)` で聞くだけにする。こうすると、ほかの NPU のための変更で Core AI の版を上げずに済む (Qualcomm の最初の変更で、チャットのモデル 24 個の test が落ちた。2026-12-02)。`TestAppleCodeNamesNoOtherNPU` が、hash するファイルが `BackendQNN` や `internal/qnn` を名指ししていないことを確かめる。Intel の前からの分岐 (`llm.BackendIntel`) は、まだ一部に残っている
- `CodeHash` は改行を LF にそろえて読む (Windows の CRLF の checkout でも同じ hash)
- 版を上げると、手元の書き出しも作り直す。書き出しの `entry.json` の版がレシピの版と違えば、なかったものとして取り直すか作り直す (`llm.StaleExport`)。名前は変わらなくてよい
- `apple.convert` の値を読むのは Core AI の書き出しを作るときだけ。Intel の書き出しは `intel.convert` (下の Intel の節) を読む。Core ML の書き出しと、`bonsaiai-image convert` で手で作るときは、コードの既定のまま。動かすときにも要る値 (models.yaml の `npu.apple` の大きさと形式、`settings`) は models.yaml に残す。`settings` で変えたものはレシピより先に使う
- 今 `convert` があるのは、画像のモデル (FLUX.2 klein、FLUX.3 klein、Anima: 形式とプログラムの段の数。Anima は層ごとの形式 `format_for` も)、視覚と音声のモデル (検出、姿勢、分割、SigLIP 2、DA3、MoGe、YuNet、PP-OCR、SwiftF0、Basic Pitch: 重みの形式 `format`; Magenta: `format` と量子化 `quant`)、チャットのアーキテクチャで変換するモデル (チャット、翻訳、埋め込み、Whisper、LFM3-Audio の TTS、d1: 下の「チャットのモデルの形式」)、Ming-Image (下)
- **チャットのモデルの形式** (2026-12-02 にコードから移した): `apple.convert` と `intel.convert` に
  - `format`: 重みの形式 (Apple は lut4 / lut6 / lut8、Intel は int4 / int8)。models.yaml の `settings` の `format` が先
  - `quant`: Neural Engine の表の当て方 (`kmeans-minmax`)
  - `mtp_format`: 多トークン予測の層の形式 (Qwen3.5)
  - `format_for`: 一部のテンソルの形式の規則 (gpt-oss の `self_attn=lut8r`、`lm_head=lut6r`、Qwen3.6 の `lm_head=lut6r`)。頼まれた規則 (`-format-for`) の前に入り、プログラムの名前には入らない
  - `prompt_rows`: 専門家で分けたモデル (llm.Routed) のプロンプトを読むプログラムの 1 回のトークン数 (既定 128)。Qwen4-35B-A3B は 32: 128 行の関数を持つパートが M1 の Neural Engine に載りきらず、呼び出しのたびに読み直した ([design/llm-qwen.md](design/llm-qwen.md))
  - `routed_draft`: 専門家をホストで動かすモデル (llm.HostRouted) の、生成するプログラムの 1 回のトークン数 (既定 1: 下書きを確かめない)。2 で下書きを 1 つ確かめ、チェックポイントに MTP の層があればその下書きも使う (Qwen4-35B-A3B が 2: `qwen4moe-mtp` の書き出しを本体の隣に作る。M1 で日本語 8.8 → 9.8〜10.3、Go のコード 8.6 → 10.7 トークン/秒: [design/llm-qwen.md](design/llm-qwen.md))
  - 読むところは `chat.RecipeValue` / `RecipeList`。レシピのない変換 (手で変換するもの、定義にないチェックポイント) だけが、アーキテクチャの既定 (`llm.Arch.Format`、`IntelFormat`) を使う。モデルごとに config.json から形式を決めていたコード (`Format()`、`IntelFormat()`) はなくした
  - 音のモデルも同じに: MOSS-SoundEffect の文のエンコーダーと DiT (`text_format`、`dit_format`: 16 GB の v2.0 は fp16 と lut8、8 GB の -lut8 は lut8 と lut8。前は `sfx.Formats` が機械のメモリで選んでいた)。AMD の書き出しの文のエンコーダーの形式も、`amd.args` に `--text bf16` (v2.0) / `--text q8` (-lut8) と書く (2026-12-03。前はコードが `sfx.Formats` と `{text}` で入れていた。models.yaml の `settings` の `text-format` は今も先に使う: `sfx.withText`)、Magenta の transformer (`format`、`quant`: Core ML と Intel もレシピから)
  - fp16 でしか書かないプログラム (多モーダルのエンコーダー、TTS の depthformer と codec、MOSS の DAC と文脈、Magenta のエンコーダーとデコーダー、Supertonic) の fp16 は、選べる形式がないので、コードに残した
  - `chat.TestRecipeFormats` が、これらのモデルがみなレシピに形式を持つことを確かめる
  - d1 (`internal/systemone`) は 2026-12-03 まで、レシピに書いてあっても `lut8` を決め打ちしていた (Qualcomm の `int8` が効かなかった)。今は `format` と `quant` を `chat.RecipeValue` で読む。レシピのない d1 だけが `lut8` (Intel は int8、グラフの NPU はその既定)
  - 移したときに、どのモデルも移す前のコードと同じ形式になることを確かめ、Core AI の版は上げずに `-update` だけした
- **層ごとの形式 (`format_for`、Anima)**: 部品の形式 (`text_format`、`dit_format`) と違う形式にするテンソルを、`"名前の一部=形式"` のリストで書く。チャットのモデルの `-format-for` と同じ規則 (`llm.Options.FormatFor`) で、当たるもののうち最後のものが勝つ。名前は変換が重みを読む名前 (`qwen.layers.N.`、`dit.llm_adapter.blocks.N.`、`dit.blocks.N.`、`dit.final_layer.`、`dit.t_embedder.` など)。番号の後ろには `.` を付ける (`dit.blocks.1` は 10〜19 にも当たる)。VAE は fp16 のまま
  ```yaml
  convert:
    text_format: int8
    dit_format: int8
    format_for: ["dit.blocks.0.=fp16", "dit.blocks.27.=fp16", "qwen.layers.27.mlp.=lut8"]
  ```
  - どのテンソルにも当たらない規則 (打ち間違い、VAE だけに当たるもの) や、知らない形式があると、変換は止まる (`anima.CheckFormatFor`)
  - 規則は書き出しの名前に入る (`…-int8-int8-f028d13a7-g4-q512-…`: 規則を並べた順の SHA-256 の頭 8 桁)。規則のない書き出しの名前は前と同じ
  - ほかの `convert` の値と同じく、変えたら版を上げる (`go test ./internal/recipe` が止める)。`memory`、`bytes` (models.yaml) も測り直す
  - レシピに書く前に試すには `bonsaiai-image convert DIR -m OUT --format-for dit.blocks.0.=fp16,...` で書き出しを作り、`bonsaiai-image generate -m OUT` で描く
- **Ming-Image** (2026-12-03 にコードから移した): `text_format` (Ling の射影)、`experts_format` / `experts_group` / `experts_quant` (Neural Engine で動かすときの専門家)、`dit_format`、`vae_format`、`group` (DiT のプログラムあたりのブロック)、`qchunk` (VAE の注意の一度のクエリ)。読むのは `ming.FromRecipe` (`ming.Prepare` が呼ぶ)。コードの既定はレシピを読まない `tools/coreai/archive/mingimage` のためだけに残した
- 移したとき (d1、MOSS、Ming-Image) は、`tools/coreai/same-exports.sh` で前と後の書き出しがバイトまで同じことを見て、Core AI の版は上げずに `-update` だけした。Ming-Image は `image/transformer/diffusion_pytorch_model.safetensors` (ホストが読む重み) だけが違ったが、テンソルの名前、形、値は同じで、ファイルの中の並びだけが違う (`hostWeights` が読むシャードの順がマップの順で、前から毎回変わる)。MOSS の AMD はレシピの指紋が変わるので版を 5 に上げ、取得元の v4 を中身はそのまま v5 に置き直した
- 視覚と音声の `format` は書き出しの名前にも入る (`rtmdet-…-r1-fp16-640`)。動かすときも名前を作るのでレシピを読む (組み込みのレシピ)。書き出しの場所からモデルを引くので、動かしながら作る大きさ (DA3、MoGe、YuNet、PP-OCR) も同じ値になる
- 2026-12-03 にコードから移した残り (Hugging Face に上げる前の点検で見つかったもの)。どれも値は前のコードと同じで、Core AI の版は上げずに `-update` だけした (Mac の `tools/coreai/same-exports.sh` でバイトまで同じことをまだ確かめていない)。AMD のレシピ (args) は変えていないので AMD の版と取得元の書き出しはそのまま
  - **FLUX.2-klein-4B**: `text_format`、`dit_format` (lut8。`flux2klein` の `defaults` にあった)。flux-3-image-klein と同じく `FromRecipe` が読む
  - **MOSS**: `dit_group` (DiT のプログラムあたりのブロック、5。apple と intel の `convert`)。`sfx.Prepare` が読み、レシピのないモデルは `sfx.DefaultDitGroup`。AMD の書き出しは `iron_moss_sfx.py` が `model.json` に書く `group` を動かすときに読む (`sfx.AMDPaths`)。形式は `sfx.ExportFormats` に一つにし、準備の計画 (`partsEffect`) も同じものから書き出しの名前を作る (前は機械のメモリだけで選んでいて、レシピを変えると作られない書き出しを探した)
  - **LFM3-Audio-2B-TTS**: `cache` (2048)、`seqs` ([1, 64])、`depth_format`、`codec_format` (fp16)、`codec_frames` (64)。`speech.ProgramsOf` が読み、`speech.Prepare` と準備の計画 (`speakPrograms`) がそこから名前を作る。AMD の書き出し (`iron_lfm3speech.py`) の `--cache` はスクリプトの既定のまま (ToolsHash が見る)
  - **d1-2B、d1-Omni-2B**: `seqs` ([512])、`vision_format`、`image` (fp16、512x512)、d1-Omni の `audio_format`、`frames` (fp16、3000)
  - **supertonic-3**: `format` (fp16。apple の `convert`)。`supertonic.Format` が読み、`ProgramNames` も同じ形式で名前を作る
  - **Anima** (レシピではなく models.yaml): 取りに行くリポジトリを `from` と `with.diffusers` から (`anima.ConvertOptions` の `Repo`、`Diffusers`)。前はコードの定数 (`RepoSplit`、`RepoDiffusers`) で models.yaml と二重だった
- MOSS の fp16 に残す層は、AMD の書き出し (`iron_moss_sfx.py` の作る形) と動かすときも読むので、コードに残す (`code` の hash が見る)
- **`target: coreml`** (2026-12-03): Mac で Core AI の書き出しでなく Core ML のパッケージを Neural Engine で動かすモデル (Supertonic: Core AI の lowering に 1 次元の畳み込みがない)。そのパッケージを `coreml` の対象として `version` の版で取得元と Hugging Face に置く (`bonsaiai-dev models package MODEL/coreml`)。`coreai` の対象は持たない (`hf plan` にも Apple の行は出ず、`coreml` の行だけ)。書かなければ `coreai`
- **動かすときに読むものは書き出しの中に** (2026-12-03): Hugging Face の `original/` は重みの拡張子 (`.onnx`、`.tflite` など) と 48 MiB を超えるファイルを置かない (`hfcmd/originals.go`)。それを動かすときに読むモデルは、書き出しにその分を入れて版を上げた: RTMO (`host.onnxpart`)、SwiftF0 と Basic Pitch (`front.onnxpart`)、PP-OCR (`config.onnxpart`)、EfficientSAM (`decoder.onnxpart`)、YuNet (出力の形をメタデータ `bonsaiai.outshapes` に)、Supertonic (文字の埋め込みの表、`table.onnxpart`)、Magenta (MusicCoCa の mapper、quantizer、audio preprocessor の `.tflite` を MusicCoCa の書き出しに)。Core ML のパッケージで前からしていたことを Core AI の書き出しにも (`llm.HoldsParts`)。前の版の書き出ししかないときは、前のとおり元のリポジトリのファイルを読む

### Intel (`intel`)

Intel の NPU のプログラム (OpenVINO IR) を書くときの値を、`apple.convert` と同じ名前で `intel.convert` に書く。

```yaml
models:
  YuNet:
    intel:
      convert: {format: fp16}          # 重みの形式 (chat.ConvertFormat)
  Anima-Aesthetic:
    intel:
      convert:                         # anima.FromRecipe
        text_format: fp16
        dit_format: fp16
        qchunk: 512                    # group は書かない: 大きさごとに DefaultGroup (Windows の 2 秒に収める)
```

- IR は各マシンで初回に変換し、取得元に置かないので、版も指紋もない。プログラムを変える値は書き出しの名前に入る (形式、Anima の形式と group) ので、値を変えれば別の書き出しになる
- 書いていないモデルや値は、コードの既定のまま (今の値は、移したときのコードの既定と同じ: 2026-12-02)
- 読むところは `chat.ConvertFormat` (視覚と音声のモデルの `format`) と `chat.IntelConvert` (Anima の `anima.FromRecipe`)。models.yaml の `settings` (`text-format`、`dit-format`、`dit-group`、`qchunk`) はレシピより先に使う
- チャットのモデルの Intel の形式も `intel.convert.format` に書く (上の「チャットのモデルの形式」)
- Anima のレシピを読むコード (`internal/imagegen/anima/recipe.go`) は、`apple.code` から外した (プログラムを書かないので)

### Qualcomm (`qualcomm`)

Hexagon NPU の HTP 向けにコンパイルしたチャットのモデルのパッケージ (`qnn-ARCH`) の作り方を書く。Apple の節と同じように、モデルを足したり直したりするときにコードを変えずに済むよう、モデルごとの値はここに置く (2026-12-02 にコードから移した)。

```yaml
qualcomm:
  # パッケージを書くコード (モデルの apple.code に足す): MIL と重み、QNN のグラフへの下ろし方、
  # 較正、1 つの塊の attention、コンパイラの最適化のレベル
  code: [internal/mlpackage, internal/llm/manifest.go, internal/llm/weights.go, internal/qnn/qnnlower, internal/llm/calib, internal/chat/qnncalib.go, internal/backend/qnn/opt.go, internal/qnn/qnnprep]
  calibration: {tokens: 256, margin: 2}   # 整数の経路の活性の範囲の測り方
  prebuild:                               # パッケージを作る HTP のアーキテクチャと、作り方
    v73: {qairt: 2.41.0.251128, vtcm: 8}  # Snapdragon X
    v81: {qairt: 2.41.0.251128, vtcm: 8}  # Snapdragon X2

models:
  LFM3-1.7B:
    qualcomm:
      version: 3                 # パッケージの版。取得元では converted/LFM3-1.7B/qnn-v81/chat/v3 (qnn-v73 も)
      convert: {format: int8}    # 重みの形式 (int8: HTP の整数の経路)。書かなければ GraphNPU の fp16
      # code: [...]              # このモデルだけのコード (apple.code と qualcomm.code の後に)
```

- **`convert`**: `apple.convert` と同じ名前で、Hexagon NPU 向けの変換の値を書く。`format` (`chat.RecipeValue` が読む) と `draft`。`format` は LFM3 の系統 (LFM3-1.7B、VL、Audio、Audio の TTS、Omni、d1)、Gemma 4 E2B、PLaMo 3 Translate 0.8B が `int8`。前はコード (`llm.GraphNPU` のアーキテクチャごとの形式) にあった。models.yaml の `settings` の `format` が先。レシピのない変換 (`bonsaiai-dev convert` で手で作るとき) は GraphNPU の `fp16`
- **`draft`** (2026-12-04): チャットのモデルの、生成するプログラムの 1 回のトークン数 (下書きの確かめ)。コマンド (`--draft`) と定義の `settings` が言わないときの既定で、なければ 8。`1` で下書きなし (`ai/text/engine` が `chat.RecipeInt` で読む)。HTP では 8 トークンのプログラムが 1 トークンのものより重く (Gemma 4 E2B の int8 で 1 ステップ 50 ms 対 29 ms)、プロンプトから引く下書きがほとんど当たらないモデル (Gemma 4 E2B の物語で 1157 中 64、翻訳で 14 中 0) では遅くなる。Gemma 4 E2B と PLaMo 3 Translate (0.8B、2B、8B) が `1`
- **`prefill_from`** (2026-12-09): プロンプトを読むプログラムを持つ機械のメモリの下限 (GB)。それ未満の機械では、コマンド (`--prefill`) と定義が言わないとき、生成するプログラムがプロンプトも読む (`chat.PrefillFor`、`ai/text/engine` が呼ぶ)。HTP はプログラムごとに重みを持つので、Qwen4-35B-A3B は 24: 16 GB では 2 つ目のプログラム (システムのメモリ 6.6 GB) と専門家 12.3 GB で Windows の空きが 0.2〜0.3 GB になった (docs/design/qualcomm.md 17 節)
- 用意の記録 (`store.json`) は、用意したときのレシピの指紋を持つ (言語モデルの役割: chat、translate、embed。値 `recipe`、`chat.RecipeFingerprint`: その NPU の `qualcomm.convert` と較正、`intel.convert`、Apple の `AppleFingerprint`)。今のレシピの指紋と違う記録は、役割の `Usable` (`chat.CurrentRecipe`) が使えないとし、用意し直す: 名前の変わったプログラム (形式) や新しい `v0-HASH` のパッケージを作るか取得元から取る。2026-12-04 より前の記録は指紋を持たないので、一度だけ用意し直す (ファイルはあるので変換はない)。定義の `programs` で手で渡したプログラム (`programs_given`) と AMD の書き出し (版で決まる) は見ない。それまでは、Gemma 4 E2B を int8 にしても、用意済みの機械は fp16 のプログラムを使い続け、`bonsaiai models outdated` も見つけなかった (2026-12-04)
- **`calibration`** (ファイル全体だけ。利用者の層には書けない): int8 の重みに 16 ビットの活性を掛ける経路の、活性の範囲の測り方。変換のときに CPU で測り (`internal/llm/calib`)、プログラムの `qnn-ranges.json` に書く。各テキストの `tokens` 個のトークンを読み、範囲を `margin` 倍する。書かなければ 256 と 2
- **`prebuild`** (2026-12-06。ファイル全体だけ): パッケージを作る HTP のアーキテクチャ (`v73`: Snapdragon X、`v81`: Snapdragon X2) ごとの作り方。パッケージはどれも 1 台の Windows で、QAIRT の x86-64 のコンパイラがオフラインで作る (`internal/qnn/qnnprep`。Snapdragon のドライバーは自分の HTP 向けにしかコンパイルしない)。`qairt` はコンパイラの版で、`internal/qnn/qairt` がそのファイルの SHA-256 を固定し、Qualcomm の SDK の zip から Range で取る。版は、文脈の blob の版を通して、どのドライバーが読めるかを決める (2.37〜2.41 は 3.3.3 で、HNRD 2.41 が読む。2.42 からは断られる。[design/qualcomm.md](design/qualcomm.md) 10 節)。`vtcm` はグラフが使う VTCM (MB)。書かないとオフラインのコンパイラの小さな既定になり、1 トークンが 1.5〜2 倍遅かった。`soc` はコンパイルする SoC (`Qnn_SocModel_t`、書かなければアーキテクチャの既定)。指紋 (`QualcommFingerprint`) に入るので、変えたら全モデルの `version` を上げる
- **`version`**: パッケージの版。上げるのは、`convert`、`calibration`、`prebuild`、またはパッケージを書くコードが変わって中身が変わったとき。パッケージを書くコードは、モデルの `apple.code` (アーキテクチャの変換。Core AI と共有)、`qualcomm.code`、モデルの `qualcomm.code` の順。`internal/recipe/testdata/qualcomm-versions.txt` に版ごとの指紋 (`QualcommFingerprint`: `convert`、`calibration`、`prebuild`) とコードの hash (`CodeHash`) があり、同じ版のまま変わると `TestQualcommVersions` が落ちる。版を上げてから `go test ./internal/recipe -run TestQualcommVersions -update`。版がないモデルのパッケージは `v0-HASH`
- **`ggml`** (2026-12-14、モデルだけ): QNN の代わりに、BonsaiAI が組む ggml のグラフ (`internal/llm/ggmldec`、ggml の Hexagon バックエンド) で動かす。パッケージは全 HTP に共通の GGUF 1 つ (対象 `ggml-hexagon`、`converted/MODEL/ggml-hexagon/chat/vN`)、QNN のパッケージは代わりとして残る ([design/qualcomm-hexagon.md](design/qualcomm-hexagon.md))。`release` (llama.cpp のリリース `bNNNN`) と `commit` (その完全なコミット) の `convert_hf_to_gguf.py` を `tools/ggml/convert_nofuse.py` から (Qwen3.5 の結合を切る) 動かし、同じリリースの `llama-quantize` で `quant` (q4_0: ggml-hexagon の HTP の行列積が取る型。ほかに q8_0、mxfp4) に量子化する。`embedding` はトークンの埋め込みの型 (`--token-embedding-type`、書かなければ llama-quantize の既定: q4_0 では q6_k)、`tensors` は名前ごとの型 (`--tensor-type NAME=TYPE`)。`version` は 1 以上で、`internal/recipe/testdata/ggml-versions.txt` に版ごとの指紋 (`GGMLFingerprint`: 版以外の `ggml`) と `tools/ggml` の hash があり、同じ版のまま変わると `TestGGMLVersions` が落ちる。版を上げてから `go test ./internal/recipe -run TestGGMLVersions -update`
- パッケージの鍵には、モデルの元のファイル、動かすときの設定、`qnnPrebuiltVersion` (2: オフラインのコンパイル)、`qnnlower.FormatVersion`、コンパイラの最適化のレベル (`qnnbackend.OptLevel`)、そのアーキテクチャの `prebuild` (QAIRT の版、VTCM、SoC)、レシピの指紋が入る。利用者の層で `convert` を変えると、別のパッケージになる
- コンパイラの最適化のレベルは、端末のコンパイルとパッケージ作り (`internal/qnn/qnnprep`) で同じものを使う (`internal/backend/qnn/opt.go` の `DefaultOpt` = 3。`BONSAIAI_DEV=qnn.opt=N` で変える)。レシピには書かない。端末で動かすときにも読む値で、`internal/recipe` は QNN のバックエンドを読み込むので、逆向きには読めないため
- バックエンド全体の決まり (いちばん短い塊 512、1 つの塊の attention の形 `paged.Single`、形式の確かめ) は `internal/llm/backends.go` の `GraphNPU` に残す。モデルによらないので、モデルを足しても変わらない
- 作るのは `bonsaiai-dev models package MODEL/qnn` (`prebuild` のすべてのアーキテクチャ。`MODEL/qnn-v81` で 1 つ。モデルの名前だけでも、版のあるモデルなら作る)。Windows ならどこでも (x86-64 ではそのプロセスで、Windows on Arm ではチェックアウトから `GOARCH=amd64` でビルドした補助プログラム `internal/qnn/qnnprep/qnnc` をエミュレーションで。`BONSAIAI_QNN_COMPILER` でほかの補助プログラムを指せる)。Snapdragon は要らない。どの HTP のパッケージにも同じ版が効く (`targets.qnn`)。鍵にはファイルのコミットを入れない (パッケージはネットなしで動く)
- いまは dense のモデルだけ。中身と取り方は [design/distribution.md](design/distribution.md) の Qualcomm packages
- **画像のモデル (Anima、2026-12-03)**: パッケージはまだなく (`version` なし)、端末で初回に変換とコンパイルをする (Intel と同じ)。`convert` に Intel の `intel.convert` と同じ名前で `text_format`、`dit_format` (どちらも `int8`。線形層は 1 × 1 の `Conv2d` で fp16 と 6 % 以内の速さ、重みと読み込みは半分)、`group` (4)、`qchunk` (512) と、Qualcomm だけの `dit_rows` (DiT のプログラムの行の段。`[1024, 4096]` で 512² は 1024 行、1MP 級の 7 つの大きさは 4096 行の 1 組を共有する: HTP はグラフの間で重みを共有できないので、大きさごとの DiT を持たない。design/qualcomm.md 11 節) と `vae_split` (VAE の 10 段をプログラムに分ける切れ目。`[5]` で 0〜4 と 5〜9 の 2 本。Hexagon NPU はプログラムの読み込みと解放が 1 本 1〜2.5 秒かかり、段ごとでは VAE が 7.3 秒、2 本で 2.5 秒) を書く。読むのは `anima.FromRecipe` (`recipe.go`)。どれも書き出しの名前に入り (`-r1024_4096-s5`)、書き出しの `manifest.json` に残るので、動かすときはそこから読む

## 3. 通らないプログラムがあったとき

`bonsaiai-dev models package` と `bonsaiai-dev prebuild` は、レシピにないプログラムが落ちると止まる。

- 落ちたプログラムがある書き出しは、そのチップ向けのものを取得元に置かない。人によって置かれるものが変わらないようにするため。ほかのチップのものは置く
- coreai-build のエラーは出力ではなく os_log に出る。そこで、落ちた coreai-build のプロセスのログ (`/usr/bin/log show --predicate 'processID == PID'`) から、理由の行を拾って表示する
- 表示の最後に、そのプログラムを端末に回すときのレシピの規則を示す。プログラムの作り方を直すか、その規則を model-recipes.yaml に書き足して PR にする
- 2 本同時のコンパイルで NPU から外れたものは、Build が最後に 1 本ずつ作り直してから判断する (外した Chroma1 の double で見た)
- コンパイルが通っても、プログラムの LLIR に「読むカーネルの終わりより先の係数を読むタスク」があれば落ちたものとして扱う (`internal/coreai/llir`、`llirtasks -check` と同じ検査)。M1 はそういうプログラムの最初の呼び出しが終わらず、その間ほかのプロセスの Neural Engine も止まるため ([known-issues](known-issues.md) 16 節、2026-11-27)。前に作ってある prebuilt も同じに読み、あれば作り直す。まず活性化の並びをそろえる書き方 ([design/apple-neural-engine.ja.md](design/apple-neural-engine.ja.md) の「活性」) を試し、だめなら端末に回す規則を書く
- 同じ source の prebuilt が端末で落ちた印 (`build.json` の `device.status`) のある部品は、作り直しても同じものになるので作らず、同じように止まって端末に回す規則を示す ([prebuilt-reuse](prebuilt-reuse.md) 3節)

## 4. 実機に回る仕組み

- 動かすときにプリビルドを使うのは、モデルのレシピに `prebuilt: true` があり、その Mac のチップがレシピの `archs` にあるときだけ (`coreai.PrebuiltTaken`、`chat.prebuiltTaken`)。取得元や書き出しの隣に、ほかのチップのものや、端末に任せると決めたモデルのものがあっても使わない (確かめるために作ったもの: M1 の Qwen3-0.6B は h13g のプリビルドで初回 5 分 16 秒、端末のコンパイルで 31 秒、2026-11-28)。レシピが端末に任せるプログラム (`do: device`) の prebuilt も使わない。`BONSAIAI_COREAI_PREBUILT=any` で、チップと `prebuilt: true` によらず使う (確かめるとき。端末に任せる規則はそのときも効く)
- `do: device` のプログラムはプリビルドしない。端末がそのプログラムのプリビルドを探しても見つからないので、端末のコンパイラがコンパイルする (初回だけ。そのあとは Core AI のキャッシュから)
- 文のエンコーダー (`text*`) と、名前が `_device` で終わるプログラムは、レシピとは別に、どのチップでもいつも端末に回る (`coreai.LeftToDevice`)。動かすときにも使う決まりなので、コードに残している。VAE (`vae_*`) はチップとモデルで違うので、レシピに書く (下の表)

## 5. いまのレシピの中身 (2026-11-25)

| モデル | M1 (h13g) | M2 (h14g) | M3 (h15g) |
|---|---|---|---|
| FLUX.2 klein 4B | 全部プリビルド。ただし書き出しは M1 用 (1024² の参照 1 枚を 512 で読む。8192 キー以上の関数は h13g のプリビルトが壊れる: [known-issues](known-issues.md) 13 節)。VAE (`vae_*`) は端末で (縞、`Request cancelled`) | VAE (`vae_*`) を端末で (512² の帯) | 全部プリビルド |
| FLUX.3 klein | VAE (`vae_*`) を端末で (FLUX.2 klein と同じ復号器) | VAE (`vae_*`) を端末で (512² の帯) | 全部プリビルド |
| Anima-Turbo、Anima-Aesthetic | VAE (`vae_*`) を端末で | VAE を端末で | VAE を端末で |
| MOSS-SoundEffect v2.0 (`-lut8` も) | sin は級数 | sin は級数 | sin はそのまま (`-sin-native` の書き出し) |

FLUX.3 klein (Apple の版 2) は、規則なしで 3 つのチップとも通った (2026-11-25、M3 の上の coreai-build 3605.6.3)。DiT の 9 本 (`ctx`、`dit_image_0`、`dit_text_0`、`dit_single_*` の 6 本) をプリビルドし、文のエンコーダーと VAE は端末に回る (このときは `LeftToDevice`。VAE はいま M3 以降でプリビルドする: 上の表)。単ブロックの 1 本 (5 ブロック) は M3 で 6〜7 分、M2 で 9〜12 分、M1 で 18〜27 分。M1 のコンパイルされた区間は M2 の 1.5 倍 (74 MB と 49.5 MB)。M1 の実機では、NAS の書き出し (9.2 GB) と h13g のプリビルド (0.15 GB) を取ってきて、プリビルドの失敗 (`the prebuilt program failed`) なしに全部 Neural Engine で動いた。512² は 1 ステップ 4.0〜4.2 秒、1024² は 16.8〜17.2 秒 (16 ステップと VAE 9.3 秒で 4 分 45 秒)。どちらも縞、雑音、継ぎ目はない。初回は 49 分 33 秒 (取得 7 分 25 秒、残りは端末に回る文のエンコーダーと VAE のコンパイルと仕上げ。FLUX.2 のプリビルドを同時に動かしていたので遅めに出ている)。

MOSS の DAC の sin は、coreai-build で 5 つの段を見た。sin をそのまま書くと、h13g、h14g、h14c (M2 Pro・Max) は 1 段が Neural Engine の 8〜9 個の区間に分かれる (sin がその間で外に出る)。h15g/c、h16g/s/c、h17g/s/c/d は 1 区間に収まる (h15s/m/d と h17p は coreai-build が落ちるので見ていない)。M3 では、この書き出しを取ってきて音を作れた。級数はどのチップでも 1 区間。sin の前の clip は、sin とまとめられて (NEFUSED_EW: EW: MAX) h15g でも通らないので、そのまま書くときは clip を外す (clip は丸めのためのもの)。音声のプリビルドは置かない (M1 で遅いか壊れていた) ので、DAC は全部端末に回す規則にしてある。

FLUX.2 klein の VAE は、M3 で端末がコンパイルすると初回に 10 段で 2799 秒 (`vae_s6`〜`s8` が各約 600 秒) かかり、h15g のプリビルドなら 0.9 秒で、どの段の出力もバイトまで同じだった (2026-11-25)。M1 と M2 は 512² で 112 行ごとの帯が出た。FLUX.3 klein も同じ復号器で、M3 の 1024² の初回が 19 分 27 秒から 2 分 43 秒になり、絵はバイトまで同じだった (2026-11-26)。M1 と M2 は端末に回し、M3 以降はプリビルドする。Anima の VAE は、書き出し v5 まで coreai-build (Metal Toolchain 27.2.47) がどのチップでも 10 段のうち 8 段を落としていた (residual block のネイティブの silu)。v6 で exp の形にしてからは全段が通り、M3 では端末のコンパイルが 512² の 10 段で 482 秒 (v5 は 3552 秒)、h15g のプリビルドと出力がバイトまで同じだった (2026-11-26)。M3 では、プリビルドの VAE で描いた絵が、端末でコンパイルした VAE の絵と 512² も 1024² もバイトまで同じだった。M1 も正しく描けたのでプリビルドする。M2 は h14g のプリビルドで 160 ピクセルごとの帯が出たので、端末に回す (2026-11-27)。

どれも、落ちるまでに 1 本 1〜3 時間かかっていた。レシピに書いたので、もう試さない。

## 6. まだレシピにないもの (次の PR)

- **ほかの置き換え**: 2 節の `rewrite` は、いまは MOSS の DAC の sin だけ。ほかはコードに直接書いてある (softmax を exp と逆数で、x / c を 1 / c 倍で、sigmoid と tanh を exp で、conv_transpose を polyphase で、など)。M1 と M2 以降で違うものから、書き方を `Ways` に足して移す。sin の表引きも、そのときに書き方として足す
- **変換の設定 (Apple)**: 形式とプログラムの形は `convert` に移した (4 節)。言語モデルの prefill の長さと区切りの段は、まだコードにある
- **動かすときにも読む値**: 今は形式やプログラムの形 (`group`、`seqs` など) を、動かすときもレシピから読んでいる。書き出しの `build.json` に移し、動かすときはレシピを読まないようにする ([design/self-contained-exports.ja.md](design/self-contained-exports.ja.md))。FLUX.2 klein の編集の組み合わせ (`npu.apple.generation_edits`) は選ぶための値なので models.yaml に残す。FLUX.2 klein の `npu.apple.formats` は、形式がレシピに移ってから誰も読んでいないので消してよい
- **AMD の xdna1**: レシピは書けるが、BonsaiAI が `amd-xdna1` の書き出しを読んで動かすところ (`.amd-npu1` の名前、`cache.AMDTarget` の世代ごとの切り替え、`iron_export_lm.py` の xclbin を段ごとにした書き出しの読み込み) がまだない。xdna1 の機械で確かめてから `recipe.Built` に足す
- **AMD の書き出しのキー**: 手で作った書き出し (DA3、SigLIP2 など。Anima は `key: source` で元のデータと args も入る) のキーはいまも名前だけで、ほかの多くもコードの版だけ。レシピの args を変えても、ピンのないものは前の書き出しを取ってしまう。args をキーに入れる (取得元の書き出しを作り直してピンし直すことになる)
- **道具の版 (AMD)**: mlir-aie と Python の版 (`tools.iron`)
- **Core AI の書き出しの固定**: `bonsaiai-dev models pin MODEL/coreai` は slot で固定する。slot を持つ種類 (`chat.RegisterSlots`) は、まだ YuNet と Supertonic だけ ([design/self-contained-exports.ja.md](design/self-contained-exports.ja.md))

## 7. 確かめ方

- `go test ./internal/recipe`: 組み込みのレシピが読めること、M1 / M2 / M3 で規則が分かれること、AMD のコマンドの組み立て (置き場所、variants、世代の extra、skip)、AMD のレシピが変わったら版も上がっていること (`testdata/amd-versions.txt`)、Apple の `convert` か `code` が変わったら版も上がっていること (`testdata/apple-versions.txt`)
- `go test ./cmd/bonsaiai-dev/modelscmd`: Core AI の書き出しのあるモデルに、どれも `apple.version` があること
- `tools/coreai/same-exports.sh BASE MODEL...`: 変える前の commit と今のコードで書き出しを作って比べる。同じなら版を上げずに `-update` してよい。作るのは M1 の書き出し。`CHIP=M2` を付けると、ほかのチップの書き出しで比べる (M1 だけ書き出しが違うモデル)
- `go test ./internal/chat`: レシピの名前が models.yaml のモデルであること、`iron_export_lm.py` のレシピが `AMDExport` になること (`extends` と variants も)。`recipes_test.go`: 組み込みのレシピが合成しても変わらないこと、利用者の層と `recipe:` の重ね方
- `go test ./internal/prep`: AMD の NPU で動かすモデルに、コードが読むスクリプトのレシピがあり、置き場所がコードの入れるものであること。コマンドが前のコードのものと同じこと
- まだレシピの `archs` にないチップのプリビルドは、そのチップの Mac で `BONSAIAI_COREAI_PREBUILT=any` を付けて動かし、`BONSAIAI_COREAI_PREBUILT=off` (端末のコンパイル) と同じ seed で答えを比べる。署名の識別子と実行ファイルの名前は、回ごとに変える (Core AI のキャッシュは実行ファイルの名前ごと)。答えが同じで、初回が端末より大きく遅くなければ `archs` に足す。違えば、そのプログラムを端末に回す規則を書く
- 作ったプリビルドが端末で仕上がるかは、オフラインではわからない。そのチップの Mac で Core AI のキャッシュを空にして描き、「the prebuilt program failed」が出ないこと、DiT の各部品が数十秒で開くことを見る ([known-issues](known-issues.md) 12 節)

## 8. 利用者の層と継承 (2026-12-02)

新しいトークナイザやアーキテクチャのようなコードの要らないモデルは、プログラムを変えずに利用者が足せるようにする。そのため、レシピも models.yaml と同じ層で重ねて読む。組み込みの `models.yaml` と `model-recipes.yaml` は 2 つのファイルのまま。

読む順 (あとのものが前のものを上書き):

1. 組み込みの `model-recipes.yaml`
2. 機械の `model-recipes.yaml` (`/etc/bonsaiai/`、`/Library/Application Support/bonsaiai/`、`%ProgramData%\bonsaiai\`: 機械の models.yaml の隣)
3. 利用者の `model-recipes.yaml` (`~/.config/bonsaiai/`、`%LOCALAPPDATA%\bonsaiai\`: 利用者の models.yaml の隣)
4. 環境変数 `BONSAIAI_RECIPES` のファイル (`:` 区切り、Windows では `;`)
5. 定義ファイル (どの層の models.yaml、`BONSAIAI_MODELS`、`--models`、アプリの定義も) のモデルの `recipe:`。モデルの定義とレシピを 1 つのファイルに書ける

```yaml
# ~/.config/bonsaiai/models.yaml
version: 1
models:
  my-gptoss:
    extends: gpt-oss-20b          # 欄もレシピも引き継ぐ
    tag: mine
    recipe:                       # model-recipes.yaml の models.NAME と同じ形
      amd:
        args: [gptoss, "{in}", "{out}", --max-seq-len, "4096", --prefill-chunk, "256", --expert-places, "16", --host-route]
```

- 2〜4 のファイルに書けるのは `version` と `models` だけ。`tools`、`apple`、`amd` (どのモデルにも効くもの) は組み込みのファイルのもの
- 重ね方は compose の `extends` と同じ: 表 (`apple`、`amd`、`convert`、`variants`、`extra`、`chips`) はキーごとに合成、リスト (`args`、`prebuild`、`finish`、`skip`、`code`) は丸ごと置き換え、値は書いたときだけ置き換え (0 や false には戻せない)
- `extends` のモデルが自分のレシピを持てば、継承元のレシピ (継承元も同じように合成したもの) の上に重ねる。持たなければ継承元のレシピで作る (`Model.Recipe` は継承元の名前で、書き出しも継承元のもの)
- 合成したあとに 2 節の検査をする (版がない、知らないスクリプトなど)。新しいモデルのレシピは、組み込みのものと同じだけ書く
- 組み込みのモデルのレシピを層で変えると警告する。models.yaml で固定した書き出し (`exports`、`hub`) は組み込みのレシピで作ったもの。AMD の書き出しの名前と鍵は `args` から作るので別のものになるが、Apple の書き出しは `version` で決まるので、`convert` だけを変えたときは版も上げる (固定との食い違いを鍵で防ぐのは次の PR)
- コードが要るもの (`internal/llm/archs` にないアーキテクチャ、知らないトークナイザ、tools/amd にないスクリプト) は、読むか作るときにエラーになる
- `bonsaiai-dev models check MODEL...` は、どの層を読んだかと、モデルの定義とレシピを合成したものを、models.yaml の形で出す (`docker compose config` に当たる)。名前を書かなければ、読んだファイルだけを出す
