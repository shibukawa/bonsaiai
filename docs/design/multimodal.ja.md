# チャットとエージェントの画像、動画、音声

[English](multimodal.md)

チャットのモデルが画像、動画、音声を受け取る仕組みです。API (`text.Message`)、bonsaiai-chat、bonsaiai-agent
(端末、ACP、OpenCode)、サーバーを扱い、まだできていないことも書きます。モデルごとの読み方 (エンコーダとソフトトークン)
は [llm-models.ja.md](llm-models.ja.md) と [amd-llm.ja.md](amd-llm.ja.md) にあります。

## 方針

- **モデルは読めるものだけを読み、ほかは断る。** `vision` や `audio` の機能のないモデルに画像や音声を送ると、モデルが何かを読む前に
  `text.ErrMedia` で断ります。エラーには、その機能を持つチャットのモデルを、用途が選ぶものを先にして示します:
  `chat: media: LFM3-1.7B reads no images; a model that does: LFM3-VL-2B (the use vision), LFM3-Omni-2B`。
  サーバーは 400、ACP は invalid params で返し、コマンドはそのまま表示します。
- **モデルを勝手に組み合わせない。** 読めないモデルのために、OCR、説明文、書き起こしで画像や音声を文字にすることはしません。
  呼び出し側の知らないところでツールをつなぐこともしません。そうした処理が要るアプリは API を組み合わせて作ります
  (`vision.OCR`、`speech.Transcribe`、`imagegen`、`text.Chat`。[developer-guide.ja.md](../developer-guide.ja.md))。何が動いたかは呼び出し側に見えます。
- **決めるのはエンジン。** エンジンの Reply と Count が `chatter.checkMedia` (ai/text/engine/media.go) を呼びます。ライブラリ、
  bonsaiaid のクライアント、サーバー、エージェントがここを通ります。raw のプロンプト (`ChatOptions.Raw`) は画像も音声も受け取らず、断ります。
  bonsaiai-chat の `/image`、`/video`、`/audio` は、読まないモデルには自分でそう伝え、何も送りません (そのメッセージは機能を持つチャットの
  モデルを並べる)。`--image`、`--video`、`--audio` と bonsaiai-agent のコマンドはエンジンに任せます。ファイルはエンジンに聞く前にデコード
  するので、文字だけのモデルに送った動画は、デコードしてから断られます。

## 受け付ける場所

| どこで | 入力 |
|---|---|
| `text.Message` | `Media` (文の前) か `Parts` (順番どおり)。ユーザーのメッセージだけ (ツールの結果には付かない) |
| bonsaiai-chat | `--image FILE`、`--video FILE`、`--audio FILE`。`/image FILE 文`、`/video FILE 文`、`/audio FILE 文` |
| bonsaiai-agent | 課題と一緒に `--image FILE`、`--video FILE`、`--audio FILE`。`/image FILE 課題`、`/video FILE 課題`、`/audio FILE 課題`。`coding.Session.RunMedia` |
| ACP | image と audio のブロック、image/*、video/* (その絵 4 枚。`--frames` にかかわらない)、audio/* の種類の埋め込み blob。initialize では、モデルを読み込む前に答えるので、モデルにかかわらず画像と音声を受け付けると伝えます。読まないモデルはプロンプトを断り、そのプロンプトは会話にも保存するセッションにも残りません |
| OpenCode | 書き出す設定に、モデルごとに読めるものを `modalities` と `attachment` (models.dev の項目) で書きます。OpenCode はそれに従います (下) |
| `/v1/chat/completions` | `image_url` (data URL) と `input_audio`。ほかの種類の部分は `/v1/responses` と同じく 400 (以前は捨てていたので、それ抜きで質問していた) |
| `/v1/responses` | `input_image` と `input_audio` |

**音声**は、どの経路でも書き起こしと同じに読みます (`internal/audio.Decode` が `internal/audiofile` の読めるものを読む)。
WAV、MP3、FLAC、Ogg Vorbis は Go で、Ogg Opus、WebM、M4A、AAC はシステムのコーデック (Linux では libopus、libavcodec、libfdk-aac)
で読みます。コーデックがなければ、何が足りないかをエラーで伝えます。動画の音声も、MP4 と MOV の AAC か Opus、WebM の Opus なら同じに読みます
(`--audio movie.mp4`)。ほかの音声 (カメラの MOV の LPCM、WebM の Vorbis) は断ります。

**画像**はデータで渡します。http(s) の URL は取りに行きません。エンジンのどの経路 (Apple、AMD の IRON、systemone) も通る
`vision.DecodeDataURL` が、PNG、JPEG、GIF と、機械のハードウェアの HEVC と AV1 のデコーダで HEIC/HEIF と AVIF を読みます
(github.com/shibukawa/hwmediacodec/image。`internal/mediafile` が import して `image.Decode` に登録する。github.com/Eyevinn/mp4ff も一緒に入る)。
bonsaiai-image と `/v1/images/edits` も import します。デコーダのない機械では、そう書いたエラーで断ります。WebP は読みません。hwmediacodec に
そのコーデックがなく、読むもの (golang.org/x/image/webp) を入れると依存が増えるためです。

**動画** (H.264、HEVC、AV1 の MP4 と MOV。WebM と Matroska は AV1 だけ。hwmediacodec の WebM の demuxer が V_AV1 だけを取るため) は、
動画ではなく絵として送ります。全体を等分した各部分の始まりかその前のキーフレームを `--frames` 枚 (既定 4 枚) ハードウェアのデコーダで
取り出し (`mediafile.Frames`。1 枚に 1 回のデコード)、JPEG にして送ります。音声は一緒には送りません。同じファイルを `--audio` で渡すと送ります。
モデルに何を渡すかをユーザーが見て選べるようにするためです。モデルは 1 枚を画像として読む (LFM3-VL では 512x512 で 256 トークン) ので、
4 枚で約 1000 トークンです。MP4 の回転 (トラックの行列) は demuxer が読まないので、スマートフォンの縦の動画は横倒しのままモデルに届きます。

**1 つのプロンプトに入る画像と音声は、違うものが 16 個まで**です (`text.MaxMedia`)。エンジンはエンコードしたものを 16 個持ち、手放したものは
その要求の中で読み直せません。それより多いと、モデルに聞く前に断ります。画像や音声を交えて続く会話は、新しい 16 個を残します (`text.KeepMedia`)。
bonsaiai-chat、エージェント、サーバー (`/v1/chat/completions`、`/v1/responses`) は、古いものをメッセージの文の中の注記 (`[an image no longer shown]`) に替え、
そう知らせます (サーバーはログで)。OpenCode のようなクライアントは毎回会話の全部を送るので、これがないと、17 個たまった会話はそれ以降のすべての要求で断られます。4 枚の動画は 4 個です。

モデルが断った課題は、エージェントの会話から外します。次の課題は、それを送らなかったときと同じに動きます。

## ツールが返す画像、動画、音声

`read` は次のものを `Outcome.Media` として返し、結果には 1 行を書きます (`cat.png is an image, image/png (44 KB).`)。

- 画像 (先頭のバイトで判断する PNG、JPEG、GIF、HEIC、AVIF。WebP はバイナリのファイル)
- 動画。その絵として (`coding.Config.Frames`、`--frames`)。結果に、音声は見せていないと書きます
- 音声。先頭のバイトで判断します (MP3 と AAC は拡張子があるときだけ。2 バイトのフレーム同期で始まるバイナリのファイルはほかにもあるため)。
  絵をここで読めない MP4、MOV、WebM (VP9、Matroska の H.264) の音声も返し、結果にそう書きます

MP4 のように始まっても、そのどちらもないファイル (カメラの RAW の写真) はバイナリのファイルです。

MCP のツールが返す image と audio、画像か音声の種類の埋め込み blob も同じく取っておきます (`mcp.Client.CallMedia`)。文のほうには、
それぞれのあった場所に 1 語を残し (`[image image/png]`)、取っておけなかったもの (データがない、ほかの種類) には `not shown` と書きます。

エンジンが画像と音声を受け取るのはユーザーのメッセージだけです (`Engine.Tokens`: `they go in user messages`)。そこでエージェントは、
1 ラウンドの結果を並べた後に、そのラウンドの画像と音声を持つユーザーのメッセージを 1 つ足し、ファイル名で示します (`Above: the image of card17.png, the images of clip.mp4 that read returned.`)。
古いものが注記になった後は、順番だけでは取り違えるためです (18 枚のカードを読んだモデルが、card01 に 3 枚目の番号を付けた)。
次の要求の前に、16 個を超えた古いものを落とし (`text.KeepMedia`)、新しいものが見えるようにしてから、会話のトークンを数えます。これは要求と同じく画像と音声を読みます。

- 読めるモデルは、それを見て答えます
- モデルが読まないもの (`text.ErrMedia`。機能のないモデル、デコーダが断るファイル) は、呼び出し 1 つずつ外し、ほかは残します。外したものの
  結果には `(Not shown to you: LFM3-1.7B reads no images; a model that does: .... Tell the user so.)` を付け (OpenCode が自分の文を `Inform the user.` で
  終えるのに倣う)、ユーザーにも同じことを知らせます。
  課題は続けます。モデルが読めないのはツールの出力で、ユーザーの頼みではないからです

ACP では、エディタが文字のファイルを読みます (fs/read_text_file)。そのため、名前から画像、動画、音声とわかるファイル (`coding.MediaPath`) はディスクから読みます。

`read` の宣言は、画像か音声を読むモデル (text.Chatter の Images と Audio) にはそう伝えます:
`Read a file: a text file (...), or an image (PNG, JPEG, HEIC, ...), a video (MP4, MOV, WebM: pictures of
it) or an audio clip (WAV, MP3, FLAC, ...), which you are then shown.`。ルールにも `To look at an image or a video or
listen to a clip, read it by its exact name.` を足します。「Read a text file」では、read が絵を見せることがそうしたモデルに伝わりません。
文字だけのモデルの宣言は前のままです。

### 測ったもの

AMD の NPU (Ryzen AI 9 365、LFM3-Omni-2B、`--tools read`)、2026 年 12 月 19 日の未明。宣言はそのときのもので、
`... or an image (PNG, JPEG, GIF, WebP) or an audio clip (WAV, MP3, FLAC, Ogg, M4A) ...` とルール `To look at an image or listen to a clip, ...`
でした。上の文 (WebP を外し、動画を足した) では測っていません。ディレクトリ A は front.mp3、hummingbird.jpg、prepare.log、red.png、surfer.jpg、
ディレクトリ B は hummingbird.jpg、red.png、surfer.jpg、wave.jpg (surfer.jpg の写し) です。

| 課題 | 宣言「Read a text file.」 | 上の宣言 (そのときのもの) |
|---|---|---|
| 「Look at hummingbird.jpg ...」(A) | 読んで鳥を説明した (1 回) | 同じ (2 回中 2 回) |
| 「Look at red.png ...」(A) | 「a solid red square」(1 回) | 「red」(2 回中 2 回) |
| 「Read surfer.jpg and describe it ...」(A) | 読んで「夕日の波に乗るサーファー」(1 回) | 試していない |
| 「Look at surfer.jpg ...」「What is in the picture surfer.jpg?」(A) | **hummingbird.jpg** を読み、それを surfer.jpg として説明した (6 回中 6 回) | 同じ (4 回中 4 回) |
| 「Look at surfer.jpg ...」(B、hummingbird.jpg を除いた B も)、「Look at wave.jpg ...」(B) | 試していない | 名前のファイルを読んで「夕日の波に乗るサーファー」(各 1 回) |
| 「What is said in front.mp3?」(A) | 試していない | 読んで「Front. Center.」(2 回中 2 回) |
| 「Describe the images in this directory.」(A) | 試していない | hummingbird.jpg、red.png、front.mp3 を読み、2 つの画像を説明した。front.mp3 は音らしいと推測しただけ。surfer.jpg は抜けた (2 回中 2 回) |
| LFM3-1.7B (文字だけ)、「Look at hummingbird.jpg ...」(A) | 読み、見せられないと伝えられ、そう断ってファイル名から答えた (1 回) | (宣言は変わらない) |

正しいファイルを指定した呼び出しなら、画像はモデルに届いて読まれます。ディレクトリ A で surfer.jpg を聞くと、どちらの宣言でも毎回
hummingbird.jpg を read しました。B では指定したファイルを読みました。画像の渡し方よりも、そのプロンプト 1 つでの 2B のモデルの呼び出しの
選び方を指しますが、1 回だけの欄では決められません。「Describe the images in this directory.」の最後の要求は、AMD で画像 2 つと音声 1 つを持ち、答えが返りました。

### HEIC、AVIF、動画

同じ日の後で、この機械 (Radeon 890M、VA-API) の hwmediacodec 自身のエンコーダで作ったファイル (512x512 の写真 2 枚の HEIC と AVIF、
AAC の音声つきの H.264 の MP4、AV1 の WebM) を読み戻しました。

- `vision.DecodeDataURL` で、HEIC と AVIF は元の絵になった (目で確かめた)
- `mediafile.Pictures` で、MP4 と WebM は 0、1、2、3 秒の 4 枚になり、前の 2 枚が 1 枚目の写真、後の 2 枚が 2 枚目の写真で、作ったとおりだった (目で確かめた)
- `internal/audio.Decode` で、MP4 の音声は 1.43 秒になり、同じ音の MP3 と同じだった。音声のない WebM は断った (`no Opus track`)

`internal/mediafile` の TestHardware が、1 色の絵で同じことを確かめます (エンコーダのない機械では飛ばす。128x96 は VA-API の HEVC の
エンコーダが断る大きさなので 256x256)。

そのあと、AMD の NPU の LFM3-Omni-2B に聞きました (同じ日の昼、各 1 回)。

| 入力 | 答え |
|---|---|
| `--image hummingbird.heic` | 「This is a hummingbird, ...」 |
| `--image surfer.avif` | 「A surfer wearing a headband rides a white surfboard across a wave at sunset, ...」 |
| `--video clip.mp4` (鳥、鳥、サーファー、サーファー) | 先にハチドリ、後で夕日のサーファー |
| `--video clip.webm` (サーファー、サーファー、鳥、鳥) | 先にサーファー、後でハチドリ |
| `--audio clip.mp4` | 「Front, center.」 |
| LFM3-1.7B、`--video clip.mp4` | `chat: media: LFM3-1.7B reads no images; a model that does: LFM3-VL-2B (the use vision), LFM3-Omni-2B` |
| エージェント: 「Read clip.mp4 ...」「Read hummingbird.heic ...」 | 読んで、2 つの場面を順に、鳥を説明した |
| エージェント: `--video clip.webm`、`/video clip.mp4` | 2 つの場面を順に |

下の修正の前は、WebM を「最初も最後もハチドリ」と答え、エージェントの clip.mp4 の read は終わりませんでした (2 時間で止めた)。
**修正 (`internal/chat/iron.go` の `mediaPiece`)**: 動画の動かない場面のフレームは同じ JPEG になり、エンジンは 2 回送られた絵のエンコードを
1 つだけ持つので、そのソフトトークンは同じ行で 2 回来ます。AMD の placed のプロンプトチャンクは、各プレースホルダーの行を `before` から
順に読むので、同じ画像を 2 回持つ区切りは、2 回目でタワーの 256 行の先を読んでいました。今はソフトトークンの並びが行 0 に戻るところで区切りを
終え、2 回目は行 0 からの別の区切りになります (タワーは走り直さない)。これは動画の前からあり、1 つのプロンプトで同じ画像を 2 回送っても起きました。
Apple と Qualcomm の経路は行をトークン ID で 1 つずつ引く (`Engine.rows`) ので、同じ画像の繰り返しで取り違えません。これはコードから読んだことで、実機では試していません。

カメラやスマートフォンの動画 (10 ビットの HEVC、B フレーム) は試していません。hwmediacodec/image
が扱うのは 8 ビットの 4:2:0 の絵だけで、そのガイドは iPhone の HDR の写真 (10 ビット) を対象外としています。そうしたファイルがここでどう失敗するかは試していません。

## OpenCode

OpenCode 1.19.6 を、要求を記録するサーバーにつないで確かめました (2026 年 12 月 19 日。`opencode run`。設定は bonsaiai-agent opencode が書くものと同じで、
文・画像・音声を読むモデルと、文だけのモデル)。

| したこと | OpenCode が送ったもの |
|---|---|
| JPEG を添付 (`-f`) | ユーザーのメッセージ: read の呼び出しの文、`Image read successfully`、画像の `image_url` (data URL)、質問 |
| モデルが OpenCode の read で JPEG を開く | ツールの結果 `Image read successfully` と、画像を持つユーザーのメッセージ `Attached media from tool result:`。上のエージェントと同じやり方 |
| 同じことを文だけのモデルで | 画像を `ERROR: Cannot read "hummingbird.jpg" (this model does not support image input). Inform the user.` に置き換える |
| PDF (添付でも read でも) | `ERROR: ... (this model does not support pdf input). Inform the user.`。PDF を読むと宣言するモデルがないので、`file` の部分 (サーバーが断る) は来ない |
| HEIC、MP3、MP4 を添付 | 何も送らない。モデルが何を読むかにかかわらず、OpenCode 自身が断る (`Cannot read binary file`) |
| 最初の要求 | セッションの題名を、同じモデルに同じ画像つきで聞く |

OpenCode の read はどのモデルにも画像と PDF を読めると伝えます。エージェントの read は読めるモデルにだけ伝えます。絵で試したのは JPEG だけです。HEIC、動画、
音声は OpenCode を通らないので、bonsaiai-chat、エージェント、API を使います。OpenCode が WebP を送れば、サーバーが断り、会話に残るのでそれ以降の要求もすべて断られます
(コードから読んだことで、試していません)。作業ディレクトリより上に
プロジェクトの `opencode.json` があると、bonsaiai-agent opencode が渡す設定より先に読まれます (CHAT.ja.md 6 節)。

AMD の NPU で `bonsaiai-agent opencode` を通して試しました (2026 年 12 月 20 日、OpenCode 1.19.6、`opencode run`)。文脈 12288 の書き出しでは、
OpenCode の最初の要求 (ユーザーの言葉の前だけで LFM3 の 12.1K トークン。システムプロンプトと 10 個の道具) で埋まり、絵にも答えにも余地がありませんでした:

| モデル、したこと | 12288 で起きたこと |
|---|---|
| LFM3-Omni-2B、JPEG を添付 | 断られた: `the prompt does not fit in the context: 12395 tokens, the cache holds 12288` |
| LFM3-Omni-2B、「Read the file hummingbird.jpg ...」 | モデルが read を呼び、絵を見て答えた。そのあと OpenCode が圧縮と続行を繰り返し、止めるまで (25 分) 終わらなかった |
| LFM3-1.7B、JPEG を添付 | 要求に OpenCode の `ERROR: Cannot read "hummingbird.jpg" (this model does not support image input). Inform the user.` があり、モデルの答えは文脈の終わりで切れた (`length`) |

64512 (16 GB から 128000) の書き出し (#646。この機械は 128000) では収まります:

| モデル、したこと | 128000 で起きたこと |
|---|---|
| LFM3-Omni-2B、JPEG を添付 | 「The animal in this picture is a **hummingbird**.」(読み込みを含め 24 秒。12288 で断られたのと同じ 12395 トークンの要求) |
| LFM3-Omni-2B、「Read the file hummingbird.jpg ...」 | read を呼び、「The image shows a vibrant, iridescent hummingbird in flight, ...」(21 秒、圧縮なし) |
| LFM3-Omni-2B、JPEG を 2 つ添付 | 2 つとも順に説明した (ハチドリ、夕日のサーファー) |
| LFM3-1.7B、JPEG を添付 | 「I can't view or analyze images — this model doesn't support image input — ...」 |
| LFM3-Omni-2B、MP3 を添付 | OpenCode が送らない (`Read tool failed ... Cannot read binary file`)。モデルは `file://` の WebFetch を繰り返し、止めた (11 分) |

絵は OpenCode を正しく通ります。音声、HEIC、動画は OpenCode が通さないので、bonsaiai-chat、エージェント、API を使います。

## まだできていないこと

手を付ける順です。

1. **モデルの入力を広げる。** 画像は 1 つの大きさ (512x512 に引き伸ばす)、音声は 30 秒まで (AMD は 41 秒) です。amd-llm.md には、
   AMD では 1 つのプロンプトに画像 1 つと音声 1 つまでとありますが、`ironSession.stepMedia` はプロンプトをそれぞれ 1 つまでの区切りで
   流します (上の「測ったもの」)。ソフトトークンを囲むトークンは、`Engine.Tokens` が LFM3 と IRON のためだけに選んでいます。AMD の
   `iron.Multimodal` のように、モデルのマニフェストから取るべきです。画像や音声のある会話はプロンプトの置き場に残りません。それらの
   トークン ID がプロセスごとに振り直されるためです。ID を中身のハッシュから決めれば残せます。
2. **Gemma 4 と Qwen3.5 のタワー。** Gemma 4 E2B が画像と音声を読むのは手で作った AMD の書き出しだけで、models.yaml にもそうは書いてありません。
   Qwen3.5 の vision タワーは変換していません。
3. **出力。** チャットの答えは、呼び出し側が指定した読み上げのモデルで音声にします。AMD の NPU では、LFM3-Audio-2B と LFM3-Omni-2B が自身の
   声でも答えます (下の「音声で答える」)。Apple と Qualcomm の NPU での自身の声 (チャットのプログラムが隠れ状態を出さない) と、日本語の
   自身の声 (聞き取れない。下) は残っています。画像の答えは呼び出し側が動かす `imagegen` のままにします。画像を作る小さなチャットのモデルはありません。

## 音声で答える

答えを書くのはチャットのモデルで、読むのはサーバーやコマンドが出す読み上げのモデルです (`speech.Speak`: Supertonic 3、LFM3-Audio-2B-TTS)。
呼び出し側が頼んだときだけ読み、指定も有効化もされていないモデルを足すことはしません。

- サーバー: `/v1/chat/completions` に `modalities: ["text", "audio"]` と `audio` (`voice`、`format`、bonsaiai の `model` と `language`)。
  OpenAI と同じ形です (`ai/server/openai/chataudio.go`)。`stream` なしでは `message.audio` に音声 (base64) と、`transcript` として答えを入れ、
  `content` は null。`stream` では答えを `audio.transcript` の差分で送り、続けて文ごとの音声を `pcm16` の `audio.data` の差分で送ります。
  読み上げのモデルは答えを書く前に取ります。出せない要求は、チャットのモデルが動く前に断るためです
- bonsaiai-chat の `--speak` (スピーカー。oto で、鳴らすときにシステムの音のライブラリを読み込むので、実行ファイルのリンクは増えない) と
  `--speak-out FILE`。bonsaiai-agent の `--speak` はタスクごとの最後の答えを読みます (`internal/chatcli/speak.go`)
- 読む内容: Markdown を除いた答え (`speech.SpokenText`: コードブロックは「(code)」、リンクはその文字、表の行はセル) を文に切り
  (`flow.SplitSentences`)、文ごとに読みます。次の文を作る間に、前の文を鳴らすか送ります。種は答えで 1 つ。言語は文字から決めます
  (`speech.GuessLanguage`: かなか漢字なら ja、ハングルなら ko、漢字だけなら zh、ほかはモデルの en)。呼び出し側が指定すればそれに従います
- 読み上げは答えを書き終えてからです。NPU で 2 つのモデルを同時には動かしません。最初の文の音声は、最初の文の後ではなく答え全体の後に出ます

### モデル自身の声 (AMD の NPU の LFM3-Audio-2B、LFM3-Omni-2B)

モデルカードの音声チャット (「Respond with interleaved text and audio.」と `<|mixed_start|>` で始まる答え。チェックポイントの `_generate`) と
同じく、文の間に音声を書きます。文 6 トークンと 80 ms の音声 12 フレームを交互に作り、`<|text_end|>` で文が終わると、depth decoder の
終わりのフレームまで音声を続け、そのあと `<|im_end|>` まで答えます。

- 1 フレーム: テキストのモデルの最後の隠れ状態 h から、depth decoder が MaskGIT で 12 個のコードを選びます。h はエクスポートが
  `bonsaiai_hidden` に書きます (`iron_lfm3 --speech-hidden`、AMD 版 8。プロンプトのチャンク、placed、デコード。デコードは常駐カーネルが
  head の中で h を作るので、`sandwich_add` 1 つで作り直す)。フレームは、そのコードの `codebook_embedding` の行の和として 1 行でモデルに
  戻します (`iron.Model.StepRow`)。終わりのフレームも読ませ、音声にはしません
- 部品: チャットのモデルの `settings.speech` が名指す読み上げのモデル (LFM3-Audio-2B-TTS、LFM3-Omni-2B-TTS。同じチェックポイント) の
  depth decoder、codec、表。最初の音声の答えで用意します (`speech.Voice`: テキストのモデルのない Synth)
- `chat.Engine.GenerateMixed`: 文の番はトークンを選び (プレースホルダーは選ばない)、音声の番は h を読んでフレームを選び、読ませます。
  ドラフトも思考の上限もありません。キャッシュのトークンでは、フレームをトークンでないもの (`frameFed`) として記録し、後のプロンプトが
  そこより先を共有しないようにします。これらのモデルの文字だけの答えでは、`<|mixed_start|>` と `<|audio_start|>` を選びません
  (カードの suppress_mixed と suppress_audio_out)。クリップの書き起こしを頼むと、LFM3-Omni が音声で答え、文字にタグが入っていました
- `text.ChatOptions.Speak`、`text.Chatter.Speaks`、`text.Delta.Audio` (12 フレームごとに、前回からのフレームを codec の look back 付きで
  復号した音)、`text.Answer.Audio`。サーバーの `modalities` と bonsaiai-chat の `--speak` は、読み上げのモデルの指定 (`audio.model`、
  `--speech`) がなく、要求にツールも形式もないとき、モデル自身の声を使います。bonsaiai-agent の最後の答えは読み上げのモデルが読みます

Ryzen AI 9 365 で測ったもの (2026 年 12 月 20 日。何と言ったかは LFM3-Omni-2B の ASR):

| モデル、質問 | 音声 | 聞き取り |
|---|---|---|
| LFM3-Omni-2B、「What is the tallest mountain in Japan? ...」(bonsaiai-chat) | 9.1 秒、10 秒で作成 | 「The tallest mountain in Japan is Mount Fuji. It rises to about 3,777 meters, making it the country's highest peak.」 |
| LFM3-Audio-2B、同じ | 9.8 秒 | 「The tallest mountain in Japan is Mount Fuji. Its peak rises to about 3,777 meters, ...」 |
| LFM3-Omni-2B、「Name two colors ...」(サーバー、stream) | 1.8 秒、最初の音声は 1.0 秒後 | 「Red and blue.」 |
| LFM3-Omni-2B / LFM3-Audio-2B、日本語 | 12.6 / 16.6 秒 | 言葉にならない: 「洞穴サイコフォームはフシャザマス。…約3777メートル…」/「زندдесь, элла, да, философия…」 |

日本語の TTS は聞き取れ (LFM3-Audio-2B-TTS: 「日本で一番高い山は富士山です。…」)、英語の自身の声も同じコードで聞き取れるので、日本語の
交互の音声はモデルによるものです (参照実装では試していません)。日本語の答えには読み上げのモデル (`--speech speech`、`audio.model`) を
使います。版 8 の文字の答えは版 7 と同じ速さです (毎秒 28.1 トークン。同じ日の版 7 は 29.4〜29.9)。
