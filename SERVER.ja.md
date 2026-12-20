# bonsaiai-server: クラウドのサービスの API

[English](SERVER.md)

`bonsaiai-server` は、NPU のモデルをクラウドのサービスの API で出し、それ向けに書かれたプログラムから使えるようにします。今は OpenAI の API で、[CHAT.ja.md](CHAT.ja.md) のチャットと埋め込みのモデル、[USAGE_AUDIO.ja.md](USAGE_AUDIO.ja.md) の書き起こしと読み上げのモデル、[USAGE_IMAGE.ja.md](USAGE_IMAGE.ja.md) の画像のモデルを出します。モデルは bonsaiai-chat と同じく bonsaiaid で動きます。

## 1. 動かす

```bash
go run ./cmd/bonsaiai-server
```

```bash
go run ./cmd/bonsaiai-server --listen 127.0.0.1:8080 -m LFM3-1.7B,plamo-embedding-1b
```

| エンドポイント | |
|---|---|
| `GET /v1/models` | モデル (下記) の名前 (`LFM3-1.7B`、`plamo-embedding-1b`)、用途 `kind` (`chat` か `embedding`)、機能 `capabilities` (`bonsaiai-chat models` にあるモデルのみ)、`available`、`loaded`、`status` (`loaded`、`loaded at its first request`、`not available: ` と理由)、`default`、読み込み済みのモデルは `context_length`、埋め込みモデルは `dimensions` も |
| `POST /v1/chat/completions` | 画像と音声を読むモデルには `image_url` (data URL) と `input_audio` (読まないモデルは 400 で読めるモデルを示す。ほかの種類の部分も 400。16 個を超える会話は新しい 16 個で、古いものは注記に)、`stream` (SSE)、`tools` と `tool_calls`、`reasoning_content`、`max_tokens`、`temperature`、`top_p`、`top_k`、`repetition_penalty`、`seed`、`stop`、`stream_options.include_usage` |
| `POST /v1/responses` | Responses API (Codex CLI、OpenAI Agents SDK): `input` (文字列か、項目の配列。`input_text`、`input_image`、`input_audio`、`output_text` のメッセージ、`function_call`、`function_call_output`、`reasoning`)、`instructions`、種類 `function` の `tools` (`web_search` などほかの種類は外してログに書く)、`tool_choice`、`stream` (応答のイベント)、`max_output_tokens`、`reasoning.effort`、`text.format`、`previous_response_id` と `store`、上のサンプリングのフィールド。出力は `reasoning` (考えた文を `reasoning_text` に)、`message`、呼び出しごとの `function_call` です。`GET /v1/responses/{id}` で残した応答を返します |
| `POST /v1/completions` | 旧来の completions: モデルが `prompt` をそのまま続けます。チャットの形式にはせず (前に付くのはモデルの文頭のトークンだけ)、考えません。`max_tokens` (省くと OpenAI と同じく 16、`-1` でキャッシュが埋まるまで)、`stream`、`echo`、`stop` とサンプリングのフィールド。`suffix`、1 を超える `n` と `best_of`、`logprobs` は断ります |
| `POST /v1/embeddings` | `input` (文字列かその配列)、`encoding_format` (`float` か `base64`)、`dimensions` (モデルの 2048 のみ)、OpenAI にないものとして `input_type` (`query` か `document`、[CHAT.ja.md](CHAT.ja.md) 4 節) と `truncate` |
| `POST /v1/audio/transcriptions` | 書き起こしのモデル (既定は Cohere Transcribe 2.0、Whisper は名前で): マルチパートのフォームで `file` (WAV、MP3、FLAC、Ogg Vorbis は Go で復号する。ブラウザやスマートフォンの録音、つまり WebM や Ogg の Opus と M4A や ADTS の AAC は、その機械のコーデックで復号する: macOS は AudioToolbox、Windows は Media Foundation、Linux は libopus と libavcodec か libfdk-aac。無い機械では 501 `codec_unavailable`。レートとチャネル数は問わない)、`model`、`language`、`response_format` (`json`、`text`、区間つきの `verbose_json`、`srt`、`vtt`)、`timestamp_granularities[]` (`segment`。`word` は断る)。`prompt` と `temperature` は読まない |
| `POST /v1/audio/translations` | 同じく。話された言語にかかわらず英語の文にする (Whisper の translate の仕事: Whisper を名前で `model: whisper`。Cohere Transcribe は翻訳せず、断る)。定義の Whisper の whisper-large-v3-turbo は書き起こしだけで調整されていて、たいてい話された言語のまま書く: M3 で日本語は日本語のまま返った (`bonsaiai-audio transcribe --translate` も同じ) |
| `POST /v1/chat/completions` に `modalities: ["text", "audio"]` | OpenAI と同じく答えを音声でも返します。`audio.voice` (`/v1/audio/speech` と同じ)、`audio.format` (既定は `wav`。`mp3`、`flac`、`opus`、`aac`、`pcm16`。ストリームでは `pcm16`)、OpenAI にないものとして `audio.model` (読み上げのモデル。省くとその種類の既定) と `audio.language` (省くと答えの文字から: 日本語、韓国語、中国語、ほかはモデルの英語)。答えを書くのはチャットのモデル、読むのは読み上げのモデルで、書き終えてから文ごとに Markdown を除いて読みます。`stream` なしでは `message.audio` が `{id, data (base64), expires_at, transcript}` で `content` は null。`stream` では答えを `audio.transcript` の差分で送り、続けて文ごとの音声を `audio.data` の差分で送ります。ツール呼び出しだけの答えは読みません。読み上げのモデルのないサーバーは 404。`-m LFM3-Omni-2B,speech` で両方を出します。AMD の NPU では、`audio.model` の指定がなく、ツールも `response_format` もない要求には、LFM3-Audio-2B と LFM3-Omni-2B が書きながら自身の声で答えます (stream の最初の音声は要求から約 1 秒。英語のみ: 日本語は聞き取れない) |
| `POST /v1/audio/speech` | `model`、`input`、`voice` (女声か男声。OpenAI の `echo`、`onyx`、`fable`、`ash`、`ballad`、`verse` は男声)、`response_format` (既定は OpenAI と同じ `mp3`、モノラルの 64 kbit/s。`opus` は Ogg に、`aac` は ADTS に入れ、その機械のコーデックで符号化する。無い機械では 501 `codec_unavailable`。`wav` と `flac` はモデルのレート。`pcm` は OpenAI と同じく 24 kHz の 16 ビット、リトルエンディアン、モノラル)、`speed` (話す速さを自分で決めるモデル: Supertonic)、OpenAI にないものとして `language` と `seed` |
| `POST /v1/images/generations` | `model`、`prompt`、`n` (10 まで。モデルができるならまとめて描く)、`size` (`WIDTHxHEIGHT`。形の最も近いモデルの大きさで描く。または `auto`)、`response_format` (ここでの既定は `b64_json`。`url` なら 1 時間、最新 32 枚をここに置き `/v1/images/files/NAME` で返す)、`output_format` (`png` か `jpeg`)、`output_compression`、OpenAI にないものとして `seed`、`steps`、`negative_prompt`、`guidance`。`quality`、`style`、`moderation` は読まず、透明の `background` は断る |
| `POST /v1/images/edits` | 同じ内容をマルチパートのフォームで。編集や合成の元の絵を `image` (か `image[]`、4 枚まで。プロンプトでは「image 1」「image 2」) に入れる。編集できるモデル (FLUX.2 klein) のみ。`mask` は断る |

- 考えるかどうかは `--think` (既定はモデルの定義) で決め、要求ごとに `reasoning_effort` (none、minimal、low で考えない、medium、high で考える) か `chat_template_kwargs.enable_thinking` で変えられます
- `--think-budget` (既定 1024) は考えるトークン数の上限です。超えたら「もう時間がない」という一文で思考を閉じ、そこまでの考えで答えさせます。小さなモデルは放っておくと数千トークン考え (1 トークン 64 ms なら数分)、エージェントはその間待たされます。切ったときはログに `thinking cut` と出ます。`0` で無制限
- 要求は 1 つずつ処理します。前の要求と共通の先頭は読み直さず、`usage.prompt_tokens_details.cached_tokens` にその数が入ります。別の会話が割り込んでも、長い会話は 2 本まで取っておいて戻ります
- 読んだプロンプトはディスクにも残します (`--prompt-cache`、既定は `~/Library/Caches/bonsaiai/prompts`)。起動し直した後、先頭が同じプロンプトは、共通の先頭の中の最後の印 (512 トークンごとと各プロンプトの終わりに取る) からディスクで戻り、残りだけを読みます。ログに `N tokens from the prompt store` と出ます。モデルと変換ごとに 1024 トークン以上の系列を 4 本まで残し、LFM3-1.7B で 1 トークンあたり約 19 KiB (全注意の層の K/V が 1 トークン 12 KiB、印ごとのリングと窓とロジットが 3.5 MB。OpenCode の最初の要求 7.9K トークンで 145 MB)、使われていないものから消します。M3 では、その要求を冷えた状態で読むと 14.6 秒、ストアから戻すと 0.2 秒です。`--prompt-cache off` で止まります
- 堂々めぐりを始めたら止めます。短い同じ並びの繰り返しのほか、同じ行 (やトークンの並び) が 3 回目以降も戻ってくる繰り返しです。小さなモデルは知らないことを聞かれるとこれに落ちます (「- Gifu? Already.」「- Mie? Already.」…)。下書きをもう 1 回清書する答えは止めません。思考の中なら `--think-budget` に届いたときと同じく思考を閉じて答えさせます。ログに `stopped repeating itself` か `thinking cut going round in circles` と出ます
- `seed` を省くか 0 にすると要求ごとに新しい seed を引きます。使った seed は応答 (ストリームなら各チャンクにも) の `seed` とログに出ます。その `seed` で送り直せば同じ答えになります
- `--dump DIR` で、要求、プロンプト、生成した文を要求ごとに保存します。クライアントが何を送っているかを調べるときに使います
- OpenAI 自身のモデル名 (`whisper-1`、`gpt-4o-transcribe`、`tts-1`、`tts-1-hd`、`gpt-4o-mini-tts`、`dall-e-2`、`dall-e-3`、`gpt-image-1`) は、その用途の既定のモデルに行きます。OpenAI 向けに設定したクライアントがそのまま使えます
- `-m` のモデルは起動時に読み込み、そのまま置いておきます。定義にあるほかのチャット、埋め込み、書き起こし、読み上げ、画像のモデルも一覧に出します (`--no-others` で出さない)。手元で準備済み (ダウンロードと変換が済んだもの) なら、名前を指した最初の要求で読み込み、要求のないまま `--unload-after` (10 分) たつと手放します。それ以外は `"available": false` と理由 (`not downloaded (about 1.2 GB; bonsaiai models prepare NAME downloads and prepares it)`) を付けて出し、その名前の要求には 404 (コード `model_not_available`) を返します。要求のためにダウンロードはしません。それは `bonsaiai models prepare NAME` の役目です。2 つを同時に読み込むと両方の分のメモリを使います。AMD の NPU が一度に載せられるモデルのプログラムは少数です (aix1 では Whisper と Supertonic を載せると Anima の場所がなかった)。場所がないときは、読み込み済みでどの要求も使っておらず、また読み込めるモデル (`-m` のチャットと埋め込みのモデル以外) を手放して、もう一度試します。ログに `let NAME go: the NPU had no room for NAME` と出て、手放したモデルは次の要求で読み込み直します (Supertonic で 0.3 秒)
- 要求は、エンドポイントの用途のモデルのうち `model` の名前 (大文字小文字は区別しない。それを選ぶ用途やファミリーでもよい) のものに行きます。名前のない要求はその用途の既定のモデルに行きます。既定は `--default NAME,...` (用途ごとに 1 つ)、なければ `-m` のその用途の最初のもの、それもなければその用途 (`transcribe`、`speech`、`image`) が機械に合わせて選ぶモデルです。その用途で使えるモデルが 1 つだけなら、名前にかかわらずそれが答えます。複数あるときに知らない名前なら 404 です。用途の違うモデルの名前 (`/v1/chat/completions` に `plamo-embedding-1b`) や、その用途のモデルがないエンドポイントはエラーになります
- Responses API は最新の 64 個の応答をメモリに残し (`"store": false` なら残さない)、`previous_response_id` でその会話を続けられます。OpenAI と同じく、前の `instructions` は引き継ぎません。起動し直すと忘れます

```bash
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"lfm3","messages":[{"role":"user","content":"日本の首都は？"}]}'
```

## 2. オプション

| オプション | 既定 | |
|---|---|---|
| `--listen ADDR` | `127.0.0.1:8080` | 待ち受けるアドレス。この機械の外から届くアドレス (`127.0.0.1`、`localhost`、`::1` 以外。`:8080` や `0.0.0.0` はすべてのアドレス) は `--api-key` がないと断る (`--no-api-key` で許す) |
| `--api-key KEY,...` | なし (`BONSAIAI_SERVER_API_KEY`) | 要求が持つべき API キー (どれか 1 つ)。OpenAI のクライアントがキー (`OPENAI_API_KEY`) を送る形の `Authorization: Bearer KEY`、または `x-api-key` / `api-key`。ない要求は 401 (`invalid_api_key`)。`/health`、ブラウザの CORS の事前確認、画像の URL (名前はランダム) はキーなしで通す |
| `--api-key-file FILE` | なし | 追加のキー。1 行に 1 つ (`#` で始まる行は注釈) |
| `--no-api-key` | | 機械の外から届くアドレスでもキーなしで出す。届く人は誰でもモデルを動かせる |
| `--cors ORIGINS` | なし | ブラウザから API を呼んでよいページのオリジン (`http://localhost:3000`)、または `*` |
| `-m`、`--model NAME,...` | `LFM3-1.7B` | 起動時に読み込んで置いておくモデル (上のどの用途でも): 定義の名前 (`bonsaiai-chat models`、`bonsaiai-audio`、`bonsaiai-image`)、用途やファミリー (`transcribe`、`speech`、`image`)、リポジトリ `OWNER/NAME`。先に準備しておきます (`bonsaiai models prepare NAME`)。手元にないモデルはエラーです。ただしビルダー (`?writeback=true` の取得元のある機械、[CHAT.ja.md](CHAT.ja.md)) は準備します (端末なら確認し、`--yes-download` なら確認しない)。`-m ""` でなし |
| `--default NAME,...` | `-m` の用途ごとの最初のもの、なければ用途の選ぶもの | 名前のない要求が行くモデル: 用途ごとに 1 つ |
| `--others`、`--no-others` | 出す | 定義にあるこれらの用途のほかのモデルも一覧に出す |
| `--unload-after DURATION` | `10m` | 要求で読み込んだモデルを、要求のないままこの時間たったら手放す (`0` で手放さない) |
| `--think`、`--no-think` | モデルの定義 | 要求が言わないとき、チャットのモデルに考えさせるか |
| `--think-budget TOKENS` | `1024` | 考えるトークン数の上限 (`0` で無制限) |
| `--dump DIR` | なし | チャットの要求、プロンプト、生成した文を保存する |
| `--backend NAME` | `BONSAIAI_BACKEND`、なければ見つけた NPU | `coreai`、`intel`、`levelzero`、`openvino` |
| `--prompt-cache DIR` | キャッシュの prompts | 読んだプロンプトをディスクに残す (`off` で残さない) |
| `--idle DURATION` | `5m` | AMD の NPU: 要求のないままこの時間たったら NPU のメモリを返す |
| `--models FILES` | なし | 追加の定義ファイル (models.yaml の形) |

チャットのモデルの変換のしかた (`--context`、`--paged`、`--package` など) は bonsaiai-chat の役目です。先にそちらで変換するか (`bonsaiai-chat -m NAME --context ...`)、`--models` のファイルに自分の定義を書きます。以前この API を出していた `bonsaiai-chat serve` はなくなりました。`bonsaiai-agent opencode` は今も OpenCode のために自分でサーバーを立てます。

