# Images, videos and audio in chat and the agent

[日本語](multimodal.ja.md)

How chat models take images, videos and audio clips. This covers the API (`text.Message`),
bonsaiai-chat, bonsaiai-agent (the terminal, ACP and OpenCode) and the server, and what is not done yet.
How each model reads them, with its encoders and soft tokens, is in [llm-models.md](llm-models.md) and
[amd-llm.md](amd-llm.md).

## Policy

- **A model reads what it reads, and refuses the rest.** An image or a clip sent to a model without the
  `vision` or `audio` feature is refused before the model reads anything, with `text.ErrMedia` naming the
  chat models of the definitions that have the feature, the use's pick first:
  `chat: media: LFM3-1.7B reads no images; a model that does: LFM3-VL-2B (the use vision), LFM3-Omni-2B`.
  The server answers it with 400, ACP with invalid params, and the commands print it.
- **Nothing combines models on its own.** No OCR, captioning or transcription is run to turn media into
  text for a model that cannot read it, and no tool chain does that behind the caller's back. An app that
  wants such a pipeline builds it from the APIs (`vision.OCR`, `speech.Transcribe`, `imagegen`, `text.Chat`;
  [developer-guide.md](../developer-guide.md)). The caller sees what ran.
- **The engine decides.** `chatter.checkMedia` (ai/text/engine/media.go) runs in Reply and Count of the
  engine, for the library, bonsaiaid's clients, the server and the agent. A raw prompt (`ChatOptions.Raw`)
  takes no media and refuses them. bonsaiai-chat's `/image`, `/video` and `/audio` say so themselves for
  a model that does not read them, before anything is sent (their message lists the chat models with the
  feature); its `--image`, `--video` and `--audio` and bonsaiai-agent's commands leave it to the engine.
  A file is decoded before the engine is asked: a video sent to a text-only model is decoded, then refused.

## What takes media

| Where | Input |
|---|---|
| `text.Message` | `Media` (before the text) or `Parts` (in order); only user messages, so a tool's result carries none |
| bonsaiai-chat | `--image FILE`, `--video FILE`, `--audio FILE`; `/image FILE text`, `/video FILE text`, `/audio FILE text` |
| bonsaiai-agent | `--image FILE`, `--video FILE`, `--audio FILE` with a task; `/image FILE task`, `/video FILE task`, `/audio FILE task`. `coding.Session.RunMedia` |
| ACP | image and audio blocks, and embedded blobs of an image/*, video/* (4 of its pictures, whatever `--frames` says) or audio/* type. initialize says images and audio are taken whatever the model, as it answers before the model loads; a model that does not read them refuses the prompt, which is then not kept in the conversation nor in the stored session |
| OpenCode | the config written for it declares each model's `modalities` and `attachment` (models.dev's fields) by what it reads; OpenCode honours them (below) |
| `/v1/chat/completions` | `image_url` (data URL) and `input_audio`; any other type of part is a 400, as in `/v1/responses` (it used to be dropped, which asked the question without it) |
| `/v1/responses` | `input_image` and `input_audio` |

**Clips** are read on every path as the transcriptions read them (`internal/audio.Decode` reads what
`internal/audiofile` reads): WAV, MP3, FLAC and Ogg Vorbis in Go, and Ogg Opus, WebM, M4A and AAC with
the system's codecs (on Linux libopus, libavcodec or libfdk-aac; without them the error says what is
missing). The sound of a video is read the same way when it is AAC or Opus in MP4 or MOV, or Opus in
WebM (`--audio movie.mp4`); other sound (LPCM in a camera's MOV, Vorbis in WebM) is refused.

**Images** are given as data; an http(s) URL is not fetched. `vision.DecodeDataURL`, which every engine's
path goes through (Apple's, AMD's IRON, systemone), reads PNG, JPEG and GIF, and HEIC/HEIF and AVIF with
the machine's hardware HEVC and AV1 decoder (github.com/shibukawa/hwmediacodec/image, imported by
`internal/mediafile`, which registers them with `image.Decode`; it brings github.com/Eyevinn/mp4ff with
it). bonsaiai-image and `/v1/images/edits` import it too. A machine without the decoder refuses the file
with an error that says so. WebP is not read: hwmediacodec has no codec of it, and a decoder of it
(golang.org/x/image/webp) would be a new dependency.

**Videos** (MP4 or MOV of H.264, HEVC or AV1; WebM or Matroska of AV1 alone, as hwmediacodec's WebM
demuxer takes V_AV1 alone) are sent as pictures, not as a video: `--frames` of them (4 by default) spread
over it, each the keyframe at or before the start of an equal part, decoded by the hardware decoder
(`mediafile.Frames`; one decode a picture) and sent as JPEG. Their sound is not sent with them: `--audio`
with the same file sends it, so the user sees and chooses what the model is given. The models read each
picture as an image (512x512 on LFM3-VL: 256 tokens), so 4 pictures take about 1000 tokens. An MP4's
rotation (its track's matrix) is not read by the demuxer, so a phone's portrait video reaches the model
on its side.

**At most 16** different images and clips go in one prompt (`text.MaxMedia`): the engine keeps 16 encoded,
and one it lets go cannot be read again within the request. More are refused before the model is asked.
A conversation that goes on with media keeps its latest 16 (`text.KeepMedia`): bonsaiai-chat, the agent
and the server (`/v1/chat/completions`, `/v1/responses`) replace older ones by a note in their message's
text (`[an image no longer shown]`) and say so (the server in its log). A client such as OpenCode sends the
whole conversation at each request: without this, one that had gathered 17 would be refused at every
request from then on. A
video of 4 pictures is 4 of them.

A task the model refuses is dropped from the agent's conversation, so the next task runs as if it had
not been sent.

## Media from tools

`read` returns as `Outcome.Media`, with a line for the result (`cat.png is an image, image/png (44 KB).`):

- an image (PNG, JPEG, GIF, HEIC, AVIF by its first bytes; a WebP file is a binary file);
- a video, as its pictures (`coding.Config.Frames`, `--frames`); the result says that its sound is not shown;
- a clip, by its first bytes (MP3 and AAC only with their extension, as their frame sync of two bytes
  starts other binary files too); and the sound of an MP4, MOV or WebM whose pictures are not read here
  (VP9, H.264 in Matroska), which the result says.

A file that starts as an MP4 but has neither (a camera's raw picture) is a binary file.

An MCP tool's image and audio contents, and its embedded blobs of an image or audio type, are kept the
same way (`mcp.Client.CallMedia`). Its text keeps a word where each was (`[image image/png]`), and one not
kept (no data, another type) says `not shown`.

The engine takes media in user messages alone (`Engine.Tokens`: `they go in user messages`). So after a
round's results the agent adds one user message with the round's media, named by file: `Above: the image of
card17.png, the images of clip.mp4 that read returned.` (by the order alone, once older ones are
notes, the model mislabels them: having read 18 cards it gave card01 the third's number). Before the next
request it drops the oldest beyond 16 (`text.KeepMedia`), so that the new ones are shown, and counts the
conversation, which reads the media as the request will:

- a model that reads them answers from them;
- media the model does not read (`text.ErrMedia`: a model without the feature, or a file its decoder
  refuses) are taken out one call at a time, the others kept; each result whose media are out gets
  `(Not shown to you: LFM3-1.7B reads no images; a model that does: .... Tell the user so.)` (as OpenCode
  ends its own with `Inform the user.`), and the user is told the same.
  The task goes on: it is a tool's output, not the user's request, that the model cannot read.

Under ACP the editor reads text files (fs/read_text_file), so a file whose name says it is an image, a
video or a clip (`coding.MediaPath`) is read from the disk.

`read`'s declaration says so to a model that reads images or audio (text.Chatter's Images and Audio):
`Read a file: a text file (...), or an image (PNG, JPEG, HEIC, ...), a video (MP4, MOV, WebM: pictures of
it) or an audio clip (WAV, MP3, FLAC, ...), which you are then shown.`, with the rule `To look at an image
or a video or listen to a clip, read it by its exact name.` "Read a text file" does not tell such a model
that read shows it pictures. A text-only model's declaration is as it was.

### Measured

On AMD's NPU (Ryzen AI 9 365, LFM3-Omni-2B, `--tools read`), in the early hours of 2026-12-19, with the
declaration of then: `... or an image (PNG, JPEG, GIF, WebP) or an audio clip (WAV, MP3, FLAC, Ogg, M4A)
...` and the rule `To look at an image or listen to a clip, ...`. The text above (WebP taken out, videos
added) has not been measured. Directory A holds front.mp3, hummingbird.jpg, prepare.log, red.png and
surfer.jpg; directory B hummingbird.jpg, red.png, surfer.jpg and wave.jpg (wave.jpg is surfer.jpg copied).

| Task | Declared "Read a text file." | Declared as above (of then) |
|---|---|---|
| "Look at hummingbird.jpg ..." (A) | read it, described the bird (1 run) | the same (2 of 2) |
| "Look at red.png ..." (A) | "a solid red square" (1 run) | "red" (2 of 2) |
| "Read surfer.jpg and describe it ..." (A) | read it: "a surfer riding a wave at sunset" (1 run) | not tried |
| "Look at surfer.jpg ...", "What is in the picture surfer.jpg?" (A) | read **hummingbird.jpg** and described it as surfer.jpg (6 of 6) | the same (4 of 4) |
| "Look at surfer.jpg ..." (B; and B without hummingbird.jpg), "Look at wave.jpg ..." (B) | not tried | read the file named: "a surfer riding a wave at sunset" (1 run each) |
| "What is said in front.mp3?" (A) | not tried | read it: "Front. Center." (2 of 2) |
| "Describe the images in this directory." (A) | not tried | read hummingbird.jpg, red.png and front.mp3 and described the two images; of front.mp3 it only guessed that it is a sound; left surfer.jpg out (2 of 2) |
| LFM3-1.7B (text only), "Look at hummingbird.jpg ..." (A) | read it, was told it is not shown, answered from the name, saying so (1 run) | (its declaration does not change) |

When the call names the right file the image reaches the model and is read. Asked about surfer.jpg in
directory A, the model called read on hummingbird.jpg in every run, with either declaration; in directory
B it read the file named. That points to the 2B model's choice of a call in that one prompt rather than to
how the image is passed, but cells of one run do not settle it. The last request of "Describe the images
in this directory." held two images and a clip, on AMD, and was answered.

### HEIC, AVIF and videos

Later the same day, files made with hwmediacodec's own encoders on this machine (Radeon 890M, VA-API) were
read back: HEIC and AVIF of two photos of 512x512, an MP4 of H.264 with AAC sound, a WebM of AV1.

- through `vision.DecodeDataURL`, the HEIC and the AVIF gave the pictures (looked at);
- through `mediafile.Pictures`, the MP4 and the WebM gave 4 frames at 0, 1, 2 and 3 s, the first
  photo for the first two and the second for the last two, as encoded (looked at);
- through `internal/audio.Decode`, the MP4's sound gave 1.43 s, as the MP3 of the same clip did; the
  WebM, which has no sound, was refused (`no Opus track`).

`internal/mediafile`'s TestHardware does the same with pictures of one colour (it is skipped on a machine
without the encoders; 128x96 is a size VA-API's HEVC encoder refuses, so it uses 256x256).

LFM3-Omni-2B on AMD's NPU was then asked about them (1 run each, at noon of the same day):

| Input | Answer |
|---|---|
| `--image hummingbird.heic` | "This is a hummingbird, ..." |
| `--image surfer.avif` | "A surfer wearing a headband rides a white surfboard across a wave at sunset, ..." |
| `--video clip.mp4` (bird, bird, surfer, surfer) | first the hummingbird, then the surfer at sunset |
| `--video clip.webm` (surfer, surfer, bird, bird) | first the surfer, later the hummingbird |
| `--audio clip.mp4` | "Front, center." |
| LFM3-1.7B, `--video clip.mp4` | `chat: media: LFM3-1.7B reads no images; a model that does: LFM3-VL-2B (the use vision), LFM3-Omni-2B` |
| agent: "Read clip.mp4 ...", "Read hummingbird.heic ..." | read them, described the two scenes in order, and the bird |
| agent: `--video clip.webm`, `/video clip.mp4` | the two scenes in order |

Before the fix below, the WebM was described as a hummingbird first and last, and the agent's read of
clip.mp4 did not end (stopped after 2 hours). **The fix (`internal/chat/iron.go`, `mediaPiece`):** a
video's still frames are the same JPEG, and the engine keeps one encoding of a picture sent twice, so its
soft tokens come twice with the same rows. On AMD a placed prompt chunk reads each placeholder's rows from
`before` on, one after another; a piece that held the same image twice read the second time past the
tower's 256 rows. A piece now ends where a run of soft tokens starts over, so the second time is a piece
of its own from row 0 (the tower does not run again). This was there before videos: the same image sent
twice in one prompt hit it too. Apple's and Qualcomm's paths look each row up by its token id
(`Engine.rows`), which a repeated image does not confuse; that is read from the code, not tried there.

Videos from cameras and phones (10-bit HEVC, B-frames) have not been tried. hwmediacodec/image handles
8-bit 4:2:0 pictures alone; its guide puts an iPhone's HDR photos (10 bits) out of scope. How such a file
fails here has not been tried.

## OpenCode

OpenCode 1.19.6, through a server that recorded its requests (2026-12-19; `opencode run`, the config
bonsaiai-agent opencode writes: one model reading text, images and audio, one text alone):

| What | What OpenCode sent |
|---|---|
| a JPEG attached (`-f`) | a user message: the text of a read call, `Image read successfully`, the image as `image_url` (a data URL), then the question |
| the model calls OpenCode's read on a JPEG | the tool's result `Image read successfully`, then a user message `Attached media from tool result:` with the image: the agent's way above |
| the same to the text-only model | the image replaced by `ERROR: Cannot read "hummingbird.jpg" (this model does not support image input). Inform the user.` |
| a PDF, attached or read | `ERROR: ... (this model does not support pdf input). Inform the user.`: no model declares PDFs, so no `file` part comes (which the server refuses) |
| a HEIC, an MP3 or an MP4 attached | nothing: OpenCode refuses them itself (`Cannot read binary file`), whatever the model reads |
| the first request | the title of the session asked of the same model, with the same image |

OpenCode's read tells every model that it reads images and PDFs; the agent's tells only a model that
reads them. Of pictures only JPEG was tried; HEIC, videos and audio do not get through OpenCode and need
bonsaiai-chat, the agent or the API. A WebP that OpenCode sent would be refused by the server, and, as
it stays in the conversation, every later request of it too (read from the code, not tried). A project's `opencode.json`
above the working directory comes before the config bonsaiai-agent opencode hands over (CHAT.md
section 6).

Through `bonsaiai-agent opencode` on AMD's NPU (2026-12-20, OpenCode 1.19.6, `opencode run`). With
the exports of a context of 12288, OpenCode's first request (12.1K tokens of LFM3 before the user's words:
its system prompt and 10 tools) left no room for a picture or an answer:

| Model, what | What happened at 12288 |
|---|---|
| LFM3-Omni-2B, a JPEG attached | refused: `the prompt does not fit in the context: 12395 tokens, the cache holds 12288` |
| LFM3-Omni-2B, "Read the file hummingbird.jpg ..." | the model called read and answered from the picture; then OpenCode compacted the session and asked it to go on, again and again, until the run was stopped (25 minutes) |
| LFM3-1.7B, a JPEG attached | the request held OpenCode's `ERROR: Cannot read "hummingbird.jpg" (this model does not support image input). Inform the user.`; the model's answer was cut at the context's end (`length`) |

With the exports of 64512, and 128000 from 16 GB (#646; this machine 128000), it all fits:

| Model, what | What happened at 128000 |
|---|---|
| LFM3-Omni-2B, a JPEG attached | "The animal in this picture is a **hummingbird**." (24 s, the model's load included; the request of 12395 tokens that 12288 refused) |
| LFM3-Omni-2B, "Read the file hummingbird.jpg ..." | read, then "The image shows a vibrant, iridescent hummingbird in flight, ..." (21 s; no compaction) |
| LFM3-Omni-2B, two JPEGs attached | both described, in order (hummingbird, the surfer at sunset) |
| LFM3-1.7B, a JPEG attached | "I can't view or analyze images — this model doesn't support image input — ..." |
| LFM3-Omni-2B, an MP3 attached | OpenCode does not send it (`Read tool failed ... Cannot read binary file`); the model then called WebFetch with `file://` again and again, and was stopped (11 minutes) |

Images pass through OpenCode as they should; audio, HEIC and videos do not (OpenCode's), and need
bonsaiai-chat, the agent or the API.

## Not done yet

In order:

1. **More of the models' input.** The images are one size (512x512, stretched) and the clips are at most
   30 seconds (AMD: 41). amd-llm.md says that on AMD a prompt holds at most one image and one clip, but
   `ironSession.stepMedia` runs a prompt in pieces of at most one of each (see "Measured" above). The
   soft tokens' wrapper tokens are chosen in `Engine.Tokens` for LFM3 and IRON alone; they should come
   from the model's manifest, as `iron.Multimodal` does on AMD. A conversation with media is not kept in
   the prompt store, because the media's token ids are renumbered in each process; ids from the media's
   hash would let it be kept.
2. **Gemma 4's and Qwen3.5's towers.** Gemma 4 E2B reads images and audio only from a manual AMD export,
   and models.yaml does not list it so. Qwen3.5's vision tower is not converted.
3. **Output.** A chat answer is spoken by a speech model the caller names, or on AMD's NPU by
   LFM3-Audio-2B and LFM3-Omni-2B in their own voice (below, "Spoken answers"). Their own voice on
   Apple's and Qualcomm's NPUs (their chat programs give no hidden state), and their own voice in
   Japanese (it is not understood: below), are left. An image answer stays with `imagegen`, which the
   caller runs; no small chat model makes images.

## Spoken answers

The chat model writes the answer; a speech model the server or the command serves says it
(`speech.Speak`: Supertonic 3, LFM3-Audio-2B-TTS), as the caller asked: no model is added that it did
not name or turn on.

- The server: `/v1/chat/completions` with `modalities: ["text", "audio"]` and `audio` (`voice`,
  `format`, and bonsaiai's `model` and `language`), as OpenAI's (`ai/server/openai/chataudio.go`).
  Without `stream`, `message.audio` holds the speech (base64) and the answer as its `transcript`, and
  `content` is null; with it, the answer comes as `audio.transcript` deltas and then each sentence's
  speech as an `audio.data` delta of `pcm16`. The speech model is taken before the answer is written,
  so that a request it cannot serve is refused before the chat model runs
- bonsaiai-chat `--speak` (the speakers, oto, which loads the system's sound library when it plays:
  the binaries link nothing more) and `--speak-out FILE`; bonsaiai-agent `--speak` says each task's last
  answer (`internal/chatcli/speak.go`)
- What is said: the answer without its Markdown (`speech.SpokenText`: code blocks become "(code)",
  links their text, a table's rows their cells), cut into sentences (`flow.SplitSentences`), each
  spoken as it comes and played or sent while the next is made, with one seed for the answer, in
  the language its letters are of (`speech.GuessLanguage`: kana or kanji ja, hangul ko, Chinese
  characters zh, else the model's own en) unless the caller says
- The answer is spoken once it is written: on an NPU the two models do not run at once. The first
  sentence's speech comes after the whole answer, not after the first sentence

### The model's own voice (LFM3-Audio-2B, LFM3-Omni-2B on AMD's NPU)

The model writes its speech between its text, as the model cards' voice chat ("Respond with
interleaved text and audio." and an answer that opens with `<|mixed_start|>`; the checkpoints'
`_generate`): blocks of 6 text tokens and 12 frames of 80 ms in turn, until `<|text_end|>` closes the
text; the speech goes on to the depth decoder's end of audio, then the answer to `<|im_end|>`.

- A frame: the depth decoder picks its 12 codes by MaskGIT from the text model's final hidden state
  h, which the export writes to `bonsaiai_hidden` (`iron_lfm3 --speech-hidden`, AMD version 8: the
  prompt chunks, the placed chunk and the decode step, whose resident kernel makes h inside its head,
  so it is made again beside it by one `sandwich_add`); the frame goes back to the model as one row,
  the sum of its codes' `codebook_embedding` rows (`iron.Model.StepRow`). The end of audio's frame is
  read too, not spoken
- The parts: the depth decoder, the codec and the tables of the speech model models.yaml names in the
  chat model's `settings.speech` (LFM3-Audio-2B-TTS, LFM3-Omni-2B-TTS: the same checkpoint's), made
  ready at the first spoken answer (`speech.Voice`: Synth without its text model)
- `chat.Engine.GenerateMixed`: the text slots pick tokens (never the placeholders), the speech slots
  read h, pick a frame and read it back; no drafts and no thinking budget. The cache's tokens mark a
  frame as no token (`frameFed`), so that no later prompt is taken to share the cache past it. A text
  answer of these models never picks `<|mixed_start|>` nor `<|audio_start|>` (the cards' suppress_mixed
  and suppress_audio_out): asked to transcribe a clip, LFM3-Omni answered in speech, its tags in the text
- `text.ChatOptions.Speak`, `text.Chatter.Speaks`, `text.Delta.Audio` (the samples decoded every 12
  frames, the codec over the frames since the last with its look back), `text.Answer.Audio`; the
  server's `modalities` and bonsaiai-chat `--speak` take the model's own voice when no speech model is
  named (`audio.model`, `--speech`) and the request has no tools nor format. bonsaiai-agent's last
  answers are said by a speech model

Measured on the Ryzen AI 9 365 (2026-12-20; what was said by LFM3-Omni-2B's ASR):

| Model, question | Speech | Heard |
|---|---|---|
| LFM3-Omni-2B, "What is the tallest mountain in Japan? ..." (bonsaiai-chat) | 9.1 s, made in 10 s | "The tallest mountain in Japan is Mount Fuji. It rises to about 3,777 meters, making it the country's highest peak." |
| LFM3-Audio-2B, the same | 9.8 s | "The tallest mountain in Japan is Mount Fuji. Its peak rises to about 3,777 meters, ..." |
| LFM3-Omni-2B, "Name two colors ..." (the server, stream) | 1.8 s, the first audio after 1.0 s | "Red and blue." |
| LFM3-Omni-2B / LFM3-Audio-2B, in Japanese | 12.6 / 16.6 s | not words: "洞穴サイコフォームはフシャザマス。…約3777メートル…" / "زندдесь, элла, да, философия…" |

Their TTS in Japanese is understood (LFM3-Audio-2B-TTS: "日本で一番高い山は富士山です。…"), and
their own voice in English is, through the same code: their interleaved speech in Japanese is the
models' (not tried with the reference implementation). Japanese answers want a speech model
(`--speech speech`, `audio.model`). A text answer of version 8 runs as version 7's (28.1 tokens/s,
29.4 to 29.9 for version 7 the same day).
