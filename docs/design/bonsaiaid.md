# bonsaiaid: one process for the NPU and the models

[日本語](bonsaiaid.ja.md)

Status: steps 1 and 3 are built on the Mac and on Linux with AMD's NPU (below, "Built"); the rest is design. bonsaiaid is a per-user daemon on macOS and Linux that owns the NPU and the
models: it downloads and keeps the converted models, holds the caches, loads the programs and runs
them. BonsaiAI's commands (`bonsaiai`, `bonsaiai-chat`, `bonsaiai-image`, `bonsaiai-audio`) and the apps built on
the `ai` package reach it over a Unix domain socket. They pass what their run needs and draw what
comes back; they no longer run the NPU or manage the models in their own processes. A command
starts it when none runs; on Windows too (below, "Started on demand, and Windows"). Its web page
(`bonsaiai ui`: the status, the models and their downloads) is [bonsaiaid-web.md](bonsaiaid-web.md).

## Built

Step 1 on the Mac (`cmd/bonsaiaid`, `internal/daemon`):

- `bonsaiaid serve` is the supervisor: it takes launchd's socket (`launch_activate_socket`), else
  listens on `BONSAIAI_DAEMON_SOCKET` or `~/Library/Caches/bonsaiai/bonsaiaid.sock` (mode 0600, the peer's
  uid checked with `LOCAL_PEERCRED`). It answers `GET /bonsaiaid/v1/hello` and `status` and
  `POST /bonsaiaid/v1/quit` itself and passes the rest to the engine, which it starts at the first
  such request and again after the engine ends. Under launchd it exits after `BONSAIAI_DAEMON_IDLE`
  (5m) without an engine or a request, and as soon as it is idle once its executable has been
  replaced.
- The engine (`bonsaiaid engine`) holds the chat models: `POST /bonsaiaid/v1/load` makes one ready as
  bonsaiai-chat does with its default flags and streams the log (JSON lines, with whether the
  client's terminal redraws bars), then the model; `/v1/chat/completions` is `chat.Server` over
  the model. The usage carries BonsaiAI's statistics (`chat.UsageStats`). It exits after the idle
  time, which gives the Neural Engine's memory and its lock back.
- `bonsaiai service install` writes `~/Library/LaunchAgents/com.github.shibukawa.bonsaiaid.plist` (log in
  `~/Library/Logs/bonsaiaid.log`) and bootstraps it; it warns of BonsaiAI's variables set only in the
  shell. `uninstall`, `status`, `stop`.
- `bonsaiai-chat [chat]` goes through it with `BONSAIAI_DAEMON=on` (or `auto`): the load's log, then the
  conversation, the same output and line of statistics. The flags of how a model is converted
  and run are refused there. (Step 3 moved it onto the `ai` package, below.)
- Settings ([Settings](#settings)): `hello` gives bonsaiaid's settings and the `.env` files read; a
  changed file starts the next engine with the new settings; a client of other settings is told
  (`on`) or runs by itself (`auto`); `bonsaiai service status` shows them; a client's
  `BONSAIAI_MODEL_ALLOWLIST` narrows bonsaiaid's policy.
- M3: the PLaMo 3 Translate 2B program loads in 22 s the first time under the name `bonsaiaid`
  (Core AI's entry 2.5 GB); the next run answers in 0.6 s from start to end, the model still in
  the engine.

Step 3 on the Mac (`internal/airpc`, `internal/aihost`, `internal/cachecmd`, the `ai` package):

- Every program of the `ai` package goes through bonsaiaid: `BONSAIAI_DAEMON` is `on` unless it is set
  (`daemon.DefaultMode`), and a program whose bonsaiaid does not answer fails with what to do.
  `BONSAIAI_DAEMON=off` runs the models in the program's own process, for a program that imports the
  engine (`ai/engine`: bonsaiaid's engine itself, bonsaiai-dev, the tests, an app that chooses to);
  BonsaiAI's commands do not, and fail so with what to do. `bonsaiai-chat [chat]` goes
  through bonsaiaid by default as well, through the `ai` package like the rest (below).
- A session (`internal/airpc`) is a connection to the socket upgraded from HTTP
  (`GET /bonsaiaid/v1/ai`, `Upgrade: bonsaiai-ai/1`, through the supervisor's proxy to the engine),
  with a gob stream each way of messages multiplexed by id. The client calls the methods of the
  engine's objects by name, with the types of the methods of a type of its own (the model's
  type, or `ai.Host`): the arguments and results with gob (a picture behind `image.Image` as its
  concrete type), a `context.Context` as a cancellation, a function argument and the function
  fields of a struct argument (`imagegen.Options`' `Progress`, `Drawn`, ...) as callbacks into
  the client, an iterator (`flow.Stream`, `iter.Seq`) as a stream either way, read as it is
  ranged over and stopped when its reader stops. Errors keep their registered sentinels and
  types (`ai.ErrNotPrepared`, `*ai.LicenseError`, `text.ErrContext`, `*text.FormatError`), so
  `errors.Is` and `errors.As` hold. The engine's handler returns when the session ends, so the
  engine does not exit idle under an app.
- The engine (`internal/aihost`, given to `engine.Engine.AI` (`internal/daemon/engine`) by `cmd/bonsaiaid`; `internal/daemon`
  imports no package of models) serves `ai.Host` on each session: `App.Plan` and `Plan.Run`
  make the app again from what the client sent (`App.Spec`, `ai.AppFromSpec`: the uses by
  their roles' names, `airole.Lookup`, the groups of `InTurns`, the memory, the store with its
  definitions) and plan or run it in the engine, `Run`'s stages and the models' logs going back
  as they come (the client draws them as `Run` does). `App.Open` opens a Runtime of the
  session; `Use.Get` loads the use there and gives a model of the app's own type
  (`airole.Role.Remote`) whose methods call the engine's. `Release` and `Close` unload them;
  a session that ends unloads its models. Loads and runs of all the sessions take turns. The
  client's `BONSAIAI_MODEL_ALLOWLIST` narrows bonsaiaid's policy, as `LoadRequest` does.
- So the preparing, the compiling (`Run`'s loads and `Warm`, and `CompileOnLoad`'s first load)
  and the models run under the name `bonsaiaid`: Core AI's cache is
  `coreai-cache/<OS>/bonsaiaid/` alone, and the store's `compiled_by` is `bonsaiaid` for every
  program. A model prepared for a role under one use's name is ready for another use of the
  same model, and compiled when bonsaiaid compiled either (bonsaiai-audio's `whisper-large-v3-turbo`
  is the interpreter's `transcribe`).
- Every role runs through bonsaiaid: depth, faces, label, pose, detect, segment, ocr, image and
  image-edit, transcribe, speak, translate, chat, embed, decide, music, notes, pitch and sfx
  (each registered, `airole.Register`, with its client side, `Role.Remote`). The stream methods
  that are made of a model's single calls (`TranscribeStream`, `SpeakStream`, `DetectStream`,
  `CompleteStream`, `Labeler.Label`, `Segmenter.Segment`, the nodes) run in the client over
  those calls.
- What a model's call leaves in the engine: a picture's encoding (`Segmenter.Encode`'s
  `*PictureEncoding`, the image encoder's output that `Masks` decodes) stays there behind a
  handle (`airpc.RegisterRef`): the client's value has its exported fields (the times) and the
  handle, `Masks` given it is the engine's own again, and the engine's is let go when the
  client's is garbage collected (or the session ends). A label's candidates and the embeddings
  (`Candidates`, `Embedding`) are plain data and cross as they are; `Rank` and `Probability`
  still run in the engine, with the model. A result a stream fills in as it goes
  (`MusicGenerator.Generate`'s `*MusicStats`) is sent again with the stream's end, so that it
  is whole when the loop over the stream ends, as here; a loop that stops early waits for the
  producer to stop, as a loop over an iterator does (the producer is a few chunks ahead: the
  stream has no flow control). Variadic methods (`MusicGenerator.Style`) send their slice.
- The commands' and samples' model work all goes through `ai`. What stays in the program's own
  process: `bonsaiai-image convert` (Anima's conversion, no NPU), `bonsaiai-dev` (the
  developer's process), `bonsaiai issue`, and the logs of the Neural Engine's memory
  (`mem.NPUWired`, the machine's, so a command still tells how much more it holds). A command's
  `--backend` sets this process's `BONSAIAI_BACKEND`, which bonsaiaid does not take (it says that its
  own is used).
- `bonsaiai-chat chat` runs its model through `ai` too, as its other commands do: the flags of how a
  model is converted and run become an app's definition (`ai.Definition`) that bonsaiaid prepares,
  instead of being refused, and the model's files are known to the cache's commands. The
  engine's chat routes (`/bonsaiaid/v1/load`, `/v1/chat/completions`) stay, for the OpenAI API's
  clients. What it gives up: a model the route loaded stayed in the engine until it was idle,
  so the next run answered at once (0.6 s); through `ai` the model is unloaded when the last
  client lets it go, and the next run loads it again from Apple's compiler's cache (Qwen3-0.6B:
  0.5 s, the run 1.2 s from start to end).
- One copy of a model for every client: the engine's Runtimes (one a session) share a model
  loaded alike, the same role, model, files and settings of how it runs (`LoadSettings`,
  `AllowOffNPU`): the first `Get` loads it, the next ones take it, and it is unloaded when the
  last Runtime lets it go (`Release`, `Close`, a session that ends). Its calls take turns as
  its type makes them (each runs one request at a time). An app's `InTurns` still releases its
  own share of the others of the group. The model's log goes to the latest client's that holds
  it. `bonsaiai service status` shows each model held and the clients holding it.
- The cache's commands run in the engine (`internal/cachecmd`, `cachecmd.Host` on the same
  session): `bonsaiai cache` (info, ls, prune, clear, clean) and `bonsaiai memory`, with the engine's
  settings (its `BONSAIAI_CACHE` and sources, not the shell's), their output and their question
  ("remove them?") at the client. `bonsaiai status` and the apps' `status` show the engine's cache.
  So bonsaiaid is the only process that removes from the cache: `ls` marks the units the models it
  holds are loaded from ("in use"), `clear` and `prune` keep them ("kept: bonsaiaid holds
  Qwen3-0.6B loaded, for 2 clients"), and the engine's own trimming to make room skips them
  (`cache.SetInUse`: the engine runs for long, so what it once touched is not kept for good, as
  a command's process keeps it). What removes waits for the loads and runs going on and keeps
  the next from starting until it is done. With `BONSAIAI_DAEMON=off` they run here, as before.
- The loads, runs and cache commands of every client take one turn (`syncx.Turn`; the chat
  models' loads another). Each client says who it is in the `Bonsaiai-Client` header of its requests
  and its session's upgrade (`bonsaiai-image (pid 92875)`), and the turn keeps that and what the
  holder does. A client that waits is told on its own output (`waiting for bonsaiaid: bonsaiai-image
  (pid 92875) has been preparing anima-turbo (bonsaiai-image) for 35m12s`), and can cancel the wait
  (Ctrl-C). `bonsaiai service status` shows the holder (`busy:`). Before this, a client waited
  without a word behind another's prepare of an hour.
- A pointer to a zero value crosses as one (gob sends it as nil): `ChatOptions.Think` of false
  is no thinking, not the model's own choice (`--no-think` thought anyway before).
- Not yet: the models bundled with an app (`Store.Models.Bundle`), and an app's own
  `Store.Models` in the status (it shows the engine's cache).
- M3 (macOS 27, a bonsaiaid of the worktree on its own socket, the NAS's exports): `bonsaiai-image depth` of a
  picture took 60 s the first time (bonsaiaid fetched and unpacked DA3-BASE's programs, 35 s, then
  compiled the picture's size at its first call, 24 s) and 0.2 s the next. `bonsaiai-audio
  transcribe` of 6 s of Japanese: 75 s the first time (Whisper's load compiling, 57 s), the
  speech in 0.7 s. `interpreter models` then showed `transcribe` compiled (bonsaiai-audio's
  `whisper-large-v3-turbo`), and `models prepare` made PLaMo 3 Translate 2B and LFM3-Audio-2B-TTS
  ready in 3m10s; `interpreter run` of the recording loaded its three models in 0.3, 1.3 and
  0.6 s and took 7.5 s in all. `bonsaiai-audio tts` after it loaded the interpreter's speech model
  in 0.2 s, compiling nothing; `parallax models` and `layers models` showed the depth and face
  models bonsaiai-image had run as compiled. Of Core AI's cache only `bonsaiaid/` grew (18 entries,
  2.5 GB, to 28, 5.5 GB); `bonsaiai-image/`, `bonsaiai-audio/` and `interpreter/` did not change, and
  no `parallax/` or `layers/` appeared. `bonsaiai-chat` through the same engine answered in 1.3 s
  from start to end.
- M3, the other roles (the first time each, the models fetched from the NAS): `bonsaiai-image label`
  (SigLIP 2 large) 67 s, `detect` (RTMDet-m) 27 s, `pose` (RTMO-s) 46 s, `ocr` (PP-OCRv6 small)
  14 s, `segment` (EfficientSAM-S, a point: its encoding kept in the engine for the masks) 35 s;
  `bonsaiai-audio pitch` and `notes` 11 s each, `generate` of 5 s of music (Magenta RealTime 2,
  its stats whole after the stream) 31 s; `bonsaiai-chat search` (PLaMo-Embedding-1B) 61 s, then
  0.3 s; `bonsaiai-chat systemone` (d1-2B) 3m34s, then 0.45 s; `voice-agent models prepare`
  (Whisper, LFM3-1.7B, Supertonic 3) 2m49s. Core AI's `bonsaiaid/` grew from 18 entries to 54
  (2.5 to 8.9 GB); no other program's directory changed.
- M3, one copy and the cache: two `bonsaiai-chat -m Qwen3-0.6B` open at once held the model once
  (`bonsaiai service status`: "Qwen3-0.6B (chat): loaded once, for 2 clients"; the second `Get` took the
  first's); `bonsaiai cache ls Qwen3-0.6B` marked its two units in use and `clear -y` kept them;
  after both ended, the same `clear` would remove them.

On Linux with AMD's NPU, the same supervisor and engine:

- `bonsaiai service install` writes systemd's user units `~/.config/systemd/user/bonsaiaid.socket`
  (`ListenStream=$XDG_RUNTIME_DIR/bonsaiaid.sock`, mode 0600, `FileDescriptorName=bonsaiaid`) and
  `bonsaiaid.service` (`ExecStart=… serve`, `KillMode=mixed`: the supervisor stops the engine
  itself), then `systemctl --user enable --now bonsaiaid.socket`. The supervisor takes the socket
  from `LISTEN_FDS` (the variables are not passed to the engine) and checks the peer's uid with
  `SO_PEERCRED`. The log is the journal (`journalctl --user -u bonsaiaid`). systemd's user manager
  gives the service `~/.config/environment.d`'s variables, so `install` warns only of those
  neither it nor a `.env` file sets.
- The engine's chat routes (`/bonsaiaid/v1/load`, `/v1/chat/completions`, kept for the OpenAI API's
  clients) hold one chat model at a time on AMD's NPU: a load of another closes the one held,
  once its requests have ended (no new request gets it meanwhile). The requests of a model take
  turns on it (`chat.Engine` runs one generation at a time), in the order they came. The models
  of the `ai` sessions (step 3, below) are not among them: the engine holds those side by side,
  chat models too, and nothing closes one for another yet (step 4's budget).
- The NPU lock (`neural-engine.lock`) is taken on AMD too, when a chat, embedding or decision
  model's IRON export loads (in bonsaiaid's engine and in a program run with `BONSAIAI_DAEMON=off`), so
  such a program prints `waiting for the NPU: process N (bonsaiaid) is using it` and waits for the
  engine's idle exit. In the engine every role's models share one process; a program with
  `BONSAIAI_DAEMON=off` that runs Whisper, speech or a picture model opens the NPU without the lock
  (step 4).
- `bonsaiai service status` shows the engine's NPU buffers, which are pinned (`drm-total-memory` of
  `/proc/self/fdinfo`, `mem.DRMMemory`).
- Ryzen AI 9 365 (`bonsaiai service install`'s units, and `systemd-socket-activate` for a second socket):
  LFM3-1.7B's export loads in 2.6 s the first time and answers at 17 tok/s; the next run takes
  3.1 s from start to end with no load (1.62 GiB pinned). Three clients at once are served one
  after the other (12 s, 24 s, 43 s). A load of Qwen3.5-0.8B closes LFM3-1.7B first (1.02 GiB
  pinned after). `bonsaiai service stop` ends the service; the next connection starts it again.

Step 3 on Linux with AMD's NPU: the same code as on the Mac; nothing in it is the Mac's own.

- `BONSAIAI_DAEMON` is `on` by default here too: with no bonsaiaid answering, every command of the
  `ai` package fails and says what to do (`bonsaiai service install`, or `BONSAIAI_DAEMON=off`).
  Since 2026-12-16 it starts one first (below).
- The engine holds the models of every session side by side, whatever their roles (two chat
  models, a chat and Whisper, ...). Their commands interleave on the NPU, a call of one between
  two calls of another; the barriers of the models that need one (`stepBarrier`,
  `GraphOptions.Barrier`) hold, each graph running its own.
- Ryzen AI 9 365 (2026-11-23, `bonsaiaid serve` of the worktree on its own socket, the cache's
  exports): through bonsaiaid ran `bonsaiai-chat` (LFM3-1.7B loaded in 1.9 s, 16.9 tok/s as in its own
  process; Qwen3.5-0.8B and 4B), `bonsaiai-audio tts` and `transcribe` (the spoken sentence
  transcribed back exactly, Whisper loaded in 0.5 s), `bonsaiai-image generate` (FLUX.2 klein, 28 s),
  `depth`, `segment`, `detect`, `label`, `face-detect`, `bonsaiai-chat search` (PLaMo-Embedding-1B),
  `bonsaiai cache info` and `bonsaiai status`. With LFM3-1.7B generating, three `transcribe`s of 2.6 s
  of speech took 2.2 s each instead of 1.0 s, the chat's 16.6 tok/s unchanged. Two chat models
  generating at once (LFM3-1.7B and Qwen3.5-4B, 5.35 GiB pinned) went from 16.6 and 7.7 tok/s
  alone to 6.1 and 5.7 tok/s, both ending in 3.5 min, about as one after the other would. The
  kernel logged nothing. Two large models side by side (Qwen3.6-35B-A3B) were not tried.
- Found on the way, in the programs' own processes as well (`BONSAIAI_DAEMON=off`), and fixed:
  SigLIP 2's text graph hung its second call (ERT_CMD_STATE_TIMEOUT: `label` embeds its 444
  labels 8 a call), which `GraphOptions.Barrier` cures as for the image models; and a YuNet
  prepared for the CPU while ONNX Runtime was there failed to load once it was gone, where
  `airole.Role.Usable` now makes the store count it as not prepared, and preparing again puts
  it on BonsaiAI's own executor (`milcpu`, made several times faster for it: [vision-models](vision-models.md)).

Started on demand, and Windows (2026-12-16; `internal/daemon/launch*.go`, `install_windows.go`,
`cmd/bonsaiaidw`), after bacon's `bacon serve`:

- **A client starts it.** With `BONSAIAI_DAEMON=on` (the default) a client that finds none
  answering starts `bonsaiaid serve --exit-idle` in the background (`daemon.Launch`: the
  `bonsaiaid` beside the client's executable, links followed, else on `PATH`) and waits for it
  (30 s). It is detached (a session of its own on Unix; on Windows a process group of its own and a
  console without a window, which its engine shares so that CTRL_BREAK still ends the engine, out
  of the client's job when the job lets it), gets the client's environment without what the
  `.env` files set (as a supervisor run by hand), and writes its own log (`--log`,
  `daemon.OwnLogPath`: `~/Library/Logs/bonsaiaid.log`, `~/.local/state/bonsaiai/bonsaiaid.log`,
  `%LOCALAPPDATA%\bonsaiai\bonsaiaid.log`; started anew past 8 MB). It exits as one launchd
  started does: after the idle time without an engine or a request, and when its executable has
  been replaced. Two clients at once start two; the second finds the socket answering and ends.
  `auto` starts none; tests (`testing.Testing`) start none.
- `hello` says who started it (`service`: `launchd`, `systemd`, `a client, on demand`,
  `bonsaiai service start`, `the Run key, at login`) and whether it exits when idle (`exit_idle`).
  `restart` of one started in the background lets it exit and starts the next the same way.
- **`bonsaiai service start`** not installed (or on Windows) starts it in the background until
  `bonsaiai service stop`; `--foreground` runs it in the terminal as before. `stop` waits until
  the supervisor and the engine have exited (45 s): an installer replaces their files next.
- **Windows: the Run key.** `bonsaiai service install` writes `HKCU\...\Run\bonsaiaid` =
  `"…\bonsaiaidw.exe" start`: `bonsaiaid start` starts the supervisor in the background (no idle
  exit) and ends. A service of Windows would run as another user in a session of its own, without
  the user's cache and the NPU's session. `bonsaiaidw.exe` (built with `-H windowsgui`, as
  `baconw` and `pythonw`) runs the `bonsaiaid.exe` beside it without a console; without it the
  console shows for a moment at login.
- **The MSI** (`packaging/windows`, WiX 5): for the user, `%LOCALAPPDATA%\Programs\bonsaiai`, the
  user's `Path`; on arm64 GenieX's libraries in `ggml` beside the commands, used there
  (`internal/ggml`: `InstalledDir`) and not appended to `bonsaiaid.exe` (the zip keeps them
  appended, extracted at first use). Before an update or a removal it runs the installed
  `bonsaiai service stop`, and on removal `bonsaiai service uninstall`. The release's `msi` job
  builds it on Windows from what the build job staged and runs `test-install.ps1`.
- Snapdragon X2 Plus: a chat from no bonsaiaid starts it and answers (LFM3-1.7B, 60 tokens/s);
  `bonsaiai service stop` ends the engine with CTRL_BREAK (`exited`, not killed); installing the
  MSI again while the engine holds ggml's libraries takes 1 s with no restart asked (exit 0).
- Mac (2026-12-18, macOS 27.3, build 63af210b, LFM3-1.7B, the LaunchAgent uninstalled): a chat
  from no bonsaiaid starts it (`a client, on demand, exits when idle`) and answers (80 tokens/s);
  the engine exits 5 min after the last request and the supervisor 5 s after it. Four chats at
  once all answer, one bonsaiaid stays (the other three log `another bonsaiaid answers`) and the
  model is loaded once. `restart` of one a client started starts the next the same way.
  `bonsaiai service start` runs it detached (parent launchd, no terminal, no idle exit);
  `service stop` returns when the supervisor and the engine holding a model have exited
  (`exited`, not killed). `--foreground` runs it in the terminal; SIGINT to its process group (as
  Ctrl-C) ends the engine (`exited`) and the supervisor (exit 0), no socket left. The executable
  replaced (a new inode) ends one `service start` started within 10 s (`replaced or removed`).
  `service install` writes the plist and launchd serves the chat (`started by launchd`);
  `uninstall` leaves no plist, launchd entry, socket or process. Not checked: the y/N before a
  download (no terminal).

## Why

### Mac

What grows with each process today (M3, macOS 27; [Core AI](apple-coreai.md), [Apple Neural Engine](apple-neural-engine.md)):

| Copy | Key | How it grows |
|---|---|---|
| Core AI entries (`~/Library/Caches/coreai-cache/<OS build>/<executable name>/`) | The executable's name | About the weights' size again for each name. On the development machine: bonsaiai-chat 15 GB, bonsaiai-image 15 GB, parallax 8.3 GB, layers 6.5 GB, interpreter 5.2 GB, about 50 GB in all; layers and parallax hold the same depth and image models as bonsaiai-image |
| aned's compiled ANE code (`/Library/Caches/com.apple.aned`) | The signing identifier | Shared today because every Go build is ad-hoc signed as `a.out`. Apps signed with their own identifiers would each get their own copy |
| ANE wired memory (`mem.NPUWired`) | The process that loaded the program | One process at a time, because of `neural-engine.lock` |

The lock keeps the memory from adding up, but a process holds it until it exits. While app A is
open, app B prints `waiting for the Neural Engine` and stops. Turning the lock off would load the
weights twice, and two processes on the ANE have frozen an M1.

### Linux (AMD XDNA)

The exports in `entries/amd-xdna2` are already one copy on disk. What adds up is the memory and
the fragility of several processes on the NPU ([AMD](amd.md)):

- **Pinned memory per process.** Every page of an NPU buffer (`BO_SHARE`) is pinned and counted
  against no process's RSS: Gemma 4 E2B raises `Unevictable` by 9.3 GB (Ryzen AI 9 365). Two apps
  that open the same model pin it twice.
- **Several processes are fragile.** `CREATE_HWCTX` right after another process's context ended
  sometimes fails with `EINVAL` (retried for 5 s). Asking the firmware while a model creates its
  contexts has hung the SMU until a reboot. NPU1 has 6 hardware contexts and one model uses them all.
- **Priority** is already set per context (QoS LOW / NORMAL / HIGH) and the firmware orders the
  commands. BonsaiAI's full ELFs carry no preemption sections (they are refused), so a switch most
  likely comes only between commands (one graph call), the same grain as the gate below. Whether
  the QoS works across processes has not been measured.

### Both

One process on the NPU removes all of this:

- One copy of the caches on disk (on the Mac, the Core AI cache under the name `bonsaiaid`)
- A model two apps use is on the NPU, and pinned, once
- Apps wait on each other for one program call, not for a whole process
- No two processes ever use the NPU together
- One place that downloads, keeps and removes the models, with the same API on every NPU

## Models and caches

From now on the machines do not build the models. They download them nearly ready from the
sources ([Distribution](distribution.md): Hugging Face, a NAS, S3) and use them. bonsaiaid is what
does it, and the only writer of BonsaiAI's cache.

- **The clients draw, bonsaiaid decides.** `list`, `status` and `models prepare` of each command and
  of the `ai` cli send what they need (the uses, the machine's memory, the app's name) and draw
  the answer: the rows of `chat.ListHave`, an `ai.Plan`, a stream of `ai.Progress`. `bonsaiai`'s model
  commands (`bonsaiai cache`, `bonsaiai memory`) do the same. These types become the wire types.
- **One download for everyone.** Two clients preparing the same model share one download. When a
  client goes away its download goes on while another client waits for it, and stops when none
  does.
- **The locks between processes go away.** The download, convert and export locks
  (`cache.Lock`) become exclusion inside bonsaiaid.
- **Removing knows what is in use.** `bonsaiai cache`'s gc and the trimming to the free-space floor
  skip what is loaded.
- **The sources are read from files**, as the other settings of where the models are and come from
  ([Settings](#settings)).
- **Licenses**: bonsaiaid has no terminal. For a model with `accept: true` it answers "needs
  acceptance" with the terms; the client asks the user and sends the answer, which goes to
  `licenses.json` as now. `chat.Policy` (`BONSAIAI_MODEL_ALLOWLIST`, `policy:`) is applied in bonsaiaid,
  and a client's narrows it ([Settings](#settings)).
- **What still builds**: `bonsaiai-dev convert` and putting exports to the sources stay in the
  developer's own process. On the Mac the device still finishes the ANE code (prebuilt or not) and
  compiles again when an entry is gone; that runs in bonsaiaid, or another name's cache appears again.
- **One code.** The fetching and the cache stay a library that bonsaiaid hosts; the in-process
  fallback (below) runs the same code.

## Settings

BonsaiAI's settings are environment variables today, which each process reads from its shell and
from the `.env` files (`envfile`: the current directory's, `~/.config/bonsaiai/.env`, the machine's).
With bonsaiaid they split in two.

| Whose | Variables | How bonsaiaid gets them |
|---|---|---|
| bonsaiaid's | Where the models are and come from, and how the machine runs them: `BONSAIAI_CACHE`, `BONSAIAI_CACHE_MIN_FREE`, `BONSAIAI_CACHE_MAX_SIZE`, `BONSAIAI_MODEL_SOURCE*`, `BONSAIAI_MODEL_HUGGING_FACE`, `BONSAIAI_MODELS`, `BONSAIAI_BACKEND`, `BONSAIAI_DEVICE`, `BONSAIAI_MEMORY`, `BONSAIAI_ACCEPT_LICENSE`, `BONSAIAI_COREAI_*`, the credentials (`BONSAIAI_WEBDAV_*`, `HF_TOKEN`, `HF_ENDPOINT`, `AWS_*`) | From the `.env` files and the environment it was started with, never from a request |
| The client's | What this run needs: the model, its memory (`--memory`, a tag), the model policy (`BONSAIAI_MODEL_ALLOWLIST`) | With each request |

- **Not the shell's.** launchd and systemd do not read the login shell's profile, so
  `BONSAIAI_MODEL_SOURCE` set in `~/.zprofile` does not reach bonsaiaid: it goes in
  `~/.config/bonsaiai/.env`.
- **Why the cache is not a client's.** bonsaiaid exists so that the machine has one copy of each
  model, one download and one exclusion. A client with its own `BONSAIAI_CACHE` would make a second
  copy outside the locks and the use counts; one with its own sources would make what an app
  gets depend on its shell. Credentials have no reason to cross the socket either.
- **The files are the truth, not a command that sets bonsaiaid's memory.** bonsaiaid exits when idle and
  launchd starts it again, so a value set only inside it would be lost. The processes that do not
  go through it (`BONSAIAI_DAEMON=off`, `bonsaiai-dev convert`) read the same files, so every path runs
  with the same settings.
- **A changed file is read without restarting bonsaiaid.** The supervisor keeps the environment it
  was started with, without what the files set (`envfile.Original`), and reads the files again
  for each new engine (`envfile.Environ`). Every 5 seconds, and at `POST /bonsaiaid/v1/reload`
  (`bonsaiai config set`), it compares all of BonsaiAI's, Hugging Face's and AWS's variables (not
  `BONSAIAI_DAEMON*`, read when it starts) with those the engine started with: when they changed and
  no request goes on it stops the engine, and the next request starts one with them (so does a
  request that finds no other going on). A model loaded from the old cache is not kept. `hello`
  gives the settings the next engine gets (credentials only as set, passwords taken out of URLs,
  the model policy too), the files read, and `pending`, the names the running engine has other
  values of.
- **BonsaiAI service, not bonsaiaid.** bonsaiaid has only what the service manager runs (`serve`, and
  `engine` for the supervisor); the user looks after it with `bonsaiai service
  install|uninstall|status|start|stop|restart` (`internal/servicecmd`), as `tailscale` does
  `tailscaled`. Installed, `start` starts the supervisor (by connecting: the service manager
  starts it) and the engine (`POST /bonsaiaid/v1/start`), `stop` quits it (the next connection
  starts it again), and `restart` asks it (`POST /bonsaiaid/v1/restart`) to exit and waits for the
  service manager to start a new one (a new executable too), then starts the engine. Not
  installed, `start` starts it in the background (since 2026-12-16; `--foreground`: as follows),
  and `start --foreground` runs `bonsaiaid serve` in its place, in the foreground (`exec`, with the
  environment it was started with and not what the files set, to read them itself); `stop` and
  `restart` from another terminal work the same, and `restart` of a supervisor run by hand makes
  it run its executable again in its own process (`Run` returns `ErrRestart`, `serve` execs
  itself): the terminal keeps its log. `hello`'s `started` tells the new from the old, of the
  same pid.
- **A client of other settings is told.** A client compares its own settings (its shell and its
  `.env` files, with a project's) with `hello`'s. With `BONSAIAI_DAEMON=on` it goes through and logs
  that bonsaiaid's settings are used and which files bonsaiaid reads; with `auto` it runs in its own
  process with its own settings. `bonsaiai service status` shows the settings and what differs in the
  shell it runs in; `bonsaiai service install` warns of the variables only the shell sets.
  An app's `models env` (`ai/cli.Env`) shows the settings in effect, bonsaiaid's, and only the
  names of what the shell sets that bonsaiaid does not take (its values would read as used), and when a
  prepare stops at what the sources lack (`ai.ErrNotInSources`, which crosses the socket) while
  only the shell has a source written back to, the client adds how to give bonsaiaid that source
  (`bonsaiai config add model-source`): bonsaiaid's settings stay its own (2026-11-30).
- **The policy narrows, never widens.** A client sends its `BONSAIAI_MODEL_ALLOWLIST`
  (`LoadRequest.allowlist`, `X-Bonsaiai-Model-Allowlist`). bonsaiaid runs a model when its own policy
  allows it and the definition files' rules with the client's items do too
  (`chat.AllowedAlso`): a client can refuse more, and its `+nsfw` or `+license` does not
  override bonsaiaid's `-`. An administrator's rules go in the machine's `models.yaml` (`policy:`),
  which every process reads. A family is picked by bonsaiaid's policy alone so far: when the client
  refuses the pick it is an error, not the next model, until the Accept-like pick (below).
- **A command to change them**, by keys as git config (`envfile.Keys`): the users name settings
  by keys, not by the variables. `bonsaiai config set|get|remove KEY` for a single value
  (`cache`, `memory`, ...), `bonsaiai config add|get|remove KEY` for a list, an item at a time:
  `get` numbers the items and `remove N` takes the number (or the item). `model-source` is the
  sources in the order they are looked in, kept as `BONSAIAI_MODEL_SOURCE`, `_1`, `_2`, ... and
  numbered again when one is removed (`add --at 1` puts one first). `model-allowlist` and
  `model-denylist` are the `+` and the `-` items of `BONSAIAI_MODEL_ALLOWLIST`, written without the
  sign (`bonsaiai config add model-allowlist nsfw`, `bonsaiai config add model-denylist
  license:non-commercial`). `BonsaiAI config` lists what is in effect and where it comes from,
  `bonsaiai config keys` the keys. They are kept in `~/.config/bonsaiai/.env` (`--file` another), its
  comments and other lines kept, which every process reads; a change is applied by bonsaiaid at once
  (`reload`), and the command tells what wins over the file (the shell, a file read before).
  Credentials in the OS's store (`--secret`, below) are not built yet.

Decided (2026-11-22), not built yet:

- **Credentials in the OS's store.** The NAS's password and the tokens leave `.env`.
  `bonsaiai config set --secret NAME` puts one in the Keychain on the Mac (a generic password of
  service `bonsaiai`, account `NAME`, through `/usr/bin/security`: the item's access list then names
  Apple's signed tool, not bonsaiaid's ad-hoc signature, which changes with every `go install` and
  would ask again after each) and in the Secret Service on Linux (`secret-tool` or D-Bus,
  attributes `service=bonsaiai name=NAME`). A variable the environment sets still wins, for CI.
  A Linux machine with no keyring unlocked (headless, the systemd user unit before a login)
  falls back to `~/.config/bonsaiai/secrets.env` at mode 0600, which bonsaiaid refuses to read when
  others can.
- **Moving the cache is clearing it.** A new `BONSAIAI_CACHE` starts empty and fills from the sources
  (the NAS's prebuilt exports, Hugging Face); the old root is removed, not migrated
  (`bonsaiai cache clean --root OLD`, or by hand once bonsaiaid no longer uses it).
- **A family is picked as HTTP picks a representation by Accept.** A client sends what it
  accepts with preferences instead of a single name: `accept: ["plamo3translate;q=1",
  "lfm3;q=0.5", "+license:open"]`, the policy items as filters and the names, families and
  features with q. bonsaiaid picks among the family's models for the machine's memory the best that
  its policy and the client's accept, and answers which one and why, as `Content-Type` and
  `Vary`; when none is left it answers as `406`, with each candidate and what refused it.
  `BONSAIAI_MODEL_ALLOWLIST` becomes the filter part of it.
- **The developers' variables are sorted out** ([Variables](variables.md), #294): the switches are
  `BONSAIAI_DEV`'s keys, which bonsaiaid does not take from a client (`Settings` leaves them out), and
  the tests' run in their own process with the Neural Engine's lock.

Later:

- **A client's own definitions.** An experiment's model, or a distilled model of another
  architecture compatible with one bonsaiaid runs, is defined in the client's `models.yaml`. The
  client sends the file with its requests; bonsaiaid reads it over its own for that client only,
  and keys what it builds and caches by the definition, so two clients' models of the same name
  do not meet. The architecture has to be one bonsaiaid's build knows; a new one runs with
  `BONSAIAI_DAEMON=off` until bonsaiaid is built with it.
- **The definitions of the client's build.** A client newer than bonsaiaid may know models that
  bonsaiaid's built-in `models.yaml` does not; names are resolved by bonsaiaid, so the commands' `list`
  has to come from bonsaiaid too (step 2), and an older bonsaiaid is replaced at its next idle exit.
- **Several users on one Mac** each have their own bonsaiaid and cache; the Neural Engine's lock is
  the machine's, so the second user's engine waits for the first one's to exit.

## Boundary: models, not graphs

The RPC is a model's call at the grain of the `ai` package's uses: `Transcribe(pcm)`,
`Generate(prompt)` with a stream of tokens back, generating an image, and so on.

- Not one RPC per graph call. chain and runner write caches and state straight into the program's
  arrays (Core AI's `cai_input_array`, IRON's banks) and bind the same arrays to several programs,
  so KV caches, rings and windows must live in the daemon. A call costs at least 160 µs (M2) or
  0.06 ms (XDNA), and a token takes several.
- The `ai` package already splits declaring, `Plan`, `Open` and `Get`, so `ai.Runtime` gets a
  remote side behind the same API. An app's code does not change.
- Data is copied over the socket at first: an image at 1024² is a few MB, audio less. Shared
  memory passed with `SCM_RIGHTS` comes when a large tensor needs it.

## Processes

| | Mac | Linux |
|---|---|---|
| Service | Per-user LaunchAgent (`~/Library/LaunchAgents/<label>.plist`) | systemd user units (`~/.config/systemd/user/bonsaiaid.socket` and `.service`) |
| Started on the socket | The plist's `Sockets`; Go takes the descriptor with `launch_activate_socket` through purego | `bonsaiaid.socket`; Go reads `LISTEN_FDS` |
| Socket | Under the user's cache (`sun_path` is at most 104 bytes) | `$XDG_RUNTIME_DIR/bonsaiaid.sock` |
| Peer check | `LOCAL_PEERCRED` | `SO_PEERCRED` |

- **Per user, not root**: the cache, the license answers and `models.yaml` are all per user. Neither
  NPU needs root to run.
- **Idle exit**: it starts at the first connection and exits after it has been idle for a while,
  so it holds no NPU memory (ANE wired, XDNA pinned) and no resident memory when nothing uses it.
  This generalizes `bonsaiai-chat -idle` (release after 5 min) to every model.
- **A supervisor and one engine.** Core AI takes the whole process down when its own conversion
  fails (LLVM), and a stuck NPU command must not take the socket with it. The supervisor holds the
  socket, the queue and the model management and never touches the NPU. The engine is the same
  executable run again (`bonsaiaid engine`), so on the Mac it has the same name and hits the same
  Core AI cache. There is only ever one engine; the supervisor starts a new one when it dies and
  fails the requests that were running. The NPU memory goes with the process.
- **The engine holds the NPU lock only while it has programs on the NPU**: `neural-engine.lock` on
  the Mac as now, and the same lock on Linux (taken by the chat, embedding and decision models' IRON exports so far). It releases the lock when it
  unloads after going idle, so tools that open the NPU in their own process (`bonsaiai-dev probe`,
  `aicheck`, the IRON tools) still run and wait their turn.

## Scheduling across apps

One process makes some limits shared by every app:

- **Programs**: 112 a process on the Mac (M2): the 113th load fails and Core AI silently runs it
  on the GPU. Hardware contexts on XDNA (6 on NPU1). The engine counts them (`aneLive` on the Mac)
  as a budget and unloads the least recently used models before it is reached.
- **Memory**: `App.InTurns` grows into one plan for the machine: the budget (models.yaml's
  `memory`), one copy of a model shared by every client, and the order of unloading.
- **Priority, at each program call**: the engine passes the NPU from one program call to the next
  with a priority gate around the call (`cai_run`, an IRON command), not around a request. An
  interactive request (chat, speech) waits for the call that is running, not for the image:
  Anima's DiT on the Mac is 7 calls of 4 blocks a step (about 0.8 s each on M1, step 5.6 s) and the
  VAE 10 stages, so speech gets in between two of those. Anima holds only 0.57–0.84 GiB on the ANE
  (`runner.Ring`), so the speech models stay loaded beside it and pay no load. What it costs: a
  large DiT group after another program pays the switch (+50–70 ms, `aicheck cycle`; an XDNA
  context switch 0.46 ms), and the image takes as much longer as the calls run in between. The
  CPU's parts (samplers, tokenizers) run beside the gate. The gate is also what makes the
  priority hold: without it the calls queue in the order they came.

## Clients and versions

- `BONSAIAI_DAEMON=on|off|auto`, `on` unless it is set (decided 2026-11-23): every program, the `ai`
  package's apps and BonsaiAI's commands, goes through bonsaiaid and fails when it does not answer;
  `auto` takes it when it answers with a matching protocol, else runs in its own process; `off`
  runs in its own process, as a test does (with the engine imported). A worktree's code is tried
  through a bonsaiaid of the worktree on its own socket: `bonsaiai-dev daemon -- go run
  ./cmd/bonsaiai-chat chat ...` builds `./cmd/bonsaiaid`, serves on a socket in the user's cache, runs
  the command with `BONSAIAI_DAEMON_SOCKET` and stops it after (`BONSAIAI_DEV` and the other variables of
  the shell go to that bonsaiaid too).
- `BONSAIAI_DAEMON_SOCKET` points to another socket, to try a bonsaiaid built from a worktree beside the
  installed one.
- The first message (`hello`) gives the protocol version, the build, the hash of the model
  definitions and recipes built in (`definitions`: models.yaml and model-recipes.yaml, which decide
  the exports and how the models run; once runs stop reading recipes ([self-contained-exports.md](self-contained-exports.md)), the recipes matter only to what a bonsaiai builds) and the settings each role takes (`roles`, the names of
  `ai.LoadSettings`; `airole.Role.LoadSettings`). Added 2026-11-27, after an installed bonsaiaid of
  11-24 ran newer clients' models by its own definitions and dropped a setting it did not know
  (`reserve_moe_memory`) without a word.
  - Another protocol: the client refuses, as before.
  - No `definitions` (a bonsaiaid from before), or others than the client's: the client says so in one
    line (`go install ./cmd/bonsaiaid && bonsaiai service restart`), and so does `bonsaiai service status`,
    and runs through it. An app built against another version of the module meets the same line;
    it is a note, not an error, as its bonsaiaid is the machine's.
  - A setting a role of bonsaiaid's does not take: the client stops before opening (with the names
    the role takes, and the version when it differs). The engine refuses one too (`Open`,
    `CheckSettings`), and so does a process of its own (`BONSAIAI_DAEMON=off`): a misspelled name is
    an error everywhere.
- The supervisor watches its executable: once it is replaced (`go install`, an installer, a
  package's upgrade: another file at its path, by its inode and modification time) or removed (the
  package removed) and no engine runs, it exits, and the service manager, or a client, starts the
  new one at the next connection. A bonsaiaid whose file
  was never replaced keeps running: the line above is what tells.
- The socket is mode 0600 and the daemon checks the peer's uid.

## Plan: clients without the engine (not built yet)

Written 2026-11-27. Every program that uses BonsaiAI links the whole engine: `bonsaiai-chat` depends on
88 of BonsaiAI's packages, bonsaiaid on 123, and an app of the `ai` package on as many. With
`BONSAIAI_DAEMON=off` a client runs the models itself. That was the way before bonsaiaid and stays the
way of the tests, but it has costs beyond turning the sharing off:

- Two paths. The same machine may run a model differently through bonsaiaid and in a process of its
  own; an investigation done with `off` (Anima's VAE on the M2, 2026-11-27) says nothing of the
  bonsaiaid path.
- Versions that do not show. The engine's code and definitions decide the exports and how the
  models run; a client carries its own besides bonsaiaid's (`definitions` above now tells them apart).
- Settings in two places: a client of its own reads its shell; bonsaiaid reads the .env files.
- aned's compile cache is keyed by the signing identity, `a.out` for every Go build: the more
  binaries that run the Neural Engine, the more often one reuses another's program (a bad prebuilt
  VAE came back in a fresh build, 2026-11-27).
- Every app is as large as the engine, with the shims embedded (Core AI's dylib).

Decided 2026-11-27: a client holds no model definitions of its own, it asks bonsaiaid for the table,
the policy's verdicts and the memory a model runs as; and an app runs the models in its own
process only when it imports the engine (`import _ "github.com/shibukawa/bonsaiai/ai/engine"`, as
bonsaiaid, bonsaiai-dev and the tests do), which is what `BONSAIAI_DAEMON=off` then means.

Stages, each a pull request; `internal/boundary`'s test lists the packages that must not reach the
engine, and each stage adds its own:

1. Done: `internal/daemon` is the client and the supervisor; the engine is
   `internal/daemon/engine`, which cmd/bonsaiaid joins to them. The load's stream (`LoadStream`) and
   the answers' helpers are the protocol's, in `internal/daemon`.
2. Done: the definitions' data (`Model`, `Kind`, the licenses, the memory by vendor and chip, the
   variants) is `internal/catalog`, which reads nothing of BonsaiAI's; `internal/chat` names its types
   (aliases). `internal/airole` reads `internal/catalog` instead of `internal/chat`, and finding the
   machine's NPU (`airole.Here`) is a hook the engine sets (`internal/chat`); a client has none.
3. Done: the definitions are bonsaiaid's. What a client through bonsaiaid asks of them is two things,
   so they are two methods of the engine's `ai.Host`, not the files (whose reading is tangled with
   the fetching): `Catalog` (`Store.Catalog`: the models, the uses and their picks, the aliases,
   the machine's memory and NPU vendor) and `Find` (`Catalog.Find`, with the role's check; a name
   of none comes back as the `*NoModelError`). A bonsaiaid without them says to install the new one.
   The `ai` package still imports `internal/chat` for its own process's path, until stage 4.
4a. Done: the `ai` package and `modelstore` read no engine. What they did of `internal/chat` (the
   table, the policy, the licenses, the memory, fetching) is `internal/aieng.Engine`, which
   `ai/engine` sets (`import _ "github.com/shibukawa/bonsaiai/ai/engine"`); without it their own
   process's paths say so (`aieng.ErrNone`). Until the role packages are taken apart, each of them,
   `cmd/bonsaiai` and `internal/aihost` import `ai/engine`, so no program changes.
4b. Done for `ai/text` (chat, translate, embed, decide): each type calls an implementation, bonsaiaid's
   (`Remote`) or the engine's in this process; the engine's is `ai/text/engine`, which sets the
   roles' `Prepare` and `Load` (through `ai/text/internal/bridge`) and makes its models the client's
   types. What both share without the engine (the errors, `AutoTarget`, `Cosine`) is
   `internal/chatwire`. `ai/engine` gathers `internal/aiengine` (ai's and modelstore's
   `aieng.Engine`) and the roles' engines; the tests of `ai` and `modelstore` import
   `internal/aiengine` alone. `cmd/bonsaiai-chat` imports `ai/engine` until stage 5.
4c. Done for the others the same way: `ai/vision`, `ai/speech`, `ai/sound` and `ai/imagegen`, each
   with `engine` and `internal/bridge`. What their clients need without the engine is in
   `internal/visionwire` (the COCO classes, the keypoints, the labels, ...), `internal/speechwire`
   (the WAV reading and writing, the rate) and `internal/soundwire` (the rates and defaults, MIDI,
   WAV). These are copies, not moves, of code in the models' `code:` lists (model-recipes.yaml),
   which a move would change; each engine's test checks that the copy gives what the original
   does. When that code changes anyway, it should point at the wire package. `imagegen.Export`
   needs the engine to tell an export's family. Every command and sample imports `ai/engine`
   once (until stage 5 for the commands, stage 7 for the samples).
4. The role packages: `Prepare` and `Load` (and the engine types they return) move into
   `ai/engine/...`, registered with `airole.Register`; the client types call an implementation,
   bonsaiaid's (`Remote`) or the engine's when it is imported.
5. Done: `bonsaiai`, `bonsaiai-chat`, `bonsaiai-image` and `bonsaiai-audio` import no engine (`internal/boundary`
   checks them). What they asked of the engine besides the models goes to bonsaiaid through
   interfaces of their own bound on the session, as `internal/cachecmd`'s: `internal/chatcmd` (the
   list, a use's pick, keeping `--memory`, the device check, the profile), `internal/imagewire`
   (the list, an export's family, a pinned export, `bonsaiai-image convert`, which runs in bonsaiaid's
   engine with its log streamed back), `npustatus.Host` (`status --wake`'s devices) and
   `cachecmd.ListHost` (`bonsaiai-audio models`); `internal/aihost` implements them, the engine side in
   `internal/aieng`'s other interfaces (`aieng.Chat`, `aieng.M`). `ai/cli`, `ai/server/openai`,
   `internal/npustatus` and `internal/cachecmd` are light too. `bonsaiai-dev` keeps the engine.
6. Done: `BONSAIAI_DAEMON=off` without the engine imported is `aieng.ErrNone`, which says to go through
   bonsaiaid, a checkout's own with `bonsaiai-dev daemon -- COMMAND`.
7. Done (2026-12-10): the samples (interpreter, layers, parallax, voice-agent) import no engine either and go
   through bonsaiaid only. A Mac's binary went from 44 MB to 18 MB (parallax, with Ebitengine, from 53 MB to
   28 MB). What imports the engine: bonsaiaid, `bonsaiai-dev`, the tests, and an app that imports `ai/engine`
   itself.

The steps as first written:

1. The client side alone. Each role package (`ai/text`, `ai/imagegen`, ...) keeps its types, its
   `Remote` and its uses, and moves `Prepare` and `Load` (and what they import) into a package of
   the engine that registers them (`airole.Register`), imported by bonsaiaid (`internal/aihost`),
   bonsaiai-dev and the tests. `internal/daemon`'s client (`Client`, `Use`, `Hello`) moves apart from
   the supervisor and the engine, which import the backends today. A test checks that
   `cmd/bonsaiai-chat` and an app of `ai` import none of `internal/llm`, `internal/backend` and
   `internal/coreai`.
2. The commands go through bonsaiaid only. `BONSAIAI_DAEMON=off` stays where the engine is linked
   (bonsaiaid itself, `bonsaiai-dev`, `go test`); elsewhere it is an error that says how to run a
   bonsaiaid of the worktree.
3. Development: a worktree's code runs through a bonsaiaid of the worktree on its own socket
   (`BONSAIAI_DAEMON_SOCKET`), which a command of `bonsaiai-dev` builds and starts, so that the path
   tried is the path shipped.

To find out first:

- bonsaiaid runs on the Mac (launchd), Linux (systemd) and Windows (started by a client, or the
  Run key at login; `install_windows.go`).
- Whether every path of the commands works through the engine as with `off`: the CPU checks
  (`--cpu`, BonsaiAI's CPU interpreter) and the first preparing (`CompileOnLoad`) in particular.
- `bonsaiai-dev` (convert, prebuild, models package) stays a process of its own: it makes the
  programs, it does not serve them.

## Installing and distributing

### Now: built with Go

- `go install ./cmd/bonsaiaid` (or `go build`) names the executable `bonsaiaid`, which on the Mac is the
  only key of Core AI's entries. `go run ./cmd/bonsaiaid` runs under the same name from a temporary
  folder and hits the same cache.
- Go's linker signs ad-hoc as `a.out` on the Mac, as every development build is, so aned's code
  stays shared. No `codesign` step.
- `bonsaiai service install` writes the service files pointing at its own path (`os.Executable`, usually
  `~/go/bin/bonsaiaid`) and starts them (`launchctl bootstrap gui/$UID`, `systemctl --user enable
  --now bonsaiaid.socket`). `BonsaiAI service uninstall` undoes it. After `go install` replaces the binary, the
  next start runs the new one.

### Later: binaries for people without Go

- The executable keeps the name `bonsaiaid` for good, so new versions keep the Core AI cache.
- On the Mac, an ad-hoc signature can carry a chosen identifier without a paid Apple Developer
  account (`codesign -f -s - -i <id>` gives `Identifier=<id>`, `Signature=adhoc`). Release builds
  use the reverse-domain identifier that a Developer ID signature would use later.
- Gatekeeper only checks files that carry the quarantine attribute:

| Way | Quarantine | Without notarization |
|---|---|---|
| `go install` | No | Runs |
| A Homebrew formula (from source or a bottle) | No | Runs |
| `bonsaiai service install` or the `ai` cli's `daemon install`, downloading with Go and checking the sha256 | No | Runs |
| A browser download from GitHub Releases | Yes | Blocked; System Settings' "Open Anyway" or `xattr -d com.apple.quarantine` |

- The paid account (99 USD a year) is needed to hand `.app` or `.pkg` downloads to people who do not
  use a terminal, or to register a login item from an app (SMAppService). It is not needed to share
  the caches.
- On Linux, the same `daemon install` and the release binaries; distribution packages wait.
- Apps do not bundle their own bonsaiaid. They look for the installed one and offer to install it
  (`daemon install|status|uninstall` in the `ai` cli, shown like `models prepare`), and run in their
  own process when there is none.

## To measure first

Each is small; the ones on the NPU wait for the lock in the background.

1. Mac: a child exec'd from the same executable (same name, other arguments) hits the Core AI
   cache. Measured (M3): yes; a new engine loads PLaMo 3 Translate 2B in 0.3 s from the entry an
   earlier engine made.
2. Mac: aned keys only on the identifier: two ad-hoc builds with the same chosen identifier share
   the ANE code, and how long the first start takes after the identifier changes (ad-hoc `a.out`
   → chosen identifier → Developer ID with a team).
3. Mac: two apps' models in one process (interpreter and parallax): `mem.NPUWired` and the
   112-program limit.
4. Mac: speech calls between Anima's DiT calls in one process: the speech call's wait and time, the
   image's added time, and whether Core AI takes two programs' `fn.run` in flight at once. Threads
   are not the question: `cai_run`'s thread only waits on a semaphore while a `Task.detached` runs
   the call on Swift's pool, so the goroutine's thread does not matter and needs no
   `runtime.LockOSThread`.
5. Linux: two models in one process side by side (chat and speech): pinned memory, hardware
   contexts, and commands of two models interleaved at the gate (the barrier `stepBarrier` /
   `chunkBarrier` still holds). Measured without a gate (Ryzen AI 9 365, step 3 above): a chat
   and Whisper, and two chat models, ran side by side in the engine, their calls interleaved and
   their results right; two chat models shared the NPU's time about evenly. Not yet: models
   whose contexts take more than the NPU has free beside another's.

## Steps

1. bonsaiaid with the supervisor, the engine, socket start, idle exit, `install` / `uninstall` on the
   Mac and Linux; chat models only, with `bonsaiai-chat` as a client (`BONSAIAI_DAEMON=on`)
2. The model management in bonsaiaid: list, status, plan, prepare with progress, licenses, gc; the
   commands' `list` / `status` and `bonsaiai cache` as clients; `bonsaiai config`; the policy in the pick
3. The remote side of `ai.Runtime`, with `BONSAIAI_DAEMON=on` the default; samples interpreter, layers
   and parallax through the daemon, with the Core AI cache in `coreai-cache/<OS>/bonsaiaid/` only.
   Built (above)
4. Images and audio; the machine-wide scheduler (program budget, unloading, priority); one copy of
   a model for every client is built (above)
5. Release builds (a fixed identifier on the Mac), `daemon install`, a Homebrew tap; notarization
   when the paid account exists
6. Windows, after it has been looked into on a real machine (the service, the socket, XRT)

## Not taken

- **One RPC per graph call**: the KV caches and the arrays bound to several programs live in the
  process that runs them, and every token would cross the socket several times.
- **A root service** (LaunchDaemon, a system unit): the caches, licenses and definitions are per
  user; the NPUs need no root.
- **Lock off, apps on the ANE together**: the weights load twice, and two processes have frozen an
  M1 ([Apple Neural Engine](apple-neural-engine.md)).
- **Only the firmware's QoS on XDNA**: it might order the commands, but each process still pins its
  own copy of a model, and several processes have hung the SMU.
- **The clients pass their environment for the sources**: apps would see different sources and
  fill the cache differently.
- **bonsaiaid bundled in each app (SMAppService)**: needs a signed app, and copies with different
  labels and versions would split the caches again.
- **A Homebrew cask**: casks get the quarantine attribute, and Homebrew is phasing out casks that fail
  Gatekeeper.
