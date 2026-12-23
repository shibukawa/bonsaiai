# bonsaiaid's web page and tray

[日本語](bonsaiaid-web.ja.md)

Status: step 1 (the page for managing the models) is built (2026-12-20); the tray and using the
models from the page are design. BonsaiAI had no screen: what bonsaiaid holds, which models are
here and their downloads were seen only through `bonsaiai service status`, `bonsaiai models` and
`bonsaiai cache`. bonsaiaid now serves a web page of its own, which `bonsaiai ui` opens:

```
bonsaiai ui            # opens it in the browser (bonsaiaid is started first when none answers)
bonsaiai ui --print    # its address with the token, for another browser
```

## Built

- **The page**: Overview (bonsaiaid's build, process, what started it, the engine, the NPU's
  memory, who holds the turn of the loads (`busy`), the models held and their clients, the
  settings and the `.env` files they come from), Models (every model of the definitions: kind,
  the uses that pick it here, what it downloads, what the cache holds of it, its memory, its
  license, whether it is here or loaded; search, by kind, downloaded only; Prepare, Download and
  Remove), Jobs (the preparing and downloading going on, a bar for each of a job's uses, its
  stage, bytes, speed and time, its log, Cancel), Cache (the root, the shared layers, the disk's
  free space, the limits, the bytes by kind) and Log (the supervisor's and the engine's, as it is
  written). It follows the browser's language (Japanese, else English) and its light or dark
  scheme. Plain HTML, CSS and JavaScript embedded in the executable (`internal/webui/assets`): no
  build step, no package of JavaScript.
- **Where it runs**: the supervisor serves it on a TCP port of the loopback beside its socket
  (`daemon.Supervisor.Web`, `internal/daemon/web.go`); `cmd/bonsaiaid` gives it `internal/webui`'s
  handler, as it gives the engine `internal/aihost`'s, so `internal/daemon` still imports no package
  of models. The handler is a client of the supervisor's own socket, as `bonsaiai`'s commands are:
  the list is `ai.Store.Catalog` and `cachecmd.RemoteState`, a plan `ai.ModelsApp` and `App.Plan`,
  a job `Plan.Run` (Quiet, its `Progress` kept for the page), a removal `bonsaiai cache clear -y`
  (`cachecmd.RunWith`). So the models are prepared and removed in the engine, taking their turns
  with every other client's (`busy` names the page's as `bonsaiaid (pid N)`), what the engine holds
  loaded is kept, and the supervisor never touches the NPU.
- **The address**: `BONSAIAI_DAEMON_WEB` (`bonsaiaid serve --web ADDR`), `127.0.0.1:8424` unless set,
  `off` for none. A loopback address only: another is refused (logged, and the socket is served as
  before). A port another program holds falls back to one the system chooses; the hello tells
  where it is (`Hello.Web`), and `bonsaiai service status` prints it.
- **The token**: `~/.config/bonsaiai/web-token` (64 hex digits, mode 0600), made the first time
  and kept, so that a page left open, its bookmark and the tray survive bonsaiaid's restarts and
  idle exits. `bonsaiai ui` opens `/?token=...`; the page puts it in a cookie (`HttpOnly`,
  `SameSite=Strict`) and drops it from its address. A program sends it as
  `Authorization: Bearer`. Anything else gets 401 (the page that says to use `bonsaiai ui`).
- **Against other sites' pages**: a request whose `Host` is not of the loopback (a DNS name of
  another site pointed at 127.0.0.1) is refused, token or not; what changes something (POST) is
  refused when its `Origin` is not the page's or `Sec-Fetch-Site` names another site; there is no
  CORS. `X-Frame-Options: DENY`, `no-store`.
- **Idle**: the page's event stream keeps the supervisor from exiting idle (`WebHost.Watch`) but
  is not a request going on, so a change of the `.env` files still starts the engine again.
  It does not keep the engine: the engine's `status` is no longer a request of its models
  (`engine.Handler`), so the status the page asks every 2 s lets the engine exit after
  `BONSAIAI_DAEMON_IDLE` and give the NPU's memory back. A job's session keeps both while it runs.
  A job goes on when the page is closed; the next page shows it (the last 20 ended are kept, in
  the supervisor's memory).
- **The log**: the supervisor keeps the last 512 KiB of what it and the engine write
  (`logRing`), for the page; the whole log is where it was (`daemon.LogWhere`: the file on the
  Mac and Windows, the journal on Linux). With the page on, the engine's standard error is a pipe
  through that copy, and `WaitDelay` (2 s) keeps a process the engine left holding it from
  keeping the supervisor's `Wait`.

### API

Under the page, with the token (the page's own requests use the cookie):

| | |
|---|---|
| `GET /api/hello`, `/api/status` | The supervisor's hello, and bonsaiaid's status (`daemon.Status`; it starts no engine) |
| `GET /api/models` | The models of the definitions with what the cache holds of each (`webui.Models`); starts the engine |
| `GET /api/cache?scan=1` | The cache: root, layers, free space, limits, bytes by kind |
| `POST /api/plan {"models":[...]}` | What making them ready takes: items, `need`, licenses, the target, memory |
| `POST /api/jobs {"action":"prepare"\|"download","models":[...],"accept_licenses":bool}` | Starts a job (202); `GET /api/jobs` lists them, `POST /api/jobs/{id}/cancel` |
| `POST /api/remove {"models":[...]}` | `bonsaiai cache clear -y` of them; its output |
| `GET /api/log?since=N` | The log after offset N, and the next offset |
| `GET /api/events?log=N` | Server-sent events: `status` every 2 s, `jobs` when they change, `log` as it is written |

A license that asks to be accepted (`License.Accept` and not yet `Accepted`) is shown with a box to
tick before Start; the job then runs with `AcceptLicenses`, as `--accept-license` does.

### Measured

Apple M1 (16 GB), macOS 27.2.1: a bonsaiaid of the worktree on its own socket and port, an empty
`BONSAIAI_CACHE`, the NAS's source read only. The models list (44 models) came back in 0.43 s with
the cache scanned. A prepare of cohere-transcribe-2.0-nano from the page: the 0.45 GB export
downloaded at 38 MB/s, unpacked and loaded (compiled) in 23 s in all, its bar and log on the page
as it went; the plan after said ready and compiled. Remove took its two units (493.9 MB) away.
With the page's stream open, the engine's idle went on counting (7 s, 9 s, 11 s).

## Next: the tray

As bacon's tray app (`github.com/shibukawa/bacon`, `gui/`): a module of its own (`gui/`, its own
`go.mod` with `replace` to this one) on [Wails](https://wails.io) v3, built with its `purego` tag
(no cgo), so that no command takes Wails' dependencies.

- It starts bonsaiaid when none answers (`bonsaiai service start`, or the hello's launch), keeps the
  page's event stream open while it runs (the supervisor does not exit idle under it; the engine
  still does), and shows the page in a window of its own (`bonsaiai ui --print`'s address).
- The menu: the state (bonsaiaid's build, the models loaded, a job's progress), Open bonsaiai,
  Open at Login (Wails' Autostart; on Windows an entry `bonsaiai-desktop`, apart from
  `bonsaiai service`'s), Quit (the app only: bonsaiaid is a service of its own, and the commands
  still use it). Closing the window leaves it in the tray.
- The Mac: `/Applications/bonsaiai.app`, `LSUIElement` (no Dock icon), the icon drawn in code
  (template image for the menu bar). Windows: the Start menu; Linux: a package of its own (GTK 4
  and WebKitGTK 6.0, which a server does not want).
- Notifications when a job ends (Wails' notifications), so that a prepare of an hour does not need
  the page left open.

## Next: using the models from the page

- Chat: the OpenAI API's handlers (`ai/server/openai`, which `bonsaiai-server` serves) mounted on
  the page's port under `/v1/` with the same token, and a chat screen that streams
  `/v1/chat/completions` (the model, its context, thinking on or off, images for the models that
  read them). The models load through bonsaiaid as `bonsaiai-server`'s do, one copy for every client.
- Images: `/v1/images/generations` and `/edits`, a screen with the prompt, the size, the steps,
  and the pictures as they are drawn (`imagegen.Options.Drawn`) over the event stream.
- Speech and transcription later, with the browser's microphone (`getUserMedia`, which a page of
  `http://127.0.0.1` is allowed).
- Also for the page: `bonsaiai config` (the settings, written to `~/.config/bonsaiai/.env`), `models
  outdated` / `update`, `cache prune`, and restarting bonsaiaid.

## Not taken

- **A process of its own for the page** (`bonsaiai ui` serving it, as `bonsaiai-server` does): one more
  process to start and keep; the supervisor is already there whenever a client is, and its
  socket is what the page is a client of.
- **A token for each start** (bacon's monitor): bonsaiaid exits when idle and starts again at the
  next connection, which would break an open page and the tray at each start.
- **A port of the system's choosing each time**: a bookmark would not last; the fixed default falls
  back only when it is taken.
- **A framework and a build step for the page** (React, Vite): the page is small, and a build step
  would be one more thing for `go install` to need.
