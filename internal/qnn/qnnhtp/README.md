# qnnhtp: QnnHtp.dll through Bao

[日本語](README.ja.md)

QAIRT's `QnnHtp.dll` (the HTP front end of Qualcomm's QNN) is translated by
[Bao](https://github.com/moriyoshi/bao) into this Go package. The DLL's image is linked into the
binary and loaded from memory. A Snapdragon X2 then runs on the Hexagon NPU Runtime Driver (HNRD)
that its NPU driver installs, with no DLL beside the program and no `BONSAIAI_QNN_LIB`
(docs/design/architecture.md, "Qualcomm").

Programs take it with the build tag `qnnbao` (windows/arm64):

```sh
go build -tags qnnbao ./cmd/bonsaiaid ./cmd/bonsaiai-chat
go test -tags qnnbao ./internal/qnn/...
```

When `BONSAIAI_QNN_LIB` is set, that DLL is loaded instead.

## Recipe

```sh
internal/qnn/qnnhtp/gen.sh QAIRT_ROOT
```

- `QAIRT_ROOT` is the folder of QAIRT 2.52.0.261104 that holds `LICENSE.pdf` and `lib/`:
  `qairt/2.52.0.261104` in
  `https://softwarecenter.qualcomm.com/api/download/software/sdks/Qualcomm_AI_Runtime_Community/All/2.52.0.261104/v2.52.0.261104.zip`
  (no login).
- `gen.sh` checks the DLL's SHA-256 (`8fbcb768…a5a46d`), installs Bao v0.0.9, copies the DLL into a
  temporary folder and runs there

  ```sh
  bao build -target windows/arm64 -symbol QnnInterface_getProviders -package qnnhtp -o out QnnHtp.dll
  ```

  so that `bao-build.json` records `QnnHtp.dll`, not a path of the machine. It then copies Bao's
  output, and Qualcomm's license and notices, here.
- Every run gives the same files.
- For another QAIRT, change `DLL_SHA256` in `gen.sh` and the version here and in `doc.go`. Then run
  `internal/qnn`'s tests with `-tags qnnbao` on the NPU (`TestLayout` holds the structures to the
  headers).

## Files

| File | What |
|---|---|
| `doc.go`, `gen.sh`, `README.md`, `README.ja.md` | written by hand |
| `symbols_windows_arm64.go`, `.s` | Bao: the loader and `SymbolAddr0` (`QnnInterface_getProviders`) |
| `dll_windows_arm64.bin` | Bao: the DLL's image, patched for loading from memory (TLS, imports) |
| `native_*_windows_arm64.syso` | Bao: its native helpers |
| `bao-build.json`, `bao-manifest.json`, `bao-debug.json` | Bao: what was built from what, with SHA-256s |
| `LICENSE-BAO-WINDOWS.txt`, `NOTICE-BAO-WINDOWS.txt` | the license of Bao's helpers (Apache-2.0) |
| `LICENSE-QUALCOMM.pdf`, `.txt` | the Qualcomm AI Stack License: QAIRT's `LICENSE.pdf`, and its text |
| `NOTICE-QNN.txt`, `NOTICE-QNN-WINDOWS.txt` | QAIRT's `QNN_NOTICE.txt` and `NOTICE_WINDOWS.txt` (third-party notices) |

## License

`QnnHtp.dll`, and so `dll_windows_arm64.bin`, is Qualcomm's, under the AI Stack License
(`LICENSE-QUALCOMM.pdf`):

- Its object code may be distributed only as incorporated in an application, never standalone.
- It must not be reverse engineered.
- Its notices must stay with it.

This package is internal, so only BonsaiAI's programs incorporate it: bonsaiaid, which alone opens
the NPU, and the tools beside it. It ships with the license and the notices, and it is not under
the repository's license. Bao's helpers are under Apache-2.0 (`LICENSE-BAO-WINDOWS.txt`).
