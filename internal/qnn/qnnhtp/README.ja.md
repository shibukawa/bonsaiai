# qnnhtp: Bao で取り込んだ QnnHtp.dll

[English](README.md)

QAIRT の `QnnHtp.dll` (Qualcomm の QNN の HTP の窓口) を [Bao](https://github.com/moriyoshi/bao) で
Go のパッケージにしたもの。DLL のイメージはバイナリに入り、メモリから読まれる。Snapdragon X2 は
NPU ドライバが入れる Hexagon NPU Runtime Driver (HNRD) の上で動き、プログラムの横の DLL も
`BONSAIAI_QNN_LIB` も要らない (docs/design/architecture.ja.md の Qualcomm)。

windows/arm64 の `internal/qnn` のビルドは全部これをリンクする (`linked_windows_arm64.go`)。コマンドでは、
NPU を開く唯一の bonsaiaid と bonsaiai-dev。`qnn.Load("")` は `BONSAIAI_QNN_LIB` がなければこれを使い、
あればその DLL を読む。

- イメージはプログラムの起動時に読まれる (Bao のパッケージの init。X2 Plus で約 45 ms)。Snapdragon で
  なくても、Windows on Arm なら読まれる。
- QNN のバックエンドがデバイスを出すのは、ドライバストアのドライバに Hexagon NPU Runtime Driver
  (`HTP\HtpUsrDrv.dll`) があるときだけ。ほかの機械ではデバイスもエラーも出ない。
- ビルドタグ `noqnnbao` で外せる:

  ```sh
  go build -tags noqnnbao ./cmd/bonsaiaid
  ```

## 作り方

```sh
internal/qnn/qnnhtp/gen.sh QAIRT_ROOT
```

- `QAIRT_ROOT` は QAIRT 2.52.0.261104 の、`LICENSE.pdf` と `lib/` のあるフォルダ。
  `https://softwarecenter.qualcomm.com/api/download/software/sdks/Qualcomm_AI_Runtime_Community/All/2.52.0.261104/v2.52.0.261104.zip`
  (ログイン不要) の `qairt/2.52.0.261104`。
- `gen.sh` は DLL の SHA-256 (`8fbcb768…a5a46d`) を確かめ、Bao v0.0.9 を入れ、DLL を一時フォルダに
  写してそこで次を走らせる。`bao-build.json` に手元のパスではなく `QnnHtp.dll` が残るように。

  ```sh
  bao build -target windows/arm64 -symbol QnnInterface_getProviders -package qnnhtp -o out QnnHtp.dll
  ```

  そのあと Bao の出力と、Qualcomm のライセンスと notice をここに写す。
- 何度走らせても同じファイルができる。
- 別の QAIRT にするときは、`gen.sh` の `DLL_SHA256` と、ここと `doc.go` の版を変える。そのあと
  NPU の上で `internal/qnn` のテストを `BONSAIAI_TEST_NPU` で、`BONSAIAI_QNN_LIB` なしで走らせる (構造体がヘッダーに合うかは
  `TestLayout`)。

## ファイル

| ファイル | 中身 |
|---|---|
| `doc.go`、`gen.sh`、`README.md`、`README.ja.md` | 手で書いたもの |
| `symbols_windows_arm64.go`、`.s` | Bao: 読み込みと `SymbolAddr0` (`QnnInterface_getProviders`) |
| `dll_windows_arm64.bin` | Bao: DLL のイメージ。メモリから読むために書き換えたもの (TLS、import) |
| `native_*_windows_arm64.syso` | Bao: ネイティブの補助 |
| `bao-build.json`、`bao-manifest.json`、`bao-debug.json` | Bao: 何から何を作ったか、SHA-256 |
| `LICENSE-BAO-WINDOWS.txt`、`NOTICE-BAO-WINDOWS.txt` | Bao の補助のライセンス (Apache-2.0) |
| `LICENSE-QUALCOMM.pdf`、`.txt` | Qualcomm AI Stack License: QAIRT の `LICENSE.pdf` と、そのテキスト |
| `NOTICE-QNN.txt`、`NOTICE-QNN-WINDOWS.txt` | QAIRT の `QNN_NOTICE.txt` と `NOTICE_WINDOWS.txt` (第三者の notice) |

## ライセンス

`QnnHtp.dll`、したがって `dll_windows_arm64.bin` は Qualcomm のもので、AI Stack License
(`LICENSE-QUALCOMM.pdf`) に従う。

- オブジェクトコードはアプリケーションに組み込んだ形でだけ配れ、単体では配れない。
- リバースエンジニアリングはしない。
- notice は残す。

このパッケージは internal で、BonsaiAI のプログラムだけが組み込む。NPU を開くのは bonsaiaid だけで、
あとはその横のツール。ライセンスと notice を添え、リポジトリのライセンスには入らない。Bao の補助は
Apache-2.0 (`LICENSE-BAO-WINDOWS.txt`)。
