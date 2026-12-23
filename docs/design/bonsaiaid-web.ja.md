# bonsaiaid の Web 画面とトレイ

[English](bonsaiaid-web.md)

状態: 手順 1 (モデルを管理する画面) は実装済み (2026-12-20)。トレイと、画面からモデルを使うところは設計。BonsaiAI には画面がなく、bonsaiaid が何を持っているか、どのモデルがあるか、ダウンロードの進み具合は `bonsaiai service status`、`bonsaiai models`、`bonsaiai cache` でしか見られなかった。いまは bonsaiaid が自分の Web 画面を出し、`bonsaiai ui` がそれを開く。

```
bonsaiai ui            # ブラウザで開く (bonsaiaid が応答しなければ先に起動する)
bonsaiai ui --print    # トークン付きのアドレスを表示する (別のブラウザ用)
```

## 実装済み

- **画面**: 概要 (bonsaiaid のビルド、プロセス、起動元、エンジン、NPU のメモリー、ロードの順番を持っている人 (`busy`)、保持中のモデルとそのクライアント、設定とその元の `.env` ファイル)、モデル (定義にあるすべてのモデル: 種類、この機械でそれを選ぶ用途、ダウンロード量、キャッシュにある量、メモリー、ライセンス、あるか、読み込み中か。検索、種類で絞り込み、ダウンロード済みだけ。準備、ダウンロード、削除)、ジョブ (進行中の準備とダウンロード。用途ごとのバー、段階、バイト数、速さと時間、ログ、取り消し)、キャッシュ (ルート、共有レイヤー、ディスクの空き、上限、種類ごとのバイト数)、ログ (supervisor とエンジンのログを書かれるそばから)。ブラウザの言語 (日本語、それ以外は英語) とライト/ダークに合わせる。画面は素の HTML、CSS、JavaScript で、実行ファイルに埋め込む (`internal/webui/assets`)。ビルドの手順も JavaScript のパッケージもない。
- **どこで動くか**: supervisor がソケットの横で、ループバックの TCP ポートで出す (`daemon.Supervisor.Web`、`internal/daemon/web.go`)。エンジンに `internal/aihost` のハンドラーを渡すのと同じく、`cmd/bonsaiaid` が `internal/webui` のハンドラーを渡すので、`internal/daemon` はモデルのパッケージを import しないまま。ハンドラーは `bonsaiai` のコマンドと同じく supervisor 自身のソケットのクライアントになる。一覧は `ai.Store.Catalog` と `cachecmd.RemoteState`、plan は `ai.ModelsApp` と `App.Plan`、ジョブは `Plan.Run` (Quiet にして `Progress` を画面用に残す)、削除は `bonsaiai cache clear -y` (`cachecmd.RunWith`)。そのため、モデルの準備と削除はエンジンの中で、ほかのクライアントと順番に行われる (`busy` には画面のものが `bonsaiaid (pid N)` と出る)。エンジンが読み込んでいるモデルは消えず、supervisor は NPU に触らない。
- **アドレス**: `BONSAIAI_DAEMON_WEB` (`bonsaiaid serve --web ADDR`)。設定がなければ `127.0.0.1:8424`、`off` で出さない。ループバックのアドレスだけを受け付け、それ以外はログに書いて出さない (ソケットは今までどおり)。ほかのプログラムが使っているポートなら、システムが選ぶポートに切り替える。どこで出しているかは hello が伝え (`Hello.Web`)、`bonsaiai service status` にも出る。
- **トークン**: `~/.config/bonsaiai/web-token` (16 進 64 桁、モード 0600)。初回に作ってそのまま使い続けるので、開いたままの画面、ブックマーク、トレイは bonsaiaid の再起動や idle での終了の後も使える。`bonsaiai ui` は `/?token=...` を開き、画面はそれを Cookie (`HttpOnly`、`SameSite=Strict`) に入れてアドレスから消す。プログラムからは `Authorization: Bearer` で送る。それ以外は 401 で、`bonsaiai ui` で開くよう案内するページを返す。
- **ほかのサイトのページへの備え**: `Host` がループバックでない要求 (別サイトの DNS 名を 127.0.0.1 に向けたもの) は、トークンがあっても断る。変更する要求 (POST) は、`Origin` が画面自身でないとき、または `Sec-Fetch-Site` が別サイトを示すときに断る。CORS は出さない。`X-Frame-Options: DENY`、`no-store`。
- **idle**: 画面のイベントのストリームは、supervisor が idle で終わるのを止める (`WebHost.Watch`)。ただし進行中の要求には数えないので、`.env` ファイルが変われば、今までどおりエンジンを起動し直す。エンジンは止めない: エンジンの `status` をモデルの要求として数えるのをやめた (`engine.Handler`) ので、画面が 2 秒ごとに聞く状態のせいでエンジンが残ることはなく、`BONSAIAI_DAEMON_IDLE` の後に終わって NPU のメモリーを返す。ジョブのセッションは、実行中は両方を止める。ジョブは画面を閉じても続き、次に開いた画面に出る (終わったものは直近 20 件を supervisor のメモリーに残す)。
- **ログ**: supervisor は自分とエンジンが書いたものの最後の 512 KiB を画面用に残す (`logRing`)。ログ全体はこれまでの場所にある (`daemon.LogWhere`: Mac と Windows はファイル、Linux は journal)。画面があるとエンジンの標準エラーはこの写しを通るパイプになるので、エンジンが残したプロセスがパイプを持ち続けても supervisor の `Wait` が返るよう `WaitDelay` (2 秒) を付けた。

### API

画面の下で、トークンを付けて呼ぶ (画面自身の要求は Cookie を使う):

| | |
|---|---|
| `GET /api/hello`、`/api/status` | supervisor の hello と bonsaiaid の状態 (`daemon.Status`。エンジンは起動しない) |
| `GET /api/models` | 定義のモデルと、それぞれのキャッシュの量 (`webui.Models`)。エンジンを起動する |
| `GET /api/cache?scan=1` | キャッシュ: ルート、レイヤー、空き、上限、種類ごとのバイト数 |
| `POST /api/plan {"models":[...]}` | 準備に要るもの: items、`need`、ライセンス、ターゲット、メモリー |
| `POST /api/jobs {"action":"prepare"\|"download","models":[...],"accept_licenses":bool}` | ジョブを始める (202)。一覧は `GET /api/jobs`、取り消しは `POST /api/jobs/{id}/cancel` |
| `POST /api/remove {"models":[...]}` | それらに `bonsaiai cache clear -y` を実行し、出力を返す |
| `GET /api/log?since=N` | オフセット N 以降のログと次のオフセット |
| `GET /api/events?log=N` | Server-Sent Events: `status` を 2 秒ごと、`jobs` を変わったとき、`log` を書かれたとき |

同意が必要なライセンス (`License.Accept` で、まだ `Accepted` でないもの) は、開始の前にチェックボックスで同意を求める。ジョブは `--accept-license` と同じく `AcceptLicenses` 付きで動く。

### 計測

Apple M1 (16 GB)、macOS 27.2.1。このワークツリーの bonsaiaid を別のソケットとポートで動かし、`BONSAIAI_CACHE` は空、NAS のソースは読むだけにした。モデルの一覧 (44 モデル) はキャッシュの走査込みで 0.43 秒で返った。画面から cohere-transcribe-2.0-nano を準備すると、0.45 GB のエクスポートを 38 MB/s でダウンロードし、展開と読み込み (コンパイル) まで合わせて 23 秒で終わった。その間、バーとログが画面に出続けた。その後の plan は準備済み・コンパイル済みになった。削除は 2 つのユニット (493.9 MB) を消した。画面のストリームを開いたままでも、エンジンの idle は増え続けた (7 秒、9 秒、11 秒)。

## 次: トレイ

bacon のトレイのアプリ (`github.com/shibukawa/bacon` の `gui/`) と同じ作りにする。別モジュール (`gui/`。自前の `go.mod` で、`replace` でこのモジュールを参照する) にして [Wails](https://wails.io) v3 で作り、`purego` タグで cgo なしにビルドする。こうすれば、どのコマンドにも Wails の依存が入らない。

- bonsaiaid が応答しなければ起動する (`bonsaiai service start`、または hello の launch)。動いている間は画面のイベントのストリームを開いたままにする (supervisor は idle で終わらないが、エンジンは今までどおり終わる)。画面は自分のウィンドウで開く (`bonsaiai ui --print` のアドレス)。
- メニュー: 状態 (bonsaiaid のビルド、読み込み中のモデル、ジョブの進み具合)、bonsaiai を開く、ログイン時に開く (Wails の Autostart。Windows の項目名は `bonsaiai service` と重ならないよう `bonsaiai-desktop`)、終了 (アプリだけを終える。bonsaiaid は独立したサービスで、コマンドも使っているため)。ウィンドウを閉じてもトレイに残る。
- Mac: `/Applications/bonsaiai.app`、`LSUIElement` (Dock に出さない)。アイコンはコードで描く (メニューバー用はテンプレート画像)。Windows はスタートメニュー。Linux は別パッケージ (GTK 4 と WebKitGTK 6.0 が要り、サーバーには不要なため)。
- ジョブが終わったら通知する (Wails の通知)。1 時間かかる準備のあいだ、画面を開いておかなくて済むように。

## 次: 画面からモデルを使う

- チャット: OpenAI API のハンドラー (`ai/server/openai`。`bonsaiai-server` が出しているもの) を、画面のポートの `/v1/` に同じトークンで載せる。チャットの画面は `/v1/chat/completions` をストリームで呼ぶ (モデル、文脈、思考のオンとオフ、画像を読めるモデルには画像)。モデルは `bonsaiai-server` と同じく bonsaiaid 経由で読み込み、すべてのクライアントで 1 つのコピーを共有する。
- 画像: `/v1/images/generations` と `/edits`。プロンプト、サイズ、ステップ数を入れる画面で、描かれていく絵 (`imagegen.Options.Drawn`) をイベントのストリームで見せる。
- 音声合成と文字起こしは後で。ブラウザのマイク (`getUserMedia`。`http://127.0.0.1` のページなら使える) を使う。
- ほかに画面に載せるもの: `bonsaiai config` (設定。`~/.config/bonsaiai/.env` に書く)、`models outdated` / `update`、`cache prune`、bonsaiaid の再起動。

## 採らなかったもの

- **画面用の別プロセス** (`bonsaiai-server` のように `bonsaiai ui` が画面を出す): 起動して保つプロセスが 1 つ増える。supervisor はクライアントがいるときには必ずいて、画面がつなぐ先もそのソケットになる。
- **起動ごとのトークン** (bacon のモニター): bonsaiaid は idle で終わり、次の接続でまた起動するので、そのたびに開いた画面とトレイが使えなくなる。
- **毎回システムが選ぶポート**: ブックマークが続かない。決まった既定のポートが使われているときだけ切り替える。
- **画面のフレームワークとビルドの手順** (React、Vite): 画面は小さく、ビルドの手順は `go install` に要るものを 1 つ増やす。
