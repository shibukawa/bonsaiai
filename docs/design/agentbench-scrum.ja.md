# agentbench: scrum トラック

[English](agentbench-scrum.md)

`bonsaiai-dev agentbench` の Exercism の問題は 1 問 1 ファイルで、エージェントは作業するコードを探す必要がない。scrum トラックはそれで測れないものを測る: 全部は読めない大きさのプロジェクトでの作業で、モデルは道を探すのにラウンドとコンテキストを使う (grep、read、ai/codegraph のツール explore)。問題はこのために書いた自前のもので、どのモデルも見たことがない。

題材はスクラムチームのバックログを管理する Web サービス (プロダクト、バックログ項目、スプリント、タスク、ユーザー)。Go の標準ライブラリだけ、データはメモリと JSON ファイル、同じプログラムが静的な HTML と JavaScript のページも配る。

## 3 つの層

| 層 | エージェントが始めるところ | 課題の文面 | 採点 |
|---|---|---|---|
| `greenfield` | 空のモジュール (go.mod、AGENTS.md) | 小さなサービスの仕様 | HTTP API の隠しテスト、通った割合も |
| `feature` | 土台のプロジェクト | バックログ項目 (ユーザーの望み) | 機能の隠しテストと、土台のテストが通り続けること |
| `bugfix` | バグを入れた土台 | バグ報告 (見たこと。場所は言わない) | バグの隠しテストと、土台のテストが通り続けること |

`bugfix` のバグは土台のテストでは捕まらない (バグ入りのコピーで通る)。報告は症状 (ページの数字、ステータスコード) だけを言い、ファイルや関数は言わない: 場所を探すのも仕事のうち。

## ファイルの置き場所

    cmd/bonsaiai-dev/agentbench/testdata/scrum/
      seed/                土台 (go.mod は go.mod.seed: 下を参照)
      tasks/ID/
        task.md            エージェントに渡す課題
        overlay/           始める前に土台 (greenfield は空のモジュール) に重ねるファイル: bugfix のバグ入りのファイル
        tests/             隠しテスト。採点するコピーに入れる
        tests.count        隠しテストとサブテストの数 (模範解答で go test -v が通す数)
        solution/          開始状態に重ねると解ける模範解答 (verify 用)

土台の go.mod は `go.mod.seed` として置き (greenfield は `overlay/go.mod.seed`)、コピーを作るときに名前を戻す: go.mod のあるディレクトリは別モジュールで go:embed が取り込まず、testdata/ の下なのでこのリポジトリ自身の go build ./... と go test ./... も触らない。

## 採点

エージェントはコピーで作業する: 土台と overlay (bugfix、feature)、または overlay だけ (greenfield) と、テストのコマンド `go test ./...` を書いた AGENTS.md。採点はエージェントのファイルの新しいコピーを作り、開始状態のテストファイル (`*_test.go`) を元に戻し (エージェントが足したものは消す: 自分のテストが落ちても不利にならず、書き換えたテストが有利にもならない)、隠しテストを足して `go test -v ./...` を走らせる。

- `Passed`: 全テストが通った。
- `TestsPassed` / `TestsTotal`: 隠しテストとサブテストの通った数 (隠しテストの名前の `--- PASS` 行) と tests.count。コンパイルできない解答は 0。greenfield は全か無かになりにくい。
- `TestsChanged`: エージェントが開始状態のテストファイルを変えたか消した。

`agentbench verify` はモデルなしで各問題を確かめる: 開始状態では隠しテストが落ち、(feature、bugfix は) 土台のテストが通る。模範解答を重ねると全部通る。

## 土台のプロジェクト

モジュール `example.com/scrum`、Go 1.24、依存なし。Go が 94 ファイル (コード 4,300 行、テスト 3,100 行)、HTML・CSS・JavaScript が 540 行: エージェントが持つ 32K トークンのコンテキストよりずっと大きく、全部は読めない。

    cmd/scrumd/main.go         フラグ -addr、-data FILE (JSON)。API とページを配る
    internal/model/            型、検証、ステータスの遷移
    internal/store/            Store (インターフェイス)、メモリのストア、JSON ファイル、ID
    internal/auth/             ユーザー、ロール、セッション (トークン)、ロールごとの権限
    internal/service/          バックログのルール: 順位、見積もり、計画、スプリント
    internal/report/           ベロシティ、バーンダウン、スプリントのまとめ
    internal/api/              HTTP ハンドラ (net/http のパターン)、JSON、エラー、ミドルウェア (認証、ログ、recover)
    internal/clock/            時刻 (テストが設定する)
    web/                       index.html、app.js、style.css (go:embed)、ページ
    *_test.go                  各パッケージの土台のテスト

### ドメイン

- **User**: ID、Name、Email、Role (`product_owner`、`scrum_master`、`developer`、`viewer`)。
- **Product**: ID、Name、Description、CreatedAt。
- **Item** (プロダクトバックログ項目): ID、ProductID、Title、Description、Kind (`story`、`bug`、`chore`)、Status (`new`、`ready`、`in_progress`、`done`、`removed`)、Points (0 は未見積もり、ほかは 1、2、3、5、8、13、21)、Rank (バックログでの順位、1 が先頭)、SprintID (0 はなし)、AssigneeID (0 はなし)、Labels、CreatedAt、UpdatedAt。
- **Sprint**: ID、ProductID、Name、Goal、Start と End (日付)、State (`planned`、`active`、`closed`)、Capacity (ポイント)。
- **Task**: ID、ItemID、Title、Done、Remaining (時間)。
- **Comment**: ID、ItemID、AuthorID、Body、CreatedAt。
- **Change**: ItemID、From、To (ステータス)、At: 項目のステータスの履歴。バーンダウンはここから描く。

### ルール

- ステータス: `new` → `ready` (ストーリーは見積もり済みが必要) → `in_progress` (アクティブなスプリントに入っている必要) → `done`。`done` → `in_progress` (再開)。どこからでも → `removed` (プロダクトオーナーだけ)。それ以外は 409。
- 順位はプロダクトごとに 1..n で抜けがない。移動すると間の項目がずれる。新しい項目は末尾、removed の項目は順位から外れる。
- 計画: `ready` (または `in_progress`) の項目を、そのプロダクトの planned か active のスプリントに、ポイントが容量に収まる限り入れられる (超えたら 409)。
- アクティブなスプリントはプロダクトごとに 1 つ。開始で active、終了で closed になり、done でない項目はバックログの先頭に元の順序で戻る (SprintID 0、ステータス `ready`)。
- ベロシティ: 直近 N 個の closed スプリントで done になったポイントの平均 (既定 N = 3)。
- バーンダウン: スプリントの各日の終わりに、done でない項目のポイントの合計。
- ロール: viewer は読むだけ。developer はさらに項目のステータス、タスク、コメント。scrum master はさらにスプリント。プロダクトオーナーは全部 (プロダクト、項目、順位、削除)。

### API

`/api` の下で JSON をやり取りする。トークンは `POST /api/login {"email": ...}` で得て `Authorization: Bearer TOKEN` に入れる。エラーは `{"error": {"code": "...", "message": "..."}}` で、400 (壊れた JSON)、401、403、404、409 (ルール)、422 (フィールドの値)。ルートの一覧は英語版を参照。

ページ (`/`) はログインし、プロダクトのバックログを順位順に (ドラッグで並べ替え)、アクティブなスプリントのボード (ステータスごとの列) と、そのバーンダウンを素の SVG で表示する。

## greenfield の問題

同じドメインを小さくしたもの。どんな形の解答でもテストできるよう、仕様は隠しテストが使うものを名指しする:

- モジュールは `example.com/scrum`、ルートのパッケージ `scrum` に `func NewHandler() http.Handler` (データのない新しいサービス。テストは `net/http/httptest` で動かす)。
- 仕様のルート、JSON のフィールド、ステータスコード。

小さい順に: 項目だけ (作成、順位順の一覧、変更、移動、削除、検証)、次にスプリント (容量、ベロシティ)、次に API と並べて配るページ。

## 問題

problems.txt に Exercism の問題と並べて `scrum/ID TIER DIFFICULTY` で書く。難易度は作業の届く範囲: 1 は課題が名指しする関数 1 つ、3 はエージェントが探す必要のある場所、5 はパッケージをまたぐ変更 (model、store、service、API、ページ)、7 は多くの場所が依存するものの変更。

## 走らせ方

    bonsaiai-dev agentbench verify --only scrum
    bonsaiai-dev agentbench run -m MODEL --only scrum --config check
    bonsaiai-dev agentbench run -m MODEL --only scrum --config explore
    bonsaiai-dev agentbench report

fetch は要らない (ファイルは agentbench に go:embed で入っている)。check のほかに、このトラック向けの設定が 2 つある: `explore` (check に加え、ai/codegraph のツール explore をツールに入れる) と `map` (explore に加え、2,000 文字のコードの地図をシステムプロンプトに入れる、`--code-map`)。レポートの表「Finding the way」がこれらの違いを示す: 通った隠しテスト、1 回の実行のすべてのプロンプトのトークン (ラウンドごとに会話を読み直す)、ツールごとの呼び出し回数。

## 移植: scrum-js、scrum-py

土台と feature・bugfix の問題を JavaScript (`testdata/scrum-js`: Node の組み込みモジュール、`node --test`、約 5,600 行) と Python (`testdata/scrum-py`: 標準ライブラリ、unittest、約 6,000 行) に移したもの。HTTP API も task.md も同じ (bugfix-page-offset の症状は「最後の項目がまた出る」: どちらの言語も範囲外の切り出しが失敗しない)。テストのファイルは test/ と tests/ の下、通った隠しテストは node の "# pass N" と、unittest の "Ran N tests" から失敗とエラーを引いて数える。

## 分かったこと (AMD、2026-12)

- gpt-oss-20b は explore で、3 言語とも解けたバグの数は同じまま、プロンプトのトークンが 15〜30 % 減った。落とした 1 問は、`old` がファイルに 2 度ある編集 (explore は関数 1 つを見せる)。
- Gemma 4 E4B と FrogNano-4B は grep でもうコードを見つけている (最初の編集が正しいファイルに 75 % と 100 %)。explore は Gemma 4 E4B の少ないラウンドを使ってしまい (6/24、grep は 8/12)、FrogNano-4B にはヒントが少し効いた。モデルごとの code_search はこれに従う。
- feature の問題はどのモデルも 1 問より多くは解けていない。
- gpt-oss-20b が explore で落としたのは探す所でなく編集だった: いくつもの関数にある old (explore は 1 つを見せる)、1 行目の "} " を落とした old を 8 回、引数の読めない呼び出しを答えと取ったもの。edit の line (どれを変えるか)、見つからない old に似たファイルの行、その呼び出しの差し戻しで、explore のバグ修正は 3 言語で 36 回中 35 回 (2 周、それまでは 48 回中 40 回)、grep では 36 回中 34 回。
