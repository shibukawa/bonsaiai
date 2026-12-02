# 貢献について

[English](CONTRIBUTING.md)

## プルリクエスト

このリポジトリは、コラボレーター以外からのプルリクエストを受けていません (GitHub の設定で、コラボレーターだけが作れます)。ここでの変更は、NPU ごと (Apple の Neural Engine、AMD、Intel、Qualcomm) にモデルを変換し直し、それぞれの機械で絵や数値を確かめ、レシピの版を上げて変換物を固定し直すことになる場合が多いからです ([docs/model-recipes.md](docs/model-recipes.md))。プルリクエストだけでは、それができません。

## Issue

不具合、要望、質問は [Issue](https://github.com/shibukawa/bonsaiai/issues) でお願いします。

- コマンドが失敗したときは、`go run ./cmd/bonsaiai issue` が Issue の下書きを作ります。コマンド、エラー、ログの最後、この機械の NPU (`bonsaiai status`) が入ります。ホームのフォルダ、ユーザー名と機械の名前、取得元のアドレスとトークンは伏せます。GitHub のページでボタンを押すまで、何も送りません
- それ以外のときは、機械 (CPU と NPU、メモリ、OS)、実行したコマンド、表示された内容を書いてください

## ライセンス

コードは [Apache-2.0](LICENSE) です。モデルの重みは、それぞれのライセンスに従います。
