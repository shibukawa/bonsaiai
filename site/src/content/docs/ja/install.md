---
title: インストール
description: Mac、AMD Ryzen AI、Intel Core Ultra、Snapdragon X の NPU を Bonsai AI Engine で使えるようにして、確かめる。
---

Bonsai AI Engine はリポジトリから動かす Go のコードです。機械ごとに違うのは NPU のドライバーだけ。自分の機械の節を読んで、最後にレポートで確かめます。

## どの機械でも

- [Go](https://go.dev/dl/) 1.27 以降。C コンパイラーは要りません (`CGO_ENABLED=0` でビルドできます)。
- モデルのためのディスク: チャットなら数 GB、画像生成なら 15〜20 GB (元のチェックポイントと変換したもの)。

```sh
git clone https://github.com/shibukawa/bonsaiai && cd bonsaiai
go install ./cmd/...            # コマンドを ~/go/bin に (PATH に入れておく)
bonsaiai service install        # macOS と Linux: コマンドがモデルを動かす bonsaiaid のサービス
```

macOS と Linux では、コマンドは `bonsaiaid` の中でモデルを動かします。ユーザーごとのサービスで、コマンドがつなぐと起動し、使われなくなると終わります (Mac は LaunchAgent、Linux は systemd のユーザーユニット)。入れていないとコマンドはそう言って止まります。`BONSAIAI_DAEMON=off` ならコマンド単体で動きます。Windows にはまだサービスがありません (下の Snapdragon X を見てください)。`go install` でバイナリーを入れ替えると、次の起動から新しいものが動きます。

## Mac (Apple Silicon)

- M1 以降、**macOS 27**。チャット・画像・音声のコマンドは macOS 27 の Core AI で動きます。ほかに入れるものはありません。
- ディスクは 25 GB 以上空けておきます。それより少ないと macOS がコンパイル済みのプログラムを消し、次の起動でまたコンパイルします。
- `go run` ではなく、インストールしたバイナリーで動かします。コンパイル済みのプログラムはプログラム名ごとに保存されるためです。

詳しくは [INSTALL_APPLE.ja.md](https://github.com/shibukawa/bonsaiai/blob/main/INSTALL_APPLE.ja.md)

## AMD Ryzen AI (Linux)

1. BIOS で NPU (IPU) を有効にします。カーネルは 6.17 以降を (`amdxdna` ドライバーは 6.14 から本体に入っています)。
2. ドライバーとファームウェアを、Ubuntu なら AMD の PPA から:
   ```sh
   sudo add-apt-repository ppa:amd-team/xrt
   sudo apt install libxrt2 libxrt-npu2 libxrt-utils libxrt-utils-npu amdxdna-dkms
   ```
3. デバイスと、固定するメモリへの権限。設定したらログインし直します:
   ```sh
   sudo usermod -aG render $USER
   printf '* soft memlock unlimited\n* hard memlock unlimited\n' | sudo tee /etc/security/limits.d/99-amdxdna.conf
   ```
4. モデルは Hugging Face から変換済みで来ます。変換済みが公開されていないモデルだけはその機械で変換し、AMD の IRON (Python、mlir-aie) が一度要ります: その環境を `BONSAIAI_IRON_ENV` で教えます。ある機械で変換したものは、同じ NPU のほかの機械でそのまま動きます。

詳しい手順、Windows (未確認)、困ったときは [INSTALL_AMD.ja.md](https://github.com/shibukawa/bonsaiai/blob/main/INSTALL_AMD.ja.md)

## Intel Core Ultra (Linux、Windows)

- Linux: Intel の NPU のパッケージ (`intel-level-zero-npu`、`intel-driver-compiler-npu`、`intel-fw-npu`、`libze1`) と `render` グループ。
- Windows 11: Intel の NPU ドライバーだけ。

詳しくは [INSTALL_INTEL.ja.md](https://github.com/shibukawa/bonsaiai/blob/main/INSTALL_INTEL.ja.md)。いま一番助かるのは、実機で動かした結果の報告です。

## Snapdragon X (Windows on Arm)

- Windows 11 on Arm と、その機械の NPU ドライバー (中の Hexagon NPU Runtime Driver) だけで動きます。Qualcomm の QNN のフロントエンドはコマンドに組み込んであるので (windows/arm64)、ほかに入れるものはありません。
- その機械でビルドします (`go install ./cmd/...`、windows/arm64 の Go)。
- Windows には `bonsaiaid` のサービスがまだありません: コマンドを使うあいだ別のターミナルで `bonsaiaid serve` を動かすか、`BONSAIAI_DAEMON=off` にします。
- 確かめたのは Snapdragon X2 Plus (Hexagon V81)。チャットのモデルのパッケージは最初の Snapdragon X (V73) 向けにも作っていますが、まだ動かしていません。
- ほとんどのモデルが動きます: チャット、翻訳、絵や音声を読むモデル、画像生成、音声合成、書き起こし、音楽、効果音、画像認識のモデル。モデルの初回は HTP 向けにコンパイルします (数分。画像生成は 1 時間以上)。先にコンパイルしたパッケージが取得元にあれば、それを使います。

詳しくは [docs/design/qualcomm.ja.md](https://github.com/shibukawa/bonsaiai/blob/main/docs/design/qualcomm.ja.md)

## 確かめる

```sh
bonsaiai-dev report -o report.md   # 小さなテスト用モデルを NPU で動かす
bonsaiai status                     # NPU と、それを使っているもの
```

コマンドが失敗したら `bonsaiai issue` で GitHub の issue の下書きができます。エラーとこの機械の NPU が入り、ホームのパスや名前は伏せられます。GitHub のページでボタンを押すまで何も送られません。

## モデルの置き場所

モデルは初回に、Hugging Face の Bonsai AI Engine のリポジトリから NPU 向けの変換済みのものを落とし、ユーザーのキャッシュに置きます (`BONSAIAI_CACHE` で場所を変えられます)。`bonsaiai cache` で中身を、`bonsaiai cache prune` で使っていないものを消せます。同じネットワークの機械どうしは、自分たちのキャッシュ (S3、マウントしたフォルダー (NFS)、WebDAV) で落としたものを分け合えます (`BONSAIAI_MODEL_SOURCE`)。[データの流れ](/bonsaiai/ja/architecture/model-data/)
