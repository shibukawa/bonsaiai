---
title: インストール
description: Mac、AMD Ryzen AI、Intel Core Ultra、Snapdragon X の NPU を Bonsai AI Engine で使えるようにして、確かめる。
---

Bonsai AI Engine のコマンドは、ビルド済みのものが [リリース](https://github.com/shibukawa/bonsaiai/releases/latest) にあります。Mac と Linux は Homebrew、Windows はインストーラー、Debian・Ubuntu・Fedora はパッケージで入ります。Go でビルドすることもできます。機械ごとに違うのは NPU のドライバーだけ。コマンドを入れたら自分の機械の節を読み、最後にレポートで確かめます。

モデルのためのディスク: チャットなら数 GB、画像生成なら 15〜20 GB (元のチェックポイントと変換したもの)。

## コマンド

どれか一つの方法で入れます。どの方法でも同じコマンド (`bonsaiai`、`bonsaiai-chat`、`bonsaiai-dev`、`bonsaiaid` など) がまとめて入ります。コマンドは同じ場所に置いたままにしてください (隣の `bonsaiaid` を使います)。

| 機械 | 入れ方 | 更新 |
|---|---|---|
| Mac (Apple Silicon)、Linux (x86-64) | Homebrew | `brew upgrade bonsaiai` |
| Windows (x86-64、Arm) | インストーラー (`.msi`) | 新しい `.msi` |
| Linux (x86-64): Debian、Ubuntu、Fedora | `.deb` か `.rpm` | 新しいパッケージ |
| どれでも | 展開するアーカイブ、または `go install` | もう一度同じように |

### Homebrew (Mac、Linux)

```sh
brew install shibukawa/tap/bonsaiai   # 更新は brew upgrade bonsaiai
```

これだけです。Homebrew は curl でダウンロードするので、macOS で許可する操作は要りません。

### Windows: インストーラー

[リリース](https://github.com/shibukawa/bonsaiai/releases/latest) から `bonsaiai_VERSION_windows_x64.msi` (Intel Core Ultra、AMD Ryzen AI) か `bonsaiai_VERSION_windows_arm64.msi` (Snapdragon X) を落として実行します。コマンドを自分だけに `%LOCALAPPDATA%\Programs\bonsaiai` へ入れ (管理者権限は不要)、`PATH` に足します。消すときは設定の「アプリ」から。新しい `.msi` はそのまま上から入れられます (動いている `bonsaiaid` は先に止めます)。署名していないので、SmartScreen が止めたら「詳細情報」から「実行」を選びます。

### Linux: .deb と .rpm

コマンドを `/usr/bin` に入れます。NPU のドライバーとランタイムは下の節のとおり別に入れます。

```sh
sudo apt install ./bonsaiai_VERSION_linux_amd64.deb      # Debian、Ubuntu
sudo dnf install ./bonsaiai_VERSION_linux_x86_64.rpm     # Fedora など
```

`bonsaiai service install` をしていたら、パッケージを消す前に `bonsaiai service uninstall` をします (ユーザーのユニットはパッケージが消せません)。

### アーカイブ、または Go

[リリース](https://github.com/shibukawa/bonsaiai/releases/latest) には、好きな場所に展開して `PATH` に入れるアーカイブ (`darwin_arm64.tar.gz`、`linux_amd64.tar.gz`、`windows_amd64.zip`、`windows_arm64.zip`) もあります。隣の `SHA256SUMS` にハッシュがあります。署名はしていません。Mac では、ブラウザでダウンロードすると隔離の印が付き、macOS がコマンドの実行を拒否します (「Apple は検証できませんでした」)。展開したフォルダーから一度印を外すか、印の付かない curl でダウンロードしてください。

```sh
xattr -dr com.apple.quarantine bonsaiai_VERSION_darwin_arm64
```

[Go](https://go.dev/dl/) 1.27 以降があれば、clone も C コンパイラーも要りません (`CGO_ENABLED=0` でビルドできます)。

```sh
go install github.com/shibukawa/bonsaiai/cmd/...@latest   # コマンドを ~/go/bin に (PATH に入れておく)
```

### bonsaiaid

コマンドは `bonsaiaid` の中でモデルを動かします。ユーザーごとのサービスで、動いていなければコマンドが裏で起動し、使われなくなると終わります。設定することはありません。`bonsaiai service install` にすると、システムと一緒に起動します (Mac は LaunchAgent、Linux は systemd のユーザーユニットで、コマンドがつなぐと起動。Windows はログイン時の Run キー)。

更新すると (`brew upgrade`、インストーラー、パッケージ、`go install`)、動いている `bonsaiaid` はモデルが使われていない時に終わり、次のコマンドが新しいものを起動します。すぐ終わらせるなら `bonsaiai service stop`。

## Mac (Apple Silicon)

- M1 以降、**macOS 27**。チャット・画像・音声のコマンドは macOS 27 の Core AI で動きます。ほかに入れるものはありません。
- ディスクは 25 GB 以上空けておきます。それより少ないと macOS がコンパイル済みのプログラムを消し、次の起動でまたコンパイルします。
- `go run` ではなく、インストールしたバイナリーで動かします。コンパイル済みのプログラムはプログラム名ごとに保存されるためです。

詳しくは [INSTALL_APPLE.ja.md](https://github.com/shibukawa/bonsaiai/blob/main/INSTALL_APPLE.ja.md)

## AMD Ryzen AI (Linux)

:::caution[XDNA1 (Phoenix、Hawk Point、Ryzen 7040/8040) は未検証です。試して報告をお願いします]
確かめたのは Strix Point (XDNA2、Ryzen AI 9 365) だけです。XDNA1 は NPU で動くプログラムの形が違い (full ELF がなく、4 列で演算ごとの xclbin)、今のところ XDNA1 の実機で一度も動かしていません。

- **LFM3-1.7B だけ、XDNA1 向けに前もって作って配っています。** XDNA1 の機械では、コマンドが機種を見てこちらを取ってきます。同じ形のものを XDNA2 で動かすと正しく答えますが、XDNA1 で動くかはわかりません。
- ほかのモデルは XDNA1 向けにはまだ作れません。

XDNA1 の機械をお持ちなら、次を試して、結果を GitHub の issue で教えてください。動いた場合も、動かなかった場合も助かります。

```sh
bonsaiai-dev report -o report.md                 # NPU の確認
bonsaiai-chat -m LFM3-1.7B "日本の首都は？"       # LFM3-1.7B を XDNA1 の NPU で
```

失敗したときは `bonsaiai issue` で、エラーとこの機械の NPU が入った issue の下書きができます。
:::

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

詳しい手順と困ったときは [INSTALL_AMD.ja.md](https://github.com/shibukawa/bonsaiai/blob/main/INSTALL_AMD.ja.md)

### Windows

:::caution[Windows では未確認]
Windows では、AMD の NPU ドライバーが入れる XRT を、Bonsai AI Engine の小さな C のライブラリ (xrtshim) から呼びます。同じ経路を Linux の XRT の上では確かめましたが、Windows ではまだ一度も動かしていません。手順は予定であって、確かめたものではありません。
:::

- AMD の Ryzen AI の NPU ドライバー。`C:\Windows\System32\AMD\xrt-smi.exe examine` に NPU が出ること。
- コマンドはリリースのもの (x64 の `.msi` か zip)、または `GOOS=windows GOARCH=amd64` でビルドしたもの。xrtshim (`xrtshim.dll`) は入っていません。ビルドに XRT が要るので、その機械でビルドしてコマンドの隣に置きます。
- `bonsaiai-dev info` で NPU のバックエンドが `xrt` と出るか見ます。
手順: [INSTALL_AMD.ja.md の Windows の節](https://github.com/shibukawa/bonsaiai/blob/main/INSTALL_AMD.ja.md)

## Intel Core Ultra (Linux、Windows)

Intel AI Boost (タスクマネージャーやデバイスマネージャーでの NPU の名前) です。

:::caution[実機で確かめたのは一部だけ]
実機で動かしたのは Core Ultra 5 135U (Meteor Lake) の Windows 11 1 台だけで、確かめたのは `bonsaiai-dev report`、チャット (LFM3-1.7B)、エージェント、翻訳 (PLaMo 3 Translate 0.8B) です。
- **Linux の実機は未確認です。** 手順はドライバーの資料に沿ったものです。
- **Lunar Lake、Arrow Lake、Panther Lake などは未確認です。**
- **ほかのモデル** (画像、音声、画像生成、Gemma 4 など) は OpenVINO の CPU で同じプログラムを確かめただけで、NPU のコンパイラーが受け付けるか、速さ、メモリはわかっていません。

実機で動かした結果の報告が、いま一番助かります。
:::

- Linux: Intel の NPU のパッケージ (`intel-level-zero-npu`、`intel-driver-compiler-npu`、`intel-fw-npu`、`libze1`) と `render` グループ。
- Windows 11: Intel の NPU ドライバーだけ。

詳しくは [INSTALL_INTEL.ja.md](https://github.com/shibukawa/bonsaiai/blob/main/INSTALL_INTEL.ja.md)

## Snapdragon X (Windows on Arm)

:::caution[最初の Snapdragon X (X Elite、X Plus) は未検証です。試して報告をお願いします]
確かめたのは Snapdragon X2 Plus (Hexagon V81) だけです。最初の世代の Snapdragon X (Hexagon V73) 向けにも、前もってコンパイルしたパッケージを作って配っていますが、V73 の実機では一度も動かしていません。その機械のドライバーが読めるかもわかっていません (読めなければ、その機械でモデルを変換・コンパイルするので時間がかかります)。

Snapdragon X の機械をお持ちなら、次を試して、結果を GitHub の issue で教えてください。動いた場合も、動かなかった場合も助かります。

```sh
bonsaiai-dev report -o report.md                 # NPU の確認
bonsaiai-chat -m LFM3-1.7B "日本の首都は？"       # チャットのモデルを HTP で
```

失敗したときは `bonsaiai issue` で、エラーとこの機械の NPU が入った issue の下書きができます。
:::

- Windows 11 on Arm と、その機械の NPU ドライバー (中の Hexagon NPU Runtime Driver) だけで動きます。Qualcomm の QNN のフロントエンドはコマンドに組み込んであるので (windows/arm64)、ほかに入れるものはありません。
- リリースのインストーラーか zip (`windows_arm64`)、または上の `go install` (windows/arm64 の Go で)。Hexagon NPU 用の ggml のライブラリ (GenieX のもの) も付いてきます: インストーラーはコマンドの隣の `ggml` に置き、zip は `bonsaiaid.exe` に付けてあって初回に展開します。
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
