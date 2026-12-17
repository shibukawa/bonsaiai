#!/usr/bin/env bash
# formula.sh TAG REPO SHA256SUMS writes the Homebrew formula of release TAG (vX.Y.Z) of REPO
# (OWNER/NAME) to stdout, from the release's SHA256SUMS: the macOS (Apple Silicon) and Linux
# (x86-64) archives, which the release job builds. The tap (OWNER/homebrew-bonsaiai) holds it as
# Formula/bonsaiai.rb; the release's homebrew job writes it there.
#
# Homebrew downloads with curl, which sets no quarantine mark: the commands run on macOS as
# installed, unsigned, with nothing to allow first.
set -euo pipefail
tag=$1 repo=$2 sums=$3
sum() {
  local s
  s=$(awk -v f="bonsaiai_${tag}_$1.tar.gz" '$2 == f || $2 == "*" f { print $1 }' "$sums")
  if [[ -z $s ]]; then
    echo "formula.sh: no bonsaiai_${tag}_$1.tar.gz in $sums" >&2
    exit 1
  fi
  echo "$s"
}
darwin=$(sum darwin_arm64)
linux=$(sum linux_amd64)
url="https://github.com/$repo/releases/download/$tag/bonsaiai_${tag}"
cat <<RUBY
# Written by bonsaiai's release (packaging/homebrew/formula.sh in $repo): changes here are replaced
# at the next release.
class Bonsaiai < Formula
  desc "Language, speech and image models on the NPU: chat, agents, transcription"
  homepage "https://github.com/$repo"
  license "Apache-2.0"

  # what the release builds: macOS on Apple Silicon, Linux on x86-64
  on_macos do
    depends_on arch: :arm64
    on_arm do
      url "${url}_darwin_arm64.tar.gz"
      sha256 "$darwin"
    end
  end

  on_linux do
    depends_on arch: :x86_64
    on_intel do
      url "${url}_linux_amd64.tar.gz"
      sha256 "$linux"
    end
  end

  def install
    # the commands together: they start the bonsaiaid beside them when they need it
    bin.install Dir["bonsaiai*"]
    prefix.install "licenses"
    doc.install "README.md", "README.ja.md"
  end

  def caveats
    <<~EOS
      The commands start bonsaiaid when they need it, and it exits when idle. To have the
      service manager start it (launchd, systemd):
        bonsaiai service install
      After an upgrade, the bonsaiaid running from before exits once its models are idle and
      the next command starts the new one; bonsaiai service stop ends it at once.
    EOS
  end

  test do
    assert_match "bonsaiaid", shell_output("#{bin}/bonsaiai service --help")
  end
end
RUBY
