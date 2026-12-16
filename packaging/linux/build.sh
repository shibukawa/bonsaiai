#!/usr/bin/env bash
# Builds the .deb and the .rpm of Bonsai AI Engine for Linux x86-64 (nfpm.yaml) into OUT, with nFPM:
#
#   go install github.com/goreleaser/nfpm/v2/cmd/nfpm@v2.49.2
#   packaging/linux/build.sh STAGE VERSION OUT
#
# STAGE is the folder of the release's archive (the commands, LICENSE, the READMEs, licenses/), as
# the release's build job makes it; VERSION the release's (v0.6.0, v0.6.0-rc.1, the pseudo-version
# of a commit after a tag), which the packages have without the v, a pre-release's after a ~ (it
# comes before the release). It writes bonsaiai_VERSION_linux_amd64.deb and
# bonsaiai_VERSION_linux_x86_64.rpm, named as the release's other files. They are not signed.
set -euo pipefail
if [[ $# != 3 ]]; then
  echo "usage: $0 STAGE VERSION OUT" >&2
  exit 2
fi
stage=$(cd "$1" && pwd)
version=$2
out=$3
for f in bonsaiai bonsaiaid LICENSE README.md README.ja.md licenses; do
  if [[ ! -e $stage/$f ]]; then
    echo "$0: no $f in $stage" >&2
    exit 1
  fi
done
mkdir -p "$out"
config=$(dirname "$0")/nfpm.yaml
export STAGE=$stage VERSION=$version
nfpm package -f "$config" -p deb -t "$out/bonsaiai_${version}_linux_amd64.deb"
nfpm package -f "$config" -p rpm -t "$out/bonsaiai_${version}_linux_x86_64.rpm"
