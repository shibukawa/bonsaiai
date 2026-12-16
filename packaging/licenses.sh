#!/usr/bin/env bash
# Collects into OUT the licenses and notices of what the commands of cmd/ are linked from besides
# BonsaiAI's own code, for the platform GOOS/GOARCH say (the release's archives and installers have
# them as licenses/):
#
#   GOOS=windows GOARCH=arm64 packaging/licenses.sh OUT
#
# Each package's module (MODULE@VERSION/), with the files of the package's folder and of those
# above it (a part of a module under another license has its own there); the same in this
# repository, for what it holds of others (Qualcomm's QnnHtp and GenieX's ggml on Windows on Arm,
# the code made from coremltools' .proto); and Go's own, whose runtime and library are in every
# binary. It fails when a module linked has no license file. Run from the repository's root.
set -euo pipefail
if [[ $# != 1 ]]; then
  echo "usage: GOOS=... GOARCH=... $0 OUT" >&2
  exit 2
fi
lic=$1
mkdir -p "$lic/go"
cp "$(go env GOROOT)/LICENSE" "$(go env GOROOT)/PATENTS" "$lic/go/"
packages=$(mktemp)
trap 'rm -f "$packages"' EXIT
go list -deps -f '{{with .Module}}{{.Path}}{{if not .Main}}@{{.Version}}{{end}}{{"\t"}}{{.Dir}}{{"\t"}}{{.Main}}{{"\t"}}{{$.Dir}}{{end}}' ./cmd/... > "$packages"
shopt -s nocasematch # LICENSE, License.txt, license.md
while IFS=$'\t' read -r mod moddir main dir; do
  # go list on Windows writes \r\n and its paths with backslashes
  dir=${dir%$'\r'}
  moddir=${moddir//\\//}
  dir=${dir//\\//}
  if [[ -z $mod || -z $moddir || -z $dir ]]; then
    continue
  fi
  while :; do
    # the repository's own LICENSE is the archive's
    if [[ $main == true && $dir == "$moddir" ]]; then
      break
    fi
    to=$lic/$mod${dir#"$moddir"}
    for f in "$dir"/*; do
      case ${f##*/} in
        *.go) ;;
        license* | licence* | unlicense* | copying* | notice* | patents* | authors* | contributors*)
          if [[ -f $f && ! -e $to/${f##*/} ]]; then
            mkdir -p "$to"
            cp "$f" "$to/"
          fi
          ;;
      esac
    done
    if [[ $dir == "$moddir" ]]; then
      break
    fi
    dir=${dir%/*}
  done
done < "$packages"
# the module cache's files are read-only
chmod -R u+w "$lic"
# every module linked has its license among them
missing=0
while read -r mod; do
  found=0
  for f in "$lic/$mod"/*; do
    case ${f##*/} in
      license* | licence* | unlicense* | copying*) found=1 ;;
    esac
  done
  if [[ $found == 0 ]]; then
    echo "::error::no license file found in the module $mod"
    missing=1
  fi
done < <(awk -F'\t' '$3 == "false" { print $1 }' "$packages" | tr -d '\r' | sort -u)
shopt -u nocasematch
if [[ $missing != 0 ]]; then
  exit 1
fi
(cd "$lic" && find . -type f | sort)
