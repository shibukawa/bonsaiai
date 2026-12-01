#!/bin/sh
# gen.sh QAIRT_ROOT regenerates this package from QAIRT's QnnHtp.dll with Bao (README.md).
#
#	internal/qnn/qnnhtp/gen.sh ~/Downloads/v2.52.0.261104/qairt/2.52.0.261104
#
# It runs on any OS and needs Go (for Bao), sha256sum and pdftotext.
set -eu

BAO_VERSION=v0.0.9
DLL_SHA256=8fbcb76891dac08380bf70dda67ad5c2998e1fb6d9fdd96d850828e949a5a46d # QAIRT 2.52.0.261104

root=${1:?usage: gen.sh QAIRT_ROOT (the folder with LICENSE.pdf and lib/)}
here=$(cd "$(dirname "$0")" && pwd)
dll=$root/lib/aarch64-windows-msvc/QnnHtp.dll

sum=$(sha256sum "$dll" | cut -d' ' -f1)
if [ "$sum" != "$DLL_SHA256" ]; then
	echo "QnnHtp.dll is $sum, not $DLL_SHA256 (for another QAIRT, update DLL_SHA256 and README.md)" >&2
	exit 1
fi

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
GOBIN=$work/bin go install "github.com/moriyoshi/bao/cmd/bao@$BAO_VERSION"
bao=$work/bin/bao
[ -x "$bao" ] || bao=$bao.exe

# Bao records its input's path in bao-build.json: a bare name, the DLL copied beside.
cp "$dll" "$work/QnnHtp.dll"
(cd "$work" && "$bao" build -target windows/arm64 -symbol QnnInterface_getProviders -package qnnhtp -o out QnnHtp.dll)

# Bao's output, then Qualcomm's license and notices for QnnHtp.dll.
rm -f "$here"/*.bin "$here"/*.syso "$here"/symbols_* "$here"/bao-*.json "$here"/*-BAO-*.txt
cp "$work"/out/* "$here"/
cp "$root/LICENSE.pdf" "$here/LICENSE-QUALCOMM.pdf"
pdftotext "$root/LICENSE.pdf" "$here/LICENSE-QUALCOMM.txt"
cp "$root/QNN_NOTICE.txt" "$here/NOTICE-QNN.txt"
cp "$root/NOTICE_WINDOWS.txt" "$here/NOTICE-QNN-WINDOWS.txt"
echo "regenerated $here"
