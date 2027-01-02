# ggml-hexagon patches for development (llamacpp35500)

Not part of a release. The shipped ggml-hexagon is GenieX's signed bundle (`tools/ggml/bundle`);
these patches make a test-signed library to measure, ahead of the bundle, what a fix upstream will
change, and the code behind the Go build tag `llamacpp35500` is tuned on it.

- `0001-hexagon-mm-small-rows-prefetch.patch`: HVX matmuls of 2 to 16 rows (`hvx_mm_2d_tiled`,
  the multi-row path of `hvx_mm_nx_2d_tiled`) keep up to `n_prefetch` weight tiles' DMA in flight
  instead of waiting for each tile. The regression and the same fix:
  https://github.com/ggml-org/llama.cpp/issues/35500 (from the hexagon 2.0 refactor, #32582).
  On llama.cpp 56354d9 (GenieX v0.13.0's bundle), v81: LFM3 checks of 2 / 3 / 4 rows cost
  1.31 / 1.54 / 1.69 steps before, 1.03 / 1.12 / 1.21 after.
  The patch is against 56354d9; GenieX v0.14.0 (llama.cpp 223a76a1f, the bundle now pinned)
  still lacks the fix.

## Build and test-sign (Windows on ARM, Snapdragon X2)

Tools: Visual Studio (ARM64 C++), LLVM, the Hexagon SDK 6.7.0.0, the Windows Kits (Inf2Cat,
signtool). The HTP skel loads only signed: once, make a code-signing certificate, trust it and
turn test signing on (an admin PowerShell; a reboot after bcdedit):

```powershell
$c = New-SelfSignedCertificate -Type CodeSigningCert -Subject "CN=GGML.HTP.dev" -CertStoreLocation Cert:\CurrentUser\My
Export-Certificate -Cert $c -FilePath ggml-htp-dev.cer
Import-Certificate -FilePath ggml-htp-dev.cer -CertStoreLocation Cert:\LocalMachine\Root
Import-Certificate -FilePath ggml-htp-dev.cer -CertStoreLocation Cert:\LocalMachine\TrustedPublisher
bcdedit /set testsigning on
```

Then (Git Bash), with a llama.cpp checkout at the bundle's commit:

```sh
git -C LLAMACPP checkout 56354d9 && git -C LLAMACPP apply $PWD/tools/ggml/hexpatch/*.patch
THUMBPRINT=<the certificate's> sh tools/ggml/hexpatch/build.sh LLAMACPP OUT
BONSAIAI_GGML_LIB='OUT' go test -tags llamacpp35500 ./internal/llm/ggmldec/ ./internal/chat/
```

`BONSAIAI_GGML_LIB` points the daemon and the tests at OUT instead of the bundle; build the
daemon with `-tags llamacpp35500` to run it with the defaults tuned for the patched library.

## When upstream has it

Watch #35500 and its PR. When a GenieX release's llama.cpp has the fix, pin that bundle in
`tools/ggml/bundle`, check that the rows' costs match this patch's (`TestLFM3RowCost` and the
others in `internal/llm/ggmldec/rowcost_test.go`: 2 to 4 rows little more than a step), then
keep the `llamacpp35500` files' code without the tag, delete their `!llamacpp35500` pairs and
this directory (`grep -rl llamacpp35500`).
