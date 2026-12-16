package ggml

import (
	"archive/zip"
	"crypto/sha256"
	"embed"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"slices"

	"github.com/shibukawa/bonsaiai/internal/cache"
)

// BundleComment marks the zip of ggml's libraries a release appends to bonsaiaid (tools/ggml/bundle):
// a zip found at the end of the binary without it is not read.
const BundleComment = "bonsaiai ggml native libraries"

// bundleNeeds are the files a bundle must have to be used: the host libraries Load opens and the
// DSP side's catalog.
var bundleNeeds = []string{"ggml-base.dll", "ggml.dll", "ggml-hexagon.dll", "libggml-htp.cat"}

// InstalledDir is the folder an installer puts the libraries in, beside the executables (the MSI
// of packaging/windows): they are used from there, with nothing appended to bonsaiaid and nothing
// extracted.
const InstalledDir = "ggml"

// bundleDir is the folder of the libraries an installer put beside this executable (InstalledDir),
// else of the zip appended to this executable or else to the bonsaiaid beside it (the commands
// that run models in their own process find the daemon's), extracted once under the cache
// (native/KEY, KEY from the files' names, sizes and CRC-32s) and used from there after. "" with
// no error when there is none.
func bundleDir() (string, error) {
	exe, err := os.Executable()
	if err != nil {
		return "", err
	}
	if real, err := filepath.EvalSymlinks(exe); err == nil {
		exe = real
	}
	if d := filepath.Join(filepath.Dir(exe), InstalledDir); hasBundle(d) {
		return d, nil
	}
	cands := []string{exe}
	if d := filepath.Join(filepath.Dir(exe), "bonsaiaid"+exeSuffix()); !sameFile(d, exe) {
		cands = append(cands, d)
	}
	for _, p := range cands {
		dir, err := extractBundle(p, cache.Sub("native"))
		if err != nil || dir != "" {
			return dir, err
		}
	}
	return "", nil
}

// hasBundle reports whether dir has the files a bundle must have (bundleNeeds).
func hasBundle(dir string) bool {
	for _, n := range bundleNeeds {
		if fi, err := os.Stat(filepath.Join(dir, n)); err != nil || !fi.Mode().IsRegular() {
			return false
		}
	}
	return true
}

func exeSuffix() string {
	if runtime.GOOS == "windows" {
		return ".exe"
	}
	return ""
}

func sameFile(a, b string) bool {
	fa, err := os.Stat(a)
	if err != nil {
		return false
	}
	fb, err := os.Stat(b)
	return err == nil && os.SameFile(fa, fb)
}

// extractBundle extracts the bundle appended to the file at path into a folder under root, unless
// it is there: "" with no error for a file without one.
func extractBundle(path, root string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return "", nil
		}
		return "", err
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil {
		return "", err
	}
	zr, err := zip.NewReader(f, st.Size())
	if err != nil || zr.Comment != BundleComment {
		return "", nil // no zip at its end, or another's
	}
	key, err := bundleKey(zr)
	if err != nil {
		return "", fmt.Errorf("ggml: the libraries appended to %s: %w", path, err)
	}
	dir := filepath.Join(root, key)
	if bundleThere(zr, dir) {
		return dir, nil
	}
	if err := os.MkdirAll(root, 0o755); err != nil {
		return "", err
	}
	tmp, err := os.MkdirTemp(root, key+".tmp-")
	if err != nil {
		return "", err
	}
	if err := unzipFlat(zr, tmp); err != nil {
		os.RemoveAll(tmp)
		return "", fmt.Errorf("ggml: extracting the libraries appended to %s: %w", path, err)
	}
	if err := os.Rename(tmp, dir); err == nil {
		return dir, nil
	}
	// another process put the same files there meanwhile
	if bundleThere(zr, dir) {
		os.RemoveAll(tmp)
		return dir, nil
	}
	// an incomplete folder (files removed by hand) is in the way: moved aside unless a process uses
	// it (Windows does not rename a folder whose libraries are loaded), else the copy is as good
	if old, err := os.MkdirTemp(root, key+".old-"); err == nil {
		os.Remove(old)
		if os.Rename(dir, old) == nil {
			os.RemoveAll(old)
			if os.Rename(tmp, dir) == nil {
				return dir, nil
			}
		}
	}
	return tmp, nil
}

// bundleKey is the SHA-256 of the zip's files' names, sizes and CRC-32s (the first 16 bytes, in
// hex); the bundle must have bundleNeeds and nothing but files at its top.
func bundleKey(zr *zip.Reader) (string, error) {
	h := sha256.New()
	var names []string
	for _, e := range zr.File {
		if e.Name != filepath.Base(e.Name) || e.Name == "." || e.Name == ".." || e.FileInfo().IsDir() {
			return "", fmt.Errorf("the entry %q is not a file at the top", e.Name)
		}
		names = append(names, e.Name)
		h.Write([]byte(e.Name))
		h.Write(binary.LittleEndian.AppendUint64(nil, e.UncompressedSize64))
		h.Write(binary.LittleEndian.AppendUint32(nil, e.CRC32))
	}
	for _, n := range bundleNeeds {
		if !slices.Contains(names, n) {
			return "", fmt.Errorf("no %s", n)
		}
	}
	return hex.EncodeToString(h.Sum(nil)[:16]), nil
}

// bundleThere reports whether dir has every file of the zip at its size.
func bundleThere(zr *zip.Reader, dir string) bool {
	for _, e := range zr.File {
		fi, err := os.Stat(filepath.Join(dir, e.Name))
		if err != nil || uint64(fi.Size()) != e.UncompressedSize64 {
			return false
		}
	}
	return true
}

// unzipFlat writes the zip's files into dir; reading each to its end checks its CRC-32.
func unzipFlat(zr *zip.Reader, dir string) error {
	for _, e := range zr.File {
		r, err := e.Open()
		if err != nil {
			return err
		}
		w, err := os.OpenFile(filepath.Join(dir, e.Name), os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o755)
		if err != nil {
			r.Close()
			return err
		}
		_, err = io.Copy(w, r)
		r.Close()
		if cerr := w.Close(); err == nil {
			err = cerr
		}
		if err != nil {
			return fmt.Errorf("%s: %w", e.Name, err)
		}
	}
	return nil
}

// BundleLicenses are the licenses of what a bundle holds, put in it beside the libraries: GenieX's
// (BSD-3-Clause), whose release they are, and llama.cpp's (MIT), which they are built from.
//
//go:embed LICENSE-GENIEX.txt LICENSE-LLAMACPP.txt
var BundleLicenses embed.FS

// BundleFiles are the files of GenieX's SDK (lib/llama_cpp) a bundle holds: the host libraries
// ggml.dll links (its CPU, Hexagon and OpenCL backends) and the DSP side for each Hexagon version
// with its Microsoft-signed catalog, which must stay byte for byte as they are.
var BundleFiles = []string{
	"ggml-base.dll", "ggml.dll", "ggml-cpu.dll", "ggml-hexagon.dll", "ggml-opencl.dll",
	"libggml-htp-v73.so", "libggml-htp-v75.so", "libggml-htp-v79.so", "libggml-htp-v81.so", "libggml-htp-v85.so",
	"libggml-htp.cat",
}
