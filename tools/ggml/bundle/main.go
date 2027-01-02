// Command bundle makes the zip of ggml's libraries BonsaiAI runs its graphs on Qualcomm's Hexagon
// NPU with (internal/ggml, docs/design/qualcomm-hexagon.md): the files of GenieX's Windows on Arm
// SDK at the version BonsaiAI pins (its SHA-256 checked) and their licenses. A release appends it
// to bonsaiaid.exe, which extracts it once at first use; in development it is extracted into a
// folder for BONSAIAI_GGML_LIB.
//
//	go run ./tools/ggml/bundle -append bonsaiaid.exe   # the release workflow
//	go run ./tools/ggml/bundle -dir DIR                # BONSAIAI_GGML_LIB=DIR
//	go run ./tools/ggml/bundle -o ggml.zip             # the zip alone
//
// -sdk FILE uses a copy of the SDK's zip already downloaded (checked the same).
package main

import (
	"archive/zip"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"flag"
	"fmt"
	"io"
	"io/fs"
	"net/http"
	"os"
	"path"
	"path/filepath"

	"github.com/shibukawa/bonsaiai/internal/ggml"
)

// The SDK of GenieX v0.14.0, whose llama.cpp (223a76a1f; b13041's headers with functions and a type
// added, none of internal/ggml's bindings changed) internal/ggml's bindings follow.
const (
	sdkURL    = "https://github.com/qualcomm/GenieX/releases/download/v0.14.0/geniex-sdk-windows-arm64-v0.14.0.zip"
	sdkSHA256 = "a3d182354d732a1266370aa1cd899696c13bb437e5038292cb7100b3398034a4"
	sdkLib    = "sdk-windows-arm64/lib/llama_cpp/"
)

func main() {
	sdk := flag.String("sdk", "", "the SDK's zip already downloaded (else downloaded to the temporary folder)")
	app := flag.String("append", "", "append the bundle to this binary")
	dir := flag.String("dir", "", "extract the bundle's files into this folder")
	out := flag.String("o", "", "write the bundle to this file")
	flag.Parse()
	n := 0
	for _, s := range []string{*app, *dir, *out} {
		if s != "" {
			n++
		}
	}
	if n != 1 || flag.NArg() > 0 {
		fmt.Fprintln(os.Stderr, "bundle: give one of -append, -dir or -o")
		os.Exit(2)
	}
	if err := run(*sdk, *app, *dir, *out); err != nil {
		fmt.Fprintln(os.Stderr, "bundle:", err)
		os.Exit(1)
	}
}

func run(sdk, app, dir, out string) error {
	if sdk == "" {
		var err error
		if sdk, err = download(); err != nil {
			return err
		}
	} else if err := check(sdk); err != nil {
		return err
	}
	zr, err := zip.OpenReader(sdk)
	if err != nil {
		return err
	}
	defer zr.Close()
	files := map[string]*zip.File{}
	for _, f := range zr.File {
		files[f.Name] = f
	}
	switch {
	case dir != "":
		return extract(files, dir)
	case out != "":
		f, err := os.Create(out)
		if err != nil {
			return err
		}
		if err := write(f, 0, files); err != nil {
			f.Close()
			return err
		}
		return f.Close()
	}
	return appendTo(app, files)
}

// download fetches the SDK's zip into the temporary folder (kept there by its SHA-256 for the
// next run) and checks it.
func download() (string, error) {
	p := filepath.Join(os.TempDir(), "geniex-sdk-"+sdkSHA256[:16]+".zip")
	if check(p) == nil {
		return p, nil
	}
	resp, err := http.Get(sdkURL)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("%s: %s", sdkURL, resp.Status)
	}
	tmp, err := os.CreateTemp(filepath.Dir(p), "geniex-sdk-*.part")
	if err != nil {
		return "", err
	}
	defer os.Remove(tmp.Name())
	if _, err := io.Copy(tmp, resp.Body); err != nil {
		tmp.Close()
		return "", err
	}
	if err := tmp.Close(); err != nil {
		return "", err
	}
	if err := check(tmp.Name()); err != nil {
		return "", err
	}
	return p, os.Rename(tmp.Name(), p)
}

func check(p string) error {
	f, err := os.Open(p)
	if err != nil {
		return err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return err
	}
	if got := hex.EncodeToString(h.Sum(nil)); got != sdkSHA256 {
		return fmt.Errorf("%s: SHA-256 %s, not GenieX v0.13.0's SDK (%s)", p, got, sdkSHA256)
	}
	return nil
}

// write writes the bundle at offset off of w's file (the binary's size when appended to it, so
// that the zip's offsets are the file's).
func write(w io.Writer, off int64, files map[string]*zip.File) error {
	zw := zip.NewWriter(w)
	zw.SetOffset(off)
	for _, name := range ggml.BundleFiles {
		f, ok := files[sdkLib+name]
		if !ok {
			return fmt.Errorf("the SDK has no %s", sdkLib+name)
		}
		r, err := f.Open()
		if err != nil {
			return err
		}
		hdr := &zip.FileHeader{Name: name, Method: zip.Deflate, Modified: f.Modified}
		hdr.SetMode(0o755)
		e, err := zw.CreateHeader(hdr)
		if err == nil {
			_, err = io.Copy(e, r)
		}
		r.Close()
		if err != nil {
			return fmt.Errorf("%s: %w", name, err)
		}
	}
	err := fs.WalkDir(ggml.BundleLicenses, ".", func(p string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return err
		}
		b, err := fs.ReadFile(ggml.BundleLicenses, p)
		if err != nil {
			return err
		}
		hdr := &zip.FileHeader{Name: path.Base(p), Method: zip.Deflate, Modified: files[sdkLib+"ggml.dll"].Modified}
		hdr.SetMode(0o644)
		e, err := zw.CreateHeader(hdr)
		if err == nil {
			_, err = e.Write(b)
		}
		return err
	})
	if err != nil {
		return err
	}
	if err := zw.SetComment(ggml.BundleComment); err != nil {
		return err
	}
	return zw.Close()
}

// appendTo appends the bundle to the binary at p, which must not have one.
func appendTo(p string, files map[string]*zip.File) error {
	f, err := os.OpenFile(p, os.O_RDWR, 0)
	if err != nil {
		return err
	}
	st, err := f.Stat()
	if err != nil {
		f.Close()
		return err
	}
	if zr, err := zip.NewReader(f, st.Size()); err == nil && zr.Comment == ggml.BundleComment {
		f.Close()
		return fmt.Errorf("%s has a bundle already", p)
	}
	if _, err := f.Seek(st.Size(), io.SeekStart); err != nil {
		f.Close()
		return err
	}
	if err := write(f, st.Size(), files); err != nil {
		f.Truncate(st.Size())
		f.Close()
		return err
	}
	if err := f.Close(); err != nil {
		return err
	}
	fi, err := os.Stat(p)
	if err != nil {
		return err
	}
	fmt.Printf("%s: %d bytes of ggml's libraries appended (%d now)\n", p, fi.Size()-st.Size(), fi.Size())
	return nil
}

// extract writes the bundle's files into dir.
func extract(files map[string]*zip.File, dir string) error {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	for _, name := range ggml.BundleFiles {
		f, ok := files[sdkLib+name]
		if !ok {
			return fmt.Errorf("the SDK has no %s", sdkLib+name)
		}
		if err := copyOut(f, filepath.Join(dir, name)); err != nil {
			return err
		}
	}
	fmt.Printf("ggml's libraries in %s: set BONSAIAI_GGML_LIB=%s\n", dir, dir)
	return nil
}

func copyOut(f *zip.File, to string) error {
	r, err := f.Open()
	if err != nil {
		return err
	}
	defer r.Close()
	w, err := os.Create(to)
	if err != nil {
		return err
	}
	if _, err := io.Copy(w, r); err != nil {
		w.Close()
		return errors.Join(err, os.Remove(to))
	}
	return w.Close()
}
