package ggml

import (
	"archive/zip"
	"bytes"
	"os"
	"path/filepath"
	"testing"
)

// fakeBinary writes a file of some bytes with a zip of files (name to content) after them, with
// the comment given, as tools/ggml/bundle appends one.
func fakeBinary(t *testing.T, comment string, files map[string]string) string {
	t.Helper()
	exe := bytes.Repeat([]byte("MZ binary "), 1000)
	var b bytes.Buffer
	b.Write(exe)
	zw := zip.NewWriter(&b)
	zw.SetOffset(int64(len(exe)))
	for _, n := range []string{"ggml-base.dll", "ggml.dll", "ggml-hexagon.dll", "libggml-htp.cat", "extra.so"} {
		c, ok := files[n]
		if !ok {
			continue
		}
		w, err := zw.Create(n)
		if err != nil {
			t.Fatal(err)
		}
		w.Write([]byte(c))
	}
	zw.SetComment(comment)
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	p := filepath.Join(t.TempDir(), "bonsaiaid.exe")
	if err := os.WriteFile(p, b.Bytes(), 0o755); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestExtractBundle(t *testing.T) {
	files := map[string]string{"ggml-base.dll": "base", "ggml.dll": "core", "ggml-hexagon.dll": "hexagon", "libggml-htp.cat": "cat", "extra.so": "dsp"}
	root := t.TempDir()
	exe := fakeBinary(t, BundleComment, files)
	dir, err := extractBundle(exe, root)
	if err != nil || dir == "" {
		t.Fatalf("extract: %q, %v", dir, err)
	}
	for n, c := range files {
		if b, err := os.ReadFile(filepath.Join(dir, n)); err != nil || string(b) != c {
			t.Errorf("%s: %q, %v", n, b, err)
		}
	}
	// the second time uses the folder; one removed is put back
	again, err := extractBundle(exe, root)
	if err != nil || again != dir {
		t.Errorf("again: %q, %v (first %q)", again, err, dir)
	}
	os.Remove(filepath.Join(dir, "extra.so"))
	if again, err = extractBundle(exe, root); err != nil || again != dir {
		t.Errorf("after a file removed: %q, %v", again, err)
	}
	if _, err := os.Stat(filepath.Join(dir, "extra.so")); err != nil {
		t.Error(err)
	}
	if es, _ := os.ReadDir(root); len(es) != 1 {
		t.Errorf("%d entries in the root, not the one folder", len(es))
	}
	// another bundle's files go to another folder
	files["ggml.dll"] = "core 2"
	other, err := extractBundle(fakeBinary(t, BundleComment, files), root)
	if err != nil || other == dir || other == "" {
		t.Errorf("a different bundle: %q, %v", other, err)
	}
}

func TestExtractBundleNone(t *testing.T) {
	root := t.TempDir()
	// a zip without the comment, and a file without a zip, have none
	for _, exe := range []string{
		fakeBinary(t, "someone else's", map[string]string{"ggml-base.dll": "", "ggml.dll": "", "ggml-hexagon.dll": "", "libggml-htp.cat": ""}),
		filepath.Join("testdata", "none"),
	} {
		if dir, err := extractBundle(exe, root); dir != "" || err != nil {
			t.Errorf("%s: %q, %v", exe, dir, err)
		}
	}
	if dir, err := extractBundle(os.Args[0], root); dir != "" || err != nil {
		t.Errorf("the test's binary: %q, %v", dir, err)
	}
	// a bundle without a library Load needs is an error
	if _, err := extractBundle(fakeBinary(t, BundleComment, map[string]string{"ggml.dll": ""}), root); err == nil {
		t.Error("a bundle without ggml-base.dll extracted")
	}
}

// An installer's folder is one when it has every library Load needs.
func TestHasBundle(t *testing.T) {
	dir := t.TempDir()
	if hasBundle(dir) {
		t.Fatal("an empty folder has the libraries")
	}
	for i, n := range bundleNeeds {
		if err := os.WriteFile(filepath.Join(dir, n), nil, 0o644); err != nil {
			t.Fatal(err)
		}
		if got, want := hasBundle(dir), i == len(bundleNeeds)-1; got != want {
			t.Errorf("with %v: %v, want %v", bundleNeeds[:i+1], got, want)
		}
	}
}
