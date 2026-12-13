// Package ggmltools holds the scripts that make a model's package for ggml's graphs on Qualcomm's
// Hexagon NPU (target ggml-hexagon) beside llama.cpp's own tools (docs/design/qualcomm-hexagon.md):
// convert_nofuse.py runs convert_hf_to_gguf.py with Qwen3.5's merges off.
package ggmltools

import (
	"bytes"
	"crypto/sha256"
	"embed"
	"encoding/hex"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
)

//go:embed *.py
var files embed.FS

// Hash is the SHA-256 of the scripts (their names and contents, LF line ends), in hex.
func Hash() string {
	var names []string
	fs.WalkDir(files, ".", func(p string, d fs.DirEntry, err error) error {
		if err == nil && !d.IsDir() {
			names = append(names, p)
		}
		return nil
	})
	sort.Strings(names)
	h := sha256.New()
	for _, n := range names {
		b, _ := files.ReadFile(n)
		b = bytes.ReplaceAll(b, []byte("\r\n"), []byte("\n"))
		h.Write([]byte(n + "\n"))
		h.Write(b)
	}
	return hex.EncodeToString(h.Sum(nil))
}

// Extract writes the scripts into dir and returns it.
func Extract(dir string) (string, error) {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", err
	}
	err := fs.WalkDir(files, ".", func(p string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return err
		}
		b, err := files.ReadFile(p)
		if err != nil {
			return err
		}
		return os.WriteFile(filepath.Join(dir, p), b, 0o644)
	})
	return dir, err
}
