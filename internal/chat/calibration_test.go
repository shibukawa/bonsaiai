package chat

import (
	"bytes"
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	shared "github.com/shibukawa/bonsaiai/internal/store"
)

// A model's activation statistics are models.yaml's (with, files and sha256 of calibration):
// fetched from a source's repository of no commit when the file has the pinned SHA-256; one of
// another is refused, and a model that defines none has none (no file looked for).
func TestFetchCalibration(t *testing.T) {
	const repo, file = "bonsaiai/test-calibration", "x.x2.safetensors"
	nas := t.TempDir()
	dir := filepath.Join(nas, filepath.FromSlash(shared.OriginalKey(repo, "")))
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	body := []byte("stats of the DiT")
	if err := os.WriteFile(filepath.Join(dir, file), body, 0o644); err != nil {
		t.Fatal(err)
	}
	sum, err := shared.FileSHA256(filepath.Join(dir, file))
	if err != nil {
		t.Fatal(err)
	}
	lock := `{"format": 1, "repo": "` + repo + `", "files": {"` + file + `": {"sha256": "` + sum + `", "size": 16}}}`
	if err := os.WriteFile(filepath.Join(dir, shared.LockName), []byte(lock), 0o644); err != nil {
		t.Fatal(err)
	}
	define := func(digest string) {
		t.Helper()
		if _, err := withSources(t, []string{"file://" + filepath.ToSlash(nas)}, `version: 1
models:
  flux-3-image-klein:
    with: {calibration: "hf:`+repo+`"}
    files: {calibration: [`+file+`]}
    sha256: {calibration/`+file+`: "`+digest+`"}
`); err != nil {
			t.Fatal(err)
		}
	}
	ctx := context.Background()
	define(sum)
	p, err := FetchCalibration(ctx, "flux-3-image-klein")
	if b, _ := os.ReadFile(p); err != nil || !bytes.Equal(b, body) {
		t.Fatalf("from the source: %q, %v (%q)", p, err, b)
	}
	define(strings.Repeat("0", 64))
	os.RemoveAll(filepath.Join(os.Getenv("BONSAIAI_CACHE"), "original"))
	if p, err := FetchCalibration(ctx, "flux-3-image-klein"); err == nil {
		t.Errorf("a file of another SHA-256: %q taken", p)
	}
	if p, err := FetchCalibration(ctx, "Anima-Turbo"); p != "" || err != nil {
		t.Errorf("a model of no statistics: %q, %v", p, err)
	}
}
