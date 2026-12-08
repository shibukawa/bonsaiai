package hfcmd

import (
	"context"
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/cache"
	shared "github.com/shibukawa/bonsaiai/internal/store"
)

// An entry a source holds packed (files.tar.zst) is staged for Hugging Face as its files, each
// checked, with its entry.json without the pack: a machine downloads them as they are, and one
// that writes back to a source packs them again there.
func TestStageUnpacks(t *testing.T) {
	ctx := context.Background()
	t.Setenv(cache.RootEnv, t.TempDir())
	exp := filepath.Join(t.TempDir(), "m.amd-npu2")
	files := map[string]string{"manifest.json": `{"version":1}`, "bank.bin": strings.Repeat("weights", 1000), "sub/x.bin": "check"}
	for p, b := range files {
		f := filepath.Join(exp, filepath.FromSlash(p))
		os.MkdirAll(filepath.Dir(f), 0o755)
		os.WriteFile(f, []byte(b), 0o644)
	}
	rel := shared.EntryPath("m", cache.AMDTarget, "m.amd-npu2", "v1")
	e, err := shared.Describe(exp, shared.Entry{Kind: "iron-test", Scope: shared.ScopePortable, Target: cache.AMDTarget, Path: rel, Recipe: map[string]string{"model": "m"}})
	if err != nil {
		t.Fatal(err)
	}
	src := shared.Source{Store: shared.Dir{Name: "nas", Root: t.TempDir()}, Writeback: true}
	if err := shared.PutEntry(ctx, src, exp); err != nil {
		t.Fatal(err)
	}
	raw, got, err := readEntry(ctx, src, rel)
	if err != nil || got.Pack == nil {
		t.Fatalf("the source's entry: %+v %v", got, err)
	}
	f := found{want: e, got: got, raw: raw, layer: 0, from: rel}
	dir := t.TempDir()
	for range 2 { // again: staged before
		if err := stage(ctx, []shared.Source{src}, f, dir, io.Discard); err != nil {
			t.Fatal(err)
		}
	}
	out := filepath.Join(dir, filepath.FromSlash(f.rel()))
	for p, want := range files {
		if b, err := os.ReadFile(filepath.Join(out, filepath.FromSlash(p))); err != nil || string(b) != want {
			t.Errorf("%s: %q %v", p, b, err)
		}
	}
	if _, err := os.Stat(filepath.Join(out, shared.PackFile)); err == nil {
		t.Error("the pack was staged")
	}
	b, _ := os.ReadFile(filepath.Join(out, shared.EntryFile))
	var staged shared.Entry
	if err := json.Unmarshal(b, &staged); err != nil || staged.Pack != nil || staged.Digest() != e.Digest() || staged.Key != e.Key {
		t.Errorf("staged entry.json: %s %v", b, err)
	}
	// read back as a source holds it unpacked, then put in a source that packs it again
	hub := shared.Source{Store: shared.Dir{Name: "hub", Root: dir}}
	back := filepath.Join(t.TempDir(), "m.amd-npu2")
	if _, err := shared.FetchEntry(ctx, []shared.Source{hub}, f.rel(), func(shared.Entry) bool { return true }, back, nil); err != nil {
		t.Fatal(err)
	}
	if b, err := os.ReadFile(filepath.Join(back, "bank.bin")); err != nil || string(b) != files["bank.bin"] {
		t.Errorf("fetched bank.bin: %v", err)
	}
}
