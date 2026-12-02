package chat

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/cache"
	shared "github.com/shibukawa/bonsaiai/internal/store"
)

// TestAMDExportParts: an export for AMD's NPU is one part, its download, never compiled: here
// (nothing to download), else in a source at the place of a made-by-hand export (its pack's
// bytes: an export for AMD's NPU goes in a source packed), and none when neither has it.
// Nothing is fetched.
func TestAMDExportParts(t *testing.T) {
	ctx := context.Background()
	share := t.TempDir()
	if _, err := withSources(t, []string{"file://" + filepath.ToSlash(share) + "?writeback=true"}, "version: 1\nmodels:\n  LFM3-1.7B:\n    machine: 8\n"); err != nil {
		t.Fatal(err)
	}
	m := modelNamed("LFM3-1.7B")
	t.Setenv("HOME", t.TempDir())              // ~/models
	t.Setenv("USERPROFILE", os.Getenv("HOME")) // the home on Windows
	t.Setenv(cache.RootEnv, t.TempDir())
	name := "lfm3-1.7b.amd-npu2"
	out := filepath.Join(AMDRoot(), name)
	isDir := func(d string) bool { fi, err := os.Stat(d); return err == nil && fi.IsDir() }
	others := []SharedRecipe{{Kind: ImportKind, Recipe: ImportedRecipe(m, cache.AMDTarget, name)}}
	parts := func() []string {
		var s []string
		for _, p := range AMDExportParts(ctx, out, isDir, "", nil, others) {
			if p.Name != name || p.Compile || p.Functions != 0 {
				t.Errorf("part %+v", p)
			}
			s = append(s, fmt.Sprintf("%d %v", p.Bytes, p.Here))
		}
		return s
	}

	if got := parts(); got != nil {
		t.Fatalf("none anywhere: %v", got)
	}
	handExport(t, out, "here:")
	if got := parts(); len(got) != 1 || got[0] != "0 true" {
		t.Fatalf("here: %v", got)
	}

	// put in the source (as a first use does); another machine plans its download
	ShareMadeByHand(m, out, nil)
	shared.Flush(ctx)
	t.Setenv(cache.RootEnv, t.TempDir())
	es, _ := shared.ListEntries(ctx, shared.Sources()[0])
	if len(es) != 1 {
		t.Fatalf("entries %v", es)
	}
	e, err := shared.ReadEntryAt(ctx, shared.Sources()[0], es[0])
	if err != nil {
		t.Fatal(err)
	}
	if e.Pack == nil {
		t.Fatal("not packed in the source")
	}
	if got := parts(); len(got) != 1 || got[0] != fmt.Sprintf("%d false", e.Pack.Size) {
		t.Fatalf("in the source: %v, want the pack's %d bytes", got, e.Pack.Size)
	}
	if _, err := os.Stat(filepath.Join(AMDRoot(), name)); err == nil {
		t.Fatal("fetched")
	}
}
