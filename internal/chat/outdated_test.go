package chat

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/cache"
	shared "github.com/shibukawa/bonsaiai/internal/store"
)

// CheckExports takes an export whose entry is the one this bonsaiai's recipe gives as current, and
// one of another version or lowering as outdated (which a run, judging by the version alone,
// would still take); an export made here without an entry is not judged.
func TestCheckExports(t *testing.T) {
	cacheHere(t) // YuNet's files are pinned (sha256): its recipe asks no source, and nothing else is asked
	ctx := context.Background()
	m, ok := Lookup("YuNet")
	if !ok {
		t.Skip("no YuNet in the definitions")
	}
	dir := filepath.Join(ModelDir(m), "yunet-r1-fp16-320x256.coreai")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	mm, r := coreAIRecipe(WithModel(ctx, m), dir)
	if r == nil {
		t.Fatal("no recipe for YuNet's export")
	}
	want := placeOf(CoreAIKind, mm, r["target"], r["export"], r).entry
	if err := os.WriteFile(filepath.Join(dir, "model.aimodel"), []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	write := func(e shared.Entry) {
		t.Helper()
		os.Remove(filepath.Join(dir, shared.EntryFile))
		if _, err := shared.Describe(dir, e); err != nil { // as a put writes it
			t.Fatal(err)
		}
	}
	state := func() cache.ExportState {
		t.Helper()
		got, err := CheckExports(ctx, false)
		if err != nil {
			t.Fatal(err)
		}
		for _, s := range got {
			if s.Path == dir {
				return s
			}
		}
		t.Fatalf("%s not listed: %+v", dir, got)
		return cache.ExportState{}
	}

	write(want)
	if s := state(); s.State != cache.ExportCurrent {
		t.Errorf("the recipe's own entry: %+v", s)
	}

	old := want
	old.Version = want.Version - 1
	write(old)
	if s := state(); s.State != cache.ExportOutdated || s.Have != old.Version || s.Want != want.Version || !strings.Contains(s.Why, "version") {
		t.Errorf("an earlier version: %+v", s)
	}

	low := want
	low.Recipe = map[string]string{}
	for k, v := range want.Recipe {
		low.Recipe[k] = v
	}
	low.Recipe["lowering"] = "2"
	write(low)
	if s := state(); s.State != cache.ExportOutdated || !strings.Contains(s.Why, "lowering") {
		t.Errorf("an earlier lowering: %+v", s)
	}

	os.Remove(filepath.Join(dir, shared.EntryFile))
	if err := cache.WriteDone(dir+".done", dir); err != nil {
		t.Fatal(err)
	}
	if s := state(); s.State != cache.ExportUnknown {
		t.Errorf("made here without an entry: %+v", s)
	}
}
