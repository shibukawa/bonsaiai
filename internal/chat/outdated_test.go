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
	cacheHere(t)                  // YuNet's files are pinned (sha256): its recipe asks no source, and nothing else is asked
	withoutExportPins(t, "YuNet") // the recipe's place (a pin's: TestCheckExportsPinned)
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

// withoutExportPins leaves out, for the test, the exports models.yaml pins for model name.
func withoutExportPins(t *testing.T, name string) {
	t.Helper()
	for i := range Catalog {
		if Catalog[i].Name == name {
			m := Catalog[i]
			t.Cleanup(func() { Catalog[i] = m })
			Catalog[i].Pins, Catalog[i].Slots, Catalog[i].RunExports = nil, nil, nil
		}
	}
}

// A pinned export is current; one of the same recipe at an earlier version (an export before
// bonsaiai-dev sources rebrand moved it, of the same key) is outdated, as a run fetches the
// pinned one in its place (staleExport).
func TestCheckExportsPinned(t *testing.T) {
	cacheHere(t)
	ctx := context.Background()
	m, ok := Lookup("YuNet")
	if !ok || len(m.Slots[cache.CoreAITarget]) == 0 {
		t.Skip("YuNet's Core AI exports are not pinned")
	}
	const name = "yunet-r1-fp16-320x256.coreai"
	dir := filepath.Join(ModelDir(m), name)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "model.aimodel"), []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	mm, r := coreAIRecipe(WithModel(ctx, m), dir)
	if r == nil {
		t.Fatal("no recipe for YuNet's export")
	}
	p := placeOf(CoreAIKind, mm, r["target"], r["export"], r)
	if p.pin == nil {
		t.Fatalf("%s is not pinned", name)
	}
	cur := m.Targets[cache.CoreAITarget]
	write := func(v int) shared.Entry {
		t.Helper()
		e := p.entry
		e.Version, e.Target = v, cache.CoreAITarget
		os.Remove(filepath.Join(dir, shared.EntryFile))
		got, err := shared.Describe(dir, e)
		if err != nil {
			t.Fatal(err)
		}
		return got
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

	// the pinned bytes (the pin made to name these)
	e := write(cur)
	for i := range Catalog {
		if Catalog[i].Name == m.Name {
			old := Catalog[i]
			t.Cleanup(func() { Catalog[i] = old })
			slots := map[string]map[string]Pin{}
			for target, byslot := range old.Slots {
				slots[target] = map[string]Pin{}
				for k, pin := range byslot {
					if pin.Export == name {
						pin.Digest = e.Digest()
					}
					slots[target][k] = pin
				}
			}
			Catalog[i].Slots = slots
		}
	}
	if s := state(); s.State != cache.ExportCurrent {
		t.Errorf("the pinned export: %+v", s)
	}
	write(cur - 1)
	if s := state(); s.State != cache.ExportOutdated || s.Have != cur-1 || s.Want != cur || !strings.Contains(s.Why, "version") {
		t.Errorf("an earlier version: %+v", s)
	}
}

// An outdated export that models update let go of (its mark removed, its files left) is fetched
// again over itself: the file the current one has too is taken from it, not downloaded, and
// stays the same file on the disk.
func TestFetchOverOutdated(t *testing.T) {
	cacheHere(t)
	ctx := context.Background()
	m, ok := Lookup("YuNet")
	if !ok {
		t.Skip("no YuNet in the definitions")
	}
	dir := filepath.Join(ModelDir(m), "yunet-r1-fp16-320x256.coreai")
	ctx = WithModel(ctx, m)
	mm, r := coreAIRecipe(ctx, dir)
	if r == nil {
		t.Fatal("no recipe for YuNet's export")
	}
	want := placeOf(CoreAIKind, mm, r["target"], r["export"], r).entry
	weights := strings.Repeat("0123456789abcdef", shared.LinkLeast/16+1)
	put := func(d string, e shared.Entry, hash string) {
		t.Helper()
		for name, body := range map[string]string{"model.aimodel/main.mlirb": weights, "model.aimodel/main.hash": hash} {
			p := filepath.Join(d, filepath.FromSlash(name))
			os.MkdirAll(filepath.Dir(p), 0o755)
			os.Remove(p)
			if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
				t.Fatal(err)
			}
		}
		os.Remove(filepath.Join(d, shared.EntryFile))
		if _, err := shared.Describe(d, e); err != nil {
			t.Fatal(err)
		}
	}
	// the source has the current one
	root := t.TempDir()
	far := shared.Source{Store: shared.Dir{Name: "far", Root: root}, Writeback: true}
	made := filepath.Join(t.TempDir(), filepath.Base(dir))
	put(made, want, "new")
	if err := shared.PutEntry(ctx, far, made); err != nil {
		t.Fatal(err)
	}
	// a server, not the folder: a folder's files would be linked from it, whatever is here
	gets := &countGets{Dir: far.Store.(shared.Dir)}
	shared.SetSources([]shared.Source{{Store: gets}}, false)
	t.Cleanup(func() { shared.SetSources(nil, true) })

	// here: one of the version before, whole
	old := want
	old.Version = want.Version - 1
	put(dir, old, "old")
	if err := cache.WriteDone(dir+".done", dir); err != nil {
		t.Fatal(err)
	}
	before, err := os.Stat(filepath.Join(dir, "model.aimodel", "main.mlirb"))
	if err != nil {
		t.Fatal(err)
	}
	// let go of (cachecmd.RemoveExportsCmd with Marks)
	if err := os.Remove(dir + ".done"); err != nil {
		t.Fatal(err)
	}
	if !coreAIShares.Fetch(coreAIShares{}, ctx, dir) {
		t.Fatal("the current export was not fetched over the outdated one")
	}
	e, err := shared.ReadEntry(dir)
	if err != nil || e.Version != want.Version {
		t.Fatalf("the export here after the fetch: version %d (%v), want %d", e.Version, err, want.Version)
	}
	if err := shared.Verify(dir, true); err != nil {
		t.Fatal(err)
	}
	after, _ := os.Stat(filepath.Join(dir, "model.aimodel", "main.mlirb"))
	if !os.SameFile(before, after) {
		t.Error("the weights that did not change are another file: downloaded again")
	}
	if gets.whole != 0 {
		t.Errorf("%d objects were downloaded whole, want none (the frame of the changed file alone)", gets.whole)
	}
	if gets.spans == 0 {
		t.Error("no span of the pack was read for the file that changed")
	}
}

// countGets is a folder source that counts the objects got whole and the spans.
type countGets struct {
	shared.Dir
	whole, spans int
}

func (c *countGets) Get(ctx context.Context, key, dst string, bar func(done, total int64)) (int64, error) {
	c.whole++
	return c.Dir.Get(ctx, key, dst, bar)
}

func (c *countGets) GetRange(ctx context.Context, key string, offset, n int64, dst string, bar func(done, total int64)) error {
	c.spans++
	return c.Dir.GetRange(ctx, key, offset, n, dst, bar)
}
