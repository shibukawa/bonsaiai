package chat

import (
	"context"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/recipe"
	shared "github.com/shibukawa/bonsaiai/internal/store"
)

// withoutRecipe is m with nothing its recipe gave it (applyRecipe): what a run has when it reads
// no model-recipes.yaml (docs/design/self-contained-exports.md).
func withoutRecipe(m Model) Model {
	m.Recipe, m.AMDExport, m.Targets = "", nil, nil
	vs := map[int]Variant{}
	for gb, v := range m.Variants {
		v.AMDExport = nil
		vs[gb] = v
	}
	m.Variants = vs
	return m
}

// machines are the memories m runs as: its machine and each variant's.
func machines(m Model) []int {
	out := []int{max(m.Machine, 1)}
	for gb := range m.Variants {
		out = append(out, gb)
	}
	slices.Sort(out)
	return out
}

// Every model that pins exports for AMD's NPU names the one each machine runs (AMDRunName) with
// no recipe, of those it pins; for a chat model it is the one its recipe makes for that memory
// (AMDExportDir), so that models.yaml's export says what the recipe would. So on a machine of
// each generation (cache.AMDTarget): XDNA 1's run LFM3-1.7B.amd-npu1-q4-c64512.
func TestAMDRunNames(t *testing.T) {
	for _, target := range []string{cache.AMDXDNA2Target, cache.AMDXDNA1Target} {
		t.Run(target, func(t *testing.T) {
			defer cache.SetAMDTarget(target)()
			testAMDRunNames(t)
		})
	}
	defer cache.SetAMDTarget(cache.AMDXDNA1Target)()
	m, ok := Lookup("LFM3-1.7B")
	if !ok {
		t.Fatal("no LFM3-1.7B")
	}
	if got := AMDRunName(withoutRecipe(m)); got != "LFM3-1.7B.amd-npu1-q4-c64512" {
		t.Errorf("LFM3-1.7B on XDNA 1 runs %q", got)
	}
}

func testAMDRunNames(t *testing.T) {
	n := 0
	for _, m := range Catalog {
		if len(m.Pins[cache.AMDTarget]) == 0 {
			continue
		}
		n++
		bare := withoutRecipe(m)
		for _, gb := range machines(m) {
			got := AMDRunName(bare.On(gb))
			if len(m.AMDExport) == 0 {
				// the other kinds name their exports in code (NAME.amd-npu2 in lower case, the
				// sizes'...): only the chat models' names are the recipe's
				continue
			}
			want := filepath.Base(AMDExportDir(m.On(gb)))
			if got != want {
				t.Errorf("%s on %d GB: runs %q with no recipe, its recipe makes %s (models.yaml export.%s: %v)", m.Name, gb, got, want, cache.AMDTarget, pinnedNames(m))
			}
			if _, ok := m.Pins[cache.AMDTarget][got]; !ok {
				t.Errorf("%s on %d GB: %s is not pinned", m.Name, gb, got)
			}
			if !HasAMDForm(bare.On(gb)) {
				t.Errorf("%s on %d GB: no form for AMD's NPU with no recipe", m.Name, gb)
			}
		}
	}
	if n == 0 {
		t.Fatal("no model pins an export for AMD's NPU")
	}
}

// A run takes the export models.yaml pins from a source by its name and pin, with no recipe (an
// empty one: the model is in none), and an export here of other bytes under that name is stale
// and fetched again, whatever version the recipe would give.
func TestAMDPinnedWithoutRecipe(t *testing.T) {
	ctx := context.Background()
	t.Setenv(cache.RootEnv, t.TempDir())
	share := t.TempDir()
	if _, err := withSources(t, []string{"file://" + filepath.ToSlash(share)}); err != nil {
		t.Fatal(err)
	}
	name := "my-amd.amd-npu2-q4"
	made := filepath.Join(t.TempDir(), name)
	os.MkdirAll(made, 0o755)
	os.WriteFile(filepath.Join(made, "manifest.json"), []byte("pinned"), 0o644)
	e, err := shared.Describe(made, shared.Entry{Kind: "iron-lm", Model: "my-amd", Target: cache.AMDTarget, Version: 3,
		Path: shared.EntryPath("my-amd", cache.AMDTarget, name, "v3"), Recipe: map[string]string{"model": "my-amd"}})
	if err != nil {
		t.Fatal(err)
	}
	if err := shared.PutEntry(ctx, shared.Sources()[0], made); err != nil {
		t.Fatal(err)
	}
	defs := "version: 1\nmodels:\n  my-amd:\n    kind: chat\n    from: hf:someone/my-amd\n    license: {id: mit, url: \"https://example.com\", class: open}\n    exports:\n      amd-xdna2:\n        " + name + ": v3 " + e.Digest() + "\n"
	if _, err := withSources(t, []string{"file://" + filepath.ToSlash(share)}, defs); err != nil {
		t.Fatal(err)
	}
	was, _ := recipe.Get()
	recipe.Set(&recipe.File{Version: 1})
	t.Cleanup(func() { recipe.Set(was) })
	m, ok := Lookup("my-amd")
	if !ok {
		t.Fatal("no my-amd")
	}
	if got := AMDRunName(m); got != name || !HasAMDForm(m) {
		t.Fatalf("runs %q", got)
	}
	d, err := AMDExportOf(ctx, m, nil)
	if err != nil || read(t, filepath.Join(d, "manifest.json")) != "pinned" {
		t.Fatalf("AMDExportOf: %q %v", d, err)
	}
	// other bytes here under its name: stale, and the pinned ones fetched again
	os.WriteFile(filepath.Join(d, "manifest.json"), []byte("other"), 0o644)
	other, err := shared.Describe(d, shared.Entry{Kind: "iron-lm", Model: "my-amd", Target: cache.AMDTarget, Version: 9, Recipe: map[string]string{"model": "my-amd"}})
	if err != nil {
		t.Fatal(err)
	}
	if other.Digest() == e.Digest() || !staleDefined(d) {
		t.Fatal("an export of other bytes than the pin's not stale")
	}
	if d, err = AMDPinned(ctx, m, name, isExport, nil); err != nil || read(t, filepath.Join(d, "manifest.json")) != "pinned" {
		t.Fatalf("AMDPinned: %q %v", d, err)
	}
	if parts := AMDPinnedParts(ctx, m, name, isExport); len(parts) != 1 || !parts[0].Here {
		t.Errorf("parts %+v", parts)
	}
}

// A reader of AMD's or Apple's NPU (no source written back to) reads no recipes: its definitions
// have none merged (no recipe, no AMD arguments, no versions of the recipes'), and still name the
// export each machine runs (AMDRunName). A builder, another NPU, or AlwaysRecipes reads them.
func TestReaderReadsNoRecipes(t *testing.T) {
	defer func(f func() string) { HereVendor = f }(HereVendor)
	recipesInTests = false
	defer func() { recipesInTests = true }()
	reader := []shared.Source{{Store: nil}}
	builder := []shared.Source{{Writeback: true}}
	for _, c := range []struct {
		vendor  string
		sources []shared.Source
		always  bool
		want    bool
	}{{"amd", reader, false, false}, {"apple", nil, false, false}, {"amd", builder, false, true}, {"intel", reader, false, true}, {"qualcomm", nil, false, true}, {"amd", reader, true, true}} {
		HereVendor = func() string { return c.vendor }
		AlwaysRecipes = c.always
		if got := runsRecipes(c.sources); got != c.want {
			t.Errorf("%s, %d sources (writeback %v), always %v: reads the recipes %v", c.vendor, len(c.sources), len(c.sources) > 0 && c.sources[0].Writeback, c.always, got)
		}
	}
	AlwaysRecipes = false

	HereVendor = func() string { return "amd" }
	if _, err := withSources(t, nil); err != nil {
		t.Fatal(err)
	}

	f, _ := recipe.Get()
	if len(f.Models) != 0 {
		t.Errorf("a reader's recipes: %d models", len(f.Models))
	}
	n := 0
	for _, m := range Catalog {
		if m.Recipe != "" || len(m.AMDExport) > 0 || m.Targets[cache.AMDTarget] != 0 {
			t.Errorf("%s: recipe %q, AMD arguments %v, version %d on a reader", m.Name, m.Recipe, m.AMDExport, m.Targets[cache.AMDTarget])
		}
		for _, gb := range machines(m) {
			if len(m.Pins[cache.AMDTarget]) > 0 && m.DeviceFor("amd") != "cpu" && AMDRunName(m.On(gb)) == "" && len(m.Pins[cache.AMDTarget]) == 1 {
				t.Errorf("%s on %d GB: no export", m.Name, gb)
			}
		}
		n++
	}
	if n == 0 || len(ChipLimits) == 0 {
		t.Fatalf("%d models, chips %v", n, ChipLimits)
	}
}
