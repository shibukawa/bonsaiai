package chat

import (
	"context"
	"maps"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/recipe"
	shared "github.com/shibukawa/bonsaiai/internal/store"
)

// A recipe keyed by the model's files (amd.key: source) needs them pinned: without models.yaml's
// sha256 its key would not change with a new release of the same file name.
func TestSourceKeyedPinned(t *testing.T) {
	f, err := recipe.Builtin()
	if err != nil {
		t.Fatal(err)
	}
	n := 0
	for _, m := range Catalog {
		if m.Recipe == "" || !f.AMDKeysSource(m.Recipe) {
			continue
		}
		n++
		if len(m.SHA256) == 0 {
			t.Errorf("%s: its recipe for AMD's NPU is keyed by its files (model-recipes.yaml amd.key: source), and models.yaml pins none (sha256)", m.Name)
		}
		if m.File != "" && !pinsFile(m, m.File) {
			t.Errorf("%s: models.yaml pins no sha256 of its file %s", m.Name, m.File)
		}
	}
	if n == 0 {
		t.Error("no recipe keyed by the model's files (Anima's)")
	}
}

// pinsFile reports whether m's sha256 has file (by its name, under any folder).
func pinsFile(m Model, file string) bool {
	for f := range m.SHA256 {
		if f == file || strings.HasSuffix(f, "/"+file) {
			return true
		}
	}
	return false
}

// unpinned drops model name's pins of the definitions while the test runs: what is fetched or
// stale without a pin (with one of the files, pinApplies, the pinned export is taken).
func unpinned(t *testing.T, name string) {
	t.Helper()
	for i := range Catalog {
		if Catalog[i].Name == name {
			was := Catalog[i].Pins
			Catalog[i].Pins = nil
			t.Cleanup(func() { Catalog[i].Pins = was })
		}
	}
}

// release is m as models.yaml would give an earlier release of it: another file and digest.
func release(m Model, file, digest string) Model {
	m.SHA256 = maps.Clone(m.SHA256)
	for f := range m.SHA256 {
		if strings.HasSuffix(f, "/"+m.File) {
			delete(m.SHA256, f)
			m.SHA256[strings.TrimSuffix(f, m.File)+file] = digest
		}
	}
	m.File = file
	return m
}

// An export of a recipe keyed by the model's files: its key and folder change with the files
// models.yaml gives, those of the other exports made by hand do not.
func TestImportedRecipeKeyedBySource(t *testing.T) {
	unpinned(t, "Anima-Turbo")
	m, ok := Lookup("Anima-Turbo")
	if !ok {
		t.Fatal("no Anima-Turbo")
	}
	name := "anima-turbo.amd-npu2"
	r := ImportedRecipe(m, cache.AMDTarget, name)
	if r["data"] == "" || r["file"] != m.File || r["source"] == "" || !strings.Contains(r["args"], "--dit-mlp bfp16") {
		t.Fatalf("not keyed by the files: %v", r)
	}
	for f, d := range m.SHA256 {
		if r["sha256:"+f] != strings.ToLower(d) {
			t.Errorf("sha256:%s: %q", f, r["sha256:"+f])
		}
	}
	old := release(m, "anima-turbo-v0.9.safetensors", strings.Repeat("ab", 32))
	ro := ImportedRecipe(old, cache.AMDTarget, name)
	if ro["data"] == r["data"] {
		t.Fatal("another release, the same data")
	}
	e := PlaceEntry(ImportKind, m, cache.AMDTarget, name, r)
	eo := PlaceEntry(ImportKind, old, cache.AMDTarget, name, ro)
	if e.Key == eo.Key || e.Path == eo.Path {
		t.Fatalf("two releases in one place: %s, %s", e.Path, eo.Path)
	}
	v := m.Targets[cache.AMDTarget]
	if want := "/v" + strconv.Itoa(v) + "-" + r["data"][:8]; !strings.HasSuffix(e.Path, want) || e.Version != v {
		t.Errorf("path %s (version %d), want .../%s of version %d", e.Path, e.Version, want, v)
	}

	// the others are keyed by their name alone, as before
	d, ok := Lookup("DA3-SMALL")
	if !ok {
		t.Fatal("no DA3-SMALL")
	}
	got := ImportedRecipe(d, cache.AMDTarget, "da3-small.amd-npu2")
	if want := map[string]string{"model": d.Name, "target": cache.AMDTarget, "export": "da3-small.amd-npu2", "made": "by hand (bonsaiai-dev cache import)"}; !maps.Equal(got, want) {
		t.Errorf("DA3-SMALL: %v, want %v", got, want)
	}
}

// A model's new release in models.yaml: the export of the release before here is stale, the
// sources' is not taken, and the new one's is fetched (put by its maker in a folder of its own).
func TestSourceKeyedNewRelease(t *testing.T) {
	ctx := context.Background()
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)    // the home on Windows
	t.Setenv(shared.HubEnv, "false") // not the hub of the built-in models.yaml's pins
	share := t.TempDir()
	if _, err := withSources(t, []string{"file://" + filepath.ToSlash(share) + "?writeback=true"}); err != nil {
		t.Fatal(err)
	}
	unpinned(t, "Anima-Turbo")
	m, ok := Lookup("Anima-Turbo")
	if !ok {
		t.Fatal("no Anima-Turbo")
	}
	old := release(m, "anima-turbo-v0.9.safetensors", strings.Repeat("ab", 32))
	name := "anima-turbo.amd-npu2"
	put := func(of Model, by string) {
		t.Helper()
		dir := filepath.Join(t.TempDir(), name)
		os.MkdirAll(dir, 0o755)
		os.WriteFile(filepath.Join(dir, "manifest.json"), []byte(by), 0o644)
		if _, err := shared.Describe(dir, PlaceEntry(ImportKind, of, cache.AMDTarget, name, ImportedRecipe(of, cache.AMDTarget, name))); err != nil {
			t.Fatal(err)
		}
		if err := shared.PutEntry(ctx, shared.Sources()[0], dir); err != nil {
			t.Fatal(err)
		}
	}
	// the release before, here (fetched when it was the definitions') and in the source
	put(old, "old")
	here := filepath.Join(AMDRoot(), name)
	if !fetchImported(ctx, old, here, nil) || read(t, filepath.Join(here, "manifest.json")) != "old" {
		t.Fatal("the release before not fetched")
	}
	if !staleDefined(here) {
		t.Error("the release before here: not stale")
	}
	if d := AMDNamed(ctx, m, []string{name}, isDirectory, nil); d != "" {
		t.Fatalf("the release before taken: %s (%s)", d, read(t, filepath.Join(d, "manifest.json")))
	}
	// the new release in the source, beside the one before
	put(m, "new")
	d := AMDNamed(ctx, m, []string{name}, isDirectory, nil)
	if d != here || read(t, filepath.Join(d, "manifest.json")) != "new" {
		t.Fatalf("the new release: %q", d)
	}
	if staleDefined(here) {
		t.Error("the new release here: stale")
	}
	if es, _ := shared.ListEntries(ctx, shared.Sources()[0]); len(es) != 2 {
		t.Errorf("the source holds %v, want both releases", es)
	}

	// an entry of before the key held the files (its name alone) is stale too
	e, err := shared.ReadEntry(here)
	if err != nil {
		t.Fatal(err)
	}
	e.Recipe = map[string]string{"model": m.Name, "target": cache.AMDTarget, "export": name, "made": "by hand (bonsaiai-dev cache import)", "kind": ImportKind}
	if err := shared.WriteEntry(here, e); err != nil {
		t.Fatal(err)
	}
	if !staleDefined(here) {
		t.Error("an entry keyed by the name alone: not stale")
	}
}

// An export made by hand (no entry.json) by a model's name is taken only when its dit_blocks was
// exported from the model's file: one of a release before is not.
func TestOfModelFile(t *testing.T) {
	m := Model{Name: "Anima-Turbo", File: "anima-turbo-v1.2.safetensors"}
	graph := func(meta string) string {
		dir := filepath.Join(t.TempDir(), "dit_blocks")
		os.MkdirAll(dir, 0o755)
		man := `{"version":1,"kind":"graph","graph":{"elf":"x.elf","kernels":[{}]},"meta":` + meta + `}`
		if err := os.WriteFile(filepath.Join(dir, "manifest.json"), []byte(man), 0o644); err != nil {
			t.Fatal(err)
		}
		return dir
	}
	for _, c := range []struct {
		meta string
		want bool
	}{
		{`{"checkpoint":"anima-turbo-v1.2.safetensors"}`, true},
		{`{"checkpoint":"anima-turbo-v1.1.safetensors"}`, false},
		{`{"config":{}}`, true}, // names none
	} {
		if got := OfModelFile(m, graph(c.meta)); got != c.want {
			t.Errorf("%s: %v", c.meta, got)
		}
	}
	if !OfModelFile(m, filepath.Join(t.TempDir(), "none")) {
		t.Error("no graph: refused")
	}
}

// The files AMD's prepare downloads for Anima are those models.yaml pins, each in its
// repository: the release models.yaml names, with no file name in the code.
func TestPinnedFilesAnima(t *testing.T) {
	for _, name := range []string{"Anima-Turbo", "Anima-Aesthetic"} {
		m, ok := Lookup(name)
		if !ok {
			t.Fatalf("no %s", name)
		}
		got := map[File]bool{}
		for _, f := range PinnedFiles(m) {
			got[f] = true
		}
		for _, want := range []File{
			{m.Source(), "split_files/diffusion_models/" + m.File},
			{m.Source(), "split_files/text_encoders/qwen_3_06b_base.safetensors"},
			{m.With["diffusers"], "vae/config.json"},
			{m.With["diffusers"], "vae/diffusion_pytorch_model.safetensors"},
			{m.With["diffusers"], "tokenizer/tokenizer.json"},
			{m.With["diffusers"], "t5_tokenizer/tokenizer.json"},
		} {
			if !got[want] {
				t.Errorf("%s: no %v in %v", name, want, PinnedFiles(m))
			}
		}
		if len(got) != 6 {
			t.Errorf("%s: %d files: %v", name, len(got), PinnedFiles(m))
		}
	}
}

// A pin of a model whose exports are keyed by its files is taken only for those files: its folder
// vN-DATA ends in their digest (pinApplies), as a pin of another version is not taken.
func TestPinApplies(t *testing.T) {
	data := "11308638aabbccdd"
	for _, c := range []struct {
		at   string
		v    int
		data string
		want bool
	}{
		{"v4-11308638", 4, data, true},
		{"v4-e0d762e0", 4, data, false}, // an earlier release's
		{"v3", 4, data, false},          // an earlier version's
		{"v3", 3, "", true},             // a recipe not keyed by the files
		{"v4", 5, "", false},
	} {
		if got := pinApplies(Pin{At: c.at}, c.v, c.data); got != c.want {
			t.Errorf("%s at version %d (data %q): %v", c.at, c.v, c.data, got)
		}
	}
}

// Every pin of a model whose exports are keyed by its files is of them (bonsaiai-dev models pin
// after a new release in models.yaml): one of an earlier release is never taken.
func TestSourceKeyedPinsOfData(t *testing.T) {
	for _, m := range Catalog {
		for target, pins := range m.Pins {
			for export, p := range pins {
				data := ImportedRecipe(m, target, export)["data"]
				if data != "" && !pinApplies(p, m.Targets[target], data) {
					t.Errorf("%s: %s %s is pinned at %s, not of its files of models.yaml (v%d-%s): bonsaiai-dev models pin %s",
						m.Name, target, export, p.At, m.Targets[target], data[:8], m.Name)
				}
			}
		}
	}
}
