package amdtools

import (
	"io/fs"
	"slices"
	"strings"
	"testing"
	"testing/fstest"
)

// TestLMArchCoversModels checks every model of iron_export_lm.py's MODELS has its root (lmRoot),
// and that every module of tools/amd iron_export_lm.py imports (the installs of a model's branch
// of main) is read by some model's export, a flag's or all of them: a branch that starts to import
// a module no model's files reach is caught.
func TestLMArchCoversModels(t *testing.T) {
	b, err := files.ReadFile("iron_export_lm.py")
	if err != nil {
		t.Fatal(err)
	}
	entries := modelsRe.FindAllStringSubmatch(string(b), -1)
	if len(entries) < 10 {
		t.Fatalf("MODELS: %d entries read", len(entries))
	}
	read := map[string]bool{}
	for _, e := range entries {
		if _, ok := lmRoot(e[1]); !ok {
			t.Errorf("no root of %s", e[1])
		}
		for _, p := range LMFiles([]string{e[1]}) {
			read[p] = true
		}
	}
	for _, r := range lmFlags {
		for _, p := range r {
			read[p] = true
		}
	}
	for _, m := range importRe.FindAllStringSubmatch(string(b), -1) {
		p := m[1] + m[2] + ".py"
		if _, err := files.ReadFile(p); err == nil && !read[p] {
			t.Errorf("iron_export_lm.py imports %s, which no model's, flag's or lmCommon's files reach", p)
		}
	}
}

// TestLMClosure follows the imports of the roots (not those of iron_export_lm.py), and takes the
// kernels they name: by name, by a name built from parts, and the headers those include.
func TestLMClosure(t *testing.T) {
	fsys := fstest.MapFS{
		"iron_export_lm.py": {Data: []byte("import iron_a\nimport iron_b\n")},
		"iron_a.py":         {Data: []byte("def f():\n    from iron_c import x\n    import iron_export_lm\n")},
		"iron_b.py":         {Data: []byte("import numpy\nK = 'b.cc'\n")},
		"iron_c.py":         {Data: []byte("src = here / f\"{fmt}_mv.cc\"\n")},
		"kernels/q4_mv.cc":  {Data: []byte("#include \"mv_add.h\"\n#include <aie_api/aie.hpp>\n")},
		"kernels/q8_mv.cc":  {Data: []byte("")},
		"kernels/mv_add.h":  {Data: []byte("")},
		"kernels/b.cc":      {Data: []byte("")},
		"kernels/k.cc":      {Data: []byte("")},
	}
	got := lmClosure(fsys, []string{"iron_export_lm.py", "iron_a.py"})
	if want := []string{"iron_a.py", "iron_c.py", "iron_export_lm.py", "kernels/mv_add.h", "kernels/q4_mv.cc", "kernels/q8_mv.cc"}; !slices.Equal(got, want) {
		t.Errorf("%v, want %v", got, want)
	}
}

// TestKernelsNamed: every kernel of tools/amd is named by some module (kernelsOf), so that none
// changes without changing the keys of the exports that read it.
func TestKernelsNamed(t *testing.T) {
	var sources []string
	var all []string
	fs.WalkDir(files, ".", func(p string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return err
		}
		if strings.HasSuffix(p, ".py") {
			b, _ := files.ReadFile(p)
			sources = append(sources, string(b))
		}
		if strings.HasPrefix(p, "kernels/") {
			all = append(all, p)
		}
		return nil
	})
	named := kernelsOf(files, sources)
	for _, k := range all {
		if !slices.Contains(named, k) {
			t.Errorf("%s: no module names it (by its name, or f\"{...}\" parts that match it)", k)
		}
	}
	if !slices.Contains(named, "kernels/q8_mv.cc") || !slices.Contains(named, "kernels/mv_rows.h") {
		t.Errorf("q8_mv.cc (iron_q4's f\"{fmt}_mv.cc\") or its header not found: %v", named)
	}
}

// TestLMFiles: a Gemma 4 export reads iron_hostple.py, an LFM3 one does not read Gemma 4's, an
// image model's exporter is no one's, --verify adds iron_verify.py, an unknown model is nil.
func TestLMFiles(t *testing.T) {
	g := LMFiles([]string{"gemma4", "--max-seq-len", "4096", "--q4"})
	l := LMFiles([]string{"lfm3", "--q4"})
	if !slices.Contains(g, "iron_hostple.py") || slices.Contains(l, "iron_gemma4.py") || slices.Contains(l, "iron_dit.py") {
		t.Errorf("gemma4 %v\nlfm3 %v", g, l)
	}
	if q := LMFiles([]string{"qwen35", "--verify", "3"}); !slices.Contains(q, "iron_verify.py") {
		t.Errorf("qwen35 --verify: %v", q)
	}
	if LMFiles([]string{"nothing"}) != nil {
		t.Error("an unknown model")
	}
	a, _ := LMHash([]string{"lfm3", "--q4"})
	h, _ := Hash()
	if a == h || a == "" {
		t.Error("lfm3's hash is all of them")
	}
}
