package amdtools

import (
	"io/fs"
	"regexp"
	"slices"
	"strings"
	"testing"
	"testing/fstest"
)

// TestLMArchCoversModels checks that iron_export_lm.py names no model: every module of tools/amd it
// imports is lmCommon's or a flag's (lmFlags), and no model's name is in it, so that a change for
// one model changes no other model's LMHash. A model is its MODULE:NAME (lmRoot).
func TestLMArchCoversModels(t *testing.T) {
	b, err := files.ReadFile("iron_export_lm.py")
	if err != nil {
		t.Fatal(err)
	}
	known := slices.Clone(lmCommon)
	for _, r := range lmFlags {
		known = append(known, r...)
	}
	for _, m := range importRe.FindAllStringSubmatch(string(b), -1) {
		p := m[1] + m[2] + ".py"
		if _, err := files.ReadFile(p); err == nil && !slices.Contains(known, p) {
			t.Errorf("iron_export_lm.py imports %s, which is no module of lmCommon or of a flag: a model's module is its MODULE:NAME", p)
		}
	}
	for _, m := range regexp.MustCompile(`(?i)\b(gemma|lfm|qwen|gpt-?oss|bailing|plamo|ouro)\w*`).FindAllString(codeOf(string(b)), -1) {
		t.Errorf("iron_export_lm.py names %s in its code: a model's own is its module's (its hooks)", m)
	}
	if r, ok := lmRoot("iron_qwen3:Qwen2"); r != "iron_qwen3.py" || !ok {
		t.Errorf("lmRoot(iron_qwen3:Qwen2) %q %v", r, ok)
	}
	if r, ok := lmRoot("iron.applications.gemma4.model:Gemma4"); r != "" || !ok {
		t.Errorf("lmRoot of IRON's own module %q %v", r, ok)
	}
	if _, ok := lmRoot("qwen3"); ok {
		t.Error("lmRoot(qwen3): no MODULE:NAME")
	}
}

// codeOf is a Python source without its comments and docstrings ("""...""").
func codeOf(src string) string {
	src = regexp.MustCompile(`(?s)""".*?"""`).ReplaceAllString(src, "")
	return regexp.MustCompile(`(?m)#.*$`).ReplaceAllString(src, "")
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
	g := LMFiles([]string{"iron_gemma4:Gemma4Tail", "--max-seq-len", "4096", "--q4"})
	l := LMFiles([]string{"iron_lfm3:Lfm3", "--q4"})
	if !slices.Contains(g, "iron_hostple.py") || slices.Contains(l, "iron_gemma4.py") || slices.Contains(l, "iron_dit.py") {
		t.Errorf("gemma4 %v\nlfm3 %v", g, l)
	}
	if q := LMFiles([]string{"iron_qwen35:Qwen35", "--verify", "3"}); !slices.Contains(q, "iron_verify.py") {
		t.Errorf("qwen35 --verify: %v", q)
	}
	if LMFiles([]string{"nothing"}) != nil {
		t.Error("an unknown model")
	}
	a, _ := LMHash([]string{"iron_lfm3:Lfm3", "--q4"})
	h, _ := Hash()
	if a == h || a == "" {
		t.Error("lfm3's hash is all of them")
	}
}
