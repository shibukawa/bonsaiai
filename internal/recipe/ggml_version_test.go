package recipe

import (
	"maps"
	"os"
	"slices"
	"strings"
	"testing"

	ggmltools "github.com/shibukawa/bonsaiai/tools/ggml"
)

const ggmlVersionsFile = "testdata/ggml-versions.txt"

// A model's ggml-hexagon package made otherwise under the same version (its qualcomm.ggml or the
// scripts of tools/ggml changed) would be taken for the one of before: testdata/ggml-versions.txt
// holds what each version is, and a change asks for a new version (go test ./internal/recipe
// -run TestGGMLVersions -update after raising it).
func TestGGMLVersions(t *testing.T) {
	f, err := Builtin()
	if err != nil {
		t.Fatal(err)
	}
	tools := ggmltools.Hash()
	var lines []string
	now := map[string][]string{}
	for _, name := range f.sortedModels() {
		g := f.QualcommGGMLOf(name)
		if g == nil {
			continue
		}
		row := []string{name, itoa(g.Version), f.GGMLFingerprint(name), tools}
		lines = append(lines, strings.Join(row, " "))
		now[name] = row
		// its packages quantized again (qualcomm.ggml.requant), each a version of its own
		for _, rn := range slices.Sorted(maps.Keys(g.Requant)) {
			key := name + "/" + rn
			row := []string{key, itoa(g.Requant[rn].Version), f.GGMLRequantFingerprint(name, rn, ggmltools.CalibrationHash()), tools}
			lines = append(lines, strings.Join(row, " "))
			now[key] = row
		}
	}
	if *update {
		body := "# model, version of its ggml-hexagon package (model-recipes.yaml qualcomm.ggml.version), GGMLFingerprint, tools/ggml's hash: written by\n# go test ./internal/recipe -run TestGGMLVersions -update\n" + strings.Join(lines, "\n") + "\n"
		if err := os.WriteFile(ggmlVersionsFile, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
		return
	}
	raw, err := os.ReadFile(ggmlVersionsFile)
	if err != nil {
		t.Fatal(err)
	}
	was := map[string][]string{}
	for _, l := range strings.Split(string(raw), "\n") {
		if f := strings.Fields(l); len(f) == 4 && !strings.HasPrefix(l, "#") {
			was[f[0]] = f
		}
	}
	const bump = "raise models.%s.qualcomm.ggml.version (MODEL/NAME: its requant.NAME.version), then go test ./internal/recipe -run TestGGMLVersions -update"
	for name, got := range now {
		w, ok := was[name]
		switch {
		case !ok:
			t.Errorf("%s: no line in %s (go test ./internal/recipe -run TestGGMLVersions -update)", name, ggmlVersionsFile)
		case w[1] == got[1] && (w[2] != got[2] || w[3] != got[3]):
			t.Errorf("%s: its qualcomm.ggml or tools/ggml changed under version %s: "+bump, name, got[1], name)
		case w[1] != got[1] && atoi(w[1]) >= atoi(got[1]):
			t.Errorf("%s: version %s, was %s: a recipe's version only goes up", name, got[1], w[1])
		case w[1] != got[1]:
			t.Errorf("%s: version %s is new: go test ./internal/recipe -run TestGGMLVersions -update", name, got[1])
		}
	}
}
