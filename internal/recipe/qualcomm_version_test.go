package recipe

import (
	"os"
	"strings"
	"testing"
)

const qualcommVersionsFile = "testdata/qualcomm-versions.txt"

// A model's packages for the Hexagon NPU, their recipe's qualcomm.convert, the calibration or the
// Go code that writes their programs (QualcommCode) changed under the same version would be taken
// for the packages of before (their folder stays vN): testdata/qualcomm-versions.txt holds what
// each version is (its QualcommFingerprint and the CodeHash of its code), and a change asks for a
// new version. go test ./internal/recipe -run TestQualcommVersions -update writes it after the
// version is raised (docs/model-recipes.md).
func TestQualcommVersions(t *testing.T) {
	f, err := Builtin()
	if err != nil {
		t.Fatal(err)
	}
	var lines []string
	now := map[string][]string{}
	for _, name := range f.sortedModels() {
		v := f.QualcommVersion(name)
		if v == 0 {
			continue
		}
		code, err := CodeHash("../..", f.QualcommCode(name))
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		row := []string{name, itoa(v), f.QualcommFingerprint(name), code}
		lines = append(lines, strings.Join(row, " "))
		now[name] = row
	}
	if *update {
		body := "# model, version of its packages for the Hexagon NPU (model-recipes.yaml qualcomm.version), QualcommFingerprint, CodeHash: written by\n# go test ./internal/recipe -run TestQualcommVersions -update\n" + strings.Join(lines, "\n") + "\n"
		if err := os.WriteFile(qualcommVersionsFile, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
		return
	}
	raw, err := os.ReadFile(qualcommVersionsFile)
	if err != nil {
		t.Fatal(err)
	}
	was := map[string][]string{}
	for _, l := range strings.Split(string(raw), "\n") {
		if f := strings.Fields(l); len(f) == 4 && !strings.HasPrefix(l, "#") {
			was[f[0]] = f
		}
	}
	const bump = "raise models.%s.qualcomm.version, then go test ./internal/recipe -run TestQualcommVersions -update"
	for _, name := range f.sortedModels() {
		got, ok := now[name]
		if !ok {
			continue
		}
		w, ok := was[name]
		switch {
		case !ok:
			t.Errorf("%s: no line in %s (go test ./internal/recipe -run TestQualcommVersions -update)", name, qualcommVersionsFile)
		case w[1] == got[1] && w[2] != got[2]:
			t.Errorf("%s: its qualcomm.convert or the calibration changed under version %s: "+bump, name, got[1], name)
		case w[1] == got[1] && w[3] != got[3]:
			t.Errorf("%s: the code that writes its packages (%s) changed under version %s: "+bump, name, strings.Join(f.QualcommCode(name), " "), got[1], name)
		case w[1] != got[1] && atoi(w[1]) >= atoi(got[1]):
			t.Errorf("%s: version %s, was %s: a recipe's version only goes up", name, got[1], w[1])
		case w[1] != got[1]:
			t.Errorf("%s: version %s is new: go test ./internal/recipe -run TestQualcommVersions -update", name, got[1])
		}
	}
}

// The calibration's values left out are bonsaiai's; a layer cannot write qualcomm's.
func TestQualcommRecipe(t *testing.T) {
	f, err := Builtin()
	if err != nil {
		t.Fatal(err)
	}
	if c := f.QualcommCalibration(); c.Tokens <= 0 || c.Margin < 1 {
		t.Errorf("calibration %+v", c)
	}
	if _, err := DecodeLayer("mine", []byte("version: 1\nqualcomm:\n  calibration: {margin: 3}\n")); err == nil {
		t.Error("a layer's qualcomm read")
	}
	if _, err := Parse("bad", []byte("version: 1\nqualcomm:\n  calibration: {margin: 0.5}\n")); err == nil {
		t.Error("a margin under 1 read")
	}
	// the packages are compiled for the Snapdragon X's and X2's HTPs, each with a version of QAIRT
	if got := f.QualcommArchs(); len(got) != 2 || got[0] != "v73" || got[1] != "v81" {
		t.Errorf("archs %v", got)
	}
	for _, a := range f.QualcommArchs() {
		if p, ok := f.QualcommPrebuildOf(a); !ok || p.QAIRT == "" || p.VTCM == 0 {
			t.Errorf("%s: %+v", a, p)
		}
	}
	for _, bad := range []string{"x81: {qairt: 2.41.0.251128}", "v81: {vtcm: 8}", "v81: {qairt: 2.41.0.251128, vtcm: -1}"} {
		if _, err := Parse("bad", []byte("version: 1\nqualcomm:\n  prebuild:\n    "+bad+"\n")); err == nil {
			t.Errorf("%s read", bad)
		}
	}
	other, err := Parse("other", []byte("version: 1\nqualcomm:\n  prebuild:\n    v81: {qairt: 2.40.0.251030, vtcm: 8}\n"))
	if err != nil {
		t.Fatal(err)
	}
	if other.QualcommFingerprint("LFM3-1.7B") == (&File{}).QualcommFingerprint("LFM3-1.7B") {
		t.Error("qualcomm.prebuild is not in the fingerprint")
	}
	l, err := DecodeLayer("mine", []byte("version: 1\nmodels:\n  LFM3-1.7B:\n    qualcomm:\n      convert: {format: fp16}\n"))
	if err != nil {
		t.Fatal(err)
	}
	m := f.Over(l)
	if got := m.QualcommConvertOf("LFM3-1.7B")["format"]; got != "fp16" {
		t.Errorf("a layer's format: %v", got)
	}
	if m.QualcommFingerprint("LFM3-1.7B") == f.QualcommFingerprint("LFM3-1.7B") || m.QualcommVersion("LFM3-1.7B") != f.QualcommVersion("LFM3-1.7B") {
		t.Error("a layer's format is not in the fingerprint, or changed the version")
	}
}
