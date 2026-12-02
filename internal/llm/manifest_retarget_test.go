package llm

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// TestRetargetManifest: every program's path (parts, attention, mass, smaller) is the one given,
// written relative to the new manifest, and the programs are returned once each.
func TestRetargetManifest(t *testing.T) {
	dir := t.TempDir()
	src := filepath.Join(dir, "m-q8.parts.json")
	m := &Manifest{
		Parts:     []PartRecord{{Path: filepath.Join(dir, "m-q8.part1.mlpackage")}, {Path: filepath.Join(dir, "m-q8.part2.mlpackage")}},
		Attention: &PartRecord{Path: filepath.Join(dir, "m-q8.attn.mlpackage")},
		Mass:      &PartRecord{Path: filepath.Join(dir, "m-q8.mass.mlpackage")},
		Smaller:   []PartRecord{{Path: filepath.Join(dir, "m-q8.attn512.mlpackage"), Layers: 3}},
	}
	if err := WriteManifest(src, m); err != nil {
		t.Fatal(err)
	}
	out := filepath.Join(dir, "pkg")
	if err := os.MkdirAll(out, 0o755); err != nil {
		t.Fatal(err)
	}
	dst := filepath.Join(out, "m-q8.parts.json")
	from, err := RetargetManifest(src, dst, func(p string) string {
		return filepath.Join(out, strings.TrimSuffix(filepath.Base(p), ".mlpackage")+".qnn")
	})
	if err != nil {
		t.Fatal(err)
	}
	want := []string{"m-q8.part1.mlpackage", "m-q8.part2.mlpackage", "m-q8.attn.mlpackage", "m-q8.mass.mlpackage", "m-q8.attn512.mlpackage"}
	var got []string
	for _, p := range from {
		got = append(got, filepath.Base(p))
	}
	if !slices.Equal(got, want) {
		t.Fatalf("programs %v, want %v", got, want)
	}
	raw, err := os.ReadFile(dst)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(raw), "mlpackage") || strings.Contains(string(raw), filepath.ToSlash(out)) {
		t.Fatalf("not retargeted, or not relative: %s", raw)
	}
	r, err := ReadManifest(dst)
	if err != nil {
		t.Fatal(err)
	}
	if r.Parts[1].Path != filepath.Join(out, "m-q8.part2.qnn") || r.Smaller[0].Layers != 3 || r.Mass.Path != filepath.Join(out, "m-q8.mass.qnn") {
		t.Fatalf("read back: %+v", r)
	}
}
