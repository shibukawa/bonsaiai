package llm

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/cache"
)

// TestBuildRecord checks that an export made here gets its Build when marked whole: what its
// conversion recorded (AddBuild) kept, the rest from BuildOf; that one with an entry.json (taken
// from a source) is left as it came; and that a run reads the nearest record and refuses another
// version of it.
func TestBuildRecord(t *testing.T) {
	was := BuildOf
	t.Cleanup(func() { BuildOf = was })
	BuildOf = func(string) *Build {
		return &Build{Slot: "640x480", Convert: map[string]any{"format": "fp16", "group": 5.0}, Prebuilt: &BuildPrebuilt{Archs: []string{"h14g"}}}
	}
	dir := t.TempDir()
	export := filepath.Join(dir, "m.coreai")
	part := filepath.Join(export, "504x504")
	if err := os.MkdirAll(filepath.Join(part, "vit.aimodel"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := AddBuild(part, func(b *Build) {
		b.SetConvert("format", "lut8")
		b.Parts = map[string]BuildPart{"head": {Format: "fp16"}}
	}); err != nil {
		t.Fatal(err)
	}
	if err := cache.WriteDone(part+".done", part); err != nil {
		t.Fatal(err)
	}
	b, err := ReadBuildOf(filepath.Join(part, "vit.aimodel"))
	if err != nil {
		t.Fatal(err)
	}
	if b.Slot != "640x480" || b.String("format") != "lut8" || b.PartFormat("head") != "fp16" || b.PartFormat("vit") != "lut8" {
		t.Errorf("build %+v", b)
	}
	if n, ok := b.Int("group"); !ok || n != 5 || !b.Prebuilt.Taken("vit", "h14g", false) || b.Prebuilt.Taken("vit", "h13g", false) {
		t.Errorf("group %d %v, prebuilt %+v", n, ok, b.Prebuilt)
	}
	// any takes every arch's, but not a program left to the device there
	p := &BuildPrebuilt{Archs: []string{"h14g"}, Device: map[string][]string{"h13g": {"attn"}}}
	if !p.Taken("vit", "h13g", true) || p.Taken("attn", "h13g", true) || !p.Taken("attn", "h14g", false) {
		t.Errorf("any: %+v", p)
	}
	fetched := filepath.Join(dir, "f.coreai")
	os.MkdirAll(fetched, 0o755)
	os.WriteFile(filepath.Join(fetched, "entry.json"), []byte("{}"), 0o644)
	if err := cache.WriteDone(fetched+".done", fetched); err != nil {
		t.Fatal(err)
	}
	if _, err := ReadBuild(fetched); err != ErrNoBuild {
		t.Errorf("a fetched export got a build record: %v", err)
	}
	os.WriteFile(filepath.Join(fetched, BuildFile), []byte(`{"version": 99}`), 0o644)
	if _, err := ReadBuild(fetched); err == nil {
		t.Error("a build record of another version was read")
	}
}
