package chat

import (
	"context"
	"os"
	"path/filepath"
	"slices"
	"testing"

	shared "github.com/shibukawa/bonsaiai/internal/store"
)

// TestExportPrograms groups an entry's files by their programs, with their functions, and the
// other files last.
func TestExportPrograms(t *testing.T) {
	p := ExportPlan{Found: true, Entry: shared.Entry{Files: []shared.File{
		{Path: "dit_double_2.aimodel/main.mlirb", Size: 500},
		{Path: "dit_double_2.aimodel/bonsaiai-io-s1024x1024.json", Size: 1},
		{Path: "dit_double_2.aimodel/bonsaiai-io-s512x512_ref1.json", Size: 1},
		{Path: "manifest.json", Size: 3},
		{Path: "text_0.aimodel/main.mlirb", Size: 300},
		{Path: "text/tokenizer.json", Size: 7},
	}}}
	got := p.Programs()
	if len(got) != 3 || got[0].Name != "dit_double_2.aimodel" || got[0].Bytes != 502 || got[1].Name != "text_0.aimodel" || got[2].Name != "" || got[2].Bytes != 10 {
		t.Fatalf("programs %+v", got)
	}
	if !slices.Equal(got[0].Functions, []string{"s1024x1024", "s512x512_ref1"}) || len(got[1].Functions) != 0 {
		t.Errorf("functions %v, %v", got[0].Functions, got[1].Functions)
	}
}

// TestExportProgramsPackages: a language model's .aimodel files count as the package
// (PKG.parts.json) they start with, the longest name first.
func TestExportProgramsPackages(t *testing.T) {
	p := ExportPlan{Found: true, Entry: shared.Entry{Files: []shared.File{
		{Path: "c2048-q64-last.parts.json", Size: 1},
		{Path: "c2048-q64.parts.json", Size: 1},
		{Path: "c2048-q64-last.attn.aimodel/main.mlirb", Size: 100},
		{Path: "c2048-q64.mass.aimodel/main.mlirb", Size: 200},
		{Path: "c2048-q64.attn1024.aimodel/main.mlirb", Size: 30},
		{Path: "model.part1.aimodel/main.mlirb", Size: 600}, // shared: half each
		{Path: "tables.safetensors", Size: 7},
	}}}
	got := p.Programs()
	want := []ExportProgram{{Name: "c2048-q64-last", Bytes: 401}, {Name: "c2048-q64", Bytes: 531}, {Bytes: 7}}
	if len(got) != len(want) {
		t.Fatalf("programs %+v", got)
	}
	for i := range want {
		if got[i].Name != want[i].Name || got[i].Bytes != want[i].Bytes {
			t.Errorf("%d: %+v, want %+v", i, got[i], want[i])
		}
	}
}

// TestExportPartsHere: an export made here without an entry.json tells its programs from its
// files; a size's programs are named with their size, an export's one program by the export.
func TestExportPartsHere(t *testing.T) {
	dir := t.TempDir()
	write := func(rel string, n int) {
		p := filepath.Join(dir, rel)
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, make([]byte, n), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	size := filepath.Join(dir, "da3-base-v1.coreai", "504x378")
	write("da3-base-v1.coreai/504x378/vit.aimodel/main.mlirb", 100)
	write("da3-base-v1.coreai/504x378/head.aimodel/main.mlirb", 10)
	write("da3-base-v1.coreai/504x378/model.json", 1)
	write("da3-base-v1.coreai/504x378.done", 0)
	got := ExportParts(context.Background(), size)
	if len(got) != 3 || got[0].Name != "504x378/head.aimodel" || got[1].Name != "504x378/vit.aimodel" || got[1].Bytes != 100 ||
		got[2].Name != "504x378/other files" || !got[0].Here || !got[0].Compile || got[2].Compile || got[0].Of != "da3-base-v1.coreai/504x378" {
		t.Fatalf("parts %+v", got)
	}
	write("rtmdet-r1-fp16-640.coreai/model.aimodel/main.mlirb", 50)
	write("rtmdet-r1-fp16-640.coreai.done", 0)
	got = ProgramParts(context.Background(), filepath.Join(dir, "rtmdet-r1-fp16-640.coreai", "model.aimodel"), false)
	if len(got) != 1 || got[0].Name != "rtmdet-r1-fp16-640.coreai" || got[0].Bytes != 50 || !got[0].Compile {
		t.Fatalf("one program %+v", got)
	}
	write("rtmo-r1-fp16-640.mlpackage/Manifest.json", 7)
	write("rtmo-r1-fp16-640.mlpackage.done", 0)
	got = ProgramParts(context.Background(), filepath.Join(dir, "rtmo-r1-fp16-640.mlpackage"), true)
	if len(got) != 1 || got[0].Name != "rtmo-r1-fp16-640.mlpackage" || got[0].Bytes != 7 || got[0].Compile || !got[0].Here {
		t.Fatalf("package %+v", got)
	}
	if got := ExportParts(context.Background(), filepath.Join(dir, "none.coreai")); got != nil {
		t.Errorf("an export nowhere: %+v", got)
	}
}
