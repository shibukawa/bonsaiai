package chat

import (
	"slices"
	"testing"

	shared "github.com/shibukawa/hwnpu/internal/store"
)

// TestExportPrograms groups an entry's files by their programs, with their functions, and the
// other files last.
func TestExportPrograms(t *testing.T) {
	p := ExportPlan{Found: true, Entry: shared.Entry{Files: []shared.File{
		{Path: "dit_double_2.aimodel/main.mlirb", Size: 500},
		{Path: "dit_double_2.aimodel/hwnpu-io-s1024x1024.json", Size: 1},
		{Path: "dit_double_2.aimodel/hwnpu-io-s512x512_ref1.json", Size: 1},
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
