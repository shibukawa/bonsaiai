package ming

import (
	"context"
	"github.com/shibukawa/bonsaiai/internal/recipe/recipetest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/imagegen/imageslot"
	"github.com/shibukawa/bonsaiai/internal/llm"
)

// A run takes the export models.yaml pins for its slot, whatever the recipe's DiT format names,
// and finds it here without converting; a setting's format names it as a build does. Its edits
// are models.yaml's.
func TestPinnedExport(t *testing.T) {
	m, ok := chat.Lookup("Ming-Image-0.2-Design")
	if !ok {
		t.Skip("Ming-Image-0.2-Design is not in models.yaml")
	}
	const pinned = "ming-image-0.2-design-pinned-lut4-v4.coreai"
	m.Slots = map[string]map[string]chat.Pin{cache.CoreAITarget: {imageslot.Image: {Export: pinned, At: "v1", Digest: "sha256:" + strings.Repeat("0", 64)}}}
	dir := t.TempDir()
	s, err := AppleSlotSetup(m, "M3", dir, "")
	if err != nil {
		t.Fatal(err)
	}
	if len(s.Image.Edits) != 2 || len(s.Image.Sizes) != 8 {
		t.Errorf("sizes %v, edits %v", s.Image.Sizes, s.Image.Edits)
	}
	ctx := chat.WithModel(context.Background(), m)
	name, isPinned, err := exportName(ctx, s)
	if err != nil || !isPinned || name != pinned {
		t.Fatalf("exportName = %s, %v, %v; want the pinned %s", name, isPinned, err, pinned)
	}
	out := filepath.Join(dir, pinned)
	if err := os.MkdirAll(out, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := cache.WriteDone(out+".done", out); err != nil {
		t.Fatal(err)
	}
	recipetest.NoReads(t, "Prepare of the pinned export", func() {
		if got, err := Prepare(ctx, s); err != nil || got != out {
			t.Fatalf("Prepare = %s, %v; want %s", got, err, out)
		}
	})
	if s, err = AppleSlotSetup(m, "M3", dir, "fp16"); err != nil {
		t.Fatal(err)
	}
	if name, isPinned, err := exportName(ctx, s); err != nil || isPinned || s.Slot != "" || !strings.Contains(name, "-fp16-") {
		t.Fatalf("with dit fp16: slot %q, %s, %v, %v", s.Slot, name, isPinned, err)
	}
	if err := chat.CheckSlots(ctx, m); err != nil {
		t.Fatal(err)
	}
	slots, err := chat.SlotsOf(ctx, m, "")
	if err != nil || len(slots) != 1 || !strings.HasPrefix(slots[imageslot.Image], "ming-image-0.2-design-8sizes-") {
		t.Errorf("slots %v, %v", slots, err)
	}
}

// What a conversion records in build.json beyond the recipe, for each part.
func TestRecordBuild(t *testing.T) {
	out := filepath.Join(t.TempDir(), "x.coreai")
	if err := os.MkdirAll(out, 0o755); err != nil {
		t.Fatal(err)
	}
	o := ConvertOptions{Text: TextOptions{Format: "lut8", ExpertsFormat: "lut4", ExpertsGroup: 16}, Image: ImageOptions{DitFormat: "lut8", Group: 3, QChunk: 512}}
	if err := recordBuild(out, o); err != nil {
		t.Fatal(err)
	}
	b, err := llm.ReadBuild(out)
	if err != nil {
		t.Fatal(err)
	}
	if b.PartFormat("experts") != "lut4" || b.PartFormat("dit") != "lut8" || b.PartFormat("vae") != "fp16" {
		t.Errorf("parts %+v", b.Parts)
	}
	if n, _ := b.Int("group"); n != 3 || b.String("fitted_tables") != "false" {
		t.Errorf("convert %+v", b.Convert)
	}
}
