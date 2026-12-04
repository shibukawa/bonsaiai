package flux3klein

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

// A run takes the export models.yaml pins for its slot, whatever the recipe's formats and the
// statistics would name ("x2"), and finds it here without converting or fetching the statistics;
// a setting's format names it as a build does.
func TestPinnedExport(t *testing.T) {
	m, ok := chat.Lookup("flux-3-image-klein")
	if !ok {
		t.Skip("flux-3-image-klein is not in models.yaml")
	}
	const pinned = "flux-3-image-klein-pinned-lut4-lut4-v3.coreai"
	m.Slots = map[string]map[string]chat.Pin{cache.CoreAITarget: {imageslot.Image: {Export: pinned, At: "v1", Digest: "sha256:" + strings.Repeat("0", 64)}}}
	dir := t.TempDir()
	s, err := AppleSlotSetup(m, "M3", dir, "", "")
	if err != nil {
		t.Fatal(err)
	}
	ctx := chat.WithModel(context.Background(), m)
	if out, isPinned, err := ExportPath(ctx, s); err != nil || !isPinned || out != filepath.Join(dir, pinned) {
		t.Fatalf("ExportPath = %s, %v, %v; want the pinned %s", out, isPinned, err, pinned)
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
	s, err = AppleSlotSetup(m, "M3", dir, "", "fp16")
	if err != nil {
		t.Fatal(err)
	}
	out, isPinned, err := ExportPath(ctx, s)
	if err != nil || isPinned || s.Slot != "" || !strings.HasSuffix(filepath.Base(out), "-fp16-v3.coreai") {
		t.Fatalf("with dit fp16: slot %q, %s, %v, %v", s.Slot, out, isPinned, err)
	}
}

// FLUX.3 klein's one slot is the name a build gives the export of every size: its DiT's tables
// fitted ("x2"), as models.yaml defines its statistics, whatever this machine holds.
func TestSlots(t *testing.T) {
	m, ok := chat.Lookup("flux-3-image-klein")
	if !ok {
		t.Skip("flux-3-image-klein is not in models.yaml")
	}
	ctx := chat.WithModel(context.Background(), m)
	if err := chat.CheckSlots(ctx, m); err != nil {
		t.Fatal(err)
	}
	slots, err := chat.SlotsOf(ctx, m, "M1")
	if err != nil {
		t.Fatal(err)
	}
	s, err := AppleSlotSetup(m, "M1", filepath.Join(chat.ModelsDir(), "FLUX.3-klein"), "", "")
	if err != nil {
		t.Fatal(err)
	}
	o, err := buildOptions(statsMarked(ctx, s.ConvertOptions, s.Name), s.Name)
	if err != nil {
		t.Fatal(err)
	}
	if want := ExportName(s.Name, o); len(slots) != 1 || slots[imageslot.Image] != want || !strings.Contains(want, "x2") {
		t.Errorf("slots %v; want image %s, its tables fitted", slots, want)
	}
}

// What a conversion records in build.json beyond the recipe.
func TestRecordBuild(t *testing.T) {
	out := filepath.Join(t.TempDir(), "x.coreai")
	if err := os.MkdirAll(out, 0o755); err != nil {
		t.Fatal(err)
	}
	o := ConvertOptions{TextFormat: "lut8", DitFormat: "lut6", TextGroup: 4, SingleGroup: 2, TextRows: []int{80}, Stats: "x.safetensors"}
	if err := recordBuild(out, o); err != nil {
		t.Fatal(err)
	}
	b, err := llm.ReadBuild(out)
	if err != nil {
		t.Fatal(err)
	}
	if b.PartFormat("text") != "lut8" || b.PartFormat("dit") != "lut6" || b.PartFormat("vae") != "fp16" {
		t.Errorf("parts %+v", b.Parts)
	}
	if n, _ := b.Int("single_group"); n != 2 || b.String("fitted_tables") != "true" || len(b.Ints("text_rows")) != 1 {
		t.Errorf("convert %+v", b.Convert)
	}
}

// The schedule is models.yaml's (settings: steps, shift), the release's sigmas as the constants of
// before gave them; settings that give none are refused.
func TestScheduleOf(t *testing.T) {
	m, ok := chat.Lookup("flux-3-image-klein")
	if !ok {
		t.Skip("flux-3-image-klein is not in models.yaml")
	}
	sc, err := ScheduleOf(m.Settings)
	if err != nil || sc.Steps != 16 || sc.Shift != 6.93 {
		t.Fatalf("schedule %+v, %v", sc, err)
	}
	// the constants' sigmas (Steps 16, Shift 6.93), computed as before
	const steps, shift = 16, 6.93
	want := make([]float64, steps+1)
	for i := 0; i < steps; i++ {
		t := 1 - float64(i)*(1-1.0/steps)/(steps-1)
		want[i] = float64(float32(shift * t / (1 + (shift-1)*t)))
	}
	got := sc.Sigmas()
	if len(got) != len(want) {
		t.Fatalf("%d sigmas, want %d", len(got), len(want))
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("sigma %d: %v, want %v", i, got[i], want[i])
		}
	}
	if four, err := ScheduleOf(map[string]string{"steps": "4", "shift": "3"}); err != nil || len(four.Sigmas()) != 5 {
		t.Errorf("a checkpoint distilled to 4 steps: %+v, %v", four, err)
	}
	for _, s := range []map[string]string{nil, {"steps": "16"}, {"shift": "6.93"}, {"steps": "x", "shift": "1"}} {
		if _, err := ScheduleOf(s); err == nil {
			t.Errorf("settings %v: no error", s)
		}
	}
}
