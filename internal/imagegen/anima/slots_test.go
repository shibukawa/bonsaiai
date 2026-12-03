package anima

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

// A run takes the Core AI export models.yaml pins for its slot, whatever the recipe's formats,
// group and qchunk name, and finds it here without converting; options of a setting name it as a
// build does, and so does a Core ML export (no slots).
func TestPinnedExport(t *testing.T) {
	m, ok := chat.Lookup("Anima-Turbo")
	if !ok {
		t.Skip("Anima-Turbo is not in models.yaml")
	}
	const pinned = "anima-turbo-v1.2-pinned-lut8-lut8-g2-q256-v7.coreai"
	m.Slots = map[string]map[string]chat.Pin{cache.CoreAITarget: {imageslot.Image: {Export: pinned, At: "v1", Digest: "sha256:" + strings.Repeat("0", 64)}}}
	dir := t.TempDir()
	s := AppleSetup(m, dir, ConvertOptions{})
	ctx := chat.WithModel(context.Background(), m)
	var out string
	recipetest.NoReads(t, "ExportPath of the pinned export (a prepare's plan)", func() {
		var err error
		if out, err = ExportPath(ctx, s); err != nil || out != filepath.Join(dir, pinned) {
			t.Fatalf("ExportPath = %s, %v; want the pinned %s", out, err, pinned)
		}
	})
	o, err := BuildOptions(s)
	if err != nil {
		t.Fatal(err)
	}
	if built := ExportName(o); built == pinned || !strings.HasPrefix(built, "anima-turbo-v1.2-8sizes-") {
		t.Fatalf("a build names it %s", built)
	}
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
	s = AppleSetup(m, dir, ConvertOptions{Group: 7})
	if out, err := ExportPath(ctx, s); err != nil || s.Slot != "" || !strings.Contains(filepath.Base(out), "-g7-") {
		t.Fatalf("with group 7: slot %q, %s, %v", s.Slot, out, err)
	}
	coreml := Setup{Dir: dir, Slot: imageslot.Image, ConvertOptions: ConvertOptions{Backend: "coreml", Width: 1024, Height: 1024, Dit: m.File}}
	if out, err := ExportPath(ctx, coreml); err != nil || !strings.HasSuffix(out, ".coreml") {
		t.Fatalf("Core ML: %s, %v", out, err)
	}
	if err := chat.CheckSlots(ctx, m); err != nil {
		t.Fatal(err)
	}
	slots, err := chat.SlotsOf(ctx, m, "M1")
	if err != nil || len(slots) != 1 || slots[imageslot.Image] != ExportName(o) {
		t.Errorf("slots %v, %v; want image %s", slots, err, ExportName(o))
	}
}

// What a Core AI conversion records in build.json beyond the recipe.
func TestRecordBuild(t *testing.T) {
	out := filepath.Join(t.TempDir(), "x.coreai")
	if err := os.MkdirAll(out, 0o755); err != nil {
		t.Fatal(err)
	}
	o := ConvertOptions{Backend: llm.BackendCoreAI, TextFormat: "int8", DitFormat: "lut8", Group: 4, QChunk: 1024, FormatFor: []string{"final=fp16"}, Dit: "anima.safetensors"}
	if err := recordBuild(out, o); err != nil {
		t.Fatal(err)
	}
	b, err := llm.ReadBuild(out)
	if err != nil {
		t.Fatal(err)
	}
	if b.PartFormat("text") != "int8" || b.PartFormat("dit") != "lut8" || b.PartFormat("vae") != "fp16" {
		t.Errorf("parts %+v", b.Parts)
	}
	if n, _ := b.Int("qchunk"); n != 1024 || len(b.Strings("format_for")) != 1 || b.String("dit") != "anima.safetensors" {
		t.Errorf("convert %+v", b.Convert)
	}
}
