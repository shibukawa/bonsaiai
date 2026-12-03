package flux2klein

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

// pinnedKlein is FLUX.2 klein of the definitions with its slot slot pinned to export.
func pinnedKlein(t *testing.T, slot, export string) chat.Model {
	t.Helper()
	m, ok := chat.Lookup("FLUX.2-klein-4B")
	if !ok {
		t.Skip("FLUX.2-klein-4B is not in models.yaml")
	}
	m.Slots = map[string]map[string]chat.Pin{cache.CoreAITarget: {slot: {Export: export, At: "v8", Digest: "sha256:" + strings.Repeat("0", 64)}}}
	return m
}

// A run takes the export models.yaml pins for its slot, though the recipe's formats (in the name
// a build gives it) are others, and finds it here without converting; a setting's format, which
// no pin is for, takes the name a build gives it.
func TestPinnedExport(t *testing.T) {
	const pinned = "flux.2-klein-4b-pinned-lut4-lut6-v9.coreai"
	m := pinnedKlein(t, imageslot.Image, pinned)
	dir := t.TempDir()
	s, err := AppleSlotSetup(m, "M3", dir, "", "")
	if err != nil {
		t.Fatal(err)
	}
	if s.Slot != imageslot.Image {
		t.Fatalf("slot %q", s.Slot)
	}
	ctx := chat.WithModel(context.Background(), m)
	out, err := ExportPath(ctx, s)
	if err != nil || out != filepath.Join(dir, pinned) {
		t.Fatalf("ExportPath = %s, %v; want the pinned %s", out, err, pinned)
	}
	o, err := buildOptions(s)
	if err != nil {
		t.Fatal(err)
	}
	if built := ExportName(s.Name, o); built == pinned || !strings.Contains(built, "-lut8-lut8-") {
		t.Fatalf("a build names it %s", built)
	}
	// the pinned export here: Prepare takes it as it is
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
	// a format of a setting: no slot, the name a build gives it
	s, err = AppleSlotSetup(m, "M3", dir, "fp16", "")
	if err != nil {
		t.Fatal(err)
	}
	if out, err := ExportPath(ctx, s); err != nil || s.Slot != "" || !strings.Contains(filepath.Base(out), "-fp16-lut8-") {
		t.Fatalf("with text fp16: slot %q, %s, %v", s.Slot, out, err)
	}
}

// The slots of FLUX.2 klein: the export of every size and edit and its DeviceExport, the M1's of
// its own edits (generation_edits) under a slot of its own; each the name a build gives it.
func TestSlots(t *testing.T) {
	m := pinnedKlein(t, "none", "none.coreai")
	ctx := chat.WithModel(context.Background(), m)
	if err := chat.CheckSlots(ctx, m); err != nil {
		t.Fatal(err)
	}
	other, err := chat.SlotsOf(ctx, m, "")
	if err != nil {
		t.Fatal(err)
	}
	m1, err := chat.SlotsOf(ctx, m, "M1")
	if err != nil {
		t.Fatal(err)
	}
	s, err := AppleSlotSetup(m, "", "", "", "")
	if err != nil {
		t.Fatal(err)
	}
	o, err := buildOptions(s)
	if err != nil {
		t.Fatal(err)
	}
	name := ExportName(m.Name, o)
	if other[imageslot.Image] != name || other[SlotDevice] != filepath.Base(DeviceExport(name)) || len(other) != 2 {
		t.Errorf("slots %v; want image %s", other, name)
	}
	if m1["image/M1"] == "" || m1["image/M1"] == name || m1["device/M1"] == "" {
		t.Errorf("M1's slots %v", m1)
	}
}

// What a conversion records in build.json, and the DeviceExport converted later with the
// export's own values (exportOptions), not those of the recipe or models.yaml now.
func TestRecordBuild(t *testing.T) {
	out := filepath.Join(t.TempDir(), "x.coreai")
	if err := os.MkdirAll(out, 0o755); err != nil {
		t.Fatal(err)
	}
	o := ConvertOptions{TextFormat: "lut6", DitFormat: "lut4", TextGroup: 4, DoubleGroup: 3, SingleGroup: 1}
	if err := recordBuild(out, o, false); err != nil {
		t.Fatal(err)
	}
	b, err := llm.ReadBuild(out)
	if err != nil {
		t.Fatal(err)
	}
	if b.PartFormat("text") != "lut6" || b.PartFormat("dit") != "lut4" || b.PartFormat("vae") != "fp16" || b.Prebuilt != nil {
		t.Errorf("build %+v", b)
	}
	m, ok := chat.Lookup("FLUX.2-klein-4B")
	if !ok {
		t.Skip("FLUX.2-klein-4B is not in models.yaml")
	}
	s, err := AppleSlotSetup(m, "M3", "", "", "")
	if err != nil {
		t.Fatal(err)
	}
	got, err := exportOptions(s, out)
	if err != nil {
		t.Fatal(err)
	}
	if got.TextFormat != "lut6" || got.DitFormat != "lut4" || got.TextGroup != 4 || got.DoubleGroup != 3 || got.SingleGroup != 1 {
		t.Errorf("exportOptions %+v", got)
	}
	// a DeviceExport takes no prebuilt
	dout := filepath.Join(t.TempDir(), "x-device.coreai")
	if err := os.MkdirAll(dout, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := recordBuild(dout, o, true); err != nil {
		t.Fatal(err)
	}
	if b, err := llm.ReadBuild(dout); err != nil || b.Prebuilt == nil || b.Prebuilt.Taken("", "h15g", false) {
		t.Errorf("DeviceExport's build %+v, %v", b, err)
	}
}
