package chat

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/llm"
)

// TestBuiltModel checks that the build record of an export is of the model its conversion
// started for (llm.Starting with WithModel), where models share a folder (RTMDet-tiny, -s and -m
// in RTMDet-ONNX), and of the folder's model without one.
func TestBuiltModel(t *testing.T) {
	tiny, ok := Lookup("RTMDet-tiny")
	if !ok {
		t.Skip("no RTMDet-tiny in the definitions")
	}
	root := filepath.Join(t.TempDir(), tiny.DirName())
	export := filepath.Join(root, "rtmdet-x-r1-fp16-640.coreai")
	if err := os.MkdirAll(export, 0o755); err != nil {
		t.Fatal(err)
	}
	other := filepath.Join(root, "rtmdet-y-r1-fp16-640.coreai")
	if m, ok := builtModel(other); !ok || m.DirName() != tiny.DirName() {
		t.Fatalf("the folder's model: %v %v", m.Name, ok)
	}
	if err := llm.StartExport(WithModel(context.Background(), tiny), export); err != nil {
		t.Fatal(err)
	}
	if m, ok := builtModel(filepath.Join(export, "model.aimodel")); !ok || m.Name != "RTMDet-tiny" {
		t.Errorf("a program of the export: %q %v, want RTMDet-tiny", m.Name, ok)
	}
	if m, ok := builtModel(export); !ok || m.Name != "RTMDet-tiny" {
		t.Errorf("the export: %q %v, want RTMDet-tiny", m.Name, ok)
	}
}

// TestNPUFormatsGone checks that a file of the user's that still gives npu formats (taken from the
// recipe since 2026-12-03) is told so, not read as if it changed nothing.
func TestNPUFormatsGone(t *testing.T) {
	_, err := withSources(t, nil, "version: 1\nmodels:\n  FLUX.2-klein-4B:\n    npu:\n      apple:\n        formats: {dit: lut6}\n        sizes: {\"1:1\": 1024x1024}\n")
	if err == nil || !strings.Contains(err.Error(), "formats is no more") {
		t.Errorf("npu formats: %v", err)
	}
}

// TestSlotPinWhateverVersion checks that a slot's pin applies whatever version the recipe gives
// the target now (a run reads neither), while a pin by the export's name still follows it.
func TestSlotPinWhateverVersion(t *testing.T) {
	slot := Pin{Export: "yunet-r1-fp16-640x480.coreai", At: "v4", Digest: "sha256:00"}
	if !pinApplies(slot, 5, "") {
		t.Error("a slot's pin of v4 not taken for v5")
	}
	if pinApplies(Pin{At: "v4", Digest: "sha256:00"}, 5, "") {
		t.Error("a pin by name of v4 taken for v5")
	}
}

// A file of one's own adds an aspect ratio to an image model's sizes (1:2) by a line of
// models.yaml; a name that is no aspect ratio is refused.
func TestNPUSizeOfOwnRatio(t *testing.T) {
	if _, err := withSources(t, nil, "version: 1\nmodels:\n  Anima-Turbo:\n    npu:\n      amd:\n        sizes: {\"1:2\": 704x1408}\n"); err != nil {
		t.Fatal(err)
	}
	m, _ := Lookup("Anima-Turbo")
	if wh := m.NPU["amd"].Sizes["1:2"]; wh != [2]int{704, 1408} {
		t.Errorf("1:2: %v", wh)
	}
	if _, err := withSources(t, nil, "version: 1\nmodels:\n  Anima-Turbo:\n    npu:\n      amd:\n        sizes: {\"tall\": 704x1408}\n"); err == nil || !strings.Contains(err.Error(), "aspect ratio") {
		t.Errorf("a size named tall: %v", err)
	}
}
