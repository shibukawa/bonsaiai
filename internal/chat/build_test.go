package chat

import (
	"context"
	"os"
	"path/filepath"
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
