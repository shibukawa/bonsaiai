package llm

import (
	"os"
	"path/filepath"
	"testing"
)

// The Hexagon NPU's programs are Core ML packages, which hold their part files as the CPU's do:
// a machine with one takes them from the sources and reads no ONNX file. Intel's IR holds none.
func TestHoldsParts(t *testing.T) {
	for backend, want := range map[string]bool{
		BackendCoreML: true, BackendCoreAI: true, BackendQNN: true, BackendIntel: false, "": false, "other": false,
	} {
		if got := HoldsParts(backend); got != want {
			t.Errorf("HoldsParts(%q) = %v, want %v", backend, got, want)
		}
	}
	if ext := ProgramExt(BackendQNN); ext != ".mlpackage" {
		t.Errorf("the Hexagon NPU's programs are %s, not Core ML packages: they hold no part files then", ext)
	}
}

// A loader that builds a program's name finds the manifest of its compiled context where a
// package compiled for the Hexagon NPU keeps it; a Core ML package that is there is itself.
func TestCompiledProgram(t *testing.T) {
	dir := t.TempDir()
	here := filepath.Join(dir, "here.mlpackage")
	if err := os.MkdirAll(here, 0o755); err != nil {
		t.Fatal(err)
	}
	for _, n := range []string{"here.parts.json", "vit.parts.json"} {
		if err := os.WriteFile(filepath.Join(dir, n), []byte(`{"parts":[{"path":"vit.qnn"}],"meta":{"k":"v"}}`), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	for in, want := range map[string]string{
		here:                                   here,
		filepath.Join(dir, "vit.mlpackage"):    filepath.Join(dir, "vit.parts.json"),
		filepath.Join(dir, "none.mlpackage"):   filepath.Join(dir, "none.mlpackage"),
		filepath.Join(dir, "vit.parts.json"):   filepath.Join(dir, "vit.parts.json"),
		filepath.Join(dir, "model.aimodel"):    filepath.Join(dir, "model.aimodel"),
		filepath.Join(dir, "x", "y.mlpackage"): filepath.Join(dir, "x", "y.mlpackage"),
	} {
		if got := CompiledProgram(in); got != want {
			t.Errorf("CompiledProgram(%s) = %s, want %s", in, got, want)
		}
	}
	m, err := ReadManifest(filepath.Join(dir, "vit.mlpackage"))
	if err != nil {
		t.Fatal(err)
	}
	if len(m.Parts) != 1 || filepath.Base(m.Parts[0].Path) != "vit.qnn" || m.Meta["k"] != "v" {
		t.Errorf("%+v", m)
	}
	// a context has no metadata of its own: a manifest without any reads none from it
	if meta, err := ReadMeta(&Manifest{Parts: []PartRecord{{Path: filepath.Join(dir, "vit.qnn")}}}); err != nil || len(meta) != 0 {
		t.Errorf("%v, %v", meta, err)
	}
}
