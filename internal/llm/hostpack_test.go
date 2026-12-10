package llm

import (
	"bytes"
	"os"
	"path/filepath"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/llm/experts"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
	"github.com/shibukawa/bonsaiai/internal/safetensors"
)

// The experts of a manifest's parts go beside it as a pack, which the manifest then names
// relative to itself: read from another place, it still finds them, where a checkpoint's path in
// a cache's derived/ would be taken to the model's own pack (localCheckpoint).
func TestPackExperts(t *testing.T) {
	root := t.TempDir()
	cache.SetRoot(root)
	t.Cleanup(func() { cache.SetRoot("") })
	ckpt := filepath.Join(root, "derived", "Qwen", "Tiny@abc", "model.safetensors")
	if err := os.MkdirAll(filepath.Dir(ckpt), 0o755); err != nil {
		t.Fatal(err)
	}
	names := experts.MXFP4{GateUpBlocks: "mtp.layers.0.mlp.experts.gate_up_proj_blocks", GateUpScales: "mtp.layers.0.mlp.experts.gate_up_proj_scales",
		DownBlocks: "mtp.layers.0.mlp.experts.down_proj_blocks", DownScales: "mtp.layers.0.mlp.experts.down_proj_scales", Router: "mtp.layers.0.mlp.gate.weight"}
	var outs []safetensors.Out
	for i, n := range []string{names.GateUpBlocks, names.GateUpScales, names.DownBlocks, names.DownScales, names.Router, "model.other.weight"} {
		b := bytes.Repeat([]byte{byte(i + 1)}, 32)
		outs = append(outs, safetensors.Out{Name: n, DType: "U8", Shape: []int{32}, Size: 32, Data: bytes.NewReader(b)})
	}
	if err := safetensors.Write(ckpt, outs, nil); err != nil {
		t.Fatal(err)
	}
	// the model's own pack in the cache, which the layer's manifest must not be taken to
	own := filepath.Join(root, "experts", "Qwen", "Tiny", experts.PackFile)
	if err := os.MkdirAll(filepath.Dir(own), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(own, []byte("{}"), 0o644); err != nil {
		t.Fatal(err)
	}
	export := filepath.Join(root, "models", "Tiny", "tiny-mtp.coreai")
	if err := os.MkdirAll(export, 0o755); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(export, "model.parts.json")
	man := &Manifest{Model: "tiny", Seq: 2, Cache: 8, Parts: []PartRecord{{Path: filepath.Join(export, "model.part1.aimodel#main"), Output: FeatureRecord{Name: "y", DType: mlpackage.Float16.String(), Shape: []int{1, 2, 4}}}},
		Experts: &ExpertsRecord{Layers: []int{0}, Shape: experts.Shape{Hidden: 32, Inter: 32, Experts: 1, TopK: 1},
			Host: &experts.HostRecord{Checkpoint: ckpt, Layers: map[int]experts.MXFP4{0: names}, Act: experts.Act{Kind: experts.ActSiLU}}}}
	if err := WriteManifest(path, man); err != nil {
		t.Fatal(err)
	}
	if err := PackExperts(path); err != nil {
		t.Fatal(err)
	}
	pack := filepath.Join(export, experts.PackFile)
	f, err := safetensors.Open(pack)
	if err != nil {
		t.Fatal(err)
	}
	for _, n := range []string{names.GateUpBlocks, names.GateUpScales, names.DownBlocks, names.DownScales, names.Router} {
		if b, err := f.Bytes(n); err != nil || len(b) != 32 {
			t.Errorf("the pack's %s: %d bytes, %v", n, len(b), err)
		}
	}
	if _, err := f.Bytes("model.other.weight"); err == nil {
		t.Error("the pack holds a tensor that is not the experts'")
	}
	f.Close()
	// moved, as an export fetched elsewhere: the manifest names the pack beside it
	moved := filepath.Join(root, "elsewhere.coreai")
	if err := os.Rename(export, moved); err != nil {
		t.Fatal(err)
	}
	got, err := ReadManifest(filepath.Join(moved, "model.parts.json"))
	if err != nil {
		t.Fatal(err)
	}
	if want := filepath.Join(moved, experts.PackFile); got.Experts.Host.Checkpoint != want {
		t.Errorf("the experts' checkpoint is %s, want %s", got.Experts.Host.Checkpoint, want)
	}
	// a manifest without experts on the host is refused
	plain := filepath.Join(root, "plain.parts.json")
	if err := WriteManifest(plain, &Manifest{Model: "tiny", Parts: []PartRecord{{Path: filepath.Join(root, "a.aimodel")}}}); err != nil {
		t.Fatal(err)
	}
	if err := PackExperts(plain); err == nil {
		t.Error("a manifest without experts was packed")
	}
}

// A setting marked Optional is left out of the metadata at its default, so that the programs
// built before it was added are written as they were.
func TestMetadataOptionalParam(t *testing.T) {
	a := &Arch{Name: "tiny", Params: []Param{{Name: "old", Default: "0"}, {Name: "new", Default: "0", Optional: true}}}
	w := Synthetic{}
	m := metadata(a, nil, w, Options{Format: "fp16"})
	if _, ok := m[MetaParam+"new"]; ok || m[MetaParam+"old"] != "0" {
		t.Errorf("at the defaults: %v", m)
	}
	m = metadata(a, nil, w, Options{Format: "fp16", Params: map[string]string{"new": "1"}})
	if m[MetaParam+"new"] != "1" {
		t.Errorf("with the setting given: %v", m)
	}
}
