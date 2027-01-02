package experts

import (
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"slices"

	"github.com/shibukawa/bonsaiai/internal/safetensors"
)

// An experts pack is what a run of a model whose experts the host runs (llm.HostRouted: gpt-oss)
// reads of its checkpoint, alone, in one file the host maps whole: every routed layer's experts
// in MXFP4 (blocks, scales, biases), its router and the norm before it, the same bytes under
// the same names as in the checkpoint, each tensor's data on pages of its own (PackAlign). A
// machine that prepares the model takes the pack from the sources (a few hundred MB less than
// the checkpoint, none of what the Neural Engine's programs hold), not the checkpoint, and the
// host opens it as it opened the checkpoint (HostRecord.Checkpoint names it).

// PackFile is the pack's file in its directory.
const PackFile = "experts.safetensors"

// PackVersion is the version of what WritePack writes: raised when its layout changes. 2: gpt-oss's
// routers and norms, which its records do not name, are in it (the prefetcher's guess reads them).
const PackVersion = 2

// PackAlign is where each tensor's data begins in the pack: a multiple of the largest page of
// the machines that run it (Apple silicon's 16 KiB), so that wiring, reading ahead and the page
// cache's dropping take an expert's tensors without their neighbours'.
const PackAlign = 16384

// WritePack writes the pack of rec (its layers' tensors, read from rec.Checkpoint) into dir as
// PackFile, through a temporary file, so that one cut off is never taken for whole.
func WritePack(rec *HostRecord, dir string) error { return writePack(rec, dir, nil, nil) }

// writePack is WritePack with the tensors replace gives (ok) in place of the checkpoint's, a
// layer's tensors of the names it returns ("" for none) when it is not nil, and meta added to the
// pack's metadata.
func writePack(rec *HostRecord, dir string, replace func(l int, name string) (out safetensors.Out, ok bool, err error), meta map[string]string) error {
	files := map[string]*safetensors.File{}
	defer func() {
		for _, f := range files {
			f.Close()
		}
	}()
	var out []safetensors.Out
	for _, l := range slices.Sorted(maps.Keys(rec.Layers)) {
		n, _ := routerNames(rec, l) // the router and norm the prefetcher reads, gpt-oss's named by it
		for _, name := range []string{n.GateUpBlocks, n.GateUpScales, n.DownBlocks, n.DownScales, n.GateUpBias, n.DownBias, n.Router, n.RouterBias, n.Norm, n.ChoiceBias} {
			if name == "" {
				continue
			}
			if replace != nil {
				o, ok, err := replace(l, name)
				if err != nil {
					return err
				}
				if ok {
					if o.Name != "" {
						out = append(out, o)
					}
					continue
				}
			}
			path, err := shardOf(rec.Checkpoint, name)
			if err != nil {
				return err
			}
			f := files[path]
			if f == nil {
				if f, err = safetensors.Open(path); err != nil {
					return err
				}
				files[path] = f
			}
			sec, t, err := f.Section(name)
			if err != nil {
				return fmt.Errorf("experts: %s: %w", path, err)
			}
			out = append(out, safetensors.Out{Name: name, DType: t.DType, Shape: t.Shape, Size: sec.Size(), Data: sec})
		}
	}
	if len(out) == 0 {
		return fmt.Errorf("experts: %s names no tensors to pack", rec.Checkpoint)
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	m := map[string]string{"format": "bonsaiai-experts", "version": fmt.Sprint(PackVersion), "act": rec.Act.Kind}
	maps.Copy(m, meta)
	return safetensors.WriteAligned(filepath.Join(dir, PackFile), out, m, PackAlign)
}
