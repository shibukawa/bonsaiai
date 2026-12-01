package experts

import (
	"fmt"
	"maps"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/safetensors"
)

// The pack of a checkpoint's experts runs bit for bit as the checkpoint does, with every
// tensor's data at a multiple of PackAlign in its file.
func TestWritePack(t *testing.T) {
	sh := Shape{Hidden: 64, Inter: 64, Experts: 4, TopK: 2}
	act := Act{Kind: ActGptOss, Alpha: 1.702, Limit: 7}
	rec := writeHost(t, sh, 2, act, true)
	dir := t.TempDir()
	if err := WritePack(rec, dir); err != nil {
		t.Fatal(err)
	}
	pack := &HostRecord{Checkpoint: filepath.Join(dir, PackFile), Act: rec.Act, Layers: rec.Layers}

	f, err := safetensors.Open(pack.Checkpoint)
	if err != nil {
		t.Fatal(err)
	}
	for _, l := range slices.Sorted(maps.Keys(rec.Layers)) {
		n := rec.Layers[l]
		for _, name := range []string{n.GateUpBlocks, n.GateUpScales, n.DownBlocks, n.DownScales, n.GateUpBias, n.DownBias} {
			if _, off, ok := f.Offset(name); !ok || off%PackAlign != 0 {
				t.Errorf("%s at %d (found %v), not a multiple of %d", name, off, ok, PackAlign)
			}
		}
	}
	f.Close()

	from, err := OpenHost(rec, sh)
	if err != nil {
		t.Fatal(err)
	}
	defer from.Close()
	packed, err := OpenHost(pack, sh)
	if err != nil {
		t.Fatal(err)
	}
	defer packed.Close()
	r := rand.New(rand.NewPCG(5, 6))
	const n = 3
	rows, idx, w := make([][]float32, n), make([][]int, n), make([][]float32, n)
	for i := range rows {
		rows[i] = make([]float32, sh.Hidden)
		for j := range rows[i] {
			rows[i][j] = float32(r.NormFloat64())
		}
		idx[i], w[i] = r.Perm(sh.Experts)[:sh.TopK], []float32{0.6, 0.4}
	}
	for l := range 2 {
		a, b := make([][]float32, n), make([][]float32, n)
		for i := range a {
			a[i], b[i] = make([]float32, sh.Hidden), make([]float32, sh.Hidden)
		}
		if err := from.Run(l, rows, idx, w, a); err != nil {
			t.Fatal(err)
		}
		if err := packed.Run(l, rows, idx, w, b); err != nil {
			t.Fatal(err)
		}
		for i := range a {
			if !slices.Equal(a[i], b[i]) {
				t.Fatalf("layer %d row %d: the pack runs otherwise than the checkpoint", l, i)
			}
		}
	}
}

// gpt-oss-20b's pack runs its layers bit for bit as its checkpoint does, and holds the routers
// the prefetcher reads (BONSAIAI_TEST_GPTOSS_CKPT_DIR: the checkpoint; BONSAIAI_TEST_GPTOSS_PACK: the
// pack's file, bonsaiai's cache's experts/openai/gpt-oss-20b/experts.safetensors).
func TestPackGptOss(t *testing.T) {
	dir, pack := os.Getenv("BONSAIAI_TEST_GPTOSS_CKPT_DIR"), os.Getenv("BONSAIAI_TEST_GPTOSS_PACK")
	if dir == "" || pack == "" {
		t.Skip("BONSAIAI_TEST_GPTOSS_CKPT_DIR and BONSAIAI_TEST_GPTOSS_PACK: gpt-oss-20b's checkpoint and its pack")
	}
	sh := Shape{Hidden: 2880, Inter: 2880, Experts: 32, TopK: 4}
	rec := &HostRecord{Checkpoint: filepath.Join(dir, "model.safetensors.index.json"), Act: Act{Kind: ActGptOss, Alpha: 1.702, Limit: 7}, Layers: map[int]MXFP4{}}
	for l := range 24 {
		p := fmt.Sprintf("model.layers.%d.mlp.experts.", l)
		rec.Layers[l] = MXFP4{GateUpBlocks: p + "gate_up_proj_blocks", GateUpScales: p + "gate_up_proj_scales", GateUpBias: p + "gate_up_proj_bias", DownBlocks: p + "down_proj_blocks", DownScales: p + "down_proj_scales", DownBias: p + "down_proj_bias"}
	}
	packed := &HostRecord{Checkpoint: pack, Act: rec.Act, Layers: rec.Layers}
	from, err := OpenHost(rec, sh)
	if err != nil {
		t.Fatal(err)
	}
	defer from.Close()
	to, err := OpenHost(packed, sh)
	if err != nil {
		t.Fatal(err)
	}
	defer to.Close()
	if to.pre == nil {
		t.Error("the pack's host has no prefetcher: its routers are not in it")
	}
	r := rand.New(rand.NewPCG(9, 10))
	rows := make([][]float32, 2)
	for i := range rows {
		rows[i] = make([]float32, sh.Hidden)
		for j := range rows[i] {
			rows[i][j] = float32(r.NormFloat64())
		}
	}
	idx := [][]int{{1, 5, 9, 30}, {31, 0, 9, 5}}
	w := [][]float32{{0.4, 0.3, 0.2, 0.1}, {0.7, 0.1, 0.1, 0.1}}
	for _, l := range []int{0, 11, 23} {
		a, b := make([][]float32, len(rows)), make([][]float32, len(rows))
		for i := range a {
			a[i], b[i] = make([]float32, sh.Hidden), make([]float32, sh.Hidden)
		}
		if err := from.Run(l, rows, idx, w, a); err != nil {
			t.Fatal(err)
		}
		if err := to.Run(l, rows, idx, w, b); err != nil {
			t.Fatal(err)
		}
		for i := range a {
			if !slices.Equal(a[i], b[i]) {
				t.Fatalf("layer %d row %d: the pack runs otherwise than the checkpoint", l, i)
			}
		}
	}
}
