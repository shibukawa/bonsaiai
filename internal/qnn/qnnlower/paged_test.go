//go:build arm64

package qnnlower_test

import (
	"cmp"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/milspec"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
	"github.com/shibukawa/bonsaiai/internal/qnn/qnnlower"
)

// A model split at its attention (BONSAIAI_TEST_QNN_DIR, a Paged architecture), converted for qnn
// as bonsaiai-chat converts it (the parts of BONSAIAI_TEST_QNN_SEQ (8) tokens a call, the
// attention, mass and smaller programs): every program lowers (no compile).
func TestPagedLowers(t *testing.T) {
	dir := os.Getenv("BONSAIAI_TEST_QNN_DIR")
	if dir == "" {
		t.Skip("BONSAIAI_TEST_QNN_DIR not set")
	}
	b := backend(t)
	a, mdl, err := llm.LoadConfig(filepath.Join(dir, "config.json"), "")
	if err != nil {
		t.Fatal(err)
	}
	pm, ok := mdl.(llm.Paged)
	if !ok {
		t.Skipf("%s is not split at its attention", a.Name)
	}
	w, err := llm.OpenWeights(filepath.Join(dir, "model.safetensors"), a)
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()
	seq, _ := strconv.Atoi(cmp.Or(os.Getenv("BONSAIAI_TEST_QNN_SEQ"), "8"))
	out := filepath.Join(t.TempDir(), "m.mlpackage")
	path, err := llm.Convert(a, mdl, w, out, "any", 0, llm.Options{Seq: seq, Cache: 262144, Paged: 8192, Format: "fp16", Backend: llm.BackendQNN}, io.Discard)
	if err != nil {
		t.Fatal(err)
	}
	form, sh := cmp.Or(a.Param(llm.Options{}, "attn"), "grouped"), pm.PagedShape()
	if err := llm.AddMass(path, form, sh.Scale); err != nil {
		t.Fatal(err)
	}
	if err := llm.RefreshAttention(path, form, sh); err != nil {
		t.Fatal(err)
	}
	pkgs, _ := filepath.Glob(filepath.Join(filepath.Dir(path), "*.mlpackage"))
	for _, pkg := range pkgs {
		m, err := mlpackage.ReadModel(pkg)
		if err != nil {
			t.Fatal(err)
		}
		f, err := os.Open(filepath.Join(pkg, "Data", "com.apple.CoreML", "weights", "weight.bin"))
		var wr io.ReaderAt
		if err == nil {
			defer f.Close()
			wr = f
		}
		ctx, err := b.NewContext()
		if err != nil {
			t.Fatal(err)
		}
		g, err := ctx.NewGraph("probe")
		if err != nil {
			t.Fatal(err)
		}
		var fn *milspec.Function = m.GetMlProgram().GetFunctions()["main"]
		p, err := qnnlower.Lower(g, fn, wr)
		if err != nil {
			t.Errorf("%s: %v", filepath.Base(pkg), err)
		} else {
			t.Logf("%s: in %v out %v", filepath.Base(pkg), p.InShape, p.OutShape)
		}
		ctx.Close()
	}
}
