package calib

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/llm"
	_ "github.com/shibukawa/bonsaiai/internal/llm/archs"
	"github.com/shibukawa/bonsaiai/internal/llm/experts"
	"github.com/shibukawa/bonsaiai/internal/tokenizer"
)

func TestRound(t *testing.T) {
	for _, c := range []struct{ in, want float32 }{{1, 1}, {1.1, 1.25}, {3, 3}, {3.1, 3.5}, {100, 112}, {0.3, 0.3125}} {
		if got := Round(c.in); got != c.want {
			t.Errorf("Round(%v) = %v, want %v", c.in, got, c.want)
		}
	}
}

// TestMeasure calibrates a checkpoint (BONSAIAI_TEST_CALIB_DIR; BONSAIAI_TEST_CALIB_FORMAT, int8)
// and shows its ranges.
func TestMeasure(t *testing.T) {
	dir := os.Getenv("BONSAIAI_TEST_CALIB_DIR")
	if dir == "" {
		t.Skip("BONSAIAI_TEST_CALIB_DIR not set")
	}
	a, mdl, err := llm.LoadConfig(filepath.Join(dir, "config.json"), "")
	if err != nil {
		t.Fatal(err)
	}
	w, err := llm.OpenWeights(filepath.Join(dir, "model.safetensors"), a)
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()
	tok, err := tokenizer.Load(filepath.Join(dir, "tokenizer.json"))
	if err != nil {
		t.Fatal(err)
	}
	seqs, err := Seqs(tok, 256)
	if err != nil {
		t.Fatal(err)
	}
	format := os.Getenv("BONSAIAI_TEST_CALIB_FORMAT")
	if format == "" {
		format = "int8"
	}
	r, err := Measure(context.Background(), mdl, w, llm.Options{Format: format, Params: map[string]string{}}, seqs, 2, os.Stderr)
	if err != nil {
		t.Fatal(err)
	}
	for _, n := range r.Names() {
		l := r.Linears[n]
		t.Logf("%-60s in %9.3f (rms %7.3f, %6.0fx) out %9.3f", n, l.In, l.InRMS, l.In/l.InRMS, l.Out)
	}
}

// TestMeasureRouted calibrates a mixture of experts checkpoint (BONSAIAI_TEST_CALIB_DIR) with its
// experts in MXFP4 from the conversion's file (BONSAIAI_TEST_CALIB_EXPERTS: llm.ConvertRoutedGraph's)
// or the checkpoint's own (llm.HostRouted: gpt-oss), int8 but the routers, BONSAIAI_TEST_CALIB_TOKENS
// of each text (256).
func TestMeasureRouted(t *testing.T) {
	dir, ex := os.Getenv("BONSAIAI_TEST_CALIB_DIR"), os.Getenv("BONSAIAI_TEST_CALIB_EXPERTS")
	if dir == "" {
		t.Skip("BONSAIAI_TEST_CALIB_DIR not set")
	}
	a, mdl, err := llm.LoadConfig(filepath.Join(dir, "config.json"), "")
	if err != nil {
		t.Fatal(err)
	}
	rm, ok := mdl.(llm.Routed)
	if !ok {
		t.Fatalf("%s is not a mixture of experts", dir)
	}
	weights := filepath.Join(dir, "model.safetensors")
	if _, err := os.Stat(weights + ".index.json"); err == nil {
		weights += ".index.json"
	}
	w, err := llm.OpenWeights(weights, a)
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()
	tok, err := tokenizer.Load(filepath.Join(dir, "tokenizer.json"))
	if err != nil {
		t.Fatal(err)
	}
	tokens := 256
	if v := os.Getenv("BONSAIAI_TEST_CALIB_TOKENS"); v != "" {
		fmt.Sscan(v, &tokens)
	}
	seqs, err := Seqs(tok, tokens)
	if err != nil {
		t.Fatal(err)
	}
	host := &experts.HostRecord{Checkpoint: ex, Layers: map[int]experts.MXFP4{}, Act: experts.Act{Kind: experts.ActSiLU}}
	formatFor := []string{"feed_forward.gate=fp16"}
	if hm, ok := mdl.(llm.HostRouted); ok { // the checkpoint's own MXFP4 (gpt-oss)
		host.Checkpoint, host.Act, formatFor = weights, hm.ExpertAct(), []string{"mlp.router=fp16"}
		for _, l := range rm.RoutedLayers() {
			host.Layers[l] = hm.HostExperts(l)
		}
	} else {
		if ex == "" {
			t.Skip("BONSAIAI_TEST_CALIB_EXPERTS not set")
		}
		for _, l := range rm.RoutedLayers() {
			host.Layers[l] = experts.MXFP4Names(l, rm.ExpertNames(l).Bias != "")
		}
	}
	r, err := MeasureRouted(context.Background(), mdl, w, llm.Options{Format: "int8", FormatFor: formatFor, Params: map[string]string{}}, host, nil, seqs, 2, os.Stderr)
	if err != nil {
		t.Fatal(err)
	}
	for _, n := range r.Names() {
		l := r.Linears[n]
		t.Logf("%-60s in %9.3f (rms %7.3f, %6.0fx) out %9.3f", n, l.In, l.InRMS, l.In/l.InRMS, l.Out)
	}
}
