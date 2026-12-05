package inkling2

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/check"
	"github.com/shibukawa/bonsaiai/internal/llm/experts"
	"github.com/shibukawa/bonsaiai/internal/llm/qwen35"
	"github.com/shibukawa/bonsaiai/internal/milcpu"
	"github.com/shibukawa/bonsaiai/internal/mxfp4"
	"github.com/shibukawa/bonsaiai/internal/safetensors"
)

// crossJSON is a small Inkling 2 whose experts are as large as their forms need (64 x 32: whole
// blocks of 32), for checking the conversion against transformers' own model on random weights
// (TestWriteTinyRelease, tools/ref/ref_inkling2.py, TestReference): layers 0 to 5 NVFP4, 6 and 7
// MXFP8, as Inkling-2-Mini's 0 to 19 and 20 to 23.
const crossJSON = `{"architectures": ["Inkling2LoopForConditionalGeneration"], "model_type": "inkling2_loop",
	"text_config": {"model_type": "inkling2_loop_text", "hidden_size": 64, "num_hidden_layers": 8,
		"vocab_size": 48, "unpadded_vocab_size": 40, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
		"swa_num_attention_heads": 4, "swa_num_key_value_heads": 2, "swa_head_dim": 16, "sliding_window_size": 4,
		"d_rel": 3, "rel_extent": 6, "log_scaling_n_floor": 4, "log_scaling_alpha": 0.1, "rms_norm_eps": 1e-6,
		"use_value_norm_no_gamma": true, "qk_l2_clip_threshold": 1.0, "rel_l2_clip_threshold": 0.5,
		"sconv_kernel_size": 4, "final_logit_softcapping": 3.0, "n_layers_per_attn_res_block": 2,
		"attn_res_normalize_values": true, "n_routed_experts": 8, "num_experts_per_tok": 2, "n_shared_experts": 0,
		"intermediate_size": 32, "mlp_gate_softcap": 4.0, "mlp_up_softcap": 25.0, "route_scale": 8.0,
		"use_gate_bias": true, "q_bias": false, "o_bias": false,
		"layer_types": ["hybrid_sliding", "hybrid", "hybrid_sliding", "hybrid", "hybrid_sliding", "hybrid", "hybrid_sliding", "hybrid"],
		"loop_config": {"core_start": 2, "core_end": 6, "num_passes": 3, "gate_rank": 4, "is_varloop": false}}}`

// TestWriteTinyRelease writes, with BONSAIAI_INKLING2_TINY=DIR, a checkpoint of crossJSON in the
// release's form (DIR/release: its text tensors from the synthetic checkpoint, F32, its experts
// random NVFP4 and MXFP8) and DeriveHostExperts's of it (DIR/derived), for
// tools/ref/ref_inkling2.py and TestReference.
func TestWriteTinyRelease(t *testing.T) {
	dir := os.Getenv("BONSAIAI_INKLING2_TINY")
	if dir == "" {
		t.Skip("BONSAIAI_INKLING2_TINY: where to write the checkpoints")
	}
	c, err := ParseConfig([]byte(crossJSON))
	if err != nil {
		t.Fatal(err)
	}
	syn := &scaled{Synthetic: llm.NewSynthetic(c), by: map[string]float32{"q_l2_clip.scale": 200, "wk_dv.weight": 20, "rel_l2_clip.scale": 100, "norm.weight": 10}}
	rel := filepath.Join(dir, "release")
	if err := os.MkdirAll(rel, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(rel, "config.json"), []byte(crossJSON), 0o644); err != nil {
		t.Fatal(err)
	}
	var outs []safetensors.Out
	add := func(name, dtype string, shape []int, b []byte) {
		outs = append(outs, safetensors.Out{Name: name, DType: dtype, Shape: shape, Size: int64(len(b)), Data: bytes.NewReader(b)})
	}
	f32s := func(v []float32) []byte {
		b := make([]byte, 4*len(v))
		for i, x := range v {
			binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(x))
		}
		return b
	}
	for name, shape := range c.Tensors() {
		v, _, err := syn.Get(name)
		if err != nil {
			t.Fatal(err)
		}
		add(name, "F32", shape, f32s(v))
	}
	r := rand.New(rand.NewPCG(15, 16))
	random := func(n, lo, span int) []byte {
		b := make([]byte, n)
		for i := range b {
			b[i] = byte(lo + r.IntN(span))
		}
		return b
	}
	E, H, I := c.NumExperts, c.HiddenSize, c.Intermediate
	for l := range c.NumLayers {
		for _, m := range []struct {
			name       string
			rows, cols int
		}{{"w13_weight", 2 * I, H}, {"w2_weight", H, I}} {
			p := layerPrefix(l) + "mlp.experts." + m.name
			if l < 6 {
				add(p, "U8", []int{E, m.rows, m.cols / 2}, random(E*m.rows*m.cols/2, 0, 256))
				add(p+"_scale", "F8_E4M3", []int{E, m.rows, m.cols / 16}, random(E*m.rows*m.cols/16, 0x28, 0x10)) // 2^-2 .. 2^-1
				amax := make([]float32, E)
				for e := range amax {
					amax[e] = float32(500 + r.IntN(1000))
				}
				add(p+"_amax", "F32", []int{E}, f32s(amax))
				add(p+"_outer_scale_denominator", "F32", []int{1}, f32s([]float32{2688}))
				continue
			}
			v := random(E*m.rows*m.cols, 0, 256)
			for i, b := range v {
				if b&0x7f == 0x7f {
					v[i] = 0
				}
			}
			add(p, "F8_E4M3", []int{E, m.rows, m.cols}, v)
			add(p+"_scale", "U8", []int{E, m.rows, m.cols / 32}, random(E*m.rows*m.cols/32, 118, 2))
		}
	}
	if err := safetensors.Write(filepath.Join(rel, "model.safetensors"), outs, nil); err != nil {
		t.Fatal(err)
	}
	if err := DeriveHostExperts(qwen35.DirSource(rel), "tiny", filepath.Join(dir, "derived"), os.Stderr); err != nil {
		t.Fatal(err)
	}
}

// refValues is a reference's value of a layer of Layers: PREFIX.NAME.bin holds Layers of them.
func refValues(t *testing.T, ref *check.Ref, name string, layers, n int) [][]float32 {
	t.Helper()
	v, ok, err := ref.Extra(name)
	if err != nil || !ok || len(v) != layers*n {
		t.Fatalf("the reference's %s: %d values, %v %v", name, len(v), ok, err)
	}
	out := make([][]float32, layers)
	for i := range out {
		out[i] = v[i*n : (i+1)*n]
	}
	return out
}

// TestReference checks the conversion of a checkpoint DeriveHostExperts wrote
// (BONSAIAI_TEST_INKLING2_DIR) against tools/ref/ref_inkling2.py's reference of it
// (BONSAIAI_TEST_INKLING2_REF, its prefix): each part on its own, fed the reference's inputs (the
// residual, the experts' output and the named values), against the reference's experts' input,
// residual or logits; then the parts chained with the host's experts against the logits.
// BONSAIAI_TEST_INKLING2_FORMAT is the weights' format (fp16 by default), with
// BONSAIAI_TEST_INKLING2_F16=1 every operation rounded to fp16.
func TestReference(t *testing.T) {
	dir, prefix := os.Getenv("BONSAIAI_TEST_INKLING2_DIR"), os.Getenv("BONSAIAI_TEST_INKLING2_REF")
	if dir == "" || prefix == "" {
		t.Skip("BONSAIAI_TEST_INKLING2_DIR and BONSAIAI_TEST_INKLING2_REF: a derived checkpoint and tools/ref/ref_inkling2.py's reference of it")
	}
	c, err := LoadConfig(filepath.Join(dir, "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	w, err := llm.OpenWeights(filepath.Join(dir, "model.safetensors.index.json"), Arch)
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()
	ref, err := check.LoadRef(prefix)
	if err != nil {
		t.Fatal(err)
	}
	n, d, vocab := c.Layers(), c.HiddenSize, c.UnpaddedVocab
	if err := ref.Validate(n, d, vocab); err != nil {
		t.Fatal(err)
	}
	seq := len(ref.IDs)
	if missing, unused, mismatched, ok := llm.Inventory(c, w); ok {
		var extra []string
		for _, u := range unused {
			if !strings.Contains(u, ".mlp.experts.") {
				extra = append(extra, u)
			}
		}
		t.Logf("tensors: %d missing, %d mismatched, %d unused besides the experts %v", len(missing), len(mismatched), len(extra), extra)
		if len(missing)+len(mismatched)+len(extra) > 0 {
			t.Errorf("missing %v, mismatched %v", missing, mismatched)
		}
	}
	moeX := refValues(t, ref, "moe_x", n, seq*d)
	moeO := refValues(t, ref, "moe_o", n, seq*d)
	resid := refValues(t, ref, "resid", n, seq*d)
	format := os.Getenv("BONSAIAI_TEST_INKLING2_FORMAT")
	if format == "" {
		format = "fp16"
	}
	run := milcpu.Options{RoundF16: os.Getenv("BONSAIAI_TEST_INKLING2_F16") == "1"}
	opts := llm.Options{Seq: seq, Format: format}
	parts, err := llm.PlanRouted(c, opts, 1<<40)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("%d tokens, %d layers, format %s, fp16 rounding %v", seq, n, format, run.RoundF16)
	extra := func(name string) []float32 {
		v, ok, err := ref.Extra(name)
		if err != nil || !ok {
			t.Fatalf("the reference has no %s: %v", name, err)
		}
		return v
	}
	worst := 0.0
	type built struct {
		p         *milcpu.Program
		ins, outs []string
		shapes    map[string][]int
	}
	var progs []built
	for _, part := range parts {
		o := opts
		o.Start, o.Layers = part.Start, part.Layers
		p, ins, outs := buildProgram(t, c, w, o)
		b := built{p: p, shapes: map[string][]int{}}
		for _, f := range ins {
			b.ins = append(b.ins, f.Name)
			b.shapes[f.Name] = f.Shape
		}
		for _, f := range outs {
			b.outs = append(b.outs, f.Name)
		}
		progs = append(progs, b)
	}
	// each part on its own, fed the reference's values
	for i, b := range progs {
		start := time.Now()
		part := parts[i]
		first := part.Layers == llm.NoLayers
		in := map[string]milcpu.Tensor{}
		for _, name := range b.ins {
			var v []float32
			switch {
			case name == "x" && first:
				v = ref.Layer(0, d)
			case name == "x":
				v = resid[part.Start]
			case strings.HasPrefix(name, "moe_o_"):
				v = moeO[part.Start]
			default:
				v = extra(name)
			}
			in[name] = milcpu.Tensor{Shape: b.shapes[name], Data: v}
		}
		res, err := b.p.Run(in, run)
		if err != nil {
			t.Fatalf("part %+v: %v", part, err)
		}
		next := part.Start + 1
		if first {
			next = 0
		}
		line := fmt.Sprintf("part %d (layer %d", i, next)
		if next < n {
			sx, _ := check.Compare(res[fmt.Sprintf("moe_x_%d", next)].Data, moeX[next])
			sy, _ := check.Compare(res["y"].Data, resid[next])
			worst = max(worst, sx.RelRMS, sy.RelRMS)
			line += fmt.Sprintf("): experts' input %v; residual %v", sx, sy)
		} else {
			llm.Softcap(res["y"].Data, c.HostSoftcap(opts)) // the host's
			ls, _ := check.CompareLogits(res["y"].Data, ref.Logits, vocab)
			line += fmt.Sprintf(", the head): %v", ls)
		}
		t.Logf("%s, %.1fs", line, time.Since(start).Seconds())
	}
	if worst > 0.01 {
		t.Errorf("a part's relative RMS error %.4f is over 0.01", worst)
	}
	// the whole model, the host running the experts
	rec := &experts.HostRecord{Checkpoint: filepath.Join(dir, "model.safetensors.index.json"), Act: c.ExpertAct(), Layers: map[int]experts.MXFP4{}}
	for v := range n {
		rec.Layers[v] = c.HostExperts(v)
	}
	h, err := experts.OpenHost(rec, c.ExpertShape())
	if err != nil {
		t.Fatal(err)
	}
	defer h.Close()
	routing := c.Routing()
	// each layer's experts on the reference's input, chosen by the router in float32
	for v := range n {
		l := c.WeightLayer(v)
		gate, _, err := w.Get(layerPrefix(l) + "mlp.gate.weight")
		if err != nil {
			t.Fatal(err)
		}
		e := c.NumExperts
		rows, idx, wt, outs := make([][]float32, seq), make([][]int, seq), make([][]float32, seq), make([][]float32, seq)
		for s := range seq {
			rows[s] = moeX[v][s*d : (s+1)*d]
			lg := make([]float32, e)
			for i := range e {
				var z float64
				for j := range d {
					z += float64(gate[i*d+j]) * float64(rows[s][j])
				}
				lg[i] = float32(z)
			}
			idx[s], wt[s], outs[s] = make([]int, c.TopK), make([]float32, c.TopK), make([]float32, d)
			routing.Choose(lg, h.ChoiceBias(v), idx[s], wt[s])
		}
		if err := h.Run(v, rows, idx, wt, outs); err != nil {
			t.Fatal(err)
		}
		var got []float32
		for s := range seq {
			got = append(got, outs[s]...)
		}
		st, _ := check.Compare(got, moeO[v])
		t.Logf("layer %d's experts (weights %d): %v", v, l, st)
	}
	// the whole model: the parts chained with the experts run by the host, or in float64 on their
	// values dequantized (exactExperts), which leaves out the host's int8 vectors
	chain := func(exact bool) check.LogitStats {
		vals := map[string][]float32{}
		cur := ref.Layer(0, d)
		for _, b := range progs {
			in := map[string]milcpu.Tensor{}
			for _, name := range b.ins {
				v := cur
				if name != "x" {
					v = vals[name]
				}
				in[name] = milcpu.Tensor{Shape: b.shapes[name], Data: v}
			}
			res, err := b.p.Run(in, run)
			if err != nil {
				t.Fatal(err)
			}
			for _, name := range b.outs[1:] {
				vals[name] = res[name].Data
			}
			cur = res["y"].Data
			for _, name := range b.outs {
				l, ok := strings.CutPrefix(name, "moe_logits_")
				if !ok {
					continue
				}
				var v int
				fmt.Sscan(l, &v)
				e := c.NumExperts
				rows := make([][]float32, seq)
				idx := make([][]int, seq)
				wt := make([][]float32, seq)
				outs := make([][]float32, seq)
				for s := range seq {
					rows[s] = vals["moe_x_"+l][s*d : (s+1)*d]
					idx[s], wt[s], outs[s] = make([]int, c.TopK), make([]float32, c.TopK), make([]float32, d)
					routing.Choose(vals[name][s*e:(s+1)*e], h.ChoiceBias(v), idx[s], wt[s])
				}
				if exact {
					exactExperts(t, c, dir, v, rows, idx, wt, outs)
				} else if err := h.Run(v, rows, idx, wt, outs); err != nil {
					t.Fatal(err)
				}
				o := make([]float32, 0, seq*d)
				for s := range seq {
					o = append(o, outs[s]...)
				}
				vals["moe_o_"+l] = o
			}
		}
		llm.Softcap(cur, c.HostSoftcap(opts)) // the host's
		ls, err := check.CompareLogits(cur, ref.Logits, vocab)
		if err != nil {
			t.Fatal(err)
		}
		return ls
	}
	t.Logf("whole model, the experts in float64: %v", chain(true))
	t.Logf("whole model, the host's experts: %v", chain(false))
}

// exactExperts runs layer v's experts of the derived checkpoint in dir in float64 on their values
// dequantized (mxfp4.DequantizeNV, DequantizeQ8), adding them into outs.
func exactExperts(t *testing.T, c *Config, dir string, v int, rows [][]float32, idx [][]int, wt [][]float32, outs [][]float32) {
	t.Helper()
	l := c.WeightLayer(v)
	f, err := safetensors.Open(filepath.Join(dir, fmt.Sprintf("model-layer-%02d.safetensors", l)))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	n := c.HostExperts(v)
	get := func(name string) []byte {
		b, err := f.Map(name)
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	floats := func(name string) []float32 {
		v, err := f.Float32(name)
		if err != nil {
			t.Fatal(err)
		}
		return v
	}
	E, H, I := c.NumExperts, c.HiddenSize, c.Intermediate
	matrix := func(e int, gate bool) []float32 {
		rowsN, cols := H, I
		w, s := get(n.DownBlocks), get(n.DownScales)
		var g float32
		if gate {
			rowsN, cols = 2*I, H
			w, s = get(n.GateUpBlocks), get(n.GateUpScales)
		}
		out := make([]float32, rowsN*cols)
		nw, ns := len(w)/E/rowsN, len(s)/E/rowsN
		for r := range rowsN {
			o := e*rowsN + r
			if t, _ := f.Lookup(n.GateUpBlocks); t.DType == "U8" { // NVFP4's values (Q8's are I8)
				g = floats(n.DownFactor)[e]
				if gate {
					g = floats(n.GateUpFactor)[e]
				}
				mxfp4.DequantizeNV(out[r*cols:(r+1)*cols], w[o*nw:(o+1)*nw], s[o*ns:(o+1)*ns], g)
			} else {
				mxfp4.DequantizeQ8(out[r*cols:(r+1)*cols], w[o*nw:(o+1)*nw], s[o*ns:(o+1)*ns])
			}
		}
		return out
	}
	for s := range rows {
		for k, e := range idx[s] {
			gu, dn := matrix(e, true), matrix(e, false)
			act := make([]float64, I)
			for j := range I {
				var g, u float64
				for m := range H {
					g += float64(gu[(2*j)*H+m]) * float64(rows[s][m])
					u += float64(gu[(2*j+1)*H+m]) * float64(rows[s][m])
				}
				act[j] = c.GateSoftcap * math.Tanh(g/c.GateSoftcap) * sigmoid(g) * c.UpSoftcap * math.Tanh(u/c.UpSoftcap)
			}
			for o := range H {
				var y float64
				for j := range I {
					y += float64(dn[o*I+j]) * act[j]
				}
				outs[s][o] += float32(float64(wt[s][k]) * y)
			}
		}
	}
}
