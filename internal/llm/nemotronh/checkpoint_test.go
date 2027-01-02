package nemotronh

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"google.golang.org/protobuf/proto"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/check"
	"github.com/shibukawa/bonsaiai/internal/llm/experts"
	"github.com/shibukawa/bonsaiai/internal/llm/qwen35"
	"github.com/shibukawa/bonsaiai/internal/milcpu"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
	"github.com/shibukawa/bonsaiai/internal/mxfp4"
)

// The programs of the release, in fp16 on the CPU interpreter with the experts in float32 between
// them (chosen as the host chooses them), against tools/ref/ref_nemotronh.py's reference:
//
//	NEMOTRONH_CHECKPOINT=DIR NEMOTRONH_REF=PREFIX go test -run TestCheckpoint -v ./internal/llm/nemotronh/
//
// Each part from an MoE layer's experts to the next one's starts from the reference's hidden state
// (the parts' error does not add up over the layers), and its hidden state after the next MoE
// layer is compared with the reference's; the logits are the last part's on the reference's
// hidden state before it. NEMOTRONH_FORMAT sets the programs' format (fp16 by default; lut8 is the
// recipe's); NEMOTRONH_CHAIN=1 runs the parts one after the other as a run does. With NEMOTRONH_DERIVED=DIR (bonsaiai-dev mxfp4's checkpoint) the experts run on the
// host from its MXFP4 (experts.Host, as bonsaiai runs them); with NEMOTRONH_PACK=FILE from a pack
// (experts.WriteLowbitPack's), and with NEMOTRONH_STATS_OUT=FILE the importance of their columns
// over the run is added to FILE's (experts.Stats, for a pack's rounding).
func TestCheckpoint(t *testing.T) {
	dir, prefix := os.Getenv("NEMOTRONH_CHECKPOINT"), os.Getenv("NEMOTRONH_REF")
	if dir == "" || prefix == "" {
		t.Skip("NEMOTRONH_CHECKPOINT and NEMOTRONH_REF are not set")
	}
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	c, err := ParseConfig(raw)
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
	if err := ref.Validate(c.NumLayers, c.HiddenSize, c.VocabSize); err != nil {
		t.Fatal(err)
	}
	seq, d := len(ref.IDs), c.HiddenSize
	format := os.Getenv("NEMOTRONH_FORMAT")
	if format == "" {
		format = "fp16"
	}
	opts := llm.Options{Seq: seq, Format: format, FormatFor: []string{"lm_head=fp16"}}
	parts, err := llm.PlanRouted(c, opts, 1<<40)
	if err != nil {
		t.Fatal(err)
	}
	run := func(l int, xs, lg []float32) []float32 { return hostRows(t, c, w, l, xs, lg, seq) }
	if dd, pack := os.Getenv("NEMOTRONH_DERIVED"), os.Getenv("NEMOTRONH_PACK"); dd != "" || pack != "" {
		path := filepath.Join(dd, "model.safetensors.index.json")
		if pack != "" {
			path = pack
		}
		rec := &experts.HostRecord{Checkpoint: path, Layers: map[int]experts.MXFP4{}, Act: c.ExpertAct()}
		for _, l := range c.RoutedLayers() {
			rec.Layers[l] = c.HostExperts(l)
		}
		h, err := experts.OpenHostWith(rec, c.ExpertShape(), experts.Placement{Unwired: true})
		if err != nil {
			t.Fatal(err)
		}
		defer h.Close()
		if out := os.Getenv("NEMOTRONH_STATS_OUT"); out != "" {
			// the importance of the experts' columns over the run, added to out's
			st := h.CollectStats()
			defer func() {
				if err := st.AddTo(out); err != nil {
					t.Error(err)
				}
			}()
		}
		run = func(l int, xs, lg []float32) []float32 {
			E, K := c.NumExperts, c.TopK
			rows, idx, wt, out := make([][]float32, seq), make([][]int, seq), make([][]float32, seq), make([][]float32, seq)
			for r := range seq {
				rows[r], idx[r], wt[r], out[r] = xs[r*d:(r+1)*d], make([]int, K), make([]float32, K), make([]float32, d)
				c.Routing().Choose(lg[r*E:(r+1)*E], h.ChoiceBias(l), idx[r], wt[r])
			}
			if err := h.Run(l, rows, idx, wt, out); err != nil {
				t.Fatal(err)
			}
			flat := make([]float32, 0, seq*d)
			for _, o := range out {
				flat = append(flat, o...)
			}
			return flat
		}
	}
	// NEMOTRONH_CHAIN=1: the parts one after the other from the embeddings, their error adding up
	// as in a run (the logits then the whole model's)
	chained := os.Getenv("NEMOTRONH_CHAIN") == "1"
	vals := map[string][]float32{}
	cur := ref.Layer(0, d)
	tmp := t.TempDir()
	for _, part := range parts {
		o := opts
		o.Start, o.Layers = part.Start, part.Layers
		if c.Kind(part.Start) == MoELayer && !chained {
			// from the reference's hidden state after the layer's experts: x is it, the experts'
			// output none
			cur = ref.Layer(part.Start+1, d)
			vals[fmt.Sprintf("moe_o_%d", part.Start)] = make([]float32, seq*d)
		}
		p, ins, outs, done := buildPart(t, c, w, o, tmp)
		in := map[string]milcpu.Tensor{}
		for _, f := range ins {
			v := cur
			if f.Name != "x" {
				var ok bool
				if v, ok = vals[f.Name]; !ok {
					t.Fatalf("part %+v: no value for its input %s", part, f.Name)
				}
			}
			in[f.Name] = milcpu.Tensor{Shape: f.Shape, Data: v}
		}
		res, err := p.Run(in, milcpu.Options{})
		done()
		if err != nil {
			t.Fatalf("part %+v: %v", part, err)
		}
		for _, f := range outs[1:] {
			vals[f.Name] = res[f.Name].Data
		}
		cur = res[outs[0].Name].Data
		for _, f := range outs {
			n, ok := strings.CutPrefix(f.Name, "moe_logits_")
			if !ok {
				continue
			}
			var l int
			fmt.Sscan(n, &l)
			mo := run(l, vals["moe_x_"+n], vals[f.Name])
			vals["moe_o_"+n] = mo
			h := make([]float32, len(cur))
			for i := range h {
				h[i] = cur[i] + mo[i]
			}
			st, err := check.Compare(h, ref.Layer(l+1, d))
			if err != nil {
				t.Fatal(err)
			}
			mark := ""
			if st.RelRMS > 0.01 {
				mark = " <- over 0.01"
			}
			t.Logf("layers %d to %d (%s): %v%s", part.Start, l, c.Pattern[part.Start:l+1], st, mark)
		}
	}
	ls, err := check.CompareLogits(cur, ref.Logits, c.VocabSize)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("logits: %v", ls)
	// the mean loss of the next tokens, the model's and the reference's
	nll := func(lg []float32) float64 {
		var sum float64
		V := c.VocabSize
		for i := 0; i+1 < seq; i++ {
			row := lg[i*V : (i+1)*V]
			m := row[0]
			for _, v := range row {
				m = max(m, v)
			}
			var z float64
			for _, v := range row {
				z += math.Exp(float64(v - m))
			}
			sum += math.Log(z) - float64(row[ref.IDs[i+1]]-m)
		}
		return sum / float64(seq-1)
	}
	t.Logf("loss: model %.4f, reference %.4f", nll(cur), nll(ref.Logits))
	if ls.KL > 0.05 {
		t.Errorf("KL %.4f over 0.05", ls.KL)
	}
}

// buildPart builds a part into its own weight file in dir, which done closes and removes.
func buildPart(t *testing.T, c *Config, w llm.Weights, opts llm.Options, dir string) (p *milcpu.Program, ins, outs []mlpackage.Feature, done func()) {
	t.Helper()
	path := filepath.Join(dir, fmt.Sprintf("part%d.bin", opts.Start))
	blobs, err := mlpackage.NewBlobWriter(path)
	if err != nil {
		t.Fatal(err)
	}
	b := mlpackage.NewBuilder("CoreML8", blobs)
	ins, outs, err = c.BuildCached(b, w, opts)
	if err != nil {
		t.Fatal(err)
	}
	var names []*mlpackage.Var
	for _, o := range outs {
		names = append(names, &mlpackage.Var{Name: o.Name})
	}
	prog := b.Finish(names...)
	if err := blobs.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := (proto.MarshalOptions{Deterministic: true}).Marshal(prog); err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	done = func() { f.Close(); os.Remove(path) }
	if p, err = milcpu.Load(prog, f); err != nil {
		t.Fatal(err)
	}
	return p, ins, outs, done
}

// quant8 is x as the host quantizes it for its products (mxfp4.Vec): int8 of each block of 32
// values' largest magnitude.
func quant8(x []float32) []float32 {
	v := mxfp4.NewVec(len(x))
	v.Quantize(x)
	out := make([]float32, len(x))
	for b := range len(x) / 32 {
		for j := range 16 {
			out[b*32+2*j] = float32(v.Q[b*32+j]) * v.S[b]
			out[b*32+2*j+1] = float32(v.Q[b*32+16+j]) * v.S[b]
		}
	}
	return out
}

// roundMX is v (rows of cols) rounded to MXFP4.
func roundMX(v []float32, cols int) []float32 {
	b, s := make([]byte, cols/2), make([]byte, cols/32)
	out := make([]float32, len(v))
	for o := 0; o < len(v); o += cols {
		mxfp4.Encode(b, s, v[o:o+cols])
		mxfp4.Dequantize(out[o:o+cols], b, s)
	}
	return out
}

// hostRows is layer l's routed experts on the rows of xs (moe_x_N), chosen from the logits lg as
// the host chooses them, in float32 from the release's weights: each chosen expert's weights read
// once for all its rows.
func hostRows(t *testing.T, c *Config, w llm.Weights, l int, xs, lg []float32, rows int) []float32 {
	H, E, K, I := c.HiddenSize, c.NumExperts, c.TopK, c.MoEIntermediate
	n := c.ExpertNames(l)
	bias, _, err := w.Get(n.Bias)
	if err != nil {
		t.Fatal(err)
	}
	byExpert := map[int][][2]float32{} // rows and their weights, by expert
	for r := range rows {
		idx, wt := make([]int, K), make([]float32, K)
		c.Routing().Choose(lg[r*E:(r+1)*E], bias, idx, wt)
		for k, e := range idx {
			byExpert[e] = append(byExpert[e], [2]float32{float32(r), wt[k]})
		}
	}
	out := make([]float32, rows*H)
	for e, rs := range byExpert {
		up, _, err := w.Get(n.Up(e))
		if err != nil {
			t.Fatal(err)
		}
		down, _, err := w.Get(n.Down(e))
		if err != nil {
			t.Fatal(err)
		}
		if os.Getenv("NEMOTRONH_ROUND") == "mxfp4" {
			// the weights rounded to MXFP4, the products in float32: the weights' share of the
			// host's error
			up, down = roundMX(up, H), roundMX(down, I)
		}
		a := make([]float32, I)
		int8Act := os.Getenv("NEMOTRONH_ACT") == "int8"
		for _, rw := range rs {
			r, wt := int(rw[0]), rw[1]
			x := xs[r*H : (r+1)*H]
			if int8Act {
				x = quant8(x)
			}
			for j := range I {
				var s float32
				for i, v := range up[j*H : (j+1)*H] {
					s += v * x[i]
				}
				s = max(s, 0)
				a[j] = s * s
			}
			if int8Act {
				// the host's form of the activations (mxfp4.Vec): int8 over 32 values a block
				copy(a, quant8(a))
			}
			for i := range H {
				var s float32
				for j, v := range down[i*I : (i+1)*I] {
					s += v * a[j]
				}
				out[r*H+i] += wt * s
			}
		}
	}
	return out
}

// A pack of the release's experts in internal/lowbit's formats (experts.WriteLowbitPack), for
// measuring a plan with TestCheckpoint's NEMOTRONH_PACK:
//
//	NEMOTRONH_CHECKPOINT=RELEASE NEMOTRONH_DERIVED=DIR NEMOTRONH_PLAN=0-51:q3k/q3k NEMOTRONH_PACK_OUT=OUT \
//	    [NEMOTRONH_STATS=FILE] go test -run TestWriteLowbitPack -v ./internal/llm/nemotronh/
func TestWriteLowbitPack(t *testing.T) {
	rel, dd, planText, out := os.Getenv("NEMOTRONH_CHECKPOINT"), os.Getenv("NEMOTRONH_DERIVED"), os.Getenv("NEMOTRONH_PLAN"), os.Getenv("NEMOTRONH_PACK_OUT")
	if rel == "" || dd == "" || planText == "" || out == "" {
		t.Skip("NEMOTRONH_CHECKPOINT, NEMOTRONH_DERIVED, NEMOTRONH_PLAN and NEMOTRONH_PACK_OUT are not set")
	}
	raw, err := os.ReadFile(filepath.Join(rel, "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	c, err := ParseConfig(raw)
	if err != nil {
		t.Fatal(err)
	}
	plan, err := experts.ParseLowbitPlan(planText)
	if err != nil {
		t.Fatal(err)
	}
	for l := range plan {
		if c.Kind(l) != MoELayer {
			delete(plan, l)
		}
	}
	var st *experts.Stats
	if p := os.Getenv("NEMOTRONH_STATS"); p != "" {
		if st, err = experts.LoadStats(p); err != nil {
			t.Fatal(err)
		}
	}
	rows, err := OpenRelease(qwen35.DirSource(rel))
	if err != nil {
		t.Fatal(err)
	}
	rec := &experts.HostRecord{Checkpoint: filepath.Join(dd, "model.safetensors.index.json"), Layers: map[int]experts.MXFP4{}, Act: c.ExpertAct()}
	for _, l := range c.RoutedLayers() {
		rec.Layers[l] = c.HostExperts(l)
	}
	var reuse []string // NEMOTRONH_REUSE: packs whose matrices of the plan's formats are copied
	if r := os.Getenv("NEMOTRONH_REUSE"); r != "" {
		reuse = strings.Split(r, ",")
	}
	if err := experts.WriteLowbitPack(rec, c.ExpertShape(), rows, plan, st, out, os.Stderr, reuse...); err != nil {
		t.Fatal(err)
	}
}
