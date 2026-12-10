package qwen4

import (
	"math"
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
)

// tinyMTPJSON is tinyJSON with a multi-token prediction layer; tinyMTP that layer's model and
// its synthetic checkpoint:
// the layer's tensors and its experts as the release has them (the test's host runs them).
var tinyMTPJSON = strings.Replace(tinyJSON, `"hc_count": 4,`, `"hc_count": 4, "mtp_num_hidden_layers": 1, "mtp_use_dedicated_embeddings": false,
		"mtp": {"hybrid": true, "layer_types": ["full_attention"], "mtp_use_hidden_state_from_layer": null, "num_hidden_layers": 1, "rope_theta": 5000},`, 1)

func tinyMTP(t *testing.T) (*MTP, llm.Synthetic) {
	t.Helper()
	m, err := ParseMTP([]byte(tinyMTPJSON))
	if err != nil {
		t.Fatal(err)
	}
	w := llm.NewSynthetic(m)
	c := m.c
	p := c.layer(0) + "mlp.experts."
	w[p+"gate_up_proj"] = []int{c.NumExperts, 2 * c.MoEIntermediate, c.HiddenSize}
	w[p+"down_proj"] = []int{c.NumExperts, c.HiddenSize, c.MoEIntermediate}
	return m, w
}

// mtpInputs is the layer's inputs for the tokens ids, rounded to fp16 as the programs take them:
// x, row i the embedding of ids[i] (the token after the position), and hid, pseudo random streams
// of the size the model's are.
func mtpInputs(t *testing.T, m *MTP, w llm.Weights, ids []int32) (x, hid []float32) {
	t.Helper()
	x, err := llm.Embed(w, m, ids)
	if err != nil {
		t.Fatal(err)
	}
	for i, v := range x {
		x[i] = mlpackage.Float16Value(mlpackage.Float16Bits(v))
	}
	n := m.c.streams()
	hid = make([]float32, len(ids)*n)
	for i, id := range ids {
		for j := range n {
			v := 1.5 * math.Sin(float64(int(id)*37+j*11+i*5))
			hid[i*n+j] = mlpackage.Float16Value(mlpackage.Float16Bits(float32(v)))
		}
	}
	return x, hid
}

// mtpRef is MtpLayerHC in float64 on the rows x and hid: the logits a row.
func mtpRef(t *testing.T, m *MTP, w llm.Weights, x, hid [][]float64) [][]float64 {
	c := m.c
	r := ref{t, c, w}
	d, hc := c.HiddenSize, c.HCCount
	fe, fh := f16(t, w, mtpPrefix+"fc_embedding.weight"), f16(t, w, mtpPrefix+"fc_hidden.weight")
	h := make([][]float64, len(x))
	for i := range x {
		e := matvec(fe, d, rms(x[i], r.onePlus(mtpPrefix+"pre_fc_norm_embedding.weight"), c.NormEps))
		hn := r.groupRMS(hid[i], mtpPrefix+"pre_fc_norm_hidden.weight")
		for k := range hc {
			row := matvec(fh, d, hn[k*d:(k+1)*d])
			for j := range row {
				row[j] += e[j]
			}
			h[i] = append(h[i], row...)
		}
	}
	_, logits := r.layers(h, nil)
	return logits
}

// The config of a checkpoint without the layer, or with settings not implemented, is refused, and
// the layer's tensors are its own: no n-gram embedding, no indexer, no Gated DeltaNet.
func TestParseMTP(t *testing.T) {
	if _, err := ParseMTP([]byte(tinyJSON)); err == nil {
		t.Error("a config without mtp_num_hidden_layers was taken")
	}
	m, _ := tinyMTP(t)
	if got := m.c.RopeParameters.Theta; got != 5000 {
		t.Errorf("rope_theta %g, want the layer's 5000", got)
	}
	for name := range m.Tensors() {
		ok := strings.HasPrefix(name, mtpPrefix) || name == m.Head() || name == m.Embedding()
		if !ok || strings.Contains(name, "indexer") || strings.Contains(name, ".ple.") || strings.Contains(name, "linear_attn") {
			t.Errorf("tensor %s is not the layer's", name)
		}
	}
	if e := m.HostExperts(0); e.GateUpBlocks != "mtp.layers.0.mlp.experts.gate_up_proj_blocks" || e.Router != "mtp.layers.0.mlp.gate.weight" {
		t.Errorf("the host's experts %+v", e)
	}
	// the model's own config is not changed by the layer's
	c, err := ParseConfig([]byte(tinyJSON))
	if err != nil {
		t.Fatal(err)
	}
	if c.mtp || c.layer(0) != "model.language_model.layers.0." || c.mixer() != "model.language_model.hyper_connection_mixer." {
		t.Errorf("the model's names: %s %s", c.layer(0), c.mixer())
	}
}

// The two parts, chained with the host's experts, compute the reference's logits.
func TestMTPAgainstFP64(t *testing.T) {
	m, w := tinyMTP(t)
	c := m.c
	ids := []int32{3, 1, 4, 1, 5, 9, 2, 6, 5, 3}
	x, hid := mtpInputs(t, m, w, ids)
	want := mtpRef(t, m, w, rows64(x, c.HiddenSize), rows64(hid, c.streams()))
	parts := partsOf(t, m, w, llm.Options{Seq: len(ids), Format: "fp16", FormatFor: []string{"lm_head=fp16"}})
	if len(parts) != 2 {
		t.Fatalf("%d parts, want 2 (up to the router, from the experts)", len(parts))
	}
	got, _, _ := chain(t, c, w, parts, x, map[string][]float32{"hid": hid}, len(ids))
	e := relErr64(got, want, c.VocabSize)
	if e > 1e-4 {
		t.Errorf("logits: relative error %g against the reference", e)
	}
	t.Logf("logits: relative error %.2g", e)
	// the inputs matter: another row of streams, another embedding
	hid2 := append([]float32(nil), hid...)
	copy(hid2[:c.streams()], hid[c.streams():2*c.streams()])
	other, _, _ := chain(t, c, w, parts, x, map[string][]float32{"hid": hid2}, len(ids))
	if e := relErr64(other[:c.VocabSize], want[:1], c.VocabSize); e < 1e-2 {
		t.Errorf("row 0 with another row's streams is within %g of the reference", e)
	}
}

// Steps of 2 tokens with the KV cache the host keeps, the last step padded, and steps of a token,
// give the logits of the whole sequence at once; with the output layer's rows chosen
// (llm.Options.HeadRows), those rows' logits.
func TestMTPCachedSteps(t *testing.T) {
	m, w := tinyMTP(t)
	c := m.c
	ids := []int32{3, 1, 4, 1, 5, 9, 2, 6, 5}
	x, hid := mtpInputs(t, m, w, ids)
	want := mtpRef(t, m, w, rows64(x, c.HiddenSize), rows64(hid, c.streams()))
	d, n := c.HiddenSize, c.streams()
	const cache = 12
	for _, q := range []int{2, 1} {
		for _, head := range [][]int32{nil, {7, 8, 9, 30, 2}} {
			opts := llm.Options{Seq: q, Cache: cache, Format: "fp16", FormatFor: []string{"lm_head=fp16"}, HeadRows: head}
			parts := partsOf(t, m, w, opts)
			vocab := c.VocabSize
			wantRows := want
			if head != nil {
				vocab = len(head)
				wantRows = make([][]float64, len(want))
				for i, row := range want {
					for _, r := range head {
						wantRows[i] = append(wantRows[i], row[r])
					}
				}
			}
			state, shapes := map[string][]float32{}, map[string][]int{}
			for _, pt := range parts {
				for _, f := range pt.ins {
					if llm.CacheInput(f.Name) {
						size := 1
						for _, s := range f.Shape {
							size *= s
						}
						state[f.Name], shapes[f.Name] = make([]float32, size), f.Shape
					}
				}
			}
			if len(state) != 2 {
				t.Fatalf("the state %v, want the layer's keys and values", shapes)
			}
			var got []float32
			for pos := 0; pos < len(ids); pos += q {
				valid := min(q, len(ids)-pos)
				xs, hs := make([]float32, q*d), make([]float32, q*n)
				copy(xs, x[pos*d:(pos+valid)*d])
				copy(hs, hid[pos*n:(pos+valid)*n])
				vals := map[string][]float32{"hid": hs}
				for k, v := range m.StepInputs(pos, valid, q, cache) {
					vals[k] = v
				}
				for k, v := range state {
					vals[k] = v
				}
				y, outs, _ := chain(t, c, w, parts, xs, vals, q)
				got = append(got, y[:valid*vocab]...)
				for name, v := range state {
					nv, ok := outs[name+"_new"]
					if !ok {
						t.Fatalf("no output %s_new", name)
					}
					sh := shapes[name]
					heads, hd := sh[1], sh[3]
					for hh := range heads {
						for r := range valid {
							copy(v[(hh*cache+pos+r)*hd:(hh*cache+pos+r+1)*hd], nv[(hh*q+r)*hd:(hh*q+r+1)*hd])
						}
					}
				}
			}
			if e := relErr64(got, wantRows, vocab); e > 1e-4 {
				t.Errorf("q %d, head rows %v: relative error %g against the reference", q, head, e)
			}
		}
	}
}

// The model's programs with hidden-out output h, the streams after the last layer: every row's,
// or the last row's of a program that computes its logits alone.
func TestHiddenOut(t *testing.T) {
	c, w := tiny(t)
	ids := []int32{3, 1, 4, 1, 5, 9}
	x, ngram := inputs16(t, c, w, ids)
	streams, _ := ref{t, c, w}.forward(rows64(x, c.HiddenSize), rows64(ngram, c.PLEEmbedDim))
	last := streams[len(streams)-1]
	const cache = 16
	for _, lastRow := range []bool{false, true} {
		opts := llm.Options{Seq: len(ids), Cache: cache, LastRow: lastRow, Format: "fp16", FormatFor: []string{"lm_head=fp16"},
			Params: map[string]string{"hidden-out": "1"}}
		parts := partsOf(t, c, w, opts)
		vals := map[string][]float32{"ngram": ngram}
		for k, v := range c.StepInputs(0, len(ids), len(ids), cache) {
			vals[k] = v
		}
		for _, pt := range parts {
			for _, f := range pt.ins {
				if llm.CacheInput(f.Name) {
					size := 1
					for _, s := range f.Shape {
						size *= s
					}
					vals[f.Name] = make([]float32, size)
				}
			}
		}
		if lastRow {
			sel := make([]float32, len(ids))
			sel[len(ids)-1] = 1
			vals["last"] = sel
		}
		_, outs, _ := chain(t, c, w, parts, x, vals, len(ids))
		h, ok := outs["h"]
		if !ok {
			t.Fatalf("last row %v: no output h", lastRow)
		}
		want := last
		if lastRow {
			want = last[len(last)-1:]
		}
		if len(h) != len(want)*c.streams() {
			t.Fatalf("last row %v: h has %d values, want %d rows of %d", lastRow, len(h), len(want), c.streams())
		}
		if e := relErr64(h, want, c.streams()); e > 1e-4 {
			t.Errorf("last row %v: h is %g from the reference's last streams", lastRow, e)
		}
	}
	// without the setting, no h
	parts := partsOf(t, c, w, llm.Options{Seq: 2, Cache: cache, Format: "fp16", FormatFor: []string{"lm_head=fp16"}})
	for _, f := range parts[len(parts)-1].outs {
		if f.Name == "h" {
			t.Error("a program without hidden-out outputs h")
		}
	}
}
