package flmdec

import (
	"bytes"
	"context"
	"encoding/binary"
	"fmt"
	"io"
	"os"
	"path/filepath"

	"github.com/shibukawa/bonsaiai/internal/gguf"
	"github.com/shibukawa/bonsaiai/internal/httprange"
	"github.com/shibukawa/bonsaiai/internal/llm/nemotronh"
)

// NHGGUF reads a nemotron_h_moe GGUF (bartowski's Q8_0 of Nemotron-Labs-Cascade-3-30B-A3B): its
// tensors as NHWeights, and its Q8_0 matrices in place (mapped) for NHRef.
type NHGGUF struct {
	F    *gguf.File
	map_ []byte
	imp  *gguf.File // the importance matrix (UseImportance), or nil
}

// UseImportance reads an importance matrix (llama.cpp's imatrix GGUF: in_sum2 and counts of each
// matrix) the experts' images are fitted by.
func (g *NHGGUF) UseImportance(path string) error {
	var f *gguf.File
	var err error
	if httprange.IsURL(path) {
		// read whole (110 MB): a matrix's importance is a few KB, a range each would be thousands
		var body io.ReadCloser
		if body, err = httprange.Get(context.Background(), path, 0, -1); err != nil {
			return err
		}
		b, err := io.ReadAll(body)
		body.Close()
		if err != nil {
			return err
		}
		f, err = gguf.OpenAt(bytes.NewReader(b))
	} else {
		f, err = gguf.Open(path)
	}
	if err != nil {
		return err
	}
	g.imp = f
	return nil
}

// Importance is NHImportance's.
func (g *NHGGUF) Importance(name string, e int) []float32 {
	if g.imp == nil {
		return nil
	}
	t, ok := g.imp.Lookup(name + ".in_sum2")
	if !ok {
		return nil
	}
	n := t.Shape[len(t.Shape)-1]
	sum, err := g.imp.Float32Range(name+".in_sum2", e*n, (e+1)*n)
	if err != nil {
		return nil
	}
	cnt, err := g.imp.Float32Range(name+".counts", e, e+1)
	if err != nil || cnt[0] <= 0 {
		return nil
	}
	for i := range sum {
		sum[i] /= cnt[0]
	}
	return sum
}

// OpenNHGGUF opens and maps the file, or reads it by ranges from a URL (unmapped: Q8 copies).
func OpenNHGGUF(path string) (*NHGGUF, error) {
	if httprange.IsURL(path) {
		f, err := gguf.OpenAt(&httprange.Reader{URL: path})
		if err != nil {
			return nil, fmt.Errorf("flmdec: %s: %w", path, err)
		}
		return &NHGGUF{F: f}, nil
	}
	f, err := gguf.Open(path)
	if err != nil {
		return nil, err
	}
	b, err := mapFile(path)
	if err != nil {
		f.Close()
		return nil, err
	}
	return &NHGGUF{F: f, map_: b}, nil
}

// Close unmaps and closes the file.
func (g *NHGGUF) Close() error {
	if g.map_ != nil {
		unmapFile(g.map_)
	}
	return g.F.Close()
}

// F32 is a tensor dequantized.
func (g *NHGGUF) F32(name string) ([]float32, error) { return g.F.Float32(name) }

// Expert is expert e's rows x cols of a table.
func (g *NHGGUF) Expert(name string, e, rows, cols int) ([]float32, error) {
	return g.F.Float32Range(name, e*rows*cols, (e+1)*rows*cols)
}

// Q8 is a Q8_0 tensor's bytes in the mapped file.
func (g *NHGGUF) Q8(name string) ([]byte, error) {
	t, ok := g.F.Lookup(name)
	if !ok {
		return nil, fmt.Errorf("flmdec: no tensor %s", name)
	}
	if t.Type != gguf.Q8_0 {
		return nil, fmt.Errorf("flmdec: %s is %v, not Q8_0", name, t.Type)
	}
	if g.map_ == nil {
		return g.F.Bytes(name)
	}
	off, _ := g.F.Offset(name)
	return g.map_[off : off+int64(t.Len()/32*34)], nil
}

// Embed is the token table's rows (NHEmbedQ8).
func (g *NHGGUF) Embed(D int) (func(int32, []float32) error, error) {
	t, err := g.Q8("token_embd.weight")
	if err != nil {
		return nil, err
	}
	return NHEmbedQ8(t, D), nil
}

// NHRef is NHProducts on the host from the GGUF's Q8_0 matrices as they are (the reference the
// overlay's rounding and the Q4_K experts are measured against).
type NHRef struct {
	G *NHGGUF
	C *nemotronh.Config
}

// q8Rows writes y = W x for W's rows [r0, r0 + len(y)) of K in-features (Q8_0 rows).
func q8Rows(y []float32, W []byte, r0, K int, x []float32) {
	row := K / 32 * 34
	parallelN(len(y), 20, func(r int) {
		b := W[(r0+r)*row : (r0+r+1)*row]
		var acc float32
		for k := 0; k < K/32; k++ {
			d := f16To32(binary.LittleEndian.Uint16(b[34*k:]))
			q := b[34*k+2 : 34*k+34]
			xs := x[32*k : 32*k+32]
			var s float32
			for j := 0; j < 32; j++ {
				s += float32(int8(q[j])) * xs[j]
			}
			acc += d * s
		}
		y[r] = acc
	})
}

func (r *NHRef) mat(name string, rows, K int, x []float32) ([]float32, error) {
	W, err := r.G.Q8(name)
	if err != nil {
		return nil, err
	}
	y := make([]float32, rows)
	q8Rows(y, W, 0, K, x)
	return y, nil
}

// Dense is NHProducts' Dense.
func (r *NHRef) Dense(i int, which string, x []float32) ([]float32, error) {
	c := r.C
	D := c.HiddenSize
	if i < 0 {
		return r.mat("output.weight", c.VocabSize, D, x)
	}
	switch which {
	case "in":
		return r.mat(nhName(i, "ssm_in.weight"), NHInProj(c), D, x)
	case "out":
		return r.mat(nhName(i, "ssm_out.weight"), D, NHInner(c), x)
	case "qkv":
		H, G, hd := c.NumHeads, c.NumKVHeads, c.HeadDim
		q, err := r.mat(nhName(i, "attn_q.weight"), H*hd, D, x)
		if err != nil {
			return nil, err
		}
		k, err := r.mat(nhName(i, "attn_k.weight"), G*hd, D, x)
		if err != nil {
			return nil, err
		}
		v, err := r.mat(nhName(i, "attn_v.weight"), G*hd, D, x)
		if err != nil {
			return nil, err
		}
		return append(append(q, k...), v...), nil
	case "o":
		return r.mat(nhName(i, "attn_output.weight"), D, c.NumHeads*c.HeadDim, x)
	}
	return nil, fmt.Errorf("flmdec: no product %s", which)
}

// MoE is NHProducts' MoE.
func (r *NHRef) MoE(i int, xn []float32, ids []int, w []float32) ([]float32, error) {
	c := r.C
	D, FF, SF := c.HiddenSize, c.MoEIntermediate, c.SharedIntermediate
	up, err := r.G.Q8(nhName(i, "ffn_up_exps.weight"))
	if err != nil {
		return nil, err
	}
	dn, err := r.G.Q8(nhName(i, "ffn_down_exps.weight"))
	if err != nil {
		return nil, err
	}
	out, err := r.mat(nhName(i, "ffn_up_shexp.weight"), SF, D, xn)
	if err != nil {
		return nil, err
	}
	relu2(out, out)
	if out, err = r.mat(nhName(i, "ffn_down_shexp.weight"), D, SF, out); err != nil {
		return nil, err
	}
	h := make([]float32, FF)
	y := make([]float32, D)
	for k, e := range ids {
		q8Rows(h, up, e*FF, D, xn)
		relu2(h, h)
		q8Rows(y, dn, e*D, FF, h)
		for j := range out {
			out[j] += w[k] * y[j]
		}
	}
	return out, nil
}

// NHRefQ is NHRef with the routed experts from an export's Q4_K images (their exact values, in
// float32 on the host): the experts' quantization alone, without the overlay's arithmetic.
type NHRefQ struct {
	NHRef
	L      *NHLayout
	up, dn map[int][]byte
	Dir    string
}

func (r *NHRefQ) tables(i int) (up, dn []byte, err error) {
	if r.up == nil {
		r.up, r.dn = map[int][]byte{}, map[int][]byte{}
	}
	if r.up[i] == nil {
		if r.up[i], err = os.ReadFile(filepath.Join(r.Dir, nhUpFile(i))); err != nil {
			return
		}
		if r.dn[i], err = os.ReadFile(filepath.Join(r.Dir, nhDnFile(i))); err != nil {
			return
		}
	}
	return r.up[i], r.dn[i], nil
}

// MoE is NHProducts' MoE.
func (r *NHRefQ) MoE(i int, xn []float32, ids []int, w []float32) ([]float32, error) {
	l, c := r.L, r.C
	upT, dnT, err := r.tables(i)
	if err != nil {
		return nil, err
	}
	out, err := r.mat(nhName(i, "ffn_up_shexp.weight"), c.SharedIntermediate, c.HiddenSize, xn)
	if err != nil {
		return nil, err
	}
	relu2(out, out)
	if out, err = r.mat(nhName(i, "ffn_down_shexp.weight"), c.HiddenSize, c.SharedIntermediate, out); err != nil {
		return nil, err
	}
	for k, e := range ids {
		h := make([]float32, l.KFF)
		nc := l.KD / 256
		parallelN(l.FF, 20, func(row int) {
			p, b, rr := row/64, (row%64)/32, row%32
			var acc float32
			for cb := 0; cb < nc; cb++ {
				u := upT[e*l.UpE+((p*nc+cb)*nhUpNB+b)*Unit:]
				for col := 0; col < 256 && 256*cb+col < l.D; col++ {
					acc += Q4KWeight(u, rr, col) * xn[256*cb+col]
				}
			}
			h[row] = acc
		})
		relu2(h, h)
		nc = l.KFF / 256
		parallelN(l.D, 20, func(row int) {
			p, b, rr := row/64, (row%64)/32, row%32
			var acc float32
			for cb := 0; cb < nc; cb++ {
				u := dnT[e*l.DnE+((p*nc+cb)*nhDnNB+b)*Unit:]
				for col := 0; col < 256; col++ {
					acc += Q4KWeight(u, rr, col) * h[256*cb+col]
				}
			}
			out[row] += w[k] * acc
		})
	}
	return out, nil
}
