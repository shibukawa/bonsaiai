package flmdec

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"

	"github.com/shibukawa/bonsaiai/internal/llm/qwen4"
	"github.com/shibukawa/bonsaiai/internal/mxfp4"
	"github.com/shibukawa/bonsaiai/internal/safetensors"
)

// Checkpoint is a Qwen4 checkpoint's tensors (its shards by the index), read as float32.
type Checkpoint struct {
	Dir    string
	Config *qwen4.Config
	files  map[string]*safetensors.File // by the tensor's name
	all    []*safetensors.File
}

// OpenCheckpoint opens the checkpoint in dir (config.json, model.safetensors.index.json).
func OpenCheckpoint(dir string) (*Checkpoint, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	cfg, err := qwen4.ParseConfig(raw)
	if err != nil {
		return nil, err
	}
	var idx struct {
		WeightMap map[string]string `json:"weight_map"`
	}
	b, err := os.ReadFile(filepath.Join(dir, "model.safetensors.index.json"))
	if err != nil {
		return nil, err
	}
	if err := json.Unmarshal(b, &idx); err != nil {
		return nil, err
	}
	c := &Checkpoint{Dir: dir, Config: cfg, files: map[string]*safetensors.File{}}
	open := map[string]*safetensors.File{}
	for name, file := range idx.WeightMap {
		f, ok := open[file]
		if !ok {
			if f, err = safetensors.Open(filepath.Join(dir, file)); err != nil {
				return nil, err
			}
			if err := f.MapFile(); err != nil {
				return nil, err
			}
			open[file] = f
			c.all = append(c.all, f)
		}
		c.files[name] = f
	}
	return c, nil
}

// Close closes the shards.
func (c *Checkpoint) Close() {
	for _, f := range c.all {
		f.Close()
	}
}

// F32 is a tensor of the text model (the config's prefix before name) as float32.
func (c *Checkpoint) F32(name string) ([]float32, error) {
	full := c.Config.Prefix + name
	f, ok := c.files[full]
	if !ok {
		if f, ok = c.files[name]; !ok {
			return nil, fmt.Errorf("flmdec: no tensor %s", full)
		}
		full = name
	}
	return f.Float32(full)
}

// Bytes is a tensor's bytes in place (mapped).
func (c *Checkpoint) Bytes(name string) ([]byte, error) {
	full := c.Config.Prefix + name
	f, ok := c.files[full]
	if !ok {
		return nil, fmt.Errorf("flmdec: no tensor %s", full)
	}
	return f.Map(full)
}

// Expert is expert e of a table as float32 rows x K: the release's BF16 [experts, rows, K] (name),
// or bonsaiai's derived MXFP4 (name_blocks, name_scales: [experts, rows, K/32, 16] and
// [experts, rows, K/32]).
func (c *Checkpoint) Expert(name string, e, rows, K int) ([]float32, error) {
	if f, ok := c.files[c.Config.Prefix+name]; ok {
		// the release's own table: [experts, rows, K] in BF16, gate_up_proj's gate the first half
		// of the rows and the up the second (already the order out has)
		return f.Float32Range(c.Config.Prefix+name, e*rows*K, (e+1)*rows*K)
	}
	blocks, err := c.Bytes(name + "_blocks")
	if err != nil {
		return nil, err
	}
	scales, err := c.Bytes(name + "_scales")
	if err != nil {
		return nil, err
	}
	nb := K / mxfp4.Block
	w := blocks[e*rows*nb*16 : (e+1)*rows*nb*16]
	s := scales[e*rows*nb : (e+1)*rows*nb]
	out := make([]float32, rows*K)
	// gate_up_proj of bonsaiai's derived checkpoint (qwen4.DeriveMXFP4, gpt-oss's layout): the gate
	// the even rows, the up the odd; out has the gate's rows, then the up's
	interleaved := strings.HasSuffix(name, "gate_up_proj")
	for r := 0; r < rows; r++ {
		dst := r
		if interleaved {
			dst = r/2 + (r%2)*(rows/2)
		}
		mxfp4.Dequantize(out[dst*K:(dst+1)*K], w[r*nb*16:(r+1)*nb*16], s[r*nb:(r+1)*nb])
	}
	return out, nil
}

// Layout is the rounds of a layer's buffer (the engine's, qwen4_moe_decode.cpp), the same for
// every layer of a kind, and of the head's.
type Layout struct {
	HcdA, HcuA, HcdF, HcuF, SHGU, SHD *Round
	RouterOff                         int
	Out, InG, InA                     *Round
	GDNBytes, AttnBytes               int
	Head                              [2]*Round // the final mixer's down and up
	HeadBytes                         int
	LM                                *Round
	LMBytes                           int
}

// NewLayout plans Qwen4-35B-A3B's rounds.
func NewLayout(c *qwen4.Config) (*Layout, error) {
	D, N, R := c.HiddenSize, c.HCCount, c.HCLowRank
	ND := N * D
	l := &Layout{}
	off := 0
	next := func(n, k int, force int, pk bool) *Round {
		r, err := Plan(n, k, off, force, pk)
		if err != nil {
			panic(err)
		}
		off += r.Bytes()
		return r
	}
	l.HcdA, l.HcuA = next(R, ND, 0, false), next(ND, R, 0, false)
	l.HcdF, l.HcuF = next(R, ND, 0, false), next(ND, R, 0, false)
	l.SHGU = next(2*c.SharedIntermediate, D, 0, true)
	l.SHD = next(D, c.SharedIntermediate, 0, true)
	l.RouterOff = off
	off += c.NumExperts * Unit
	qd := c.LinearValueHeads * c.LinearValueDim
	l.Out = next(D, qd, 0, true)
	inOff := off
	gdnRows := 2*c.LinearKeyHeads*c.LinearKeyDim + qd + qd + 2*c.LinearValueHeads
	l.InG = next(gdnRows, D, 4, true)
	l.GDNBytes = off + PkSlack
	off = inOff
	// q (each head's q then its gate) | k | v | the indexer's queries | its key
	// 4 units a group, as InG's: the prefill overlay's shim DMA streams a group's units as equally
	// spaced runs, which the 5 the plan would take are not
	l.InA = next(2*c.NumHeads*c.HeadDim+2*c.NumKVHeads*c.HeadDim+(c.IndexerHeads+1)*c.IndexerHeadDim, D, 4, true)
	l.AttnBytes = off + PkSlack
	off = 0
	l.Head = [2]*Round{next(R, ND, 0, false), next(ND, R, 0, false)}
	l.HeadBytes = off + PkSlack
	off = 0
	l.LM = next(c.VocabSize, D, 0, true)
	l.LMBytes = off + PkSlack
	return l, nil
}

// parallel runs f(i) for i in [0, n) on the CPUs.
func parallel(n int, f func(i int)) {
	var wg sync.WaitGroup
	ch := make(chan int)
	for w := 0; w < runtime.NumCPU(); w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := range ch {
				f(i)
			}
		}()
	}
	for i := 0; i < n; i++ {
		ch <- i
	}
	close(ch)
	wg.Wait()
}

// quantizeQ8P is QuantizeQ8 a band of 64 rows at a time on the CPUs (N a multiple of 64: the
// blocks are [N/64][K/256][2]).
func quantizeQ8P(w []float32, N, K int) []byte {
	if N%64 != 0 {
		panic(fmt.Sprintf("flmdec: q8 of %d rows (64 a band)", N))
	}
	q := make([]byte, N/32*(K/256)*q8Block)
	band := (K / 256) * 2 * q8Block
	parallel(N/64, func(i int) {
		copy(q[i*band:(i+1)*band], QuantizeQ8(w[i*64*K:(i+1)*64*K], 64, K))
	})
	return q
}

// LayerImage writes layer i's buffer (its dense rounds and router) into buf.
func (l *Layout) LayerImage(c *Checkpoint, i int, buf []byte) error {
	cfg := c.Config
	p := fmt.Sprintf("layers.%d.", i)
	get := func(name string) []float32 {
		v, err := c.F32(p + name)
		if err != nil {
			panic(err)
		}
		return v
	}
	D, N, R := cfg.HiddenSize, cfg.HCCount, cfg.HCLowRank
	ND := N * D
	q8 := func(w []float32, n, k int) Part { return Part{Q: quantizeQ8P(w, n, k), N: n} }
	for _, h := range []struct {
		name     string
		down, up *Round
	}{{"attn_hyper_connection.", l.HcdA, l.HcuA}, {"mlp_hyper_connection.", l.HcdF, l.HcuF}} {
		d := q8(get(h.name+"input_mix_weight_down.weight"), R, ND)
		d.DS = 1 / float32(N)
		if err := h.down.Pack(buf, d); err != nil {
			return err
		}
		if err := h.up.Pack(buf, q8(get(h.name+"input_mix_weight_up.weight"), ND, R)); err != nil {
			return err
		}
	}
	SI := cfg.SharedIntermediate
	if err := l.SHGU.Pack(buf, q8(get("mlp.shared_expert.gate_proj.weight"), SI, D), q8(get("mlp.shared_expert.up_proj.weight"), SI, D)); err != nil {
		return err
	}
	if err := l.SHD.Pack(buf, q8(get("mlp.shared_expert.down_proj.weight"), D, SI)); err != nil {
		return err
	}
	(&MoE{RouterOff: l.RouterOff}).WriteRouter(buf, get("mlp.gate.weight"))
	if cfg.IsLinear(i) {
		HV, dv := cfg.LinearValueHeads, cfg.LinearValueDim
		out := get("linear_attn.out_proj.weight")
		nw := get("linear_attn.norm.weight")
		K := HV * dv
		for r := 0; r < D; r++ {
			for k := 0; k < K; k++ {
				out[r*K+k] *= nw[k%dv]
			}
		}
		if err := l.Out.Pack(buf, q8(out, D, K)); err != nil {
			return err
		}
		qkv := 2*cfg.LinearKeyHeads*cfg.LinearKeyDim + K
		ab := append(get("linear_attn.in_proj_a.weight"), get("linear_attn.in_proj_b.weight")...) // a | b: one band
		return l.InG.Pack(buf, q8(get("linear_attn.in_proj_qkv.weight"), qkv, D), q8(get("linear_attn.in_proj_z.weight"), K, D),
			q8(ab, 2*HV, D))
	}
	H, G, hd := cfg.NumHeads, cfg.NumKVHeads, cfg.HeadDim
	if err := l.Out.Pack(buf, q8(get("self_attn.o_proj.weight"), D, H*hd)); err != nil {
		return err
	}
	return l.InA.Pack(buf, q8(get("self_attn.q_proj.weight"), 2*H*hd, D), q8(get("self_attn.k_proj.weight"), G*hd, D),
		q8(get("self_attn.v_proj.weight"), G*hd, D), q8(get("self_attn.indexer.index_qk_proj.weight"), (cfg.IndexerHeads+1)*cfg.IndexerHeadDim, D))
}

// ExpertImages writes layer i's experts into gu and dn (the engine's expert buffers: an expert half's
// gate | up units [g 8][cb 8][gate, up], its down units [g 16][cb 2][2 row blocks]).
func (l *Layout) ExpertImages(c *Checkpoint, i int, gu, dn []byte) error {
	cfg := c.Config
	D, I := cfg.HiddenSize, cfg.MoEIntermediate
	p := fmt.Sprintf("layers.%d.mlp.experts.", i)
	var err error
	var mu sync.Mutex
	parallel(cfg.NumExperts, func(id int) {
		g, e1 := c.Expert(p+"gate_up_proj", id, 2*I, D)
		d, e2 := c.Expert(p+"down_proj", id, D, I)
		if e1 != nil || e2 != nil {
			mu.Lock()
			err = fmt.Errorf("flmdec: layer %d expert %d: %v %v", i, id, e1, e2)
			mu.Unlock()
			return
		}
		for h := 0; h < 2; h++ {
			for gg := 0; gg < 8; gg++ {
				for cb := 0; cb < 8; cb++ {
					for b := 0; b < 2; b++ {
						u := GUUnit(id, h, gg, cb, b) * Unit
						row := 256*h + 32*gg + b*I
						QuantizeQ4KUnit(gu[u:u+Unit], g[row*D+256*cb:], D)
					}
				}
			}
			for gg := 0; gg < 16; gg++ {
				for cb := 0; cb < 2; cb++ {
					for b := 0; b < 2; b++ {
						u := ((((id*2+h)*16+gg)*2+cb)*2 + b) * Unit
						row := 1024*h + 64*gg + 32*b
						QuantizeQ4KUnit(dn[u:u+Unit], d[row*I+256*cb:], I)
					}
				}
			}
		}
	})
	return err
}

// HeadImages writes the final mixer's rounds into head and the LM head's into lm.
func (l *Layout) HeadImages(c *Checkpoint, head, lm []byte) error {
	cfg := c.Config
	D, N, R := cfg.HiddenSize, cfg.HCCount, cfg.HCLowRank
	ND := N * D
	down, err := c.F32("hyper_connection_mixer.input_mix_weight_down.weight")
	if err != nil {
		return err
	}
	up, err := c.F32("hyper_connection_mixer.input_mix_weight_up.weight")
	if err != nil {
		return err
	}
	if err := l.Head[0].Pack(head, Part{Q: quantizeQ8P(down, R, ND), N: R, DS: 1 / float32(N)}); err != nil {
		return err
	}
	if err := l.Head[1].Pack(head, Part{Q: quantizeQ8P(up, ND, R), N: ND}); err != nil {
		return err
	}
	w, err := c.F32("lm_head.weight")
	if err != nil {
		return err
	}
	return l.LM.Pack(lm, Part{Q: quantizeQ8P(w, cfg.VocabSize, D), N: cfg.VocabSize})
}
