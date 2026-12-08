package cohereasr

import (
	"fmt"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/blocks"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
)

// CrossArch registers the program that turns the encoder's output into the decoder's cross
// attention keys and values, once per clip; it is chosen with -arch.
var CrossArch = &llm.Arch{
	Name:  "cohere-asr-cross",
	Title: "Cohere Transcribe cross attention keys and values",
	Params: []llm.Param{
		{Name: "norm-scale", Default: "max", Usage: normScaleUsage},
		{Name: "audio-frames", Default: "3500", Usage: "mel frames of the encoder's program, whose positions (Tokens) the program reads"},
	},
	Format:     "lut8",
	LoadConfig: func(raw []byte) (llm.Model, error) { return ParseCrossConfig(raw) },
}

func init() { llm.Register(CrossArch) }

// Cross is the projector to the decoder's width and the cross attention's key and value
// projections of every decoder layer (llm.Model).
type Cross struct{ *Config }

// ParseCrossConfig parses config.json for the cross program.
func ParseCrossConfig(raw []byte) (*Cross, error) {
	c, err := ParseConfig(raw)
	if err != nil {
		return nil, err
	}
	return &Cross{c}, nil
}

// Hidden is the encoder's output width, the program's input.
func (c *Cross) Hidden() int { return c.Enc.HiddenSize }

// Layers is 0: the program has no layers of its own, the projections of all the decoder's
// layers at once.
func (c *Cross) Layers() int { return 0 }

// Output is the keys and values of every decoder layer per position.
func (c *Cross) Output() (int, bool) { return 2 * c.Dec.NumLayers * c.Dec.HiddenSize, false }

// Embedding is empty: the input is the encoder's output.
func (c *Cross) Embedding() string { return "" }

// Tensors lists the projector (multi_modal_projector, the checkpoint's encoder_bridge) and the
// cross attention's key and value projections and key norms.
func (c *Cross) Tensors() map[string][]int {
	d := c.Dec.HiddenSize
	t := map[string][]int{projector: {d, c.Enc.HiddenSize}}
	for i := 0; i < c.Dec.NumLayers; i++ {
		p := decLayer(i) + "cross_attention."
		t[p+"k_proj.weight"] = []int{d, d}
		t[p+"v_proj.weight"] = []int{d, d}
		t[p+"k_norm.weight"] = []int{c.Dec.HeadDim}
		if c.Dec.AttentionBias {
			t[p+"k_proj.bias"] = []int{d}
			t[p+"v_proj.bias"] = []int{d}
		}
	}
	return t
}

// CrossHeads is the rows of the cross program's output y (1, CrossHeads, positions, head_dim):
// layer N's keys are heads [2N heads, (2N+1) heads), its values the next heads, each as the
// decoder's inputs xk_N and xv_N (1, heads, positions, head_dim) take them.
func (c *Config) CrossHeads() int { return 2 * c.Dec.NumLayers * c.Dec.NumHeads }

// Build writes the program: its input x is the encoder's last hidden state (1, positions,
// encoder width), its output y the keys (after the key norm) and values (1, CrossHeads,
// positions, head_dim).
func (c *Cross) Build(b *mlpackage.Builder, w llm.Weights, opts llm.Options) (ins []mlpackage.Feature, out mlpackage.Feature, err error) {
	frames, err := Frames(CrossArch.Param(opts, "audio-frames"))
	if err != nil {
		return nil, out, err
	}
	if opts.Cache > 0 || opts.Start > 0 {
		return nil, out, fmt.Errorf("cohereasr: the cross program is in one piece, without a cache")
	}
	if opts.Group == 0 {
		opts.Group = 16
	}
	if opts.Format == "" {
		opts.Format = CrossArch.Format
	}
	normScale, err := NormScale(CrossArch.Param(opts, "norm-scale"))
	if err != nil {
		return nil, out, err
	}
	g := &blocks.Graph{Name: "cohereasr", B: b, W: w, Opts: opts}
	dc := &c.Dec
	n, nh, hd := Tokens(frames), dc.NumHeads, dc.HeadDim
	err = blocks.Run(func() {
		x := b.Input("x", mlpackage.Float16, 1, n, c.Enc.HiddenSize)
		ins = []mlpackage.Feature{{Name: "x", DType: mlpackage.Float16, Shape: x.Shape}}
		enc := g.Linear(x, projector, "", dc.HiddenSize)
		var parts []*mlpackage.Var
		for i := 0; i < dc.NumLayers; i++ {
			p := decLayer(i) + "cross_attention."
			k := g.SplitHeads(linear(g, enc, p+"k_proj", dc.AttentionBias, nh*hd), nh, hd)
			k = headNorm(g, k, p+"k_norm.weight", hd, dc.RMSNormEps, normScale)
			v := g.SplitHeads(linear(g, enc, p+"v_proj", dc.AttentionBias, nh*hd), nh, hd)
			parts = append(parts, g.ToHeads(k), g.ToHeads(v))
		}
		y := g.B.NamedOp("concat", "y", map[string]any{"values": parts, "axis": b.ScalarI32(1), "interleave": b.ScalarBool(false)}, mlpackage.Float16, 1, c.CrossHeads(), n, hd)
		out = mlpackage.Feature{Name: y.Name, DType: mlpackage.Float16, Shape: y.Shape}
	})
	return ins, out, err
}

// linear is nn.Linear with its bias when bias is set.
func linear(g *blocks.Graph, x *mlpackage.Var, name string, bias bool, out int) *mlpackage.Var {
	if bias {
		return g.LinearBias(x, name+".weight", name+".bias", "", out)
	}
	return g.Linear(x, name+".weight", "", out)
}
