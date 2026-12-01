package mil

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"

	"github.com/shibukawa/bonsaiai/internal/imagegen/milpart"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
)

// ConScale divides the connector's residual stream in its programs (Qwen2's reach the thousands
// in a few channels): proj_in and the output projections carry it.
const ConScale = 16

// Connector is the connector's shape (connector/config.json: a Qwen2 model whose attention
// Ming makes bidirectional) over the CapQueries rows of the learned queries.
type Connector struct {
	Hidden, Layers, Heads, KVHeads, HeadDim, MLP int
	Theta, Eps                                   float64
	// In is Ling's width (proj_in's input), Out the DiT's first caption's (proj_out's output).
	In, Out int
}

// ReadConnector reads root/connector/config.json.
func ReadConnector(root string, in, out int) (Connector, error) {
	b, err := os.ReadFile(filepath.Join(root, "connector", "config.json"))
	if err != nil {
		return Connector{}, err
	}
	var cfg struct {
		Type    string  `json:"model_type"`
		Hidden  int     `json:"hidden_size"`
		Layers  int     `json:"num_hidden_layers"`
		Heads   int     `json:"num_attention_heads"`
		KV      int     `json:"num_key_value_heads"`
		MLP     int     `json:"intermediate_size"`
		Theta   float64 `json:"rope_theta"`
		Eps     float64 `json:"rms_norm_eps"`
		Act     string  `json:"hidden_act"`
		Scaling any     `json:"rope_scaling"`
	}
	if err := json.Unmarshal(b, &cfg); err != nil {
		return Connector{}, fmt.Errorf("ming: connector/config.json: %w", err)
	}
	if cfg.Type != "qwen2" || cfg.Act != "silu" || cfg.Scaling != nil || cfg.Heads%cfg.KV != 0 {
		return Connector{}, fmt.Errorf("ming: the connector is %s (%s, rope_scaling %v), not Qwen2's", cfg.Type, cfg.Act, cfg.Scaling)
	}
	return Connector{Hidden: cfg.Hidden, Layers: cfg.Layers, Heads: cfg.Heads, KVHeads: cfg.KV, HeadDim: cfg.Hidden / cfg.Heads,
		MLP: cfg.MLP, Theta: cfg.Theta, Eps: cfg.Eps, In: in, Out: out}, nil
}

// ConnectorGroups splits the connector's layers into programs of at most per each.
func ConnectorGroups(c Connector, per int) [][2]int {
	var out [][2]int
	for first := 0; first < c.Layers; first += per {
		out = append(out, [2]int{first, min(per, c.Layers-first)})
	}
	return out
}

// ConnectorPart is the connector's layers first..first+count-1 over the CapQueries rows: input x
// (1, CapQueries, hidden), the residual divided by ConScale; for the first group x is the
// queries' last hidden state of Ling (1, CapQueries, In), which proj_in embeds. The last group
// ends with the final norm and proj_out: output (1, CapQueries, Out), the DiT's first caption;
// else the residual. Every row attends to every row (Ming sets is_causal false), the positions
// 0.. as Qwen2's RoPE.
func ConnectorPart(c Connector, first, count int) *Part {
	return part(fmt.Sprintf("con_%02d", first), func(g *graph) {
		R := CapQueries
		var x *mlpackage.Var
		if first == 0 {
			q := g.Input("x", 1, R, c.In)
			x = g.Scale(g.LinearBias(q, "mlp.proj_in.weight", "mlp.proj_in.bias", "", c.Hidden), 1.0/ConScale)
		} else {
			x = g.Input("x", 1, R, c.Hidden)
		}
		cos, sin := g.RopeTables("con", milpart.InvFreq(c.HeadDim, c.Theta), R, c.HeadDim)
		for i := first; i < first+count; i++ {
			x = qwen2Layer(g, c, i, x, cos, sin)
		}
		if first+count == c.Layers {
			h := g.ScaledRMSNorm(x, "con.model.norm.weight", c.Eps)
			x = g.LinearBias(h, "mlp.proj_out.weight", "mlp.proj_out.bias", "", c.Out)
		}
		g.Output(x)
	})
}

func qwen2Layer(g *graph, c Connector, i int, x, cos, sin *mlpackage.Var) *mlpackage.Var {
	p := fmt.Sprintf("con.model.layers.%d.", i)
	R, D := x.Shape[1], c.HeadDim
	h := g.ScaledRMSNorm(x, p+"input_layernorm.weight", c.Eps)
	proj := func(name string, heads int, rope bool) *mlpackage.Var {
		y := g.Reshape(g.LinearBias(h, p+"self_attn."+name+"_proj.weight", p+"self_attn."+name+"_proj.bias", "", heads*D), 1, R, heads, D)
		if rope {
			y = g.ApplyRope(y, cos, sin)
		}
		return g.Transpose(y, 0, 2, 1, 3)
	}
	q, k, v := proj("q", c.Heads, true), proj("k", c.KVHeads, true), proj("v", c.KVHeads, false)
	o := g.SDPAGrouped(q, k, v, 1/math.Sqrt(float64(D)), nil)
	x = g.Add(x, g.LinearS(g.Merge(o), p+"self_attn.o_proj.weight", "", c.Hidden, 1.0/ConScale))
	h = g.ScaledRMSNorm(x, p+"post_attention_layernorm.weight", c.Eps)
	return g.Add(x, g.SwiGLU(h, p+"mlp.gate_proj.weight", p+"mlp.up_proj.weight", p+"mlp.down_proj.weight", c.MLP, c.Hidden, 1.0/ConScale))
}
