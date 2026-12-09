// Package lfm3dflash is Lottolabs' DFlash-style block drafter for LFM3-1.7B
// (Lottolabs/LFM3-1.7B-DFlash-Drafter, code/drafter.py): a small decoder that guesses the
// block-1 tokens after the one just picked (the anchor) in one call, from the target's residual
// stream, for speculative decoding.
//
// The target's features at a position are its residual stream after some of its layers (taps:
// Hugging Face's model.layers[K] outputs, counted from 0; LFM3's Arch param taps), each RMS
// normed without a weight, side by side; fc and hidden_norm project them into one context row a
// position. A block is block rows at the anchor's position a and after: each starts as the
// anchor's embedding plus ctx_gain times the context row of a-1 plus a learned vector of its
// offset (mask; the "direct path", row 0's zero). Each decoder layer (pre-norm attention with
// q/k norms and RoPE, pre-norm SwiGLU) attends from the block's rows over the keys and values of
// the context rows a-window … a-1 (projected from the context rows as they are, no norm before)
// and of the block's own rows, with no mask inside the block. After the final norm, rows 1 to
// block-1 are scored by the target's tied embedding restricted to a draft vocabulary
// (draft_vocab.json): row i guesses the token at a+i.
//
// The drafter has no embedding table and no output layer of its own: both are the target's.
package lfm3dflash

import (
	"encoding/json"
	"fmt"
)

// Config is the drafter's config.json.
type Config struct {
	HiddenSize       int     `json:"hidden"`
	TargetHidden     int     `json:"target_hidden"`
	NumHeads         int     `json:"heads"`
	NumKVHeads       int     `json:"kv_heads"`
	HeadDim          int     `json:"head_dim"`
	IntermediateSize int     `json:"ffn"`
	NumLayers        int     `json:"layers"`
	BlockSize        int     `json:"block"`
	WindowSize       int     `json:"window"`
	RopeTheta        float64 `json:"theta"`
	TargetLayers     []int   `json:"taps"`
	Direct           bool    `json:"direct"`
	DraftVocab       int     `json:"draft_vocab"`

	// Head names the target's output layer (in the program, the rows of the draft vocabulary:
	// llm.Options.HeadRows), its tied embedding table, and VocabSize is its rows: set by the
	// caller, the drafter's checkpoint has neither
	Head      string
	VocabSize int
}

// Norm epsilons of drafter.py: RMSNorm's default, and the taps' norm without a weight.
const (
	NormEps = 1e-5
	TapEps  = 1e-6
)

// ParseConfig parses the drafter's config.json and refuses what the program does not implement.
func ParseConfig(raw []byte) (*Config, error) {
	var c Config
	if err := json.Unmarshal(raw, &c); err != nil {
		return nil, err
	}
	switch {
	case c.HiddenSize <= 0 || c.NumLayers <= 0 || c.NumHeads <= 0 || c.NumKVHeads <= 0 || c.HeadDim <= 0 || c.IntermediateSize <= 0:
		return nil, fmt.Errorf("lfm3dflash: hidden, layers, heads, kv_heads, head_dim and ffn are needed")
	case c.NumHeads%c.NumKVHeads != 0:
		return nil, fmt.Errorf("lfm3dflash: %d heads over %d kv heads", c.NumHeads, c.NumKVHeads)
	case c.HeadDim%2 != 0:
		return nil, fmt.Errorf("lfm3dflash: head_dim %d is odd", c.HeadDim)
	case c.TargetHidden <= 0:
		return nil, fmt.Errorf("lfm3dflash: no target_hidden")
	case c.BlockSize < 2:
		return nil, fmt.Errorf("lfm3dflash: block %d", c.BlockSize)
	case c.WindowSize <= 0:
		return nil, fmt.Errorf("lfm3dflash: window %d", c.WindowSize)
	case c.RopeTheta <= 0:
		return nil, fmt.Errorf("lfm3dflash: no theta")
	case len(c.TargetLayers) == 0:
		return nil, fmt.Errorf("lfm3dflash: no taps")
	case !c.Direct:
		// drafter.py's other block ([embed(anchor), mask, mask, …]) has a mask of one row
		return nil, fmt.Errorf("lfm3dflash: a block without the direct path is not supported")
	case c.DraftVocab <= 0:
		return nil, fmt.Errorf("lfm3dflash: no draft_vocab")
	}
	for i, k := range c.TargetLayers {
		if k < 0 || (i > 0 && k <= c.TargetLayers[i-1]) {
			return nil, fmt.Errorf("lfm3dflash: taps %v: layers in increasing order", c.TargetLayers)
		}
	}
	c.Head = "model.embed_tokens.weight"
	return &c, nil
}

// Features is the width of the target's features at a position: its taps side by side.
func (c *Config) Features() int { return len(c.TargetLayers) * c.TargetHidden }

// Block is the rows of a block: the anchor's and block-1 drafts'.
func (c *Config) Block() int { return c.BlockSize }

// Window is the context rows before the anchor a block sees.
func (c *Config) Window() int { return c.WindowSize }

func (c *Config) layer(i int) string { return fmt.Sprintf("layers.%d.", i) }
