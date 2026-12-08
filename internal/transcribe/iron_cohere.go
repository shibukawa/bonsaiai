package transcribe

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/llm/cohereasr"
	"github.com/shibukawa/bonsaiai/internal/llm/iron"
	"github.com/shibukawa/bonsaiai/internal/mapped"
	"github.com/shibukawa/bonsaiai/internal/safetensors"
	"github.com/shibukawa/bonsaiai/internal/vecops"
)

// Cohere Transcribe on AMD's NPU: the export of tools/amd/iron_cohere_asr.py (NAME.amd-npu2:
// encoder/, decoder/, subsampler.safetensors, model.json of kind cohere_asr, vocab.json (the part
// of the checkpoint's tokenizer.json cohereasr.LoadVocab decodes with: an export holds no
// tokenizer.json, internal/finish) and the checkpoint's config.json and generation_config.json).
// The host computes a chunk's log mel frames and the encoder's subsampler (cohereasr.Subsampler:
// the three stride 2 convolutions, whose weights subsampler.safetensors holds), the encoder graph
// the rest of the encoder and the decoder's cross attention keys and values, which the host
// copies into the decoder graph's states once a chunk; the decoder graph reads one token's
// embedding (decoder/embed.bin, looked up here) and its position's rotary angles a call, holds
// its KV cache in its states and gives the logits. cohere.go's chunking, prompt and decoding run
// over it as over the converted programs.

// cohereIronFiles are the files of the export besides the graphs' manifests.
var cohereIronFiles = []string{"subsampler.safetensors", "decoder/embed.bin", "config.json", cohereVocab}

// cohereVocab is the export's vocabulary (tools/amd/iron_cohere_asr.py's write_vocab).
const cohereVocab = "vocab.json"

// cohereIronMeta is model.json of an export of tools/amd/iron_cohere_asr.py.
type cohereIronMeta struct {
	Kind      string `json:"kind"`
	Rows      int    `json:"rows"`      // the encoder's rows: its positions padded
	Frames    int    `json:"frames"`    // a chunk's mel frames at most
	Positions int    `json:"positions"` // the encoder's positions of Frames
	Flat      int    `json:"flat"`      // the subsampler's output a position
	Cache     int    `json:"cache"`     // the decoder's KV cache
	Config    struct {
		Hidden     int `json:"hidden"`
		DecHidden  int `json:"dec_hidden"`
		DecLayers  int `json:"dec_layers"`
		DecHeadDim int `json:"dec_head_dim"`
		Vocab      int `json:"vocab"`
	} `json:"config"`
}

// ironCohere are the graphs of an export of tools/amd/iron_cohere_asr.py (cohereProgram).
type ironCohere struct {
	m         cohereIronMeta
	enc, dec  *iron.Graph
	sub       *cohereasr.Subsampler
	embed     []byte // bf16 rows (of embedFile)
	embedFile *mapped.File
	inv       []float64 // the decoder's RoPE frequencies
	mels      int
	row, ang  []byte
	logits    []float32
	at, nk    int // the next position; the chunk's encoder positions
}

// loadIronCohere loads the export of tools/amd/iron_cohere_asr.py in dir on dev.
func loadIronCohere(ctx context.Context, dev *bonsaiai.Device, dir string) (*Transcriber, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "model.json"))
	if err != nil {
		return nil, err
	}
	p := &ironCohere{}
	if err := json.Unmarshal(raw, &p.m); err != nil {
		return nil, fmt.Errorf("transcribe: %s: model.json: %w", dir, err)
	}
	cfgRaw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	m, err := newCohereModel(cfgRaw, filepath.Join(dir, cohereVocab))
	if err != nil {
		return nil, err
	}
	mc, c := p.m.Config, m.cfg
	switch {
	case mc.Hidden != c.Enc.HiddenSize || mc.DecHidden != c.Dec.HiddenSize || mc.DecLayers != c.Dec.NumLayers ||
		mc.DecHeadDim != c.Dec.HeadDim || mc.Vocab != c.Dec.VocabSize:
		return nil, fmt.Errorf("transcribe: %s: model.json is not of its config.json", dir)
	case p.m.Rows < cohereasr.Tokens(p.m.Frames) || p.m.Frames <= 0 || p.m.Cache <= 0:
		return nil, fmt.Errorf("transcribe: %s: model.json's rows %d, frames %d, cache %d", dir, p.m.Rows, p.m.Frames, p.m.Cache)
	}
	ok := false
	defer func() {
		if !ok {
			p.Close()
		}
	}()
	st, err := safetensors.Open(filepath.Join(dir, "subsampler.safetensors"))
	if err != nil {
		return nil, err
	}
	p.sub, err = cohereasr.NewSubsampler(c, tensorFile{st})
	st.Close()
	if err != nil {
		return nil, err
	}
	if p.sub.Width() != p.m.Flat {
		return nil, fmt.Errorf("transcribe: %s: the subsampler gives %d values a position, the encoder takes %d", dir, p.sub.Width(), p.m.Flat)
	}
	E, V := c.Dec.HiddenSize, c.Dec.VocabSize
	// mapped, not read: a token takes one row of the 32 MB
	if p.embedFile, err = mapped.Open(filepath.Join(dir, "decoder", "embed.bin")); err != nil {
		return nil, err
	}
	p.embed = p.embedFile.Bytes()
	if len(p.embed) != 2*E*V {
		return nil, fmt.Errorf("transcribe: %s: decoder/embed.bin is not %d rows of %d", dir, V, E)
	}
	if p.enc, err = iron.OpenGraph(ctx, dev, filepath.Join(dir, "encoder")); err != nil {
		return nil, fmt.Errorf("transcribe: encoder: %w", err)
	}
	if p.dec, err = iron.OpenGraph(ctx, dev, filepath.Join(dir, "decoder")); err != nil {
		return nil, fmt.Errorf("transcribe: decoder: %w", err)
	}
	D := c.Dec.HeadDim
	p.inv = make([]float64, D/2)
	for j := range p.inv {
		p.inv[j] = math.Pow(c.Dec.Rope.Theta, -2*float64(j)/float64(D))
	}
	p.mels = c.Enc.MelBins
	p.row, p.ang = make([]byte, 2*E), make([]byte, 2*D)
	p.logits = make([]float32, V)
	ok = true
	m.p = p
	return &Transcriber{co: m}, nil
}

// tensorFile reads a safetensors file's tensors as float32 (cohereasr.TensorReader).
type tensorFile struct{ f *safetensors.File }

func (t tensorFile) Get(name string) ([]float32, []int, error) {
	d, ok := t.f.Lookup(name)
	if !ok {
		return nil, nil, fmt.Errorf("transcribe: subsampler.safetensors has no %s", name)
	}
	v, err := t.f.Float32(name)
	return v, d.Shape, err
}

func (p *ironCohere) onNPU() bool    { return true }
func (p *ironCohere) frames() int    { return p.m.Frames }
func (p *ironCohere) reset()         { p.at = 0 }
func (p *ironCohere) positions() int { return p.m.Cache }
func (p *ironCohere) pos() int       { return p.at }

func (p *ironCohere) Close() error {
	for _, g := range []*iron.Graph{p.enc, p.dec} {
		if g != nil {
			g.Close()
		}
	}
	p.embed = nil
	if p.embedFile != nil {
		p.embedFile.Close()
	}
	return nil
}

// input is the graph's input name: the one of that name, else its i-th (an export names its
// inputs as the graph's body does: x, mask, angles).
func input(g *iron.Graph, name string, i int) (string, error) {
	ins := g.Inputs()
	for _, h := range ins {
		if h.Name == name {
			return name, nil
		}
	}
	if i < len(ins) {
		return ins[i].Name, nil
	}
	return "", fmt.Errorf("transcribe: the graph %s has no input %s", g.Manifest.Name, name)
}

// encode runs the subsampler over the clip's frames, the encoder graph over its positions (the
// rows after them zero, and zeros in mask there; nk bounds the attention's keys), and copies each
// decoder layer's cross keys and values into the decoder graph's states.
func (p *ironCohere) encode(ctx context.Context, feats []float32, valid int) error {
	m := p.m
	// an empty clip is its one frame of zeros (Features gives at least one): a position to attend
	valid = max(valid, 1)
	if len(feats) < valid*p.mels {
		return fmt.Errorf("transcribe: %d values of features for %d frames of %d", len(feats), valid, p.mels)
	}
	sub := p.sub.Run(feats[:valid*p.mels], valid)
	n := cohereasr.Tokens(valid)
	if n > m.Rows {
		return fmt.Errorf("transcribe: a chunk of %d positions, over the encoder's %d", n, m.Rows)
	}
	x := make([]byte, 2*m.Rows*m.Flat)
	encodeBF16(x, sub)
	E := m.Config.Hidden
	mask := make([]byte, 2*m.Rows*E)
	one := bf16Bits(1)
	for i := range n * E {
		binary.LittleEndian.PutUint16(mask[2*i:], one)
	}
	for j, in := range [][]byte{x, mask} {
		name, err := input(p.enc, []string{"x", "mask"}[j], j)
		if err != nil {
			return err
		}
		if err := p.enc.SetInput(name, in); err != nil {
			return err
		}
	}
	if err := p.enc.Run(ctx, map[string]int64{"nk": int64(n)}); err != nil {
		return fmt.Errorf("transcribe: encoder: %w", err)
	}
	// layer i's keys are output 2i, its values 2i + 1: into the decoder's states
	for i := 0; i < m.Config.DecLayers; i++ {
		for j, name := range []string{"xk", "xv"} {
			out, err := p.enc.Output(fmt.Sprintf("out%d", 2*i+j))
			if err != nil {
				return err
			}
			b, _, toDevice, err := p.dec.Named(fmt.Sprintf("%s%d", name, i))
			if err != nil {
				return err
			}
			if len(out) != len(b) {
				return fmt.Errorf("transcribe: the encoder's %s of layer %d is %d bytes, the decoder's %d", name, i, len(out), len(b))
			}
			copy(b, out)
			if err := toDevice(); err != nil {
				return err
			}
		}
	}
	p.nk = n
	return nil
}

// step runs the decoder graph on token id at the next position: its embedding row, and the
// position's rotary angles as IRON's RoPE reads them (cos and sin of each frequency interleaved).
func (p *ironCohere) step(ctx context.Context, id int32) ([]float32, error) {
	m := p.m
	E := m.Config.DecHidden
	if int(id) >= m.Config.Vocab || id < 0 {
		return nil, fmt.Errorf("transcribe: token %d of a vocabulary of %d", id, m.Config.Vocab)
	}
	if p.at >= m.Cache {
		return nil, fmt.Errorf("transcribe: the decoder holds %d positions", m.Cache)
	}
	copy(p.row, p.embed[2*E*int(id):2*E*(int(id)+1)])
	for j, f := range p.inv {
		s, c := math.Sincos(float64(p.at) * f)
		binary.LittleEndian.PutUint16(p.ang[4*j:], bf16Bits(float32(c)))
		binary.LittleEndian.PutUint16(p.ang[4*j+2:], bf16Bits(float32(s)))
	}
	for j, in := range [][]byte{p.row, p.ang} {
		name, err := input(p.dec, []string{"x", "angles"}[j], j)
		if err != nil {
			return nil, err
		}
		if err := p.dec.SetInput(name, in); err != nil {
			return nil, err
		}
	}
	if err := p.dec.Run(ctx, map[string]int64{"pos": int64(p.at), "n": int64(p.at + 1), "nk": int64(p.nk)}); err != nil {
		return nil, fmt.Errorf("transcribe: decoder: %w", err)
	}
	p.at++
	out, err := p.dec.Output(p.dec.Outputs()[0].Name)
	if err != nil {
		return nil, err
	}
	if len(out) < 2*len(p.logits) {
		return nil, fmt.Errorf("transcribe: the decoder's logits are %d bytes, not %d", len(out), 2*len(p.logits))
	}
	vecops.BF16ToF32(p.logits, out[:2*len(p.logits)])
	return p.logits, nil
}

// encodeBF16 writes xs into b as bf16, rounded to the nearest even (b at least 2 len(xs)).
func encodeBF16(b []byte, xs []float32) {
	for i, x := range xs {
		binary.LittleEndian.PutUint16(b[2*i:], bf16Bits(x))
	}
}
