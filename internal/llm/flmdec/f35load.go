package flmdec

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/safetensors"
)

// A dense Qwen3.5's config and tensors (a release's, or its export's for F35), and the export.

// Q35Config is a dense Qwen3.5's text config (config.json's text_config, or its root).
type Q35Config struct {
	HiddenSize        int      `json:"hidden_size"`
	Intermediate      int      `json:"intermediate_size"`
	NumLayers         int      `json:"num_hidden_layers"`
	LayerTypes        []string `json:"layer_types"`
	NumHeads          int      `json:"num_attention_heads"`
	NumKVHeads        int      `json:"num_key_value_heads"`
	HeadDim           int      `json:"head_dim"`
	LinearKeyHeads    int      `json:"linear_num_key_heads"`
	LinearValueHeads  int      `json:"linear_num_value_heads"`
	LinearKeyDim      int      `json:"linear_key_head_dim"`
	LinearValueDim    int      `json:"linear_value_head_dim"`
	ConvKernel        int      `json:"linear_conv_kernel_dim"`
	NormEps           float64  `json:"rms_norm_eps"`
	VocabSize         int      `json:"vocab_size"`
	TieWordEmbeddings bool     `json:"tie_word_embeddings"`
	RopeParameters    struct {
		Theta   float64 `json:"rope_theta"`
		Partial float64 `json:"partial_rotary_factor"`
	} `json:"rope_parameters"`
	RopeTheta float64 `json:"rope_theta"`
	Partial   float64 `json:"partial_rotary_factor"`
}

// IsLinear says whether layer i is a Gated DeltaNet layer.
func (c *Q35Config) IsLinear(i int) bool { return c.LayerTypes[i] == "linear_attention" }

// RotaryDim is the dimensions of a head RoPE turns.
func (c *Q35Config) RotaryDim() int {
	p := c.RopeParameters.Partial
	if p == 0 {
		p = c.Partial
	}
	if p == 0 {
		p = 1
	}
	return int(float64(c.HeadDim) * p)
}

func (c *Q35Config) theta() float64 {
	if c.RopeParameters.Theta != 0 {
		return c.RopeParameters.Theta
	}
	return c.RopeTheta
}

// ParseQ35Config reads config.json's text model.
func ParseQ35Config(raw []byte) (*Q35Config, error) {
	var root struct {
		Text *Q35Config `json:"text_config"`
	}
	if err := json.Unmarshal(raw, &root); err != nil {
		return nil, err
	}
	c := root.Text
	if c == nil {
		c = &Q35Config{}
		if err := json.Unmarshal(raw, c); err != nil {
			return nil, err
		}
	}
	if c.NumLayers == 0 || len(c.LayerTypes) != c.NumLayers || c.HiddenSize == 0 {
		return nil, errors.New("flmdec: no dense Qwen3.5 text config")
	}
	return c, nil
}

// q35Checkpoint is a release's tensors of the text model (model.language_model., or model.).
type q35Checkpoint struct {
	files map[string]*safetensors.File
	names map[string]string // the text model's name: the release's
	all   []*safetensors.File
}

func openQ35Checkpoint(dir string) (*q35Checkpoint, *Q35Config, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, nil, err
	}
	c, err := ParseQ35Config(raw)
	if err != nil {
		return nil, nil, err
	}
	var idx struct {
		WeightMap map[string]string `json:"weight_map"`
	}
	b, err := os.ReadFile(filepath.Join(dir, "model.safetensors.index.json"))
	if err != nil {
		return nil, nil, err
	}
	if err := json.Unmarshal(b, &idx); err != nil {
		return nil, nil, err
	}
	ck := &q35Checkpoint{files: map[string]*safetensors.File{}, names: map[string]string{}}
	open := map[string]*safetensors.File{}
	for name, file := range idx.WeightMap {
		f, ok := open[file]
		if !ok {
			if f, err = safetensors.Open(filepath.Join(dir, file)); err != nil {
				return nil, nil, err
			}
			if err := f.MapFile(); err != nil {
				return nil, nil, err
			}
			open[file] = f
			ck.all = append(ck.all, f)
		}
		short := strings.TrimPrefix(strings.TrimPrefix(name, "model.language_model."), "model.")
		if strings.HasPrefix(name, "model.visual.") || strings.HasPrefix(name, "mtp.") {
			continue
		}
		ck.files[short], ck.names[short] = f, name
	}
	return ck, c, nil
}

func (ck *q35Checkpoint) F32(name string) ([]float32, error) {
	f, ok := ck.files[name]
	if !ok {
		return nil, fmt.Errorf("flmdec: no tensor %s", name)
	}
	return f.Float32(ck.names[name])
}

func (ck *q35Checkpoint) Bytes(name string) ([]byte, error) {
	f, ok := ck.files[name]
	if !ok {
		return nil, fmt.Errorf("flmdec: no tensor %s", name)
	}
	return f.Map(ck.names[name])
}

func (ck *q35Checkpoint) Close() {
	for _, f := range ck.all {
		f.Close()
	}
}

func q35HeadWeights(ck *q35Checkpoint, c *Q35Config) ([]float32, error) {
	if c.TieWordEmbeddings {
		return ck.F32("embed_tokens.weight")
	}
	return ck.F32("lm_head.weight")
}

func rmsNorm(dst, x, w []float32, eps float32) {
	r := float32(1 / math.Sqrt(float64(Dot(x, x))/float64(len(x))+float64(eps)))
	mulScale(dst, x, w, r)
}

// A dense Qwen3.5's export for AMD FastFlowLM's Qwen3.5-4B overlays (tools/amd/flm_prepare.py, then
// the recipe's finish step flm qwen35: WriteF35Export): the release's config.json, tokenizer and chat
// template, F35File (what the export is), each layer's projections as the decode overlay's buffer
// holds them (f35projNN.bin), the LM head's (f35lm.bin), and the host's tensors (host.safetensors:
// the token embeddings, the norms, the Gated DeltaNet's convolution, decay, gated norm and alpha and
// beta, the attention's q/k norms), from which LoadF35 makes the small buffers.

// F35File is the export's description, which tools/amd/flm_prepare.py writes from its arguments.
const F35File = "flm.json"

// F35ExportVersion is the layout of the export's files.
const F35ExportVersion = 1

// F35Export is F35File's content.
type F35Export struct {
	Model   string `json:"model"`   // qwen35
	Rows    int    `json:"rows"`    // a prompt pass's tokens at most (a multiple of 512)
	Context int    `json:"context"` // the sequence's positions at most (the caches')
	Version int    `json:"version"` // F35ExportVersion, once the images are written
	// Drafter is the DFlash2 drafter in DraftDir (its release, OWNER/NAME@COMMIT; "" for none)
	Drafter string `json:"drafter,omitempty"`
	// GGUF and Imatrix are what an export of model nemotronh is written from (WriteNHExport): a
	// GGUF of Q8_0 matrices and its importance matrix, files or URLs (read by ranges)
	GGUF    string `json:"gguf,omitempty"`
	Imatrix string `json:"imatrix,omitempty"`
	// Dense4 is which of a nemotronh export's dense matrices are in Q4_K (ParseNHQuant: in,
	// head, shared; "" none)
	Dense4 string `json:"dense4,omitempty"`
}

// ReadF35Export reads dir's F35File; ok false where there is none.
func ReadF35Export(dir string) (e F35Export, ok bool, err error) {
	b, err := os.ReadFile(filepath.Join(dir, F35File))
	if errors.Is(err, os.ErrNotExist) {
		return e, false, nil
	}
	if err != nil {
		return e, false, err
	}
	if err := json.Unmarshal(b, &e); err != nil {
		return e, false, fmt.Errorf("flmdec: %s: %w", F35File, err)
	}
	switch e.Model {
	case "qwen35":
	case "gemma4", "nemotronh": // G4's (ReadG4Export), NH's (ReadNHExport)
		return e, false, nil
	default:
		return e, false, fmt.Errorf("flmdec: %s of model %q (qwen35, gemma4, nemotronh)", F35File, e.Model)
	}
	return e, true, nil
}

// f35HostTensors is the tensors the host reads of the export (the release's names, the text model's
// prefix dropped).
func f35HostTensors(c *Q35Config) []string {
	names := []string{"norm.weight", "embed_tokens.weight"}
	for i := 0; i < c.NumLayers; i++ {
		p := fmt.Sprintf("layers.%d.", i)
		names = append(names, p+"input_layernorm.weight", p+"post_attention_layernorm.weight")
		if c.IsLinear(i) {
			for _, n := range []string{"conv1d.weight", "A_log", "dt_bias", "norm.weight", "in_proj_a.weight", "in_proj_b.weight"} {
				names = append(names, p+"linear_attn."+n)
			}
		} else {
			names = append(names, p+"self_attn.q_norm.weight", p+"self_attn.k_norm.weight")
		}
	}
	return names
}

func f35ProjFile(i int) string { return fmt.Sprintf("f35proj%02d.bin", i) }

const f35LMFile = "f35lm.bin"

// WriteF35Export writes into dir (which holds F35File) the layers' and the head's images and the
// host's tensors from the release, the DFlash2 drafter's directory (DraftDir) from its release
// drafter (a directory with its config.json and model.safetensors; "" for none) named repo, and
// marks F35File's version.
func WriteF35Export(dir, release, drafter, repo string) error {
	e, ok, err := ReadF35Export(dir)
	if err != nil {
		return err
	}
	if !ok {
		return fmt.Errorf("flmdec: %s holds no %s", dir, F35File)
	}
	ck, c, err := openQ35Checkpoint(release)
	if err != nil {
		return err
	}
	defer ck.Close()
	m := &F35{C: c, S: F35ShapeOf(c, e.Context), ck: ck}
	m.l = m.S.layout()
	write := func(name string, n int, mk func(b []byte) error) error {
		b := make([]byte, n)
		if err := mk(b); err != nil {
			return err
		}
		tmp := filepath.Join(dir, name+".tmp")
		if err := os.WriteFile(tmp, b, 0o644); err != nil {
			return err
		}
		return os.Rename(tmp, filepath.Join(dir, name))
	}
	for i := 0; i < c.NumLayers; i++ {
		n := m.l.linBytes
		if !c.IsLinear(i) {
			n = m.l.attnBytes
		}
		if err := write(f35ProjFile(i), n, func(b []byte) error { return m.projImage(i, b) }); err != nil {
			return err
		}
	}
	vocabPad := (c.VocabSize + 1023) / 1024 * 1024
	if err := write(f35LMFile, vocabPad/32*(c.HiddenSize/256)*f35Q4K, func(b []byte) error {
		w, err := q35HeadWeights(ck, c)
		if err != nil {
			return err
		}
		f35PackHead(b, w, c.VocabSize, c.HiddenSize, nil)
		return nil
	}); err != nil {
		return err
	}
	var ts []safetensors.Out
	for _, n := range f35HostTensors(c) {
		b, err := ck.Bytes(n)
		if err != nil {
			return err
		}
		info, ok := ck.files[n].Lookup(ck.names[n])
		if !ok {
			return fmt.Errorf("flmdec: no tensor %s", n)
		}
		ts = append(ts, safetensors.Out{Name: n, DType: info.DType, Shape: info.Shape, Size: int64(len(b)), Data: bytes.NewReader(b)})
	}
	if err := safetensors.Write(filepath.Join(dir, hostFile), ts, nil); err != nil {
		return err
	}
	if drafter != "" {
		embed, err := ck.Bytes("embed_tokens.weight")
		if err != nil {
			return err
		}
		if err := writeDraft(filepath.Join(dir, DraftDir), drafter, embed, c.VocabSize); err != nil {
			return fmt.Errorf("flmdec: the drafter: %w", err)
		}
		e.Drafter = repo
	}
	e.Version = F35ExportVersion
	b, err := json.MarshalIndent(e, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(filepath.Join(dir, F35File), append(b, '\n'), 0o644)
}

// isF35Export says whether dir is an export (F35File), not a release.
func isF35Export(dir string) bool {
	_, err := os.Stat(filepath.Join(dir, F35File))
	return err == nil
}

// openF35Export opens an export's host tensors and config.
func openF35Export(dir string) (*q35Checkpoint, *Q35Config, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, nil, err
	}
	c, err := ParseQ35Config(raw)
	if err != nil {
		return nil, nil, err
	}
	f, err := safetensors.Open(filepath.Join(dir, hostFile))
	if err != nil {
		return nil, nil, err
	}
	if err := f.MapFile(); err != nil {
		return nil, nil, err
	}
	ck := &q35Checkpoint{files: map[string]*safetensors.File{}, names: map[string]string{}, all: []*safetensors.File{f}}
	for _, n := range f.Names() {
		ck.files[n], ck.names[n] = f, n
	}
	if len(ck.files) == 0 {
		return nil, nil, fmt.Errorf("flmdec: %s holds no tensors", hostFile)
	}
	return ck, c, nil
}
