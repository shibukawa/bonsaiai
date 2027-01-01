package flmdec

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/llm/nemotronh"
	"github.com/shibukawa/bonsaiai/internal/safetensors"
)

// NHExportVersion is the layout of a Nemotron-H export's files (F35File of model nemotronh): the
// device images as NHModel.LoadNH writes them in its cache (nh-layerNN.bin, nh-upNN.bin,
// nh-dnNN.bin, nh-lm.bin), the host's tensors (host.safetensors, the GGUF's names: the norms, the
// Mamba-2 layers' small weights, the routers in float32, the token table's Q8_0 rows as bytes), the
// release's config and tokenizer.
const NHExportVersion = 1

// ReadNHExport reads dir's F35File where it is a Nemotron-H's (model nemotronh); ok false otherwise.
func ReadNHExport(dir string) (e F35Export, ok bool, err error) {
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
	return e, e.Model == "nemotronh", nil
}

// nhHostTensors is the host's tensors (GGUF names).
func nhHostTensors(c *nemotronh.Config) []string {
	names := []string{"output_norm.weight"}
	for i := 0; i < c.NumLayers; i++ {
		names = append(names, nhName(i, "attn_norm.weight"))
		switch c.Kind(i) {
		case nemotronh.Mamba:
			for _, n := range []string{"ssm_conv1d.weight", "ssm_conv1d.bias", "ssm_a", "ssm_d", "ssm_dt.bias", "ssm_norm.weight"} {
				names = append(names, nhName(i, n))
			}
		case nemotronh.MoE:
			names = append(names, nhName(i, "ffn_gate_inp.weight"), nhName(i, "exp_probs_b.bias"))
		}
	}
	return names
}

const nhEmbed = "token_embd.weight"

// WriteNHExport writes into dir (which holds F35File of model nemotronh and the release's
// config.json) the device images and the host's tensors from the GGUF at src, and marks
// F35File's version; imatrix, where not "", is the importance matrix the experts are fitted by.
func WriteNHExport(dir, src, imatrix string, log func(string, ...any)) error {
	e, ok, err := ReadNHExport(dir)
	if err != nil {
		return err
	}
	if !ok {
		return fmt.Errorf("flmdec: %s holds no %s of a Nemotron-H", dir, F35File)
	}
	c, err := readNHConfig(dir)
	if err != nil {
		return err
	}
	l, err := NewNHLayout(c)
	if err != nil {
		return err
	}
	g, err := OpenNHGGUF(src)
	if err != nil {
		return err
	}
	defer g.Close()
	if imatrix != "" {
		if err := g.UseImportance(imatrix); err != nil {
			return err
		}
	}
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
		size := map[byte]int{nemotronh.Mamba: l.MBytes, nemotronh.Attention: l.ABytes, nemotronh.MoE: l.EBytes}[c.Kind(i)]
		if err := write(nhLayerFile(i), size, func(b []byte) error { return l.LayerImage(g, i, b) }); err != nil {
			return err
		}
		if c.Kind(i) == nemotronh.MoE {
			E := c.NumExperts
			up, dn := make([]byte, E*l.UpE+PkSlack), make([]byte, E*l.DnE+PkSlack)
			if err := l.ExpertImages(g, i, up, dn); err != nil {
				return err
			}
			if err := write(nhUpFile(i), len(up), func(b []byte) error { copy(b, up); return nil }); err != nil {
				return err
			}
			if err := write(nhDnFile(i), len(dn), func(b []byte) error { copy(b, dn); return nil }); err != nil {
				return err
			}
		}
		if log != nil {
			log("layer %d of %d", i+1, c.NumLayers)
		}
	}
	if err := write(nhLMFile, l.LMBytes(), func(b []byte) error { return l.HeadImage(g, b) }); err != nil {
		return err
	}
	var ts []safetensors.Out
	for _, n := range nhHostTensors(c) {
		v, err := g.F32(n)
		if err != nil {
			return err
		}
		b := make([]byte, 4*len(v))
		for j, f := range v {
			binary.LittleEndian.PutUint32(b[4*j:], math.Float32bits(f))
		}
		ts = append(ts, safetensors.Out{Name: n, DType: "F32", Shape: []int{len(v)}, Size: int64(len(b)), Data: bytes.NewReader(b)})
	}
	emb, err := g.Q8(nhEmbed)
	if err != nil {
		return err
	}
	ts = append(ts, safetensors.Out{Name: nhEmbed, DType: "U8", Shape: []int{c.VocabSize, c.HiddenSize / 32 * 34}, Size: int64(len(emb)), Data: bytes.NewReader(emb)})
	if err := safetensors.Write(filepath.Join(dir, hostFile), ts, nil); err != nil {
		return err
	}
	e.Version = NHExportVersion
	b, err := json.MarshalIndent(e, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(filepath.Join(dir, F35File), append(b, '\n'), 0o644)
}

func nhLayerFile(i int) string { return fmt.Sprintf("nh-layer%02d.bin", i) }
func nhUpFile(i int) string    { return fmt.Sprintf("nh-up%02d.bin", i) }
func nhDnFile(i int) string    { return fmt.Sprintf("nh-dn%02d.bin", i) }

const nhLMFile = "nh-lm.bin"

func readNHConfig(dir string) (*nemotronh.Config, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	return nemotronh.ParseConfig(raw)
}

// nhHost is NHWeights of an export's host tensors.
type nhHost struct{ f *safetensors.File }

func (h nhHost) F32(name string) ([]float32, error) { return h.f.Float32(name) }
func (h nhHost) Expert(name string, e, rows, cols int) ([]float32, error) {
	return nil, fmt.Errorf("flmdec: an export holds no %s (its images do)", name)
}

// OpenNH loads an export (ReadNHExport) onto the overlay (k: overlay.Qwen4Decode's kernel).
func OpenNH(ctx context.Context, dev *bonsaiai.Device, k *bonsaiai.Kernel, dir string, log func(string, ...any)) (*NHModel, error) {
	e, ok, err := ReadNHExport(dir)
	if err != nil {
		return nil, err
	}
	if !ok || e.Version != NHExportVersion {
		return nil, fmt.Errorf("flmdec: %s is not a Nemotron-H export of version %d", dir, NHExportVersion)
	}
	c, err := readNHConfig(dir)
	if err != nil {
		return nil, err
	}
	f, err := safetensors.Open(filepath.Join(dir, hostFile))
	if err != nil {
		return nil, err
	}
	if err := f.MapFile(); err != nil {
		return nil, err
	}
	emb, err := f.Map(nhEmbed)
	if err != nil {
		return nil, err
	}
	m, err := NewNHHost(c, nhHost{f}, NHEmbedQ8(emb, c.HiddenSize))
	if err != nil {
		return nil, err
	}
	m.Context = e.Context
	if err := m.LoadNH(ctx, dev, k, nil, NHOptions{Cache: dir, Log: log}); err != nil {
		m.Close()
		return nil, err
	}
	return m, nil
}

// The chat engine's sequence (internal/chat's flmLM).

// VocabSize is the head's rows.
func (m *NHModel) VocabSize() int { return m.L.C.VocabSize }

// PromptRows is a prompt call's tokens at most.
func (m *NHModel) PromptRows() int { return 256 }

// Prompt runs tokens at the next positions: the last one's logits.
func (m *NHModel) Prompt(ctx context.Context, tokens []int32) ([]float32, error) {
	var lg []float32
	var err error
	for _, t := range tokens {
		if lg, err = m.Step(ctx, t); err != nil {
			return nil, err
		}
	}
	return lg, nil
}

// RowBytes is a position's keys and values (every attention layer's, bf16).
func (m *NHModel) RowBytes() int {
	c := m.L.C
	n := 0
	for i := 0; i < c.NumLayers; i++ {
		if c.Kind(i) == nemotronh.Attention {
			n += 2 * c.NumKVHeads * c.HeadDim * 2
		}
	}
	return n
}

// ExportRows is positions [from, to)'s rows: per position, each attention layer's key then value.
func (m *NHModel) ExportRows(from, to int) ([]byte, error) {
	if from < 0 || to > m.pos || from > to {
		return nil, fmt.Errorf("flmdec: rows %d to %d of %d", from, to, m.pos)
	}
	kvw := m.L.C.NumKVHeads * m.L.C.HeadDim
	out := make([]byte, 0, (to-from)*m.RowBytes())
	for p := from; p < to; p++ {
		for _, ly := range m.layers {
			if ly.attn == nil {
				continue
			}
			for _, v := range [][]float32{ly.attn.k[p*kvw : (p+1)*kvw], ly.attn.v[p*kvw : (p+1)*kvw]} {
				for _, f := range v {
					out = binary.LittleEndian.AppendUint16(out, bf16(f))
				}
			}
		}
	}
	return out, nil
}

// ImportRows puts rows (ExportRows') at positions from ...
func (m *NHModel) ImportRows(from int, rows []byte) error {
	rb := m.RowBytes()
	if len(rows)%rb != 0 {
		return fmt.Errorf("flmdec: %d bytes of rows of %d", len(rows), rb)
	}
	kvw := m.L.C.NumKVHeads * m.L.C.HeadDim
	n := len(rows) / rb
	o := 0
	for p := from; p < from+n; p++ {
		for _, ly := range m.layers {
			a := ly.attn
			if a == nil {
				continue
			}
			for len(a.k) < (p+1)*kvw {
				a.k, a.v = append(a.k, make([]float32, kvw)...), append(a.v, make([]float32, kvw)...)
			}
			for _, v := range [][]float32{a.k[p*kvw : (p+1)*kvw], a.v[p*kvw : (p+1)*kvw]} {
				for j := range v {
					v[j] = math.Float32frombits(uint32(binary.LittleEndian.Uint16(rows[o:])) << 16)
					o += 2
				}
			}
		}
	}
	return nil
}

// State is the Mamba-2 layers' windows and states (float32) at the position.
func (m *NHModel) State() ([]byte, error) {
	var out []byte
	for _, ly := range m.layers {
		if mb := ly.mamba; mb != nil {
			for _, v := range [][]float32{mb.win, mb.S} {
				for _, f := range v {
					out = binary.LittleEndian.AppendUint32(out, math.Float32bits(f))
				}
			}
		}
	}
	return out, nil
}

// SetState goes to position pos with State's bytes (the rows before pos as they are).
func (m *NHModel) SetState(pos int, st []byte) error {
	o := 0
	for _, ly := range m.layers {
		if mb := ly.mamba; mb != nil {
			for _, v := range [][]float32{mb.win, mb.S} {
				if o+4*len(v) > len(st) {
					return fmt.Errorf("flmdec: a state of %d bytes", len(st))
				}
				for j := range v {
					v[j] = math.Float32frombits(binary.LittleEndian.Uint32(st[o:]))
					o += 4
				}
			}
		}
	}
	if o != len(st) {
		return fmt.Errorf("flmdec: a state of %d bytes, %d read", len(st), o)
	}
	kvw := m.L.C.NumKVHeads * m.L.C.HeadDim
	for _, ly := range m.layers {
		if a := ly.attn; a != nil {
			if len(a.k) < pos*kvw {
				return fmt.Errorf("flmdec: position %d past the %d rows", pos, len(a.k)/kvw)
			}
			a.n = pos
		}
	}
	m.pos = pos
	return nil
}

// No checks of drafts nor drafter yet.
func (m *NHModel) CanCheck() bool                       { return false }
func (m *NHModel) CheckRows() int                       { return 1 }
func (m *NHModel) Check(context.Context, []int32) error { return errors.New("flmdec: no checks") }
func (m *NHModel) CheckRow(int) []float32               { return nil }
func (m *NHModel) Commit(int) error                     { return errors.New("flmdec: no checks") }
func (m *NHModel) CanDraft() bool                       { return false }
func (m *NHModel) Draft(context.Context, int32) ([]int32, error) {
	return nil, errors.New("flmdec: no drafter")
}
