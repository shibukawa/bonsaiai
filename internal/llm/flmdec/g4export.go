package flmdec

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"

	"github.com/shibukawa/bonsaiai/internal/safetensors"
)

// G4ExportVersion is the layout of a Gemma 4 export's files (F35File of model gemma4).
const G4ExportVersion = 1

// ReadG4Export reads dir's F35File where it is a Gemma 4's (model gemma4); ok false otherwise.
func ReadG4Export(dir string) (e F35Export, ok bool, err error) {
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
	return e, e.Model == "gemma4", nil
}

func g4ProjFile(i int) string { return fmt.Sprintf("g4proj%02d.bin", i) }

const g4LMFile = "g4lm.bin"

// g4HostTensors is what the host reads of the export besides the images (the text model's names).
func g4HostTensors(c *G4Config) []string {
	names := []string{"norm.weight", "embed_tokens.weight", "embed_tokens_per_layer.weight", "per_layer_projection_norm.weight"}
	s := c.Shape()
	for i := 0; i < c.NumLayers; i++ {
		p := fmt.Sprintf("layers.%d.", i)
		for _, n := range []string{"input_layernorm.weight", "post_attention_layernorm.weight", "pre_feedforward_layernorm.weight",
			"post_feedforward_layernorm.weight", "self_attn.q_norm.weight", "post_per_layer_input_norm.weight", "layer_scalar"} {
			names = append(names, p+n)
		}
		if !s.IsSkip(i) {
			names = append(names, p+"self_attn.k_norm.weight")
		}
	}
	return names
}

// WriteG4Export writes into dir (which holds F35File of model gemma4: tools/amd/flm_gemma4_prepare.py) the layers' and the head's images and the host's tensors from the release, and marks
// F35File's version.
func WriteG4Export(dir, release string) error {
	e, ok, err := ReadG4Export(dir)
	if err != nil {
		return err
	}
	if !ok {
		return fmt.Errorf("flmdec: %s holds no %s of gemma4", dir, F35File)
	}
	ck, c, err := openG4Checkpoint(release)
	if err != nil {
		return err
	}
	defer ck.Close()
	s := c.Shape()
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
	for i := 0; i < s.Layers; i++ {
		l := s.Layer(i, 0)
		if err := write(g4ProjFile(i), l.WBytes, func(b []byte) error { return g4ProjImage(ck, s, l, b) }); err != nil {
			return err
		}
	}
	vp := G4VocabPad(s.Vocab)
	if err := write(g4LMFile, vp/32*(s.D/256)*g4Q41, func(b []byte) error { return g4HeadImage(ck, s, b) }); err != nil {
		return err
	}
	if err := write(g4PleFile, g4PleBytes(s), func(b []byte) error { return g4PleImage(ck, s, b) }); err != nil {
		return err
	}
	var ts []safetensors.Out
	for _, n := range g4HostTensors(c) {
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
	e.Version = G4ExportVersion
	b, err := json.MarshalIndent(e, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(filepath.Join(dir, F35File), append(b, '\n'), 0o644)
}

// The methods of chat's flmSession (its flmLM) that G4 has no program for yet: no check of
// drafts, no drafter, no rows kept.

// RowBytes is 0: no rows are kept (the prompt store is off).
func (m *G4) RowBytes() int { return 0 }

func (m *G4) ExportRows(from, to int) ([]byte, error) {
	return nil, errors.New("flmdec: G4 keeps no rows")
}

func (m *G4) ImportRows(from int, rows []byte) error { return errors.New("flmdec: G4 keeps no rows") }

// State is nothing past the position: the keys and values past it are never read.
func (m *G4) State() ([]byte, error) { return nil, nil }

// SetState goes back to pos.
func (m *G4) SetState(pos int, st []byte) error {
	if pos > m.pos {
		return fmt.Errorf("flmdec: G4 at %d cannot go on to %d", m.pos, pos)
	}
	m.pos = pos
	for li, n := range m.kvSynced {
		m.kvSynced[li] = min(n, pos)
	}
	return nil
}

func (m *G4) CanCheck() bool { return false }
func (m *G4) CheckRows() int { return 0 }
func (m *G4) Check(ctx context.Context, toks []int32) error {
	return errors.New("flmdec: G4 has no check")
}
func (m *G4) CheckRow(i int) []float32 { return nil }
func (m *G4) Commit(n int) error       { return errors.New("flmdec: G4 has no check") }
func (m *G4) CanDraft() bool           { return false }
func (m *G4) Draft(ctx context.Context, a int32) ([]int32, error) {
	return nil, errors.New("flmdec: G4 has no drafter")
}
