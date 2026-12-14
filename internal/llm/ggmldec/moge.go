package ggmldec

import (
	"encoding/json"
	"fmt"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/torchzip"
	mogemil "github.com/shibukawa/bonsaiai/internal/vision/moge/mil"
)

// MoGeConfigKey is the GGUF key (under DinoArch) of a MoGe-2 encoder's settings (MoGeConfig, JSON).
const MoGeConfigKey = "moge"

// MoGeConfig is what a MoGe-2 encoder's graph needs besides the picture's grid.
type MoGeConfig struct {
	Hidden, Heads int
	OutLayers     []int
	Dim           int
	Scale         []int
}

// mogePrefix is the backbone's prefix in MoGe-2's model.pt.
const mogePrefix = "model.encoder.backbone."

// WriteMoGeGGUF writes the encoder of the MoGe-2 checkpoint model.pt at pt (its DINOv2 backbone,
// the output projections and the scale head) as a GGUF at out (WriteDinoGGUFFrom), its settings
// as MoGeConfig; the neck and the heads stay the export's program.
func WriteMoGeGGUF(pt, out string) error {
	w, err := mogemil.OpenWeights(pt)
	if err != nil {
		return err
	}
	c, err := w.ReadConfig(1, 1)
	w.Close()
	if err != nil {
		return err
	}
	f, err := torchzip.Open(pt)
	if err != nil {
		return err
	}
	defer f.Close()
	extra := map[string]string{}
	for _, n := range f.Names() {
		for _, p := range []string{"model.encoder.output_projections.", "model.scale_head."} {
			if strings.HasPrefix(n, p) {
				extra[strings.TrimPrefix(strings.TrimPrefix(n, "model.encoder."), "model.")] = n
			}
		}
	}
	raw, err := json.Marshal(MoGeConfig{Hidden: c.Hidden, Heads: c.Heads, OutLayers: c.OutLayers, Dim: c.Dim, Scale: c.Scale})
	if err != nil {
		return err
	}
	return WriteDinoGGUFFrom(tzSource{f}, mogePrefix, out, extra, map[string]string{MoGeConfigKey: string(raw)})
}

// tzSource is a torchzip checkpoint as a DinoSource, a 1 x 1 convolution's weight as its matrix.
type tzSource struct{ f *torchzip.File }

func (s tzSource) Names() []string { return s.f.Names() }
func (s tzSource) Tensor(name string) ([]float32, []int, error) {
	t, ok := s.f.Lookup(name)
	if !ok {
		return nil, nil, fmt.Errorf("no tensor %s", name)
	}
	shape := t.Shape
	if len(shape) == 4 && shape[2] == 1 && shape[3] == 1 {
		shape = shape[:2]
	}
	x, err := s.f.Float32(name)
	return x, shape, err
}
