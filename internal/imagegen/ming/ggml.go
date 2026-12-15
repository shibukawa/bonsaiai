package ming

import (
	"context"
	"fmt"
	"math"
	"path/filepath"
	"time"

	devenv "github.com/shibukawa/bonsaiai/internal/dev"
	"github.com/shibukawa/bonsaiai/internal/ggml"
	"github.com/shibukawa/bonsaiai/internal/imagegen/ming/mil"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/ggmldec"
)

// This file runs Ming-Image's DiT (the caption's context refiner and the steps) on ggml's graphs
// BonsaiAI builds (internal/llm/ggmldec, the HTP through ggml's Hexagon backend) in place of the
// export's programs of it; Ling, the connector, the vision tower and the VAE stay the export's.
// The Core AI versions do not hash it (model-recipes.yaml).

// GGMLFile is the DiT's file in a ggml-hexagon package (ggmldec.WriteMingGGUF's).
const GGMLFile = "model.gguf"

// ditGGML is the DiT on ggml's graphs.
type ditGGML struct {
	m      *ggmldec.Ming
	l      *ggml.Lib
	be     ggml.Backend
	device string
}

// UseGGML runs the DiT on ggml's graphs from the ggml-hexagon package in dir (its export's
// programs not loaded) until Close.
func (m *NEModel) UseGGML(ctx context.Context, dir string) error {
	name := devenv.Value("ggml.device")
	if name == "" {
		name = "HTP0"
	}
	if name != "CPU" {
		if err := llm.LockNPU(ctx); err != nil {
			return err
		}
	}
	l, err := ggml.Load("")
	if err != nil {
		return err
	}
	dv, err := l.DeviceByName(name)
	if err != nil {
		return err
	}
	be, err := l.Open(dv)
	if err != nil {
		return err
	}
	dm, err := ggmldec.OpenMing(l, be, filepath.Join(dir, GGMLFile))
	if err != nil {
		l.Close(be)
		return err
	}
	m.Image.ggml = &ditGGML{m: dm, l: l, be: be, device: name}
	if devenv.Value("ggml.trace") != "" {
		dm.Trace = m.Image.logf
	}
	m.Image.logf("the DiT on ggml's graphs (%s)", name)
	return nil
}

// Close frees the DiT on ggml's graphs (UseGGML's); the export's programs are loaded as they run.
func (m *NEModel) Close() error {
	if g := m.Image.ggml; g != nil {
		g.m.Close()
		g.l.Close(g.be)
		m.Image.ggml = nil
	}
	return nil
}

// generateGGML is GenerateEdit's steps on ggml's graphs: the caption once (cap_embedder and the
// context refiner), then each step whole; c is the DiT at the picture's size (Refs 1 for an
// edit), refPatches the reference's patches (nil for none).
func (p *NEPipeline) generateGGML(cond NECond, c mil.Dit, capLen int, mods [][]float32, noise, refPatches []float32, sig []float64, step NEStepFunc) ([]float32, error) {
	g := p.ggml.m
	r := ggmldec.MingRows{GH: c.GH(), GW: c.GW(), Frames: 1 + c.Refs, Cap: c.CapRows, CapLen: capLen}
	c2 := make([]float32, c.TextRows()*c.Hidden)
	copy(c2, cond.C2)
	capOut, err := g.Cap(r, cond.C1, c2)
	if err != nil {
		return nil, err
	}
	if devenv.Value("ggml.trace") != "" {
		p.logf("ggml: c1 %s, c2 %s, the caption %s", valueRange(cond.C1), valueRange(c2), valueRange(capOut))
	}
	lat := append([]float32(nil), noise...)
	for i := range len(sig) - 1 {
		if sig[i+1] == sig[i] {
			continue
		}
		ts := time.Now()
		x := append(patchify(lat, c), refPatches...)
		y, err := g.Step(r, x, capOut, mods[i])
		if err != nil {
			return nil, err
		}
		if devenv.Value("ggml.trace") != "" {
			p.logf("ggml: step %d: the output %s", i, valueRange(y))
		}
		v := unpatchify(y, c)
		dt := float32(sig[i+1] - sig[i])
		for j := range lat {
			lat[j] -= dt * v[j]
		}
		if step != nil {
			step(i, lat)
		}
		p.logf("step %d of %d: sigma %.4f, %.2f s", i+1, len(sig)-1, sig[i], time.Since(ts).Seconds())
	}
	return lat, nil
}

// QNNExportHere is the directory of s's export for the Hexagon NPU converted here already
// (PrepareQNN's), "" when it is not.
func QNNExportHere(s QNNSetup) string {
	o := s.QNNOptions
	o.Only = ""
	if err := o.FromQualcommRecipe(s.Name); err != nil {
		return ""
	}
	out := filepath.Join(s.Dir, QNNExportName(s.Name, o))
	if llm.ExportDone(out + ".done") {
		return out
	}
	return ""
}

// valueRange tells the NaN, the infinities and the largest magnitude of xs (ggml.trace).
func valueRange(xs []float32) string {
	nan, inf, big := 0, 0, 0.0
	for _, v := range xs {
		switch {
		case v != v:
			nan++
		case math.IsInf(float64(v), 0):
			inf++
		default:
			big = max(big, math.Abs(float64(v)))
		}
	}
	return fmt.Sprintf("%d values, %d NaN, %d inf, largest %.4g", len(xs), nan, inf, big)
}
