package ming

import (
	"context"
	"fmt"
	"image"
	"io"
	"math/rand/v2"
	"path/filepath"
	"time"

	"github.com/shibukawa/bonsaiai"
)

// Steps is Ming's generation default (inference_profile.py GENERATION_PROFILE: 12 steps, cfg 1).
const Steps = 12

// Model is an export of Convert opened on a device: the prompt's ids, the text encoder (opened
// for a prompt and closed after it: its programs and experts are not held while the DiT runs),
// the image side.
type NEModel struct {
	Dir   string
	dev   *bonsaiai.Device
	tok   *Tokenizer
	Image *NEPipeline
	log   io.Writer
	Logf  func(string, ...any)
}

// Open opens the export dir on dev.
func OpenNE(dev *bonsaiai.Device, dir string, log io.Writer) (*NEModel, error) {
	tok, err := OpenTokenizer(filepath.Join(dir, LingDir))
	if err != nil {
		return nil, err
	}
	img, err := OpenImage(dev, filepath.Join(dir, ImageDir), filepath.Join(dir, ImageDir), log)
	if err != nil {
		return nil, err
	}
	m := &NEModel{Dir: dir, dev: dev, tok: tok, Image: img, log: log, Logf: func(string, ...any) {}}
	if log != nil {
		m.Logf = func(f string, a ...any) { fmt.Fprintf(log, f+"\n", a...) }
	}
	return m, nil
}

// Sizes are the picture sizes the export draws.
func (m *NEModel) Sizes() [][2]int { return m.Image.m.Sizes }

// Encode is the condition of prompt: Ling over the prompt and the learned queries, the connector,
// proj_directvlm.
func (m *NEModel) Encode(ctx context.Context, prompt string) (NECond, error) {
	t0 := time.Now()
	ids := m.tok.Prompt(prompt)
	if _, err := m.Image.m.CapFor(len(ids)); err != nil {
		return NECond{}, err
	}
	queries, err := m.Image.LearnedQueries()
	if err != nil {
		return NECond{}, err
	}
	enc, err := OpenText(m.dev, filepath.Join(m.Dir, TextDir), filepath.Join(m.Dir, LingDir), m.log)
	if err != nil {
		return NECond{}, err
	}
	h, last, err := enc.EncodeImage(ctx, ids, queries, nil)
	enc.Close()
	if err != nil {
		return NECond{}, err
	}
	t1 := time.Now()
	c := NECond{N: len(ids)}
	if c.C1, err = m.Image.Connector(ctx, last); err != nil {
		return NECond{}, err
	}
	if c.C2, err = m.Image.Directvlm(ctx, h, len(ids)); err != nil {
		return NECond{}, err
	}
	m.Logf("the prompt (%d tokens) in %.1f s: Ling %.1f s, the connector and proj_directvlm %.1f s", len(ids), time.Since(t0).Seconds(), t1.Sub(t0).Seconds(), time.Since(t1).Seconds())
	return c, nil
}

// Edits are the sizes the export draws edits at.
func (m *NEModel) Edits() [][2]int { return m.Image.m.Edits }

// Edit is the condition of an edit of img (its centered square) by prompt at w x h, and the
// reference's latents: the vision tower's rows of the image in among the prompt's (Ling, the
// connector, proj_directvlm as Encode), the image through the VAE's encoder at the picture's size.
func (m *NEModel) Edit(ctx context.Context, prompt string, img image.Image, w, h int) (NECond, []float32, error) {
	t0 := time.Now()
	sq := CenterSquare(img)
	in, err := m.Image.Vision(ctx, sq)
	if err != nil {
		return NECond{}, nil, err
	}
	ids := m.tok.EditPrompt(prompt, in.Tokens())
	queries, err := m.Image.LearnedQueries()
	if err != nil {
		return NECond{}, nil, err
	}
	enc, err := OpenText(m.dev, filepath.Join(m.Dir, TextDir), filepath.Join(m.Dir, LingDir), m.log)
	if err != nil {
		return NECond{}, nil, err
	}
	hs, last, err := enc.EncodeImage(ctx, ids, queries, in)
	enc.Close()
	if err != nil {
		return NECond{}, nil, err
	}
	c := NECond{N: len(ids)}
	if c.C1, err = m.Image.Connector(ctx, last); err != nil {
		return NECond{}, nil, err
	}
	if c.C2, err = m.Image.Directvlm(ctx, hs, len(ids)); err != nil {
		return NECond{}, nil, err
	}
	ref, err := m.Image.EncodeRef(ctx, RefPixels(sq, w, h), w, h)
	if err != nil {
		return NECond{}, nil, err
	}
	m.Logf("the edit's image and prompt (%d rows) in %.1f s", len(ids), time.Since(t0).Seconds())
	return c, ref, nil
}

// Noise is Gaussian latents for seed of a w x h picture (16 x h/8 x w/8).
func Noise(seed uint64, w, h int) []float32 {
	r := rand.New(rand.NewPCG(seed, 0x6d696e67))
	out := make([]float32, 16*(h/8)*(w/8))
	for i := range out {
		out[i] = float32(r.NormFloat64())
	}
	return out
}
