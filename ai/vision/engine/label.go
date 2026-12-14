package engine

import (
	"context"
	"fmt"
	"image"
	"io"
	"maps"
	"strings"
	"time"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/ai/vision"
	"github.com/shibukawa/bonsaiai/ai/vision/internal/bridge"
	"github.com/shibukawa/bonsaiai/internal/airole"
	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/imagedev"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/iron"
	"github.com/shibukawa/bonsaiai/internal/syncx"
	"github.com/shibukawa/bonsaiai/internal/vision/siglip"
)

func init() {
	r := bridge.Roles["label"]
	r.Prepare, r.Parts = prepareLabel, partsLabel
	r.Load, r.Usable = loadLabel, usableLabel
}

// usableLabel is chat.GGMLRecordUsable, an export of QNN's format (the Core ML packages the HTP
// lowers as they load) counted as QNN's package, not as an export given by hand.
func usableLabel(f airole.Files) error {
	if dir := f.Path("export"); dir != "" {
		if x, err := siglip.ReadExport(dir); err == nil && x.Format == llm.BackendQNN {
			f.Paths = maps.Clone(f.Paths)
			delete(f.Paths, "export")
		}
	}
	return chat.GGMLRecordUsable(f)
}

func prepareLabel(e airole.PrepareEnv) (f airole.Files, err error) {
	m := e.Model
	dir := program(m, "export")
	if dir == "" && e.NPU.Vendor == "qualcomm" && !interpreter(m) && chat.GGMLRecipeOf(e.Base) != nil && chat.GGMLHere() {
		// a model its recipe runs on ggml's graphs on the HTP (qualcomm.ggml): its ggml-hexagon
		// package (model.gguf, its config and tokenizer); else QNN's below
		if dir, ok := chat.GGMLPackageOf(e.Ctx, e.Base, e.Log); ok {
			f.Set("ggml", dir)
			f.SetValue("name", e.Base.Name)
			f.SetValue("backend", llm.BackendQNN)
			f.SetValue("recipe", chat.RecipeFingerprint(e.Base.Name, llm.BackendQNN)) // chat.GGMLRecordUsable
			return f, nil
		}
		logf(e.Log)("%s: no package for ggml's graphs on the HTP here or in the sources: its QNN packages", e.Base.Name)
	}
	if dir == "" {
		format := ""
		switch {
		case interpreter(m):
			format = llm.BackendCoreML // what the CPU interpreter runs
		case !e.NPU.AMD():
			format = e.NPU.Format
		}
		switch {
		case siglip.IsProgramFormat(format):
			dir, err = siglip.Prepare(chat.WithModel(e.Ctx, m), siglip.Setup{Dir: chat.ModelsDir(), Repo: m.Source(), Name: e.Base.Name, Format: format, Log: e.Log})
		case format == "":
			dir, err = chat.AMDPictureExport(e.Ctx, e.Base, "tools/amd/iron_siglip2.py", 0, e.Log)
		default:
			err = fmt.Errorf("SigLIP 2 runs on AMD's NPU, Apple's Neural Engine and Qualcomm's Hexagon NPU so far (this machine's NPU takes %s programs)", format)
		}
		if err != nil {
			return f, err
		}
	}
	x, err := siglip.ReadExport(dir)
	if err != nil {
		return f, err
	}
	if !siglip.IsProgramFormat(x.Format) && e.NPU.AMD() {
		iron.ShareExport(dir, logf(e.Log))
	}
	f.Set("export", dir)
	f.SetValue("name", e.Base.Name) // chat.GGMLRecordUsable
	return f, nil
}

func loadLabel(ctx context.Context, f airole.Files, e airole.LoadEnv) (io.Closer, error) {
	if dir := f.Path("ggml"); dir != "" {
		g, err := siglip.OpenGGML(ctx, dir, f.Values["name"])
		if err != nil {
			return nil, err
		}
		g.Logf = logf(e.Log)
		return bridge.Wrap["label"](&labeler{m: g.Model, run: g, name: e.Model, dir: dir}), nil
	}
	dir := f.Path("export")
	x, err := siglip.ReadExport(dir)
	if err != nil {
		return nil, err
	}
	var dev *bonsaiai.Device
	switch {
	case siglip.IsProgramFormat(x.Format) && interpreter(e.Def):
	case siglip.IsProgramFormat(x.Format):
		if dev, _, err = llm.OpenDevice(ctx, imagedev.ExportDevice(x.Format, e.NPU.Device), e.Cache, bonsaiai.WithPlacement(bonsaiai.PlacementStrict)); err != nil {
			return nil, err
		}
	default:
		if dev, err = bonsaiai.Open(ctx, bonsaiai.WithVendor(bonsaiai.VendorAMD)); err != nil {
			return nil, err
		}
	}
	m, err := siglip.Open(ctx, dev, dir)
	if err != nil {
		if dev != nil {
			dev.Close()
		}
		return nil, err
	}
	m.Logf = logf(e.Log)
	return bridge.Wrap["label"](&labeler{m: m, run: m, dev: dev, name: e.Model, dir: dir}), nil
}

// labeler is a label model of the engine (vision.Labeler's). It runs one request at a time; others
// wait, told who is using it (bonsaiaid's clients that share it).
type labeler struct {
	turn syncx.Turn
	m    *siglip.Model
	run  labelRunner // m's, or of its other form (siglip.GGML)
	dev  *bonsaiai.Device
	name string
	dir  string
}

// labelRunner is what runs a label model's towers.
type labelRunner interface {
	Image(ctx context.Context, img image.Image) ([]float32, error)
	CachedTexts(ctx context.Context, texts []string, dir string) ([][]float32, error)
	Close() error
}

func (l *labeler) Model() string  { return l.name }
func (l *labeler) Export() string { return l.dir }
func (l *labeler) ImageSize() int { return l.m.Config.Image }
func (l *labeler) Dim() int       { return l.m.Dim() }

func (l *labeler) EmbedPicture(ctx context.Context, img image.Image) (*vision.PictureEmbedding, error) {
	unlock, err := l.turn.LockFor(ctx, l.name, "reading a picture")
	if err != nil {
		return nil, err
	}
	defer unlock()
	t0 := time.Now()
	e, err := l.run.Image(ctx, img)
	if err != nil {
		return nil, err
	}
	return &vision.PictureEmbedding{Embedding: e, Took: time.Since(t0), Input: l.m.Times[0], NPU: l.m.Times[1]}, nil
}

func (l *labeler) EmbedTexts(ctx context.Context, texts []string) (*vision.TextEmbeddings, error) {
	return l.texts(ctx, texts, "")
}

func (l *labeler) texts(ctx context.Context, texts []string, keep string) (*vision.TextEmbeddings, error) {
	unlock, err := l.turn.LockFor(ctx, l.name, "reading texts")
	if err != nil {
		return nil, err
	}
	defer unlock()
	t0 := time.Now()
	l.m.Times = [3]time.Duration{}
	es, err := l.run.CachedTexts(ctx, texts, keep)
	if err != nil {
		return nil, err
	}
	out := &vision.TextEmbeddings{Took: time.Since(t0), NPU: l.m.Times[1]}
	for _, e := range es {
		out.Embeddings = append(out.Embeddings, e)
	}
	return out, nil
}

func (l *labeler) Candidates(ctx context.Context, labels []string, o vision.CandidateOptions) (*vision.Candidates, error) {
	tmpl := o.Template
	if tmpl == "" {
		tmpl = vision.DefaultTemplate
	}
	if !strings.Contains(tmpl, "{}") {
		return nil, fmt.Errorf("vision: the template %q has no {}", tmpl)
	}
	sentences := make([]string, len(labels))
	for i, s := range labels {
		sentences[i] = strings.ReplaceAll(tmpl, "{}", s)
	}
	keep := ""
	if !o.NoCache {
		keep = cache.Sub("siglip")
	}
	t, err := l.texts(ctx, sentences, keep)
	if err != nil {
		return nil, err
	}
	return &vision.Candidates{Labels: append([]string(nil), labels...), TextEmbeddings: *t}, nil
}

func (l *labeler) Rank(e vision.Embedding, c *vision.Candidates, o vision.RankOptions) []vision.Scored {
	texts := make([][]float32, len(c.Embeddings))
	for i, t := range c.Embeddings {
		texts[i] = t
	}
	out := []vision.Scored{}
	for _, s := range l.m.Rank(e, c.Labels, texts) {
		if (o.Top > 0 && len(out) >= o.Top) || s.Score < o.Min {
			break
		}
		out = append(out, vision.Scored{Label: s.Label, Score: s.Score})
	}
	return out
}

func (l *labeler) Probability(picture, text vision.Embedding) float64 {
	return l.m.Probability(picture, text)
}

func (l *labeler) Close() error {
	unlock, _ := l.turn.Lock(context.Background(), "", "closing", nil) // after the call running
	defer unlock()
	err := l.run.Close()
	if l.dev != nil {
		l.dev.Close()
	}
	return err
}
