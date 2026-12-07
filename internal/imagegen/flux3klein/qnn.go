package flux3klein

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime/debug"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/console"
	"github.com/shibukawa/bonsaiai/internal/imagegen/aspect"
	kmil "github.com/shibukawa/bonsaiai/internal/imagegen/flux2klein/mil"
	"github.com/shibukawa/bonsaiai/internal/imagegen/flux3klein/mil"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/runner"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
	"github.com/shibukawa/bonsaiai/internal/qnn/qnnlower"
)

// This file holds FLUX.3 klein on Qualcomm's Hexagon NPU, which the Core AI versions do not hash
// (model-recipes.yaml apple.code). The export is Core ML packages that internal/qnn/qnnlower lowers
// as they load, converted on the machine from the checkpoint (model-recipes.yaml qualcomm.convert).
//
// The Hexagon NPU's graphs cannot share a weight, so that Core AI's functions a size and text
// length would hold the DiT's weights again for each. Its programs take fixed rows instead: the
// text's longest length (QNNTextRows: every program of the text, Qwen3-VL's too) and the image's
// (dit_rows: every size of about a megapixel and 512 x 512), the rows past a prompt's text length
// and a picture's patches masked out of the attention (mil.Dit's QChunk and Fixed). A prompt of
// the shorter length is the same computation as Core AI's program of that length: the text
// encoder is causal and its pads see the prompt alone, and the DiT's text rows past that length
// are masked as keys. qnnProgram lays the rows out. The manifest has every size and length's
// variant, their programs the same files.

func init() { loaders[llm.BackendQNN] = qnnLoader }

// QNNTextRows is the text's rows of the programs of the Hexagon NPU's export: DefaultTextRows'
// longest, a prompt of up to 160 tokens in the chat template.
const QNNTextRows = 160

// QNNOptions select what ConvertQNN writes.
type QNNOptions struct {
	// TextFormat and DitFormat are the weight formats of Qwen3-VL and of the DiT (int8, fp16).
	TextFormat, DitFormat string
	// TextGroup and SingleGroup are Qwen3-VL's layers and the DiT's single blocks a program.
	TextGroup, SingleGroup int
	// QChunk is the DiT's attention's queries at a time (the heads together).
	QChunk int
	// DitRows are the image rows of the DiT's sets of programs, ascending.
	DitRows []int
	// VaeSplit is the stages at which the VAE's programs begin past the first; VaeOpt, when not 0,
	// the HTP compiler's optimization level of the VAE's programs.
	VaeSplit []int
	VaeOpt   int
	// Sizes are the picture sizes, the first the default.
	Sizes [][2]int
	// Only, when set, writes only the programs whose names hold it; the manifest still names all.
	Only string
}

// FromQualcommRecipe fills what o leaves out from model name's recipe (model-recipes.yaml
// qualcomm.convert).
func (o *QNNOptions) FromQualcommRecipe(name string) error {
	c, by, err := chat.QualcommConvert(name)
	if err != nil {
		return fmt.Errorf("flux3klein: %w", err)
	}
	for key, p := range map[string]*int{"text_group": &o.TextGroup, "single_group": &o.SingleGroup, "qchunk": &o.QChunk, "vae_opt": &o.VaeOpt} {
		if _, ok := c[key]; ok && *p <= 0 {
			if *p, err = c.Int(by, key); err != nil {
				return fmt.Errorf("flux3klein: %w", err)
			}
		}
	}
	for key, p := range map[string]*string{"text_format": &o.TextFormat, "dit_format": &o.DitFormat} {
		if _, ok := c[key]; ok && *p == "" {
			if *p, err = c.String(by, key); err != nil {
				return fmt.Errorf("flux3klein: %w", err)
			}
		}
	}
	for key, p := range map[string]*[]int{"dit_rows": &o.DitRows, "vae_split": &o.VaeSplit} {
		if _, ok := c[key]; ok && *p == nil {
			if *p, err = c.Ints(by, key); err != nil {
				return fmt.Errorf("flux3klein: %w", err)
			}
		}
	}
	return nil
}

func ints(xs []int) string {
	s := make([]string, len(xs))
	for i, x := range xs {
		s[i] = strconv.Itoa(x)
	}
	return strings.Join(s, "_")
}

// QNNExportName is the directory PrepareQNN writes the export of name and o into.
func QNNExportName(name string, o QNNOptions) string {
	return fmt.Sprintf("%s-%s-t%d-r%s-%s-%s-g%d_%d-q%d-v%s-o%d-v%d.%s", strings.ToLower(name), aspect.Tag(o.Sizes), QNNTextRows, ints(o.DitRows),
		o.TextFormat, o.DitFormat, o.TextGroup, o.SingleGroup, o.QChunk, ints(o.VaeSplit), o.VaeOpt, ExportVersion, llm.BackendQNN)
}

// ConvertQNN writes an export of the FLUX.3 klein repository root for Qualcomm's Hexagon NPU into
// out: the programs (Core ML packages), text/, TimeFile and manifest.json (backend qnn, a variant
// of every size and of DefaultTextRows' lengths, their programs those over the fixed rows).
func ConvertQNN(root, out string, o QNNOptions, log io.Writer) error {
	if o.TextGroup <= 0 || o.SingleGroup <= 0 || o.TextFormat == "" || o.DitFormat == "" || o.QChunk <= 0 || len(o.DitRows) == 0 || len(o.Sizes) == 0 {
		return fmt.Errorf("flux3klein: no formats, programs' groups, qchunk, dit_rows or sizes (FromQualcommRecipe: model-recipes.yaml qualcomm.convert)")
	}
	if !slices.IsSorted(o.DitRows) {
		return fmt.Errorf("flux3klein: dit_rows %v is not ascending", o.DitRows)
	}
	if log == nil {
		log = io.Discard
	}
	d0, err := mil.ReadDit(root, o.Sizes[0][0], o.Sizes[0][1], QNNTextRows)
	if err != nil {
		return err
	}
	tc, err := mil.ReadText(root)
	if err != nil {
		return err
	}
	vc, err := mil.ReadVae(root)
	if err != nil {
		return err
	}
	w, err := mil.OpenWeights(root, d0)
	if err != nil {
		return err
	}
	defer w.Close()
	if err := os.MkdirAll(filepath.Join(out, "text"), 0o755); err != nil {
		return err
	}
	ext := llm.ProgramExt(llm.BackendQNN)
	jobs := console.NewJobs(log)
	// write writes a program, at the HTP compiler's optimization opt when it is not 0
	// (qnnlower.MetaOptimization), else the device's; its file's name
	write := func(p *mil.Part, format string, opt int) string {
		file := p.Name + ext
		if o.Only != "" && !strings.Contains(file, o.Only) {
			return file
		}
		var describe func(*mlpackage.Package)
		if opt > 0 {
			describe = func(pkg *mlpackage.Package) { pkg.Metadata[qnnlower.MetaOptimization] = strconv.Itoa(opt) }
		}
		jobs.Add(file, func() (string, error) {
			if _, err := llm.WritePart(filepath.Join(out, file), p, w, llm.Options{Backend: llm.BackendQNN, Format: format}, describe); err != nil {
				return "", fmt.Errorf("flux3klein: %s: %w", p.Name, err)
			}
			return format, nil
		})
		return file
	}
	m := &ProgramManifest{Backend: llm.BackendQNN, Version: ExportVersion,
		Formats:    map[string]string{"text": o.TextFormat, "dit": o.DitFormat, "vae": "fp16", "ctx": "fp16"},
		EmbedScale: 1.0 / mil.TextScale,
		Dit: Config{Hidden: d0.Hidden, HeadDim: d0.HeadDim, Latent: d0.Latent, Context: d0.Context, TimeIn: d0.TimeIn,
			Modes: d0.Modes, Singles: d0.Singles, SingleGroup: o.SingleGroup, Axes: d0.Axes, Theta: d0.Theta},
		Text: TextConfig{Hidden: tc.Hidden, HeadDim: tc.HeadDim, Theta: tc.Theta, Vocab: tc.Vocab}}
	var texts []TextProgram
	for _, gr := range mil.TextGroups(o.TextGroup) {
		tap := -1
		for i, t := range mil.TextTaps {
			if gr[0]+gr[1] == t {
				tap = i
			}
		}
		texts = append(texts, TextProgram{Name: write(mil.TextGroup(tc, QNNTextRows, gr[0], gr[1]), o.TextFormat, 0), Tap: tap})
	}
	dc := d0
	dc.QChunk = o.QChunk
	ctx := write(mil.Ctx(d0), "fp16", 0)
	textModes := write(mil.TextModes(dc, 0, dc.Modes), o.DitFormat, 0)
	// the DiT's image programs of each set of rows a size uses
	rowsOf := func(sz [2]int) int {
		for _, r := range o.DitRows {
			if r >= (sz[0]/16)*(sz[1]/16) {
				return r
			}
		}
		return 0
	}
	type set struct {
		image   string
		singles []Group
	}
	sets := map[int]*set{}
	for _, sz := range o.Sizes {
		r := rowsOf(sz)
		if r == 0 {
			return fmt.Errorf("flux3klein: %dx%d has more patches than dit_rows %v hold", sz[0], sz[1], o.DitRows)
		}
		if sets[r] != nil {
			continue
		}
		fc := dc
		fc.Fixed = r
		s := &set{image: write(mil.ImageModes(fc, 0, fc.Modes), o.DitFormat, 0)}
		for _, gr := range mil.Groups(fc.Singles, o.SingleGroup) {
			s.singles = append(s.singles, Group{Name: write(mil.Singles(fc, gr[0], gr[1]), o.DitFormat, 0), First: gr[0], Count: gr[1]})
		}
		sets[r] = s
	}
	// the VAE a size, its stages in programs at VaeSplit
	vaes := map[[2]int][]string{}
	for _, sz := range o.Sizes {
		n := len(mil.VaeStages(vc, sz[0], sz[1]))
		at := append(append([]int{0}, o.VaeSplit...), n)
		for i := 0; i+1 < len(at); i++ {
			if at[i] >= at[i+1] {
				return fmt.Errorf("flux3klein: vae_split %v is not increasing stages under %d", o.VaeSplit, n)
			}
			p := kmil.VaeRange(vc, sz[0], sz[1], at[i], at[i+1])
			p.Name = fmt.Sprintf("%s_%dx%d", p.Name, sz[0], sz[1])
			p.Model = "flux3klein"
			vaes[sz] = append(vaes[sz], write(p, "fp16", o.VaeOpt))
		}
	}
	for _, sz := range o.Sizes {
		s := sets[rowsOf(sz)]
		for _, rows := range DefaultTextRows {
			m.Variants = append(m.Variants, Variant{Width: sz[0], Height: sz[1], TextRows: rows, TextGroups: texts, Ctx: ctx,
				TextModes: textModes, ImageModes: s.image, Singles: s.singles, Vae: vaes[sz]})
		}
	}
	if m.BNMean, m.BNStd, err = bnStats(w, vc, d0.Latent); err != nil {
		return err
	}
	if o.Only == "" {
		if err := writeTextFiles(root, out, w, tc); err != nil {
			return err
		}
		if err := writeTimeFile(filepath.Join(out, TimeFile), w); err != nil {
			return err
		}
	}
	if err := jobs.Run(2 << 30); err != nil {
		return err
	}
	return writeProgramManifest(out, m)
}

// QNNSetup is what PrepareQNN makes ready.
type QNNSetup struct {
	// Dir holds the exports; Repo is the Hugging Face repository; Name names the export and is the
	// model whose recipe gives what the options leave out.
	Dir, Repo, Name string
	QNNOptions
	Log io.Writer
}

// PrepareQNN makes FLUX.3 klein ready in s.Dir for Qualcomm's Hexagon NPU: it downloads the
// checkpoint's files that are missing, converts the export unless it is here (NAME.done, written
// last, says it is whole) and returns its directory. The programs compile as they first load.
func PrepareQNN(ctx context.Context, s QNNSetup) (string, error) {
	log := s.Log
	if log == nil {
		log = io.Discard
	}
	o := s.QNNOptions
	o.Only = ""
	if err := o.FromQualcommRecipe(s.Name); err != nil {
		return "", err
	}
	out := filepath.Join(s.Dir, QNNExportName(s.Name, o))
	if llm.ExportDone(out + ".done") {
		return out, nil
	}
	files, err := chat.RepoFiles(ctx, s.Name, "coreai")
	if err != nil {
		return "", err
	}
	if err := chat.FetchFiles(ctx, files, log); err != nil {
		return "", err
	}
	if err := llm.MayConvert(ctx, out); err != nil {
		return "", err
	}
	fmt.Fprintf(log, "converting %s (Qwen3-VL %s, DiT %s over %v rows): several minutes; the first load then compiles the programs for the NPU\n",
		filepath.Base(out), o.TextFormat, o.DitFormat, o.DitRows)
	t0 := time.Now()
	if err := ConvertQNN(chat.RepoDir(s.Repo), out, o, log); err != nil {
		return "", err
	}
	fmt.Fprintf(log, "converted in %s\n", time.Since(t0).Round(time.Second))
	debug.FreeOSMemory()
	if err := cache.WriteDone(out+".done", out); err != nil {
		return "", err
	}
	return out, nil
}

// QNNHeldGroups is the DiT's programs the loader holds between steps on the Hexagon NPU (the text
// and image mode blocks first, then the single blocks' groups), the others loaded each step: a
// context takes a second or more to make, and the DiT's 5 GB at int8 do not all fit (Ming-Image's
// ninth group of 0.55 GB failed, MEM_ALLOC).
const QNNHeldGroups = 6

// qnnLoader is the loader of an export of ConvertQNN: its programs over fixed rows run through
// qnnProgram, the first QNNHeldGroups of the DiT's are held until a stage of the VAE loads (the DiT
// and the VAE's programs did not fit the HTP together, FLUX.2 klein's) or the pipeline closes.
func qnnLoader(p *Pipeline) (runner.OpenFunc, func() error) {
	var mu sync.Mutex
	held := map[string]runner.Program{}
	var order []string
	release := func() error {
		mu.Lock()
		defer mu.Unlock()
		var err error
		for _, name := range order {
			err = errors.Join(err, held[name].Close())
		}
		held, order = map[string]runner.Program{}, nil
		return err
	}
	open := func(ctx context.Context, name string) (runner.Program, error) {
		base := filepath.Base(name)
		dit := strings.HasPrefix(base, "dit_")
		if strings.HasPrefix(base, "vae_") {
			release()
		}
		mu.Lock()
		h, ok := held[name]
		mu.Unlock()
		if ok {
			return heldProgram{h}, nil
		}
		pr, err := runner.Open(ctx, p.dev, filepath.Join(p.dir, name))
		if err == nil && p.dev != nil && !pr.OnNPU() {
			pr.Close()
			pr, err = nil, fmt.Errorf("%s does not run on the NPU alone", name)
		}
		if err != nil {
			return nil, err
		}
		q := newQNNProgram(pr, p)
		mu.Lock()
		defer mu.Unlock()
		if !dit || len(order) >= QNNHeldGroups {
			return q, nil
		}
		held[name] = q
		order = append(order, name)
		return heldProgram{q}, nil
	}
	return open, release
}

// heldProgram is a program the loader holds: closing it leaves it loaded.
type heldProgram struct{ runner.Program }

func (heldProgram) Close() error { return nil }

// qnnProgram runs a program over fixed rows on the inputs of the prompt's text rows (a variant's
// TextRows) and the picture's patches, as Pipeline gives them. It puts zeros past the text's and
// the image's rows (pads past a text group's prompt -1e4 in kbias; the rotary rows zeros), makes
// the mask of the DiT's programs (the keys past them out), and gives the text's and the image's
// outputs of their own rows, a single blocks' group's residual streams over the fixed rows (the
// next takes them as they are), the last's velocity of the picture's patches.
type qnnProgram struct {
	runner.Program
	p *Pipeline
}

func newQNNProgram(pr runner.Program, p *Pipeline) runner.Program {
	in := pr.Inputs()
	for _, name := range []string{"mask", "kbias", "x0"} {
		if _, ok := in[name]; ok {
			return &qnnProgram{pr, p}
		}
	}
	return pr // the VAE's
}

// segs puts n of each part's rows of v (width wide) at the head of its rows: parts given as (n,
// rows) pairs.
func segs(v []float32, width int, parts ...[2]int) []float32 {
	total := 0
	for _, s := range parts {
		total += s[1]
	}
	out := make([]float32, total*width)
	src, dst := 0, 0
	for _, s := range parts {
		copy(out[dst*width:(dst+s[0])*width], v[src*width:(src+s[0])*width])
		src += s[0]
		dst += s[1]
	}
	return out
}

// maskOf is the mask of parts as segs': 0 for the first n of each, -1e4 for the rest.
func maskOf(parts ...[2]int) []float32 {
	var out []float32
	for _, s := range parts {
		for i := range s[1] {
			if i < s[0] {
				out = append(out, 0)
			} else {
				out = append(out, -1e4)
			}
		}
	}
	return out
}

func (q *qnnProgram) Run(ctx context.Context, in map[string][]float32) ([]float32, error) {
	shapes := q.Program.Inputs()
	out := map[string][]float32{}
	for k, v := range in {
		out[k] = v
	}
	y := q.Program.Output()
	rowsOut := y[1]
	keep := rowsOut                 // the rows of the output to give
	if x0, ok := shapes["x0"]; ok { // ctx
		T, w := x0[1], x0[2]
		L := len(in["x0"]) / w
		out["x0"], out["x1"] = segs(in["x0"], w, [2]int{L, T}), segs(in["x1"], w, [2]int{L, T})
		keep = L
	} else if kb, ok := shapes["kbias"]; ok { // a text group of Qwen3-VL
		T, w, D := kb[3], shapes["x"][2], shapes["cos"][3]
		L := len(in["x"]) / w
		out["x"] = segs(in["x"], w, [2]int{L, T})
		out["cos"], out["sin"] = segs(in["cos"], D, [2]int{L, T}), segs(in["sin"], D, [2]int{L, T})
		kbias := append([]float32(nil), in["kbias"]...)
		for len(kbias) < T {
			kbias = append(kbias, -1e4)
		}
		out["kbias"] = kbias
		keep = L
	} else {
		x, E := shapes["x"], q.p.m.Dit.Hidden // x: the program's input's shape
		M := shapes["mask"][3]
		_, image := shapes["cos"]
		N := q.p.H / 16 * (q.p.W / 16)
		switch {
		case !image: // the text's mode blocks
			L := len(in["x"]) / E
			out["x"], out["mask"], keep = segs(in["x"], E, [2]int{L, M}), maskOf([2]int{L, M}), L
		case shapes["mods"][1] == 3: // the image's mode blocks (a single blocks' group takes 6 or 8)
			D := shapes["cos"][3]
			out["cos"], out["sin"] = segs(in["cos"], D, [2]int{N, M}), segs(in["sin"], D, [2]int{N, M})
			out["x"], out["mask"], keep = segs(in["x"], x[2], [2]int{N, M}), maskOf([2]int{N, M}), N
		default: // a group of single blocks: the text's rows, then the image's
			D := shapes["cos"][3]
			L := len(in["cos"])/D - N
			T, F := QNNTextRows, M-QNNTextRows
			parts := [][2]int{{L, T}, {N, F}}
			out["cos"], out["sin"] = segs(in["cos"], D, parts...), segs(in["sin"], D, parts...)
			if len(in["x"]) != M*E {
				out["x"] = segs(in["x"], E, parts...)
			}
			out["mask"] = maskOf(parts...)
			if rowsOut == F { // the last: the velocity of the picture's patches
				keep = N
			}
		}
	}
	v, err := q.Program.Run(ctx, out)
	if err != nil {
		return nil, err
	}
	width := len(v) / rowsOut
	return v[:keep*width], nil
}
