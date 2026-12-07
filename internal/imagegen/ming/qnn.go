package ming

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"runtime/debug"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/console"
	animamil "github.com/shibukawa/bonsaiai/internal/imagegen/anima/mil"
	"github.com/shibukawa/bonsaiai/internal/imagegen/aspect"
	"github.com/shibukawa/bonsaiai/internal/imagegen/ming/mil"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/qwen35"
	"github.com/shibukawa/bonsaiai/internal/llm/runner"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
	"github.com/shibukawa/bonsaiai/internal/qnn/qnnlower"
)

// This file holds Ming-Image on Qualcomm's Hexagon NPU, which the Core AI versions do not hash
// (model-recipes.yaml apple.code). The export is laid out as Apple's (ling/, text/, image/ and
// their manifests), its programs Core ML packages that internal/qnn/qnnlower lowers as they load,
// converted on the machine from the checkpoint (model-recipes.yaml qualcomm.convert).
//
// The Hexagon NPU's graphs cannot share a weight, so that each function of Apple's programs (a
// size, a caption bucket) is a program of its own here: the manifests name the programs as
// Apple's do (NAME.mlpackage, a function NAME.mlpackage#FN), and NAME_FN.mlpackage is the file
// (qnnFile). The DiT's 6.15B weights a size would be 6 GB again for each: its groups take fixed
// frame rows instead (mil.Dit's Fixed, as FLUX.2 klein's), a set for the caption of text to image
// (4096 rows: every size of about a megapixel and 512 x 512) and one for an edit's (8192: the
// picture's rows and its reference's), the rows past the frames zeros, their keys masked out
// (qnnDitProgram). Ling's experts stay on the CPU (the derived MXFP4), its other parts a program a
// row bucket.

func init() {
	// the VAE's channel norms divide x by 64 before squaring it in fp16 (mil.NormScaled)
	mil.NormScaled[llm.BackendQNN] = 64
}

// QNNInfoFile is the file beside image.json of an export for the Hexagon NPU: the DiT's sets of
// fixed rows by the caption's rows.
const QNNInfoFile = "qnn.json"

// QNNInfo is QNNInfoFile.
type QNNInfo struct {
	// DitRows are the frames' rows of the DiT's sets, ascending, by the caption's rows.
	DitRows map[int][]int `json:"dit_rows"`
}

// ReadQNNInfo reads dir's QNNInfoFile: false when dir is not an export for the Hexagon NPU.
func ReadQNNInfo(dir string) (*QNNInfo, bool, error) {
	b, err := os.ReadFile(filepath.Join(dir, QNNInfoFile))
	if os.IsNotExist(err) {
		return nil, false, nil
	}
	if err != nil {
		return nil, false, err
	}
	var q QNNInfo
	if err := json.Unmarshal(b, &q); err != nil {
		return nil, false, fmt.Errorf("ming: %s: %w", QNNInfoFile, err)
	}
	return &q, true, nil
}

// ditFunction parses the DiT's functions' names: sWxH_cN, and _r1 for an edit.
var ditFunction = regexp.MustCompile(`^s(\d+)x(\d+)_c(\d+)(_r1)?$`)

// file is the program of the export's name (as the manifests and the pipeline name it,
// NAME.mlpackage#FN): NAME_FN.mlpackage, a DiT's group the set of its rows (NAME_fROWS_cCAP), and
// whether it is the DiT's.
func (q *QNNInfo) file(name string) (string, bool, error) {
	base, fn, ok := strings.Cut(name, "#")
	if !ok {
		return name, false, nil
	}
	stem := strings.TrimSuffix(base, filepath.Ext(base))
	ext := llm.ProgramExt(llm.BackendQNN)
	m := ditFunction.FindStringSubmatch(fn)
	if m == nil || !strings.HasPrefix(stem, "dit_") || strings.HasPrefix(stem, "dit_cap") {
		return stem + "_" + fn + ext, false, nil
	}
	w, _ := strconv.Atoi(m[1])
	h, _ := strconv.Atoi(m[2])
	capRows, _ := strconv.Atoi(m[3])
	frames := (w / 16) * (h / 16)
	if m[4] != "" {
		frames *= 2
	}
	for _, r := range q.DitRows[capRows] {
		if r >= frames {
			return fmt.Sprintf("%s_f%d_c%d%s", stem, r, capRows, ext), true, nil
		}
	}
	return "", false, fmt.Errorf("ming: %s: %d frames' rows, more than the DiT's sets of a caption of %d hold (%v)", name, frames, capRows, q.DitRows[capRows])
}

// QNNOptions select what ConvertQNN writes.
type QNNOptions struct {
	// TextFormat, DitFormat and VaeFormat are the formats of Ling's parts, of the DiT's and the
	// connector's and the vision tower's projections, and of the VAE.
	TextFormat, DitFormat, VaeFormat string
	// TextRows are Ling's row buckets, a program each.
	TextRows []int
	// Group is the DiT's blocks a program (mil.DitGroups); QChunk the attention's queries at a time.
	Group, QChunk int
	// DitRows and EditRows are the frames' rows of the DiT's sets, ascending, for text to image's
	// caption (DefaultCapRows) and an edit's (EditCapRows).
	DitRows, EditRows []int
	// VaeSplit is the stages at which the decoder's programs begin past the first, its last stage
	// (the 4-channel head) a program of its own; VaeOpt, when not 0, the HTP compiler's
	// optimization level of the VAE's programs.
	VaeSplit []int
	VaeOpt   int
	// Sizes are the picture sizes, Edits the sizes an edit draws at (from one reference of the
	// picture's size).
	Sizes, Edits [][2]int
	// Only, when set, writes only the programs whose names hold it; the manifests still name all.
	Only string
}

// FromQualcommRecipe fills what o leaves out from model name's recipe (model-recipes.yaml
// qualcomm.convert).
func (o *QNNOptions) FromQualcommRecipe(name string) error {
	c, by, err := chat.QualcommConvert(name)
	if err != nil {
		return fmt.Errorf("ming: %w", err)
	}
	for key, p := range map[string]*int{"group": &o.Group, "qchunk": &o.QChunk, "vae_opt": &o.VaeOpt} {
		if _, ok := c[key]; ok && *p <= 0 {
			if *p, err = c.Int(by, key); err != nil {
				return fmt.Errorf("ming: %w", err)
			}
		}
	}
	for key, p := range map[string]*string{"text_format": &o.TextFormat, "dit_format": &o.DitFormat, "vae_format": &o.VaeFormat} {
		if _, ok := c[key]; ok && *p == "" {
			if *p, err = c.String(by, key); err != nil {
				return fmt.Errorf("ming: %w", err)
			}
		}
	}
	for key, p := range map[string]*[]int{"text_rows": &o.TextRows, "dit_rows": &o.DitRows, "edit_rows": &o.EditRows, "vae_split": &o.VaeSplit} {
		if _, ok := c[key]; ok && *p == nil {
			if *p, err = c.Ints(by, key); err != nil {
				return fmt.Errorf("ming: %w", err)
			}
		}
	}
	return nil
}

func (o *QNNOptions) defaults() {
	o.TextFormat, o.DitFormat, o.VaeFormat = cmpOr(o.TextFormat, "int8"), cmpOr(o.DitFormat, "int8"), cmpOr(o.VaeFormat, "fp16")
	if o.Group <= 0 {
		o.Group = 3
	}
	if o.QChunk <= 0 {
		o.QChunk = 512
	}
	if len(o.Sizes) == 0 {
		o.Sizes = DefaultSizes
	}
}

func cmpOr(s, def string) string {
	if s == "" {
		return def
	}
	return s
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
	o.defaults()
	edits := ""
	if len(o.Edits) > 0 {
		edits = fmt.Sprintf("-e%s-%dedits", ints(o.EditRows), len(o.Edits))
	}
	return fmt.Sprintf("%s-%s-r%s%s-t%s-%s-%s-g%d-q%d-v%s-o%d-v%d.%s", strings.ToLower(name), aspect.Tag(o.Sizes), ints(o.DitRows), edits,
		ints(o.TextRows), o.TextFormat, o.DitFormat, o.Group, o.QChunk, ints(o.VaeSplit), o.VaeOpt, ExportVersion, llm.BackendQNN)
}

// ConvertQNN writes an export of Ming-Image's folder root for the Hexagon NPU into out: Ling
// derived to MXFP4 experts (ling/, as Convert's), its parts (text/: ConvertText's programs a row
// bucket) and the image side (image/: ConvertImageQNN).
func ConvertQNN(root, out string, o QNNOptions, log io.Writer) error {
	o.defaults()
	ling := filepath.Join(out, LingDir)
	if !IsDerived(ling) {
		if err := DeriveMXFP4(qwen35.DirSource(filepath.Join(root, "mllm")), root, ling, log); err != nil {
			return err
		}
	}
	if o.Only == "" || strings.Contains("text", o.Only) {
		if err := ConvertText(ling, filepath.Join(out, TextDir), TextOptions{Rows: o.TextRows, Format: o.TextFormat, Backend: llm.BackendQNN}, log); err != nil {
			return err
		}
	}
	return ConvertImageQNN(root, filepath.Join(out, ImageDir), o, log)
}

// ConvertImageQNN writes the image side's programs for the Hexagon NPU into out: image.json (as
// ConvertImage's, its names those of the pipeline) and QNNInfoFile.
func ConvertImageQNN(root, out string, o QNNOptions, log io.Writer) error {
	o.defaults()
	if log == nil {
		log = io.Discard
	}
	if len(o.DitRows) == 0 || len(o.Edits) > 0 && len(o.EditRows) == 0 {
		return fmt.Errorf("ming: no dit_rows (or edit_rows for the edits) of the DiT (model-recipes.yaml qualcomm.convert)")
	}
	caps := []int{DefaultCapRows}
	c0, err := mil.ReadDit(root, o.Sizes[0][0], o.Sizes[0][1], DefaultCapRows)
	if err != nil {
		return err
	}
	w, err := mil.OpenWeights(root, c0.HeadDim)
	if err != nil {
		return err
	}
	defer w.Close()
	if err := os.MkdirAll(out, 0o755); err != nil {
		return err
	}
	ext := llm.ProgramExt(llm.BackendQNN)
	jobs := console.NewJobs(log)
	// write writes a program, at the HTP compiler's optimization opt when it is not 0
	// (qnnlower.MetaOptimization), else the device's
	write := func(file string, p *mil.Part, format string, opt int) {
		if o.Only != "" && !strings.Contains(file, o.Only) {
			return
		}
		var describe func(*mlpackage.Package)
		if opt > 0 {
			describe = func(pkg *mlpackage.Package) { pkg.Metadata[qnnlower.MetaOptimization] = strconv.Itoa(opt) }
		}
		jobs.Add(file, func() (string, error) {
			if _, err := llm.WritePart(filepath.Join(out, file), p, w, llm.Options{Backend: llm.BackendQNN, Format: format}, describe); err != nil {
				return "", fmt.Errorf("ming: %s: %w", file, err)
			}
			return format, nil
		})
	}
	// a function NAME#FN of the manifest's NAME as its program
	fnFile := func(name, fn string) string { return strings.TrimSuffix(name, ext) + "_" + fn + ext }
	m := ImageManifest{Kind: ImageKind, Version: ImageVersion, DitFormat: o.DitFormat, Sizes: o.Sizes, CapRows: caps, Edits: o.Edits}
	allCaps := caps
	info := QNNInfo{DitRows: map[int][]int{DefaultCapRows: o.DitRows}}
	if len(o.Edits) > 0 {
		m.EditCapRows = EditCapRows
		allCaps = append(slices.Clone(caps), EditCapRows)
		info.DitRows[EditCapRows] = o.EditRows
	}
	m.Directvlm = "directvlm" + ext
	for _, c := range allCaps {
		write(fnFile(m.Directvlm, TextFunction(c-mil.CapQueries)), mil.Directvlm(c-mil.CapQueries, c0.Hidden), o.DitFormat, 0)
	}
	m.Cap = "dit_cap" + ext
	for _, c := range allCaps {
		cc := c0
		// the heads together: the Neural Engine's form (a head at a time, its softmax of exp,
		// max and divide) gave NaN on the HTP, whose exp of about -1e4 (the pads' mask) is NaN
		cc.CapRows, cc.QChunk = c, o.QChunk
		write(fnFile(m.Cap, CapFunction(c)), mil.DitCap(cc), o.DitFormat, 0)
	}
	// the DiT's groups of each set of fixed rows that a size (or an edit) uses
	used := map[[2]int]bool{}
	mark := func(capRows int, frames int) error {
		for _, r := range info.DitRows[capRows] {
			if r >= frames {
				used[[2]int{r, capRows}] = true
				return nil
			}
		}
		return fmt.Errorf("ming: %d frames' rows, more than the DiT's sets of a caption of %d hold (%v)", frames, capRows, info.DitRows[capRows])
	}
	for _, sz := range o.Sizes {
		if _, err := mil.ReadDit(root, sz[0], sz[1], DefaultCapRows); err != nil {
			return err
		}
		if err := mark(DefaultCapRows, (sz[0]/16)*(sz[1]/16)); err != nil {
			return err
		}
	}
	for _, sz := range o.Edits {
		if err := mark(EditCapRows, 2*(sz[0]/16)*(sz[1]/16)); err != nil {
			return err
		}
	}
	for _, gr := range mil.DitGroups(c0, o.Group) {
		m.Dit = append(m.Dit, DitGroup{Name: fmt.Sprintf("dit_%02d%s", gr[0], ext), First: gr[0], Count: gr[1]})
		for _, capRows := range allCaps {
			for _, r := range info.DitRows[capRows] {
				if !used[[2]int{r, capRows}] {
					continue
				}
				fc := c0
				fc.CapRows, fc.Fixed, fc.QChunk = capRows, r, o.QChunk
				p := mil.DitGroup(fc, gr[0], gr[1])
				write(p.Name+ext, p, o.DitFormat, 0)
			}
		}
	}
	// the VAE's decoder a size: stages in programs at VaeSplit, the 4-channel head a program
	mean, std := make([]float64, 16), make([]float64, 16)
	for c := range std {
		std[c] = 1 / mil.VaeScale
	}
	n := len(mil.VaeStages(o.Sizes[0][0], o.Sizes[0][1]))
	cuts := append(append([]int{0}, o.VaeSplit...), n-1)
	for i := 0; i+1 < len(cuts); i++ {
		if cuts[i] >= cuts[i+1] {
			return fmt.Errorf("ming: vae_split %v is not increasing stages under %d", o.VaeSplit, n-1)
		}
		name := fmt.Sprintf("vae_s%d_%d%s", cuts[i], cuts[i+1], ext)
		m.Vae = append(m.Vae, name)
		for _, sz := range o.Sizes {
			p := animamil.VaeRange(sz[0], sz[1], cuts[i], cuts[i+1], mean, std, o.QChunk)
			p.Model = "ming"
			write(fnFile(name, SizeFunction(sz[0], sz[1])), p, o.VaeFormat, o.VaeOpt)
		}
	}
	head := fmt.Sprintf("vae_s%d%s", n-1, ext)
	m.Vae = append(m.Vae, head)
	for _, sz := range o.Sizes {
		write(fnFile(head, SizeFunction(sz[0], sz[1])), mil.Vae(sz[0], sz[1], n-1, o.QChunk), o.VaeFormat, o.VaeOpt)
	}
	if len(o.Edits) > 0 {
		for i := range mil.VaeEncStages(o.Edits[0][0], o.Edits[0][1]) {
			name := fmt.Sprintf("vae_enc_s%d%s", i, ext)
			m.VaeEnc = append(m.VaeEnc, name)
			for _, sz := range o.Edits {
				write(fnFile(name, SizeFunction(sz[0], sz[1])), mil.VaeEnc(sz[0], sz[1], i, o.QChunk), o.VaeFormat, o.VaeOpt)
			}
		}
		gh, gw := VisionGrid(1024, 1024) // a square image
		v, err := mil.ReadVision(root, gh, gw)
		if err != nil {
			return err
		}
		m.Vision = &v
		for _, gr := range mil.VisionGroups(v, 8) {
			name := fmt.Sprintf("vit_%02d%s", gr[0], ext)
			m.VisionPart = append(m.VisionPart, name)
			write(fnFile(name, "main"), mil.VisionPart(v, gr[0], gr[1]), o.DitFormat, 0)
		}
	}
	con, err := mil.ReadConnector(root, 2048, c0.CapFeat)
	if err != nil {
		return err
	}
	for _, gr := range mil.ConnectorGroups(con, 7) {
		name := fmt.Sprintf("con_%02d%s", gr[0], ext)
		m.Connector = append(m.Connector, name)
		write(fnFile(name, "main"), mil.ConnectorPart(con, gr[0], gr[1]), o.DitFormat, 0)
	}
	if err := jobs.Run(3 << 30); err != nil {
		return err
	}
	if err := hostWeights(root, out); err != nil {
		return err
	}
	b, err := json.MarshalIndent(info, "", "  ")
	if err != nil {
		return err
	}
	if err := writeFile(filepath.Join(out, QNNInfoFile), append(b, '\n')); err != nil {
		return err
	}
	if b, err = json.MarshalIndent(m, "", "  "); err != nil {
		return err
	}
	return writeFile(filepath.Join(out, "image.json"), append(b, '\n'))
}

// QNNSetup is what PrepareQNN makes ready.
type QNNSetup struct {
	// Dir holds the exports; Repo is the Hugging Face repository; Name names the export and is
	// the model whose recipe gives what the options leave out.
	Dir, Repo, Name string
	QNNOptions
	Log io.Writer
}

// PrepareQNN makes Ming-Image ready in s.Dir for Qualcomm's Hexagon NPU: it downloads the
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
	fmt.Fprintf(log, "converting %s (Ling's experts to MXFP4, the programs): several minutes; the first load then compiles the programs for the NPU\n", filepath.Base(out))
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

// qnnDitProgram runs a DiT's group over fixed frame rows on the inputs of the picture's own rows
// as NEPipeline.GenerateEdit gives them: x (the first group's the frames' patches, the others'
// the residual stream), cos and sin of the frames' rows and the caption's, kbias of the caption's
// pads. It puts zeros past the frames' rows, their keys masked out with the caption's pads, and
// gives the residual stream over the fixed rows (the next group takes it as it is); the last
// group's output is the fixed rows' patches, of which unpatchify reads the picture's.
type qnnDitProgram struct {
	runner.Program
	headDim, hidden, latent int
	first                   bool // x is the frames' patches (and cap an input)
}

func newQNNDitProgram(p runner.Program) (*qnnDitProgram, error) {
	in := p.Inputs()
	cs, mk, x := in["cos"], in["mask"], in["x"]
	if len(cs) != 4 || len(mk) != 4 || len(x) != 3 {
		return nil, fmt.Errorf("not a group of the DiT over fixed rows (cos %v, mask %v, x %v)", cs, mk, x)
	}
	q := &qnnDitProgram{Program: p, headDim: cs[3], hidden: x[2]}
	if c, ok := in["cap"]; ok {
		q.first, q.latent, q.hidden = true, x[2], c[2]
	}
	return q, nil
}

// Inputs are the program's but its mask, and kbias, which the pipeline gives (mil.KeyBiasInput).
func (q *qnnDitProgram) Inputs() map[string][]int {
	out := map[string][]int{}
	for k, v := range q.Program.Inputs() {
		if k != "mask" {
			out[k] = v
		}
	}
	out["kbias"] = []int{1, 1, 1, 0}
	return out
}

func (q *qnnDitProgram) Run(ctx context.Context, in map[string][]float32) ([]float32, error) {
	kb, cos := in["kbias"], in["cos"]
	capRows := len(kb)
	total := q.Program.Inputs()["mask"][3]
	fixed := total - capRows
	n := len(cos)/q.headDim - capRows // the frames' rows
	if capRows == 0 || n <= 0 || n > fixed {
		return nil, fmt.Errorf("ming: %d frames' rows and a caption of %d for a program of %d rows", n, capRows, total)
	}
	pad := func(v []float32, width int) []float32 {
		out := make([]float32, total*width)
		copy(out, v[:n*width])
		copy(out[fixed*width:], v[n*width:])
		return out
	}
	out := map[string][]float32{}
	for k, v := range in {
		if !mil.KeyBiasInput(k) {
			out[k] = v
		}
	}
	out["cos"], out["sin"] = pad(cos, q.headDim), pad(in["sin"], q.headDim)
	mask := make([]float32, total)
	for i := n; i < fixed; i++ {
		mask[i] = -1e4
	}
	copy(mask[fixed:], kb)
	out["mask"] = mask
	x := in["x"]
	switch {
	case q.first:
		if len(x) != n*q.latent {
			return nil, fmt.Errorf("ming: %d values of patches for %d rows", len(x), n)
		}
		px := make([]float32, fixed*q.latent)
		copy(px, x)
		out["x"] = px
	case len(x) == (n+capRows)*q.hidden && n < fixed:
		out["x"] = pad(x, q.hidden)
	case len(x) != total*q.hidden:
		return nil, fmt.Errorf("ming: %d values of the residual stream for %d rows", len(x), n)
	}
	return q.Program.Run(ctx, out)
}

// QNNHeldGroups is the DiT's groups the pipeline holds for a picture's steps on the Hexagon NPU,
// the others loaded each step: 8 of the 11 int8 groups (about 0.55 GB each) were held and the
// ninth's context failed to be made (QnnContext_createFromBinary MEM_ALLOC, a Snapdragon X2
// Plus); 7 leave the room of the one loading in turn.
const QNNHeldGroups = 7

// QNNHeldEditGroups is QNNHeldGroups for an edit, whose groups over 8192 frame rows take more of
// the HTP a context: four were held and the fifth failed (MEM_ALLOC).
const QNNHeldEditGroups = 3

// heldProgram is a program held for a picture's steps: closing it leaves it loaded.
type heldProgram struct{ runner.Program }

func (heldProgram) Close() error { return nil }
