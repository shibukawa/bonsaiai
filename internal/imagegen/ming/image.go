package ming

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/console"
	"github.com/shibukawa/bonsaiai/internal/imagegen/ming/mil"
	"github.com/shibukawa/bonsaiai/internal/llm"
)

// ImageKind is the kind of image.json, the manifest of the image side's programs (ConvertImage).
const ImageKind = "ming-image"

// ImageVersion is the layout of ConvertImage's export.
const ImageVersion = 1

// ImageOptions select what ConvertImage writes.
type ImageOptions struct {
	// Sizes are the pictures' sizes (w, h), a function each (512 x 512 when empty).
	Sizes [][2]int
	// CapRows are the caption buckets (mil.Dit.CapRows), a function each (DefaultCapRows when
	// empty).
	CapRows []int
	// DitFormat is the DiT's projections' format (lut8 when empty); VaeFormat the VAE's (fp16).
	DitFormat, VaeFormat string
	// Group is the DiT's blocks a program, the first group's noise refiners among them
	// (mil.DitGroups; 3 when 0: 11 programs, of which the pipeline holds two at a time).
	Group int
	// QChunk is the VAE attention's queries at a time (512 when 0).
	QChunk int
	// Edits are the sizes (w, h) an edit draws at, from one reference image of the same size:
	// the DiT's groups get a function each over the picture's and the reference's rows and a
	// caption of EditCapRows (the image's rows of the vision tower are text rows there); the
	// VAE's encoder and the vision tower come in. None when empty.
	Edits [][2]int
	// Only, when set, writes only the programs whose names hold it (a check of one part); the
	// manifest still names them all.
	Only string
	// Stats, when set, is the DiT's inputs' mean squares (FitCodes): its lut8 tables are fitted
	// to the activations.
	Stats string
}

// DefaultCapRows is the caption's rows: the learned queries' 256 and a text of up to 256 rows
// (Ming's prompts with its system prompt are 38 rows and up), the pads masked. One bucket keeps
// the DiT's functions one a size.
const DefaultCapRows = 512

// ImageManifest is image.json: the programs (Core AI, a function each of a size or bucket),
// relative to the export's directory.
type ImageManifest struct {
	Kind      string `json:"kind"`
	Version   int    `json:"version"`
	DitFormat string `json:"dit_format"`
	// FittedTables says the DiT's lut8 tables were fitted to the activations (ImageOptions.Stats).
	FittedTables bool     `json:"fitted_tables,omitempty"`
	Sizes        [][2]int `json:"sizes"`
	CapRows      []int    `json:"cap_rows"`
	// Directvlm is proj_directvlm's program, a function a text bucket (TextFunction).
	Directvlm string `json:"directvlm"`
	// Cap is the caption's program (mil.DitCap), a function a caption bucket (CapFunction).
	Cap string `json:"cap"`
	// Dit is the DiT's groups (mil.DitGroup) in order, a function a size and bucket
	// (DitFunction).
	Dit []DitGroup `json:"dit"`
	// Vae is the decoder's stages in order, a function a size (SizeFunction).
	Vae []string `json:"vae"`
	// Connector is the connector's programs in order (mil.ConnectorPart: proj_in, Qwen2's layers,
	// the final norm and proj_out), one function each.
	Connector []string `json:"connector"`
	// Edits are the sizes an edit draws at (ImageOptions.Edits), its caption EditCapRows; the
	// DiT's functions DitEditFunction.
	Edits       [][2]int `json:"edits,omitempty"`
	EditCapRows int      `json:"edit_cap_rows,omitempty"`
	// VaeEnc is the VAE encoder's stages in order, a function an edit's size (SizeFunction).
	VaeEnc []string `json:"vae_enc,omitempty"`
	// Vision is the vision tower's shape (one grid: an edit's image is square) and its programs in
	// order, one function each.
	Vision     *mil.Vision `json:"vision,omitempty"`
	VisionPart []string    `json:"vision_parts,omitempty"`
}

// EditCapRows is an edit's caption: the learned queries' 256 and the text's rows with the image's
// 576 of the vision tower (a square image), up to 768.
const EditCapRows = 1024

// DitEditFunction names the DiT's function of an edit at w x h.
func DitEditFunction(w, h int) string { return DitFunction(w, h, EditCapRows) + "_r1" }

// DitGroup is a program of the DiT's layers First..First+Count-1.
type DitGroup struct {
	Name  string `json:"name"`
	First int    `json:"first"`
	Count int    `json:"count"`
}

// SizeFunction, CapFunction, TextFunction and DitFunction name a program's functions.
func SizeFunction(w, h int) string     { return fmt.Sprintf("s%dx%d", w, h) }
func CapFunction(rows int) string      { return fmt.Sprintf("c%d", rows) }
func TextFunction(rows int) string     { return fmt.Sprintf("t%d", rows) }
func DitFunction(w, h, cap int) string { return SizeFunction(w, h) + "_" + CapFunction(cap) }

// ReadImageManifest reads dir/image.json.
func ReadImageManifest(dir string) (*ImageManifest, error) {
	b, err := os.ReadFile(filepath.Join(dir, "image.json"))
	if err != nil {
		return nil, err
	}
	var m ImageManifest
	if err := json.Unmarshal(b, &m); err != nil {
		return nil, fmt.Errorf("ming: %s/image.json: %w", dir, err)
	}
	if m.Kind != ImageKind || m.Version != ImageVersion {
		return nil, fmt.Errorf("ming: %s/image.json is %q layout %d, this bonsaiai reads %q %d: convert it again", dir, m.Kind, m.Version, ImageKind, ImageVersion)
	}
	return &m, nil
}

// CapFor is the shortest caption bucket that holds a text of n rows.
func (m *ImageManifest) CapFor(n int) (int, error) {
	for _, c := range m.CapRows {
		if mil.CapQueries+n <= c {
			return c, nil
		}
	}
	return 0, fmt.Errorf("ming: a text of %d rows, longer than the export's captions hold (%d)", n, m.CapRows[len(m.CapRows)-1]-mil.CapQueries)
}

// ConvertImage writes the image side's programs for Ming-Image's folder root (transformer/,
// vae/, mlp/, connector/, mllm/'s vision tower) into out, the host's weights and the configs
// beside them (hostWeights), and image.json last.
func ConvertImage(root, out string, o ImageOptions, log io.Writer) error {
	if log == nil {
		log = io.Discard
	}
	sizes := slices.Clone(o.Sizes)
	if len(sizes) == 0 {
		sizes = [][2]int{{512, 512}}
	}
	caps := slices.Clone(o.CapRows)
	if len(caps) == 0 {
		caps = []int{DefaultCapRows}
	}
	slices.Sort(caps)
	ditFormat, vaeFormat := o.DitFormat, o.VaeFormat
	if ditFormat == "" {
		ditFormat = "lut8"
	}
	if vaeFormat == "" {
		vaeFormat = "fp16"
	}
	group, qchunk := o.Group, o.QChunk
	if group <= 0 {
		group = 3
	}
	if qchunk <= 0 {
		qchunk = 512
	}
	c0, err := mil.ReadDit(root, sizes[0][0], sizes[0][1], caps[0])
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
	m := ImageManifest{Kind: ImageKind, Version: ImageVersion, DitFormat: ditFormat, Sizes: sizes, CapRows: caps, Edits: o.Edits}
	allCaps := caps
	if len(o.Edits) > 0 {
		m.EditCapRows = EditCapRows
		if !slices.Contains(caps, EditCapRows) {
			allCaps = append(slices.Clone(caps), EditCapRows)
		}
	}
	codes := ""
	if o.Stats != "" {
		if ditFormat != "lut8" {
			return fmt.Errorf("ming: tables fitted to the activations are lut8's; the DiT is %s", ditFormat)
		}
		codes = filepath.Join(out, CodesDir)
		if err := FitCodes(w, c0, o.Stats, codes, log); err != nil {
			return err
		}
		m.FittedTables = true
	}
	jobs := console.NewJobs(log)
	add := func(name string, fns []llm.AIFunction) {
		if o.Only != "" && !strings.Contains(name, o.Only) {
			return
		}
		jobs.Add(name, func() (string, error) {
			if _, err := llm.WriteAIFunctions(filepath.Join(out, name), w, fns); err != nil {
				return "", fmt.Errorf("ming: %s: %w", name, err)
			}
			return fmt.Sprintf("%s, %d functions", fns[0].Options.Format, len(fns)), nil
		})
	}
	fn := func(name string, p *mil.Part, format string) llm.AIFunction {
		return llm.AIFunction{Name: name, Model: p, Options: llm.Options{Backend: llm.BackendCoreAI, Format: format}}
	}
	ditFn := func(name string, p *mil.Part) llm.AIFunction {
		f := fn(name, p, ditFormat)
		f.Options.Codes = codes
		return f
	}
	// proj_directvlm, a function a text bucket
	m.Directvlm = "directvlm.aimodel"
	var fns []llm.AIFunction
	for _, c := range allCaps {
		fns = append(fns, fn(TextFunction(c-mil.CapQueries), mil.Directvlm(c-mil.CapQueries, c0.Hidden), ditFormat))
	}
	add(m.Directvlm, fns)
	m.Cap = "dit_cap.aimodel"
	fns = nil
	for _, c := range allCaps {
		cc := c0
		cc.CapRows = c
		fns = append(fns, ditFn(CapFunction(c), mil.DitCap(cc)))
	}
	add(m.Cap, fns)
	for _, gr := range mil.DitGroups(c0, group) {
		name := fmt.Sprintf("dit_%02d.aimodel", gr[0])
		m.Dit = append(m.Dit, DitGroup{Name: name, First: gr[0], Count: gr[1]})
		var fns []llm.AIFunction
		for _, sz := range sizes {
			for _, c := range caps {
				dc, err := mil.ReadDit(root, sz[0], sz[1], c)
				if err != nil {
					return err
				}
				fns = append(fns, ditFn(DitFunction(sz[0], sz[1], c), mil.DitGroup(dc, gr[0], gr[1])))
			}
		}
		for _, sz := range o.Edits {
			dc, err := mil.ReadDit(root, sz[0], sz[1], EditCapRows)
			if err != nil {
				return err
			}
			dc.Refs = 1
			fns = append(fns, ditFn(DitEditFunction(sz[0], sz[1]), mil.DitGroup(dc, gr[0], gr[1])))
		}
		add(name, fns)
	}
	if len(o.Edits) > 0 {
		for i := range mil.VaeEncStages(o.Edits[0][0], o.Edits[0][1]) {
			name := fmt.Sprintf("vae_enc_s%d.aimodel", i)
			m.VaeEnc = append(m.VaeEnc, name)
			var fns []llm.AIFunction
			for _, sz := range o.Edits {
				fns = append(fns, fn(SizeFunction(sz[0], sz[1]), mil.VaeEnc(sz[0], sz[1], i, qchunk), vaeFormat))
			}
			add(name, fns)
		}
		gh, gw := VisionGrid(1024, 1024) // a square image
		v, err := mil.ReadVision(root, gh, gw)
		if err != nil {
			return err
		}
		m.Vision = &v
		for _, gr := range mil.VisionGroups(v, 8) {
			name := fmt.Sprintf("vit_%02d.aimodel", gr[0])
			m.VisionPart = append(m.VisionPart, name)
			add(name, []llm.AIFunction{fn("main", mil.VisionPart(v, gr[0], gr[1]), ditFormat)})
		}
	}
	con, err := mil.ReadConnector(root, 2048, c0.CapFeat)
	if err != nil {
		return err
	}
	for _, gr := range mil.ConnectorGroups(con, 7) {
		name := fmt.Sprintf("con_%02d.aimodel", gr[0])
		m.Connector = append(m.Connector, name)
		add(name, []llm.AIFunction{fn("main", mil.ConnectorPart(con, gr[0], gr[1]), ditFormat)})
	}
	for i := range mil.VaeStages(sizes[0][0], sizes[0][1]) {
		name := fmt.Sprintf("vae_s%d.aimodel", i)
		m.Vae = append(m.Vae, name)
		var fns []llm.AIFunction
		for _, sz := range sizes {
			fns = append(fns, fn(SizeFunction(sz[0], sz[1]), mil.Vae(sz[0], sz[1], i, qchunk), vaeFormat))
		}
		add(name, fns)
	}
	if err := jobs.Run(3 << 30); err != nil {
		return err
	}
	if codes != "" { // the programs hold the tables now
		if err := os.RemoveAll(codes); err != nil {
			return err
		}
	}
	// beside the programs, what a run reads on the host: the export opens as root does
	if err := hostWeights(root, out); err != nil {
		return err
	}
	b, err := json.MarshalIndent(m, "", "  ")
	if err != nil {
		return err
	}
	return writeFile(filepath.Join(out, "image.json"), append(b, '\n'))
}
