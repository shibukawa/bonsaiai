package ming

import (
	"cmp"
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

// TextKind is the kind of text.json, the manifest of the text encoder's programs (ConvertText).
const TextKind = "ming-text"

// TextVersion is the layout of ConvertText's export: raised when its programs change (2: the
// rotary embedding an input, the image router's logits an output; 3: DefaultRows' longest 1088).
const TextVersion = 3

// DefaultRows are the prompt lengths a part has a function for: a prompt runs at the shortest
// that holds it (Ming's prompts of text are 38 rows and longer, its system prompt included). Ling
// reads the prompt, the image's start token, the learned queries and the end token: at most 256
// text rows of a picture's caption (DefaultCapRows) + 258, an edit's 768 (EditCapRows) + 258 =
// 1026. Not 2048: on an M2 the Neural Engine's compiler fails a MoE layer's function of 2048 rows
// (ANECCompile() FAILED), and with it the program's other functions.
var DefaultRows = []int{128, 512, 1088}

// TextOptions select what ConvertText writes.
type TextOptions struct {
	// Rows are the prompt lengths of the functions (DefaultRows when empty).
	Rows []int
	// Format is the projections' format (lut8 when empty); the router is fp16 whatever it says.
	Format string
	// Backend is llm.BackendCoreAI (when empty): a program a part with a function each of Rows;
	// or llm.BackendCoreML, a package a part and prompt length, which the CPU interpreter runs
	// in float32 (the reference where no PyTorch runs; OpenText with no device).
	Backend string
	// Experts, when set, is Ming's mllm/ to read the routed experts from (bf16), each MoE
	// layer's into a program of the Neural Engine in lut4 (mil.ExpertsPart, a function each of
	// ExpertRows): the text encoder then runs them there in place of the CPU's MXFP4.
	Experts Source
	// ExpertsFormat, ExpertsGroup and ExpertsQuant are the experts' programs' weight format, its
	// group and the tables' fitting (lut4, 16, kmeans-minmax when empty; the recipe's: FromRecipe).
	ExpertsFormat string
	ExpertsGroup  int
	ExpertsQuant  string
}

// ExpertRows are the slot sizes of the experts' programs: an expert's rows a call.
var ExpertRows = []int{16, 64}

// TextPart is a program of the text encoder: the layer whose experts it ends at, and its file.
type TextPart struct {
	Layer int    `json:"layer"`
	Name  string `json:"name"`
	// Experts is the program of the layer's routed experts on the Neural Engine (lut4, a
	// function each of ExpertRows, named RowsFunction), "" for none: the CPU runs them.
	Experts string `json:"experts,omitempty"`
}

// TextManifest is text.json: the programs of Ling's layers, each a function a prompt length
// (Rows, named RowsFunction), relative to the export's directory.
type TextManifest struct {
	Kind    string     `json:"kind"`
	Version int        `json:"version"`
	Backend string     `json:"backend"`
	Format  string     `json:"format"`
	Rows    []int      `json:"rows"`
	Scale   float32    `json:"scale"` // mil.TextScale
	Hidden  []int      `json:"hidden"`
	Parts   []TextPart `json:"parts"`
	// ExpertRows are the slot sizes of the parts' experts' programs (TextPart.Experts).
	ExpertRows []int `json:"expert_rows,omitempty"`
}

// RowsFunction is the name of a part's function of rows rows.
func RowsFunction(rows int) string { return fmt.Sprintf("r%d", rows) }

// Program is the file (with its function) of part p over rows rows.
func (m *TextManifest) Program(p TextPart, rows int) string {
	if m.Backend != llm.BackendCoreAI {
		return fmt.Sprintf("%s_%s.mlpackage", strings.TrimSuffix(p.Name, filepath.Ext(p.Name)), RowsFunction(rows))
	}
	return p.Name + "#" + RowsFunction(rows)
}

// ReadTextManifest reads dir/text.json.
func ReadTextManifest(dir string) (*TextManifest, error) {
	b, err := os.ReadFile(filepath.Join(dir, "text.json"))
	if err != nil {
		return nil, err
	}
	var m TextManifest
	if err := json.Unmarshal(b, &m); err != nil {
		return nil, fmt.Errorf("ming: %s/text.json: %w", dir, err)
	}
	if m.Kind != TextKind {
		return nil, fmt.Errorf("ming: %s/text.json is a %q, not %q", dir, m.Kind, TextKind)
	}
	if m.Version != TextVersion {
		return nil, fmt.Errorf("ming: %s is of layout %d, this bonsaiai reads %d: convert it again", dir, m.Version, TextVersion)
	}
	return &m, nil
}

// For is the shortest of the manifest's prompt lengths that holds n rows.
func (m *TextManifest) For(n int) (int, error) {
	for _, r := range m.Rows {
		if n <= r {
			return r, nil
		}
	}
	return 0, fmt.Errorf("ming: a prompt of %d tokens, longer than the text encoder's %d", n, m.Rows[len(m.Rows)-1])
}

// ConvertText writes the text encoder's programs for the checkpoint derived (DeriveMXFP4) into
// out, and text.json last: a Core AI program a MoE layer (mil.TextPart, the first holding the
// dense layers before it) with a function each of o.Rows, the weights once. The experts are not in
// them: the host runs them from derived.
func ConvertText(derived, out string, o TextOptions, log io.Writer) error {
	if log == nil {
		log = io.Discard
	}
	rows := slices.Clone(o.Rows)
	if len(rows) == 0 {
		rows = slices.Clone(DefaultRows)
	}
	slices.Sort(rows)
	format := cmp.Or(o.Format, "lut8")
	expertsFormat, expertsGroup, expertsQuant := cmp.Or(o.ExpertsFormat, "lut4"), cmp.Or(o.ExpertsGroup, 16), cmp.Or(o.ExpertsQuant, "kmeans-minmax")
	raw, err := os.ReadFile(filepath.Join(derived, "config.json"))
	if err != nil {
		return err
	}
	l, err := mil.ParseLing(raw)
	if err != nil {
		return err
	}
	w, err := llm.OpenWeights(filepath.Join(derived, "model.safetensors.index.json"), &llm.Arch{Name: "ming"})
	if err != nil {
		return err
	}
	defer w.Close()
	if err := os.MkdirAll(out, 0o755); err != nil {
		return err
	}
	backend := o.Backend
	if backend == "" {
		backend = llm.BackendCoreAI
	}
	m := TextManifest{Kind: TextKind, Version: TextVersion, Backend: backend, Format: format, Rows: rows, Scale: mil.TextScale, Hidden: mil.Hidden}
	jobs := console.NewJobs(log)
	for layer := l.Dense; layer < l.Layers; layer++ {
		name := mil.PartName(layer) + ".aimodel"
		tp := TextPart{Layer: layer, Name: name}
		m.Parts = append(m.Parts, tp)
		if backend != llm.BackendCoreAI {
			// a program a bucket (Core ML packages, which hold one function; those of another NPU,
			// whose graphs cannot share a weight)
			opts := llm.Options{Format: format}
			if backend != llm.BackendCoreML {
				opts.Backend = backend
			}
			for _, r := range rows {
				file, p := m.Program(tp, r), mil.TextPart(l, layer, r)
				jobs.Add(file, func() (string, error) {
					if _, err := llm.WritePart(filepath.Join(out, file), p, w, opts, nil); err != nil {
						return "", fmt.Errorf("ming: %s: %w", file, err)
					}
					return format, nil
				})
			}
			continue
		}
		if o.Experts != nil {
			tp.Experts = fmt.Sprintf("experts_%02d.aimodel", layer)
			m.Parts[len(m.Parts)-1] = tp
			m.ExpertRows = ExpertRows
			layer, ename := layer, tp.Experts
			jobs.Add(ename, func() (string, error) {
				gu, dn, err := LayerExperts(o.Experts, layer)
				if err != nil {
					return "", err
				}
				var fns []llm.AIFunction
				for _, r := range ExpertRows {
					fns = append(fns, llm.AIFunction{Name: RowsFunction(r), Model: mil.ExpertsPart(l, layer, r, gu, dn),
						Options: llm.Options{Backend: llm.BackendCoreAI, Format: expertsFormat, Group: expertsGroup, Quant: expertsQuant}})
				}
				if _, err := llm.WriteAIFunctions(filepath.Join(out, ename), w, fns); err != nil {
					return "", fmt.Errorf("ming: %s: %w", ename, err)
				}
				return fmt.Sprintf("%s, %d functions", expertsFormat, len(fns)), nil
			})
		}
		var fns []llm.AIFunction
		for _, r := range rows {
			fns = append(fns, llm.AIFunction{Name: RowsFunction(r), Model: mil.TextPart(l, layer, r), Options: llm.Options{Backend: llm.BackendCoreAI, Format: format}})
		}
		jobs.Add(name, func() (string, error) {
			if _, err := llm.WriteAIFunctions(filepath.Join(out, name), w, fns); err != nil {
				return "", fmt.Errorf("ming: %s: %w", name, err)
			}
			return fmt.Sprintf("%s, %d functions", format, len(fns)), nil
		})
	}
	if err := jobs.Run(4 << 30); err != nil {
		return err
	}
	b, err := json.MarshalIndent(m, "", "  ")
	if err != nil {
		return err
	}
	return writeFile(filepath.Join(out, "text.json"), append(b, '\n'))
}
