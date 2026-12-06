package sfx

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/recipe"
	"github.com/shibukawa/bonsaiai/internal/tokenizer"
)

// AMDTool is the IRON exporter of MOSS-SoundEffect (tools/amd, built into bonsaiai): the text
// encoder's, the DiT's and the DAC decoder's stages' graphs (iron_moss_dac.py) and the host's
// tables.
const AMDTool = "iron_moss_sfx.py"

// AMDExportVersion is the version of PrepareAMD's exports (a key of the shared layers:
// chat.PinnedRecipe), raised by hand when what PrepareAMD makes changes (2: the decoder's stages
// as graphs, not Core ML packages for the CPU).
const AMDExportVersion = 2

// AMDExportName is the name of the export for AMD's NPU: NAME.amd-npu2 in lower case.
func AMDExportName(name string) string { return strings.ToLower(name) + ".amd-npu2" }

// AMDTextFormat is the text encoder's format in the export for a text format of the Core AI
// conversion's names (a model's settings text-format): bf16 for fp16, q8 (iron_q4's 8.5 bits,
// TextFP16's layers in bf16) for lut8 and int8.
func AMDTextFormat(text string) string {
	if text == "lut8" || text == "int8" {
		return "q8"
	}
	return "bf16"
}

// AMDRecipe is what PrepareAMD's export of m is made from (a key of the shared layers), its text
// encoder in text's format (Formats' names: the definitions' settings) or, when text is "", in
// the recipe's (model-recipes.yaml models.NAME.amd.args --text); nil when the definitions pin
// none of m's files.
func AMDRecipe(m chat.Model, text string) map[string]string {
	r := chat.PinnedRecipe(m, AMDTool, AMDExportVersion)
	if r != nil {
		r["args"] = strings.Join(withText(chat.AMDOptions(m, amdVars(m), AMDTool), text), " ")
	}
	return r
}

// amdVars are the values of the recipe's placeholders for m's export.
func amdVars(m chat.Model) map[string][]string {
	return map[string][]string{recipe.In: {chat.RepoDir(m.Repo)}}
}

// withText is args with the value of --text the AMDTextFormat of text, when text is not "".
func withText(args []string, text string) []string {
	if text == "" {
		return args
	}
	out := slices.Clone(args)
	if i := slices.Index(out, "--text"); i >= 0 && i+1 < len(out) {
		out[i+1] = AMDTextFormat(text)
		return out
	}
	return append(out, "--text", AMDTextFormat(text))
}

// dacStage is the decoder's stage i in an export for AMD's NPU (a graph).
func dacStage(dir string, i int) string {
	return filepath.Join(dir, fmt.Sprintf("dac-%d", i))
}

// IsIronExport reports whether dir is a whole export for AMD's NPU (PrepareAMD's).
func IsIronExport(dir string) bool {
	raw, err := os.ReadFile(filepath.Join(dir, "model.json"))
	if err != nil {
		return false
	}
	var m ironModel
	if json.Unmarshal(raw, &m) != nil || m.Kind != "moss-sfx" || m.Group <= 0 || DitLayers%m.Group != 0 || m.check() != nil {
		return false
	}
	need := []string{"text/manifest.json", "dit-context/manifest.json", "host/text.safetensors", "host/timing.safetensors",
		"tokenizer/tokenizer.json", "text_encoder/config.json"}
	for _, frames := range m.lengths() {
		for first := 0; first < DitLayers; first += m.Group {
			rel, _ := filepath.Rel(dir, groupDirOf(dir, first, m.Pair, frames))
			need = append(need, filepath.Join(rel, "manifest.json"))
		}
	}
	if m.Pair {
		need = append(need, "dit-textkv/manifest.json")
	}
	for _, f := range need {
		if f == "tokenizer/tokenizer.json" && tokenizer.Exists(filepath.Join(dir, f)) {
			continue // or its binary file (the recipe's finish)
		}
		if _, err := os.Stat(filepath.Join(dir, f)); err != nil {
			return false
		}
	}
	for _, st := range DACStages() {
		if _, err := os.Stat(filepath.Join(dacStage(dir, st.Index), "manifest.json")); err != nil {
			return false
		}
	}
	return true
}

// ironModel is an export's model.json (tools/amd/iron_moss_sfx.py): its kind and the DiT's
// blocks a graph holds (group, the script's).
type ironModel struct {
	Kind  string `json:"kind"`
	Group int    `json:"group"`
	// Pair: the DiT's groups run both branches of the guidance at once (dit-pair-N, the
	// script's --cfg-pair) with the text's keys and values of dit-textkv
	Pair bool `json:"pair"`
	// Frames are the windows of the pair groups (the script's --frames: Frames, then longer
	// ones of Lengths, dit-pair-fF-N); none: Frames alone (an export made before them)
	Frames []int `json:"frames"`
}

// lengths are the windows of the export's groups (Frames alone for an export of none).
func (m ironModel) lengths() []int {
	if len(m.Frames) == 0 {
		return []int{Frames}
	}
	return m.Frames
}

// check reports windows the runtime does not run: Frames first, the others Lengths of pair groups.
func (m ironModel) check() error {
	if len(m.Frames) == 0 {
		return nil
	}
	if m.Frames[0] != Frames || (len(m.Frames) > 1 && !m.Pair) {
		return fmt.Errorf("sfx: the windows %v of an export (pair %v): %d first, longer ones of pair groups", m.Frames, m.Pair, Frames)
	}
	for _, n := range m.Frames {
		if !slices.Contains(Lengths, n) {
			return fmt.Errorf("sfx: an export's window of %d frames, not one of %v", n, Lengths)
		}
	}
	return nil
}

// groupDir is the directory of the DiT's group from first in an export (pair: its dit-pair-N).
func groupDir(dir string, first int, pair bool) string { return groupDirOf(dir, first, pair, Frames) }

// groupDirOf is groupDir over a window of frames: dit-pair-fF-N for a pair group over a longer
// one than Frames (tools/amd/iron_moss_sfx.py's pair_name).
func groupDirOf(dir string, first int, pair bool, frames int) string {
	switch {
	case pair && frames != Frames:
		return filepath.Join(dir, fmt.Sprintf("dit-pair-f%d-%d", frames, first))
	case pair:
		return filepath.Join(dir, fmt.Sprintf("dit-pair-%d", first))
	}
	return filepath.Join(dir, fmt.Sprintf("dit-blocks-%d", first))
}

// AMDPaths are the Paths of an export for AMD's NPU.
func AMDPaths(dir string) (Paths, error) {
	var m ironModel
	raw, err := os.ReadFile(filepath.Join(dir, "model.json"))
	if err == nil {
		err = json.Unmarshal(raw, &m)
	}
	if err != nil {
		return Paths{}, fmt.Errorf("sfx: %s: %w", dir, err)
	}
	if m.Group <= 0 || DitLayers%m.Group != 0 {
		return Paths{}, fmt.Errorf("sfx: %s/model.json: group %d does not divide the DiT's %d blocks", dir, m.Group, DitLayers)
	}
	if err := m.check(); err != nil {
		return Paths{}, fmt.Errorf("%s: %w", dir, err)
	}
	p := Paths{Dir: dir, Text: []string{filepath.Join(dir, "text")}, Context: filepath.Join(dir, "dit-context"), AMD: true, Group: m.Group,
		Host: map[string][]string{"": {filepath.Join(dir, "host", "text.safetensors")}, "dit.": {filepath.Join(dir, "host", "timing.safetensors")}}}
	for first := 0; first < DitLayers; first += m.Group {
		p.Blocks = append(p.Blocks, groupDir(dir, first, m.Pair))
	}
	if m.Pair {
		p.TextKV = filepath.Join(dir, "dit-textkv")
	}
	if len(m.Frames) > 1 {
		// the longer windows' groups, graphs of their own (Windows, as the Hexagon NPU's programs)
		p.Frames, p.Windows = slices.Clone(m.Frames), map[int][]string{}
		for _, n := range m.Frames[1:] {
			for first := 0; first < DitLayers; first += m.Group {
				p.Windows[n] = append(p.Windows[n], groupDirOf(dir, first, m.Pair, n))
			}
		}
	}
	for _, st := range DACStages() {
		p.Stages = append(p.Stages, dacStage(dir, st.Index))
	}
	cfg, err := TextConfig(dir)
	if err != nil {
		return p, err
	}
	p.TextCfg = cfg
	return p, nil
}

// PrepareAMD makes the export of MOSS-SoundEffect (m) for AMD's NPU ready, its text encoder in
// the recipe's format, or in AMDTextFormat(text) when text is not "" (the definitions' settings),
// and returns its Paths: the export (AMDExportName) here (cache.ExportRoots;
// one made by hand goes in the sources written back to), else from the shared layers, else it
// downloads the checkpoint and exports the graphs with IRON in IRON's environment (chat.IRONEnv)
// into the cache's entries/amd-xdna2, and puts it in the sources written back to.
func PrepareAMD(ctx context.Context, m chat.Model, text string, log io.Writer) (Paths, error) {
	if log == nil {
		log = io.Discard
	}
	name := AMDExportName(m.Name)
	if d := cache.FindExport(name, IsIronExport); d != "" {
		chat.ShareMadeByHand(m, d, log)
		return AMDPaths(d)
	}
	// the export models.yaml pins, by its name and pin: no recipe read (the recipe's below only
	// when no source has it, docs/design/self-contained-exports.md)
	if d, err := chat.AMDPinned(ctx, m, name, IsIronExport, log); err != nil {
		return Paths{}, err
	} else if d != "" {
		return AMDPaths(d)
	}
	out := filepath.Join(chat.AMDRoot(), name)
	imported := []chat.SharedRecipe{{Kind: chat.ImportKind, Recipe: chat.ImportedRecipe(m, cache.AMDTarget, name)}}
	err := chat.SharedExportOr(ctx, chat.ExportKind(AMDTool), AMDRecipe(m, text), imported, out, log, func() error {
		python, err := chat.IRONPython(ctx)
		if err != nil {
			return fmt.Errorf("%s has no export for AMD's NPU here (%s) or in the sources, and making one needs IRON (amd/IRON with mlir-aie and Peano, Python 3.12): %w. Install it as INSTALL_AMD.md says and set %s to its virtual environment or to a script that sets it up, or put an export made elsewhere in a source (bonsaiai-dev sources import)",
				m.Name, out, err, chat.IRONEnv)
		}
		fmt.Fprintf(log, "%s: no export for AMD's NPU here or in the sources; downloading the checkpoint and exporting it with IRON (about three minutes once IRON's kernels are built)\n", m.Name)
		want := make([]chat.File, len(Files))
		for i, f := range Files {
			want[i] = chat.File{Repo: m.Repo, Name: f}
		}
		if err := chat.FetchFiles(ctx, want, log); err != nil {
			return err
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		c, err := chat.AMDCommand(m, amdVars(m), AMDTool)
		if err != nil {
			return err
		}
		f, err := recipe.Get()
		if err != nil {
			return err
		}
		return chat.RunIRON(ctx, python, m.Name, c.Script, withText(c.Args, text), out, log, f.AMDFinish(m.Recipe))
	})
	if err != nil {
		return Paths{}, err
	}
	if !IsIronExport(out) {
		return Paths{}, fmt.Errorf("sfx: %s is no whole export of %s", out, AMDTool)
	}
	return AMDPaths(out)
}

// pairRows are the rows of a branch in a pair group's input and output over frames: the frames
// padded to the GEMMs' 512 (tools/amd/iron_moss_sfx.py's rows_of; 1536 for Frames).
func pairRows(frames int) int { return (frames + 511) / 512 * 512 }

// named is a program whose states the host writes (iron.GraphProgram).
type stateful interface {
	Named(name string) (b []byte, fromDevice, toDevice func() error, err error)
}

// SetTextKV writes every block's text keys and values of the contexts cond and uncond into the
// pair groups' states (tk{j}c, tv{j}c, tk{j}u, tv{j}u: their first TextRows rows), once a
// generation.
func (d *DiT) SetTextKV(ctx context.Context, cond, uncond []float32) error {
	for b, c := range map[string][]float32{"c": cond, "u": uncond} {
		kv, err := d.TextKV.Run(ctx, map[string][]float32{"ctx": c})
		if err != nil {
			return fmt.Errorf("sfx: the text's keys and values: %w", err)
		}
		if len(kv) != 2*DitLayers*TextRows*DitDim {
			return fmt.Errorf("sfx: the text's keys and values: %d values", len(kv))
		}
		first := 0
		for gi, p := range d.Groups {
			np, ok := p.(stateful)
			if !ok {
				return fmt.Errorf("sfx: DiT group %d keeps no states", gi)
			}
			for j := range d.Sizes[gi] {
				i := first + j
				for k, kind := range []string{"k", "v"} {
					buf, _, toDevice, err := np.Named(fmt.Sprintf("t%s%d%s", kind, j, b))
					if err != nil {
						return err
					}
					src := kv[(2*i+k)*TextRows*DitDim : (2*i+k+1)*TextRows*DitDim]
					if len(buf) < 2*len(src) {
						return fmt.Errorf("sfx: state t%s%d%s of %d bytes", kind, j, b, len(buf))
					}
					putBF16(buf, src)
					if err := toDevice(); err != nil {
						return err
					}
				}
			}
			first += d.Sizes[gi]
		}
	}
	return nil
}

// putBF16 writes xs as bf16 (to the nearest even) into b.
func putBF16(b []byte, xs []float32) {
	for i, x := range xs {
		bits := math.Float32bits(x)
		var h uint16
		if bits&0x7fffffff > 0x7f800000 {
			h = uint16(bits>>16) | 0x40
		} else {
			h = uint16((bits + 0x7fff + (bits>>16)&1) >> 16)
		}
		b[2*i], b[2*i+1] = byte(h), byte(h>>8)
	}
}

// velocityPair is the conditional and the unconditional velocities at x (frames rows) in one
// pass of the pair groups over frames (TextKV set).
func (d *DiT) velocityPair(ctx context.Context, x []float32, timestep float64) (vp, vn []float32, err error) {
	frames := len(x) / LatentDim
	rows := pairRows(frames)
	temb, tmod := d.Timing.Embed(timestep)
	h := make([]float32, 2*rows*LatentDim)
	copy(h, x)
	copy(h[rows*LatentDim:], x)
	first := 0
	for i, p := range d.Groups {
		n := d.Sizes[i]
		if h, err = p.Run(ctx, map[string][]float32{"x": h, "mod": d.Timing.Mod(first, n, temb, tmod)}); err != nil {
			return nil, nil, fmt.Errorf("sfx: DiT blocks %d: %w", first, err)
		}
		first += n
	}
	if len(h) != 2*rows*LatentDim {
		return nil, nil, fmt.Errorf("sfx: the pair DiT gave %d values, not 2 x %d x %d", len(h), rows, LatentDim)
	}
	return h[:frames*LatentDim], h[rows*LatentDim : rows*LatentDim+frames*LatentDim], nil
}
