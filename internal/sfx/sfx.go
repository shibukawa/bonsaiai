// Package sfx generates sound effects with MOSS-SoundEffect v2.0 (OpenMOSS-Team/MOSS-SoundEffect-v2.0,
// Apache-2.0) on the NPU: Qwen3-1.7B reads the prompt, a Wan 2.1 DiT of 1.3B parameters denoises
// 30 seconds of 128-channel latents (50 a second) in flow-matching Euler steps with
// classifier-free guidance, and the DAC VAE's decoder turns them into 48 kHz mono, of which the
// duration asked for is kept. The host tokenizes, looks up the embedding rows, applies the text
// encoder's final norm, computes the time embedding and the modulation of each step, and steps
// the latents.
//
// The structures follow OpenMOSS/MOSS-TTS moss_soundeffect_v2 (diffsynth's WanAudioModel, DAC
// and Qwen3TextEncoder, and its pipeline); tools/ref/ref_moss_sfx.py is the reference.
package sfx

import (
	"cmp"
	"context"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/console"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/iron"
	"github.com/shibukawa/bonsaiai/internal/llm/qwen3"
	"github.com/shibukawa/bonsaiai/internal/llm/runner"
	"github.com/shibukawa/bonsaiai/internal/tokenizer"
)

// The files of the repository the programs are converted from and run with. The checkpoints
// (bigFiles) are downloaded only to convert a program or to write the tables (TablesFile).
var Files = []string{
	"model_index.json",
	"scheduler/scheduler_config.json",
	"tokenizer/tokenizer.json",
	"tokenizer/tokenizer_config.json",
	"text_encoder/config.json",
	"text_encoder/model.safetensors.index.json",
	"text_encoder/model-00001-of-00002.safetensors",
	"text_encoder/model-00002-of-00002.safetensors",
	"transformer/config.json",
	"transformer/diffusion_pytorch_model.safetensors",
	"vae/config.json",
	"vae/vae_128d_48k.pth",
}

// tokenizerFile is Files' tokenizer.
const tokenizerFile = "tokenizer/tokenizer.json"

// bigFiles are Files' checkpoints: the text encoder's, the DiT's and the VAE's.
var bigFiles = map[string]bool{Files[6]: true, Files[7]: true, Files[9]: true, Files[11]: true}

// TablesFile holds what the host computes with, so that the converted programs run without the
// checkpoints (11 GB): the text encoder's token embedding and final norm, and the DiT's
// HostTensors (named "dit." and theirs). It is in the model's directory beside the exports.
const TablesFile = "sfx-tables.safetensors"

// HostTables are TablesFile's tensors by their names in it.
func HostTables() []string {
	names := []string{"model.embed_tokens.weight", "model.norm.weight"}
	for _, n := range HostTensors {
		names = append(names, "dit."+n)
	}
	return names
}

// Revision counts the changes to the programs that call for converting them again (in their
// names); DACRevision the decoder's stages' (2: sin, convolutions along the height, dilations as
// rows, for Core AI's Neural Engine, docs/design/audio-models.md; 3: snake's sine by its series, and stage 3
// over 4500 frames, for M1's, docs/design/audio-models.md); DitRevision the Core AI export of the
// DiT's (2: a function each of Lengths in the blocks' programs).
const (
	Revision    = 1
	DACRevision = 3
	DitRevision = 2
)

// The defaults of the model card: 100 steps, guidance 4, shift 5.
const (
	DefaultSteps = 100
	DefaultCFG   = 4.0
	DefaultShift = 5.0
	// MaxSeconds is the longest sound of any program: the longest of Lengths. Programs over
	// Frames alone (max_inference_seconds) make up to 30 seconds (Generator.MaxSeconds).
	MaxSeconds = 60
	// DefaultDitGroup is the DiT's blocks a program holds for a model of no recipe
	// (model-recipes.yaml apple.convert or intel.convert dit_group); an export for AMD's NPU
	// says its own (model.json group: AMDPaths).
	DefaultDitGroup = 5
)

// ExportFormats are the text encoder's and the DiT's weight formats of s's programs: the
// definitions' settings (TextFormat, DitFormat), else the recipe's (apple.convert or
// intel.convert text_format, dit_format), else Formats' by the machine's memory for a model of
// no recipe; Intel's as llm.IntelFormat takes them. Prepare converts with them, and a plan of
// the parts names its exports by them.
func ExportFormats(s Setup) (text, dit string) {
	text, dit = Formats(cmp.Or(s.Machine, chat.MachineMemory()))
	text = cmp.Or(s.TextFormat, chat.RecipeValue(s.Model, s.Repo, s.Backend, "text_format"), text)
	dit = cmp.Or(s.DitFormat, chat.RecipeValue(s.Model, s.Repo, s.Backend, "dit_format"), dit)
	// a graph NPU (Intel's, the Hexagon NPU) runs no lookup tables (llm.GraphFormat)
	text, dit = llm.GraphFormat(s.Backend, text), llm.GraphFormat(s.Backend, dit)
	return text, dit
}

// ditGroup is the DiT's blocks a program of s's holds: the recipe's dit_group, else
// DefaultDitGroup.
func ditGroup(s Setup) (int, error) {
	n := chat.RecipeInt(s.Model, s.Repo, s.Backend, "dit_group", 0)
	if n <= 0 {
		return DefaultDitGroup, nil
	}
	if DitLayers%n != 0 {
		return 0, fmt.Errorf("sfx: the recipe's dit_group %d does not divide the DiT's %d blocks", n, DitLayers)
	}
	return n, nil
}

// Formats are the text encoder's and the DiT's weight formats for a machine of memory GB: the
// DiT in lut8 (2.7 % off the reference's velocity against fp16's 2.1 %, 1.3 s a call against
// 1.7 s, half the memory); the text encoder in fp16 (0.7 % off, 2.8 GB) from 16 GB, lut8 with
// TextFP16 (4.9 %, 1.7 GB) under.
func Formats(memory int) (text, dit string) {
	if memory >= 16 {
		return "fp16", "lut8"
	}
	return "lut8", "lut8"
}

// Setup says what Prepare downloads and converts.
type Setup struct {
	Dir, Repo string
	// Machine is the memory, in GB, of the machine the model is picked for (its column of the
	// definitions: moss-soundeffect:8g), which Formats chooses by.
	Machine    int
	TextFormat string // fp16 or lut8 (Formats by default)
	DitFormat  string // lut8 or fp16
	// Backend is the program format (llm.Options.Backend): Core ML packages (the default, what
	// the CPU interpreter runs), Core AI's programs (coreai, in three exports NAME.coreai,
	// llm.CoreAIExport) or OpenVINO IR for Intel's NPU, kept in Dir/intel, whose lut8 is int8
	// (llm.IntelFormat).
	Backend string
	// Model is the model of the definitions whose recipe (model-recipes.yaml rewrite) says how
	// the Core AI programs write the operations some Neural Engines do not run (DACOps), for the
	// chip Arch ("": this Mac's); their exports are named by it (recipe.Suffix).
	Model, Arch string
	Log         io.Writer
}

// DACOps are the operations the decoder's stages have that a recipe may rewrite (snake's sin).
var DACOps = []string{"sin"}

// Paths are the files and programs of a prepared model.
type Paths struct {
	Dir     string   // the repository's files (chat.RepoDir)
	Text    []string // the text encoder's parts
	Context string
	Blocks  []string // the DiT's groups, Group blocks each
	Group   int      // the DiT's blocks a program holds
	// Frames are the lengths the groups' programs run over, a function each (Lengths: a Core AI
	// export of DitRevision 2, PATH#LengthFunction) or programs of their own (Windows); nil for
	// programs over Frames alone
	Frames []int
	// Windows are the DiT's groups over each of Frames but Frames itself, as programs of their
	// own (windowPrograms; AMD's graphs dit-pair-fF-N, AMDPaths); Blocks are those over Frames
	Windows map[int][]string
	Stages  []string // the decoder's stages
	TextCfg *qwen3.Config
	Tables  string // TablesFile
	// Tokenizer is the tokenizer to load ("": Dir's tokenizer/tokenizer.json, or its binary
	// file): Prepare's of chat.PrepareTokenizer.
	Tokenizer string
	// Host are the files the host reads the text encoder's embedding table and final norm
	// from (prefix "") and the DiT's HostTensors (prefix "dit."); nil: the checkpoint's. An
	// export for AMD's NPU has its own (PrepareAMD).
	Host map[string][]string
	// AMD says the programs are graphs for AMD's NPU (iron.GraphProgram), the decoder's stages
	// too (tools/amd/iron_moss_dac.py: amdDAC), or Core ML packages the CPU interpreter runs.
	AMD bool
	// TextKV is the graph of the text's keys and values of every block (dit-textkv) when the
	// groups run both branches of the guidance at once (dit-pair-N: DiT.TextKV); "" otherwise.
	TextKV string
}

func (p Paths) at(f string) string { return filepath.Join(p.Dir, filepath.FromSlash(f)) }

// Prepare downloads the files unless they are there and converts the programs unless they are.
func Prepare(ctx context.Context, s Setup) (Paths, error) {
	log := cmp.Or[io.Writer](s.Log, io.Discard)
	coreai := s.Backend == llm.BackendCoreAI
	// what a build takes of the recipe: read for the programs of Core ML and Intel, and on Core
	// AI only when a part is converted (its exports, pinned, say what they were made with)
	var text, dit string
	var rewrites map[string]string
	group := 0
	fromRecipe := func() error {
		var err error
		if text, dit, rewrites, err = buildValues(s); err != nil {
			return err
		}
		if !coreai {
			rewrites = nil
		}
		group, err = ditGroup(s)
		return err
	}
	if !coreai {
		if err := fromRecipe(); err != nil {
			return Paths{}, err
		}
	}
	p := Paths{Dir: chat.RepoDir(s.Repo), Group: group}
	fetch := func(names ...string) error {
		var want []chat.File
		for _, f := range names {
			want = append(want, chat.File{Repo: s.Repo, Name: f})
		}
		return chat.FetchFiles(ctx, want, log)
	}
	var small []string
	for _, f := range Files {
		if !bigFiles[f] && f != tokenizerFile {
			small = append(small, f)
		}
	}
	if err := fetch(small...); err != nil {
		return p, err
	}
	// the tokenizer as its binary file (chat.PrepareTokenizer), not the repository's text
	var err error
	if p.Tokenizer, err = chat.PrepareTokenizer(ctx, s.Repo, tokenizerFile, log); err != nil {
		return p, err
	}
	if err := os.MkdirAll(s.Dir, 0o755); err != nil {
		return p, err
	}
	cfg, err := TextConfig(p.Dir)
	if err != nil {
		return p, err
	}
	p.TextCfg = cfg
	// Core AI: the exports by part, those models.yaml pins (here or in a source), else as a
	// build names them (Exports), and what they were made with (built)
	var exports map[string]string
	if coreai {
		var err error
		exports, err = Exports(ctx, s, func(name string) bool {
			export, done := llm.CoreAIExport(s.Dir, name)
			return llm.FetchExport(ctx, export, done)
		})
		if err != nil {
			return p, err
		}
		if text, p.Group, p.Frames, err = built(s.Dir, exports, func() (int, error) { return ditGroup(s) }); err != nil {
			return p, err
		}
	}
	slots := Slots(s)
	// a graph NPU's programs in a folder of their own (Dir/intel, Dir/qnn)
	ext := llm.ProgramExt(s.Backend)
	dir, err := llm.ProgramDir(s.Dir, s.Backend)
	if err != nil {
		return p, err
	}
	// Core AI: three exports (llm.CoreAIExport), what is converted again apart: the text
	// encoder's parts (bonsaiai-text-rREV-FORMAT.coreai), the DiT's (bonsaiai-dit-…) and the
	// decoder's stages (bonsaiai-dac-rDACREV-fp16.coreai), each program KIND.aimodel in its export.
	// Core ML and Intel: a program each, bonsaiai-KIND-rREV-FORMAT.EXT with its .done
	partOf := func(kind string) string {
		switch {
		case strings.HasPrefix(kind, "dac-"):
			return PartDAC
		case strings.HasPrefix(kind, "dit-"):
			return PartDit
		}
		return PartText
	}
	exportPart := map[string]string{} // a Core AI export's part
	exportOf := func(kind string) (string, string) {
		export, done := llm.CoreAIExport(s.Dir, exports[partOf(kind)])
		exportPart[export] = partOf(kind)
		return export, done
	}
	name := func(kind, format string) string {
		if coreai {
			export, _ := exportOf(kind)
			return filepath.Join(export, kind+ext)
		}
		rev := Revision
		if strings.HasPrefix(kind, "dac-") {
			rev = DACRevision
		}
		return filepath.Join(dir, fmt.Sprintf("bonsaiai-%s-r%d-%s%s", kind, rev, format, ext))
	}
	for i := range TextSplit(text) {
		p.Text = append(p.Text, name(fmt.Sprintf("text-%d", i), text))
	}
	p.Context = name("dit-context", "fp16")
	for first := 0; first < DitLayers; first += p.Group {
		p.Blocks = append(p.Blocks, name(fmt.Sprintf("dit-blocks-%d", first), dit))
	}
	// the longer windows' groups as programs of their own (bonsaiai-dit-blocks-FIRST-fFRAMES-…)
	windows := !coreai && windowPrograms[s.Backend]
	if windows {
		p.Frames, p.Windows = Lengths, map[int][]string{}
		for _, n := range Lengths[1:] {
			for first := 0; first < DitLayers; first += p.Group {
				p.Windows[n] = append(p.Windows[n], name(windowKind(first, n), dit))
			}
		}
	}
	for _, st := range DACStagesFor(s.Backend) {
		p.Stages = append(p.Stages, name(fmt.Sprintf("dac-%d", st.Index), "fp16"))
	}

	type job struct {
		path, format string
		part         llm.Model
		w            func() (*Weights, error)
		opts         llm.Options
		kind         string
		// lengths: a Core AI program of the DiT's blocks with a function each (Lengths), the
		// part of each made by blocks
		lengths []int
		blocks  func(frames int) llm.Model
	}
	var tw, dw, vw *Weights
	defer func() {
		for _, w := range []*Weights{tw, dw, vw} {
			if w != nil {
				w.Close()
			}
		}
	}()
	// a checkpoint is downloaded and opened when a program is converted from it
	lazy := func(to **Weights, files []string, pth []string, st map[string][]string) func() (*Weights, error) {
		return func() (*Weights, error) {
			if *to == nil {
				if err := fetch(files...); err != nil {
					return nil, err
				}
				w, err := OpenWeights(pth, st)
				if err != nil {
					return nil, err
				}
				*to = w
			}
			return *to, nil
		}
	}
	textW := lazy(&tw, Files[6:8], nil, map[string][]string{"": {p.at(Files[6]), p.at(Files[7])}})
	ditW := lazy(&dw, Files[9:10], nil, map[string][]string{"dit.": {p.at(Files[9])}})
	vaeW := lazy(&vw, Files[11:12], []string{p.at(Files[11])}, nil)
	// the tables, from the shared layers or written from the two checkpoints
	tables := func() error {
		var err error
		p.Tables, err = chat.WrittenTables(ctx, filepath.Join(s.Dir, TablesFile), "moss-soundeffect", HostTables(), func(out string) error {
			if err := fetch(Files[6], Files[7], Files[9]); err != nil {
				return err
			}
			w, err := OpenWeights(nil, map[string][]string{"": {p.at(Files[6]), p.at(Files[7])}, "dit.": {p.at(Files[9])}})
			if err != nil {
				return err
			}
			defer w.Close()
			return w.WriteTables(HostTables(), out)
		}, log)
		return err
	}
	var jobs []job
	start := 0
	for i, n := range TextSplit(text) {
		o := TextOptions(text)
		o.Seq, o.Start, o.Layers, o.NoHead = PromptRows, start, n, true
		jobs = append(jobs, job{path: p.Text[i], format: text, part: cfg, w: textW, opts: o, kind: fmt.Sprintf("text-%d", i)})
		start += n
	}
	jobs = append(jobs, job{path: p.Context, format: "fp16", part: Context(), w: ditW, kind: "dit-context"})
	for i, first := 0, 0; first < DitLayers; i, first = i+1, first+p.Group {
		j := job{path: p.Blocks[i], format: dit, part: Blocks(first, p.Group, Frames), w: ditW, kind: fmt.Sprintf("dit-blocks-%d", first)}
		if coreai {
			first, group := first, p.Group
			j.lengths, j.blocks = Lengths, func(frames int) llm.Model { return Blocks(first, group, frames) }
		}
		jobs = append(jobs, j)
	}
	if windows {
		for _, n := range Lengths[1:] {
			for i, first := 0, 0; first < DitLayers; i, first = i+1, first+p.Group {
				jobs = append(jobs, job{path: p.Windows[n][i], format: dit, part: Blocks(first, p.Group, n), w: ditW, kind: windowKind(first, n)})
			}
		}
	}
	for i, st := range DACStagesFor(s.Backend) {
		jobs = append(jobs, job{path: p.Stages[i], format: "fp16", part: st.Part(), w: vaeW, opts: llm.Options{Rewrites: rewrites}, kind: fmt.Sprintf("dac-%d", st.Index)})
	}
	// what is missing: Core AI's exports not whole, the other programs without their .done
	pending := map[string]string{} // the Core AI exports to write, and their marks
	var todo []job
	for _, j := range jobs {
		if coreai {
			export, done := exportOf(j.kind)
			// here, or from the shared layers (looked for once an export)
			if _, ok := pending[export]; ok {
				todo = append(todo, j)
				continue
			}
			if llm.FetchExport(ctx, export, done) {
				continue
			}
			pending[export] = done
		} else if _, err := os.Stat(j.path + ".done"); err == nil {
			continue
		}
		todo = append(todo, j)
	}
	if len(todo) == 0 {
		return p, tables()
	}
	if coreai {
		// a build: the recipe's formats and rewrites for what is converted (the text encoder's
		// format and the group stay those the parts here were made with)
		t, g := text, p.Group
		if err := fromRecipe(); err != nil {
			return p, err
		}
		text, group = t, g
		for i := range todo {
			switch {
			case strings.HasPrefix(todo[i].kind, "dit-blocks-"):
				todo[i].format = dit
			case strings.HasPrefix(todo[i].kind, "dac-"):
				todo[i].opts.Rewrites = rewrites
			}
		}
	}
	for export := range pending {
		if err := llm.StartExport(ctx, export); err != nil {
			return p, err
		}
	}
	// written side by side (console.Jobs), the weights opened first: the jobs share them
	q := console.NewJobs(log)
	for _, j := range todo {
		w, err := j.w()
		if err != nil {
			return p, err
		}
		if !coreai {
			os.RemoveAll(j.path)
		}
		q.Add(filepath.Base(j.path), func() (string, error) {
			opts := j.opts
			opts.Backend, opts.Format = cmp.Or(s.Backend, llm.BackendCoreML), j.format
			if len(j.lengths) > 0 {
				var fns []llm.AIFunction
				for _, n := range j.lengths {
					fns = append(fns, llm.AIFunction{Name: LengthFunction(n), Model: j.blocks(n), Options: opts})
				}
				if _, err := llm.WriteAIFunctions(j.path, w, fns); err != nil {
					return "", err
				}
				return fmt.Sprintf("%s, %d lengths", j.format, len(fns)), nil
			}
			if _, err := llm.WritePart(j.path, j.part, w, opts, nil); err != nil {
				return "", err
			}
			if !coreai {
				return j.format, os.WriteFile(j.path+".done", nil, 0o644)
			}
			return j.format, nil
		})
	}
	// a job holds its program's weights up to ailower.SpillKeep and the tensors it reads (the
	// text encoder's layers, a group of the DiT's blocks)
	if err := q.Run(2 << 30); err != nil {
		return p, err
	}
	for export, done := range pending {
		part := exportPart[export]
		if part == PartDit {
			p.Frames = Lengths // the DiT's export written now: its programs have the functions
		}
		if err := recordBuild(export, part, slots[part], text, dit, p.Group, p.Frames, rewrites); err != nil {
			return p, err
		}
		if err := llm.FinishExport(export, done, filepath.Join(s.Dir, llm.BackendCoreAI)); err != nil {
			return p, err
		}
		llm.ShareExport(ctx, export)
	}
	return p, tables()
}

// Generator generates sound effects.
type Generator struct {
	p     Paths
	dev   *bonsaiai.Device
	tok   *tokenizer.Tokenizer
	textW *Weights // the embedding table and the final norm
	ditW  *Weights // the host's tensors
	dit   *DiT
	dac   []Program
	amd   *amdDAC // the decoder's stages on AMD's NPU
	progs []runner.Program
	// ditProgs are the DiT's groups' programs loaded, over ditFrames latents: those of another
	// length are let go before it is loaded (Load)
	ditProgs  []runner.Program
	ditFrames int
}

// Open reads the tokenizer and host weights (p.Tables, p.Host, else the checkpoints); Load loads
// the DiT's and the decoder's programs, and Encode the text encoder's for a prompt.
func Open(p Paths, dev *bonsaiai.Device) (*Generator, error) {
	g := &Generator{p: p, dev: dev}
	var err error
	if g.tok, err = tokenizer.Load(cmp.Or(p.Tokenizer, p.at(tokenizerFile))); err != nil {
		return nil, err
	}
	text := map[string][]string{"": {p.at(Files[6]), p.at(Files[7])}}
	dit := map[string][]string{"dit.": {p.at(Files[9])}}
	if p.Tables != "" {
		text, dit = map[string][]string{"": {p.Tables}}, map[string][]string{"": {p.Tables}}
	}
	if p.Host != nil {
		text, dit = map[string][]string{"": p.Host[""]}, map[string][]string{"dit.": p.Host["dit."]}
	}
	if g.textW, err = OpenWeights(nil, text); err != nil {
		return nil, err
	}
	if g.ditW, err = OpenWeights(nil, dit); err != nil {
		g.Close()
		return nil, err
	}
	timing, err := LoadTiming(g.ditW, "dit.")
	if err != nil {
		g.Close()
		return nil, err
	}
	g.dit = &DiT{Timing: timing}
	return g, nil
}

// FramesFor is the latents a sound of seconds is denoised over: the shortest of the DiT's
// lengths that holds it (LengthFor), Frames for programs over Frames alone (an export of
// DitRevision 1, AMD's graphs exported before their windows, Core ML's and Intel's programs; the
// Hexagon NPU's and AMD's have Windows).
func (g *Generator) FramesFor(seconds float64) int { return LengthFor(g.p.Frames, seconds) }

// Lengths are the latents the DiT's programs run over (Paths.Frames, else Frames alone).
func (g *Generator) Lengths() []int {
	if len(g.p.Frames) == 0 {
		return []int{Frames}
	}
	return slices.Clone(g.p.Frames)
}

// MaxSeconds is the longest sound the programs make: their longest length's.
func (g *Generator) MaxSeconds() int { return slices.Max(g.Lengths()) / LatentRate }

// Loaded says that the programs a generation over frames latents runs are loaded (Load).
func (g *Generator) Loaded(frames int) bool { return g.dit.Ctx != nil && g.ditFrames == frames }

// Load loads the DiT's groups over frames latents (FramesFor) on the device (nil: the CPU
// interpreter), letting those of another length go first, and the first time the context's
// program and the decoder's stages. loaded is called after each program.
func (g *Generator) Load(ctx context.Context, frames int, loaded func(name string, p runner.Program, took time.Duration)) error {
	if lengths := g.Lengths(); !slices.Contains(lengths, frames) {
		return fmt.Errorf("sfx: the DiT's programs run over %v frames, not %d", lengths, frames)
	}
	open := func(path string, to *[]runner.Program) (runner.Program, error) {
		t0 := time.Now()
		pr, err := g.open(ctx, path)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", filepath.Base(path), err)
		}
		*to = append(*to, pr)
		if loaded != nil {
			loaded(filepath.Base(path), pr, time.Since(t0))
		}
		return pr, nil
	}
	if g.dit.Ctx == nil {
		if err := g.loadBase(ctx, open); err != nil {
			return err
		}
	}
	if g.ditFrames == frames {
		return nil
	}
	g.closeDiT()
	// the blocks a program holds: Paths.Group, else of the programs' count (their groups are
	// alike: a load's Paths, of the files a prepare gave, has no group)
	group := g.p.Group
	if group <= 0 && len(g.p.Blocks) > 0 {
		group = DitLayers / len(g.p.Blocks)
	}
	if group <= 0 || group*len(g.p.Blocks) != DitLayers {
		return fmt.Errorf("sfx: %d programs of the DiT's %d blocks, of %d each", len(g.p.Blocks), DitLayers, group)
	}
	if w := g.p.Windows; w != nil && frames != Frames && len(w[frames]) != len(g.p.Blocks) {
		return fmt.Errorf("sfx: %d programs of the DiT over %d frames, not %d", len(w[frames]), frames, len(g.p.Blocks))
	}
	for i, b := range g.p.Blocks {
		switch {
		case g.p.Windows != nil:
			if frames != Frames {
				b = g.p.Windows[frames][i] // the window's programs of their own
			}
		case len(g.p.Frames) > 0:
			b += "#" + LengthFunction(frames) // the function of the length (llm.SplitFunction)
		}
		pr, err := open(b, &g.ditProgs)
		if err != nil {
			g.closeDiT()
			return err
		}
		g.dit.Groups = append(g.dit.Groups, pr)
		g.dit.Sizes = append(g.dit.Sizes, group)
	}
	g.ditFrames = frames
	return nil
}

// loadBase loads the programs of every length: the context's, AMD's text keys and values, and
// the decoder's stages.
func (g *Generator) loadBase(ctx context.Context, open func(string, *[]runner.Program) (runner.Program, error)) error {
	c, err := open(g.p.Context, &g.progs)
	if err != nil {
		return err
	}
	if g.p.TextKV != "" {
		if g.dit.TextKV, err = open(g.p.TextKV, &g.progs); err != nil {
			return err
		}
	}
	if g.p.AMD && len(g.p.Stages) > 0 && iron.IsGraph(g.p.Stages[0]) {
		if g.amd, err = openAMDDAC(ctx, g.dev, g.p.Stages); err != nil {
			return err
		}
	} else {
		for _, s := range g.p.Stages {
			pr, err := open(s, &g.progs)
			if err != nil {
				return err
			}
			g.dac = append(g.dac, pr)
		}
	}
	g.dit.Ctx = c // last: Loaded says the base is whole
	return nil
}

// closeDiT lets the DiT's groups go.
func (g *Generator) closeDiT() {
	for _, p := range g.ditProgs {
		p.Close()
	}
	g.ditProgs, g.ditFrames = nil, 0
	g.dit.Groups, g.dit.Sizes = nil, nil
}

// open loads a program: on AMD's NPU a graph (iron.GraphProgram), or a Core ML package on the
// CPU interpreter (the decoder's stages); else on the device.
func (g *Generator) open(ctx context.Context, path string) (runner.Program, error) {
	if g.p.AMD {
		if iron.IsGraph(path) {
			return iron.OpenGraphProgram(ctx, g.dev, path)
		}
		return runner.Open(ctx, nil, path)
	}
	return runner.Open(ctx, g.dev, path)
}

// Close lets the programs and the weights go.
func (g *Generator) Close() error {
	g.closeDiT()
	for _, p := range g.progs {
		p.Close()
	}
	g.progs = nil
	if g.amd != nil {
		g.amd.Close()
		g.amd = nil
	}
	for _, w := range []*Weights{g.textW, g.ditW} {
		if w != nil {
			w.Close()
		}
	}
	return nil
}

// Encode is the text encoder's output for a prompt and a duration (Prompt): the text encoder's
// parts are loaded, run and let go. loaded is called after each part.
func (g *Generator) Encode(ctx context.Context, prompt string, seconds float64, loaded func(name string, p runner.Program, took time.Duration)) ([]float32, []int32, error) {
	var parts []Program
	var progs []runner.Program
	defer func() {
		for _, p := range progs {
			p.Close()
		}
	}()
	for _, path := range g.p.Text {
		t0 := time.Now()
		pr, err := g.open(ctx, path)
		if err != nil {
			return nil, nil, fmt.Errorf("%s: %w", filepath.Base(path), err)
		}
		progs = append(progs, pr)
		parts = append(parts, pr)
		if loaded != nil {
			loaded(filepath.Base(path), pr, time.Since(t0))
		}
	}
	e := NewTextEncoder(g.tok, g.textW, g.p.TextCfg, parts)
	return e.Encode(ctx, Prompt(prompt, seconds))
}

// Noise is the initial latents (Frames x 128, rows) of a seed: standard normal.
func Noise(seed uint64) []float32 { return NoiseFrames(seed, Frames) }

// NoiseFrames is the initial latents (frames x 128, rows) of a seed: the seed's stream of
// Noise and on, so that its first Frames rows are Noise's (a sound of up to 30 seconds is the
// same over a longer window's programs too).
func NoiseFrames(seed uint64, frames int) []float32 {
	r := rand.New(rand.NewPCG(seed, seed^0x9e3779b97f4a7c15))
	x := make([]float32, frames*LatentDim)
	for i := range x {
		x[i] = float32(r.NormFloat64())
	}
	return x
}

// Options are a generation's settings.
type Options struct {
	Steps        int
	CFG, Shift   float64
	Seed         uint64
	Noise        []float32 // in place of the seed's (NoiseFrames: at least the frames of FramesFor x 128, rows)
	Step         func(i, steps int, took time.Duration)
	DecodeLoaded func()
}

// Generate is the samples (48 kHz mono) of seconds of sound for the text encoder's output.
func (g *Generator) Generate(ctx context.Context, text []float32, seconds float64, o Options) ([]float32, error) {
	if most := g.MaxSeconds(); seconds <= 0 || seconds > float64(most) {
		return nil, fmt.Errorf("sfx: %.1f s: from 0 to %d seconds", seconds, most)
	}
	// over the shortest window that holds the sound (FramesFor), its programs loaded
	n := g.FramesFor(seconds)
	if !g.Loaded(n) {
		if err := g.Load(ctx, n, nil); err != nil {
			return nil, err
		}
	}
	o.Steps = cmp.Or(o.Steps, StepsFor(n))
	if o.CFG == 0 {
		o.CFG = DefaultCFG
	}
	if o.Shift == 0 {
		o.Shift = DefaultShift
	}
	cond, err := g.dit.Context(ctx, text)
	if err != nil {
		return nil, err
	}
	cond = append([]float32(nil), cond...)
	uncond, err := g.dit.Context(ctx, make([]float32, TextRows*TextDim))
	if err != nil {
		return nil, err
	}
	uncond = append([]float32(nil), uncond...)
	x := o.Noise
	if x == nil {
		x = NoiseFrames(o.Seed, n)
	}
	if len(x) < n*LatentDim {
		return nil, fmt.Errorf("sfx: noise of %d values, not %d x %d", len(x), n, LatentDim)
	}
	x = x[:n*LatentDim]
	x, err = g.dit.Denoise(ctx, x, cond, uncond, Sigmas(o.Steps, o.Shift), o.CFG, func(i int, took time.Duration) {
		if o.Step != nil {
			o.Step(i, o.Steps, took)
		}
	})
	if err != nil {
		return nil, err
	}
	samples := int(math.Round(seconds*10)) * SampleRate / 10
	if g.amd != nil {
		return g.amd.Decode(ctx, x, n, n, samples)
	}
	z := channels(x, n, LatentDim)
	return DecodeLatents(ctx, g.dac, z, n, n, samples)
}

// channels is x (n rows of c) channel major (c x n).
func channels(x []float32, n, c int) []float32 {
	y := make([]float32, len(x))
	for j := range n {
		for i := range c {
			y[i*n+j] = x[j*c+i]
		}
	}
	return y
}

// String names the formats of the paths, for the log.
func (p Paths) String() string {
	f := func(path string) string {
		if d := filepath.Dir(path); filepath.Ext(d) == ".coreai" {
			path = d // Core AI: the export's name holds the format (bonsaiai-text-r1-fp16.coreai)
		}
		b := strings.TrimSuffix(filepath.Base(path), filepath.Ext(path))
		return b[strings.LastIndex(b, "-")+1:]
	}
	return fmt.Sprintf("text encoder %s, DiT %s", f(p.Text[0]), f(p.Blocks[0]))
}
