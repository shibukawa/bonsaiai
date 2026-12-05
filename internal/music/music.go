package music

import (
	"cmp"
	"context"
	"encoding/json"
	"fmt"
	"github.com/shibukawa/bonsaiai/internal/onnx"
	"github.com/shibukawa/bonsaiai/internal/tflite"
	"io"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/console"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
	"github.com/shibukawa/bonsaiai/internal/safetensors"
)

// The files of google/magenta-realtime-2 a model needs beside its checkpoint (models.yaml file:
// the depthformer of its size and SpectroStream's decoder and quantizer, Setup.Checkpoint):
// MusicCoCa's text side (TextFiles), its audio side (AudioStyleFiles) and SpectroStream's encoder
// (EncoderFiles), which every size shares.
var (
	TextFiles = []string{
		"resources/musiccoca/text_encoder.tflite",
		"resources/musiccoca/mapper.tflite",
		"resources/musiccoca/pretrained_vector_quantizer.tflite",
		"resources/musiccoca/spm.model",
	}
	AudioStyleFiles = []string{
		"resources/musiccoca/audio_preprocessor.tflite",
		"resources/musiccoca/music_encoder.tflite",
		"resources/musiccoca/pretrained_vector_quantizer.tflite",
	}
	EncoderFiles = []string{"resources/spectrostream/encoder.safetensors"}
	// convertOnly are the files beside the checkpoint only a conversion reads (the checkpoint
	// too: Setup.convertOnly): MusicCoCa's encoders and SpectroStream's encoder, which their
	// programs hold
	convertOnly = []string{TextFiles[0], AudioStyleFiles[1], EncoderFiles[0]}
	// textExportFiles and musicExportFiles are the files a run reads that MusicCoCa's Core AI
	// exports hold beside their programs, converted (hostPart): the TensorFlow Lite models the
	// host runs (the text side's mapper and quantizer, the music side's audio preprocessor and
	// quantizer), which the sources' copy of the repository on Hugging Face (its small files,
	// original/) leaves out with the weights. On Core AI only a conversion downloads them, and an
	// export of before them reads them from the repository
	textExportFiles  = []string{TextFiles[1], TextFiles[2]}
	musicExportFiles = []string{AudioStyleFiles[0], AudioStyleFiles[2]}
)

// HostFile is the file of the checkpoint's tensors the host reads (hostTensors: the
// conditioning's and the tokens' embeddings, SpectroStream's quantizer), as they are in it, in
// the language model's Core AI export: what runs on Core AI needs no checkpoint.
const HostFile = "host.safetensors"

var hostTensors = []string{
	"params/" + lmPrefix + "encoder/body/layers_1/branched_mulan_embedder/mulan_embedder/mulan_dequantizer/embedding",
	"params/" + lmPrefix + "encoder/body/layers_1/branched_mulan_embedder/mulan_embedder/depth_input_adapter/kernel",
	"params/" + lmPrefix + "encoder/body/layers_1/branched_regular_embedder/regular_embedder/embedding",
	"params/" + lmPrefix + "encoder/body/encoder_ln/scale",
	"params/" + lmPrefix + "encoder/body/encoder_ln/bias",
	"params/" + lmPrefix + "decoder/decoder_embedding/embedding/embedding",
	"params/soundstream/quantizer/embedding",
}

// writeHost writes the tensors of the checkpoint the host reads (hostTensors) to path.
func writeHost(checkpoint, path string) error {
	f, err := safetensors.Open(checkpoint)
	if err != nil {
		return err
	}
	defer f.Close()
	var ts []safetensors.Out
	for _, name := range hostTensors {
		r, t, err := f.Section(name)
		if err != nil {
			return fmt.Errorf("music: %w", err)
		}
		ts = append(ts, safetensors.Out{Name: name, DType: t.DType, Shape: t.Shape, Size: r.Size(), Data: r})
	}
	return safetensors.Write(path, ts, nil)
}

// Revision counts the changes to the language model's programs that call for converting them
// again (2: its Core AI export holds HostFile); ssRevision SpectroStream's (2: their inputs laid
// out on the host; 4: the decoder's blocks scaled into fp16's range).
const (
	Revision   = 2
	ssRevision = 4
)

// DecodeFrames are the frames a call of the decoder or the encoder writes; decodeContext the
// frames before them it reads again (more than its receptive field).
const (
	DecodeFrames  = 25
	decodeContext = 16
)

// Setup says what Prepare downloads and converts.
type Setup struct {
	// Name is the model's (of the definitions), whose recipe gives its format and the tables'
	// fitting (chat.RecipeValue); "" for the model of Repo
	Name      string
	Dir, Repo string
	// Format is the depthformer's weight format (lut8 by default); the other programs are fp16.
	Format string
	// Backend is the program format (llm.Options.Backend): Core ML packages (the default, what
	// the CPU interpreter runs), Core AI's programs (coreai, in exports NAME.coreai,
	// llm.CoreAIExport) or OpenVINO IR for Intel's NPU (kept in Dir/intel).
	Backend string
	Log     io.Writer
	// Text prepares MusicCoCa's text side (styles from texts), AudioStyle its audio side
	// (styles from audio), Encoder SpectroStream's encoder (continuing a clip).
	Text, AudioStyle, Encoder bool
	// Bundle is, on AMD's NPU, the export of PrepareAMD that holds what the host reads of the
	// repository (AMDWhole): the Core ML packages are taken (pinned, or converted from the
	// repository's files, downloaded then) and the host's files are the export's.
	Bundle string
}

// Paths are the files and programs of a prepared model ("" for the parts not prepared).
type Paths struct {
	// Checkpoint is the checkpoint, which only a conversion reads on Core AI: Host has the
	// tensors the host reads ("": the checkpoint's)
	Dir, Checkpoint, Host    string
	Temporal, Depth, Decoder string
	// SpectroStream's encoder: its weights and its program
	EncoderWeights, Encoder string
	// MusicCoCa: the models, and the programs of the text and the music encoders (the music
	// encoder's patches the indexes of its input each of its program's inputs takes)
	TextEncoder, MusicEncoder, AudioPreprocessor, Mapper, Quantizer, SPM string
	TextProgram, TextTable, MusicProgram, MusicPatches                   string
	// IronDecoder is, on AMD's NPU, the export of tools/amd/iron_magenta.py whose graph runs
	// SpectroStream's decoder (OpenAMD) in place of Decoder
	IronDecoder string
}

// Checkpoint is the model's checkpoint in its repository (models.yaml files: checkpoint of model
// s.Name: checkpoints/mrt2_small.safetensors), "" when the definitions give none.
func (s Setup) Checkpoint() string {
	if m, ok := chat.Lookup(s.Name); ok {
		if fs, err := m.FilesFor("checkpoint"); err == nil {
			return fs[0]
		}
	}
	return ""
}

// convertOnly reports whether file is one only a conversion reads: the checkpoint (whose tensors
// the host reads are in the language model's Core AI export, HostFile) and convertOnly's.
func (s Setup) convertOnly(file string) bool {
	return file == s.Checkpoint() || slices.Contains(convertOnly, file)
}

func (s Setup) files() []string {
	var files []string
	if c := s.Checkpoint(); c != "" {
		files = append(files, c)
	}
	add := func(fs []string) {
		for _, f := range fs {
			if !slices.Contains(files, f) {
				files = append(files, f)
			}
		}
	}
	if s.Text {
		add(TextFiles)
	}
	if s.AudioStyle {
		add(AudioStyleFiles)
	}
	if s.Encoder {
		add(EncoderFiles)
	}
	return files
}

// Prepare downloads the files unless they are there and converts the programs unless they are.
// On Core AI the files only a conversion reads (convertOnly) and those MusicCoCa's exports hold
// (textExportFiles, musicExportFiles) are downloaded when one is to be made: exports from the
// shared layers need none of them, and the paths of those not here are left out of what it
// returns.
func Prepare(ctx context.Context, s Setup) (Paths, error) {
	p, err := prepare(ctx, s)
	if s.Bundle != "" {
		UseAMDBundle(s.Bundle, &p)
	}
	if s.Backend == llm.BackendCoreAI {
		for _, path := range []*string{&p.Checkpoint, &p.TextEncoder, &p.MusicEncoder, &p.EncoderWeights} {
			if _, serr := os.Stat(*path); serr != nil {
				*path = ""
			}
		}
	}
	return p, err
}

func prepare(ctx context.Context, s Setup) (Paths, error) {
	log := cmp.Or[io.Writer](s.Log, io.Discard)
	// the depth and temporal transformers' format, and the quantizer of a lut format: the
	// definitions' format, else the recipe's (apple.convert or intel.convert format, quant), else
	// lut8 by k-means of the weights' range for a model of no recipe. On Core AI and for Core ML's
	// packages read only for what is named as a build names it or converted: a pinned export or
	// package holds its own (build.json)
	recipeFormat := sync.OnceValues(func() (string, string) {
		return cmp.Or(s.Format, chat.RecipeValue(s.Name, s.Repo, s.Backend, "format"), "lut8"),
			cmp.Or(chat.RecipeValue(s.Name, s.Repo, s.Backend, "quant"), "kmeans-minmax")
	})
	format, quant := s.Format, ""
	if s.Backend != llm.BackendCoreAI && s.Backend != llm.BackendCoreML {
		format, quant = recipeFormat()
	}
	src := chat.RepoDir(s.Repo)
	at := func(f string) string { return filepath.Join(src, filepath.FromSlash(f)) }
	ckpt := s.Checkpoint()
	if ckpt == "" {
		return Paths{}, fmt.Errorf("music: models.yaml gives model %s no files: checkpoint (its checkpoint in %s)", s.Name, s.Repo)
	}
	p := Paths{Dir: s.Dir, Checkpoint: at(ckpt)}
	coreai := s.Backend == llm.BackendCoreAI
	// the files: those a run reads now, the others before converting
	fetch := func(all bool) error {
		var want []chat.File
		for _, f := range s.files() {
			if all || !coreai || !s.convertOnly(f) && !exportHeld(f) {
				want = append(want, chat.File{Repo: s.Repo, Name: f})
			}
		}
		return chat.FetchFiles(ctx, want, log)
	}
	if s.Bundle == "" { // the export holds what the host reads (UseAMDBundle)
		if err := fetch(false); err != nil {
			return p, err
		}
	}
	if err := os.MkdirAll(s.Dir, 0o755); err != nil {
		return p, err
	}
	// Intel's NPU reads OpenVINO IR (kept in Dir/intel) and no lookup tables: lut8 is int8
	dir, ext := s.Dir, llm.ProgramExt(s.Backend)
	if s.Backend == llm.BackendIntel {
		format = llm.IntelFormat(format)
		dir = filepath.Join(s.Dir, s.Backend)
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return p, err
		}
	}
	// Core AI's exports by slot: those models.yaml pins that are here or in a source, else as a
	// build names them (ExportNames)
	var names map[string]string
	if coreai {
		names = ExportNames(ctx, s, func() string { f, _ := recipeFormat(); return f }, func(export string) bool {
			e, done := llm.CoreAIExport(s.Dir, export)
			return llm.FetchExport(ctx, e, done)
		})
	}
	// a program's path, from the slot of what holds it: Core AI's in its export (llm.CoreAIExport,
	// what is converted again apart: the language models, SpectroStream's decoder, its encoder,
	// MusicCoCa's text side and its music side), as ROLE.aimodel; Core ML's and Intel's a program
	// each with its .done
	exports := map[string]string{} // a program's export
	name := func(slot, role, legacy string) string {
		if coreai {
			e, _ := llm.CoreAIExport(s.Dir, names[slot])
			path := filepath.Join(e, role+ext)
			exports[path] = names[slot]
			return path
		}
		return filepath.Join(dir, legacy+ext)
	}
	// the language model's Core ML packages: those models.yaml pins (CPUSlot) that are here or in a
	// source, else as a build names them in the recipe's format
	lm := func(role string) string {
		if s.Backend == llm.BackendCoreML {
			if stem, ok := pinnedPackage(ctx, s, role); ok {
				return stem
			}
			if format == "" {
				format, quant = recipeFormat()
			}
		}
		return fmt.Sprintf("mrt2-small-%s-r%d-%s", role, Revision, format)
	}
	p.Temporal = name(SlotLM, "temporal", lm("temporal"))
	p.Depth = name(SlotLM, "depth", lm("depth"))
	lmExport, _ := llm.CoreAIExport(s.Dir, names[SlotLM])
	if coreai {
		p.Host = filepath.Join(lmExport, HostFile)
	}
	ssName := func(slot string) string {
		return name(slot, slot, fmt.Sprintf("mrt2-small-%s-t%d-r%d-fp16", slot, DecodeFrames+decodeContext, ssRevision))
	}
	p.Decoder = ssName(SlotDecoder)
	if s.Text || s.AudioStyle {
		p.Quantizer = at(TextFiles[2])
	}
	if s.Text {
		p.TextEncoder, p.Mapper, p.SPM = at(TextFiles[0]), at(TextFiles[1]), at(TextFiles[3])
		p.TextProgram = name(SlotText, "text", fmt.Sprintf("mrt2-musiccoca-text-r%d-fp16", musicCoCaRevision))
		p.TextTable = strings.TrimSuffix(p.TextProgram, ext) + ".table"
	}
	if s.AudioStyle {
		p.AudioPreprocessor, p.MusicEncoder = at(AudioStyleFiles[0]), at(AudioStyleFiles[1])
		p.MusicProgram = name(SlotMusic, "music", fmt.Sprintf("mrt2-musiccoca-music-r%d-fp16", musicCoCaRevision))
		p.MusicPatches = strings.TrimSuffix(p.MusicProgram, ext) + ".patches"
	}
	if s.Encoder {
		p.EncoderWeights = at(EncoderFiles[0])
		p.Encoder = ssName(SlotEncoder)
	}
	var lw, sw, ew *Weights
	defer func() {
		for _, w := range []*Weights{lw, sw, ew} {
			if w != nil {
				w.Close()
			}
		}
	}()
	type job struct {
		path   string
		prog   func() (Program, error)
		w      func() (*Weights, error)
		format string
	}
	open := func(to **Weights, path, prefix string) func() (*Weights, error) {
		return func() (*Weights, error) {
			var err error
			if *to == nil {
				*to, err = OpenWeights(map[string]string{path: prefix})
			}
			return *to, err
		}
	}
	none := func() (*Weights, error) { return nil, nil }
	fixed := func(pr Program) func() (Program, error) { return func() (Program, error) { return pr, nil } }
	jobs := []job{
		{p.Temporal, fixed(Temporal{}), open(&lw, p.Checkpoint, "params/"), format},
		{p.Depth, fixed(Depth{}), open(&lw, p.Checkpoint, "params/"), format},
		{p.Decoder, fixed(decoderProgram{&Decoder{Frames: DecodeFrames + decodeContext}}), open(&sw, p.Checkpoint, "params/soundstream/"), "fp16"},
	}
	if s.Encoder {
		jobs = append(jobs, job{p.Encoder, fixed(&Encoder{Frames: DecodeFrames + decodeContext}), open(&ew, p.EncoderWeights, "params/"), "fp16"})
	}
	if s.Text {
		jobs = append(jobs, job{p.TextProgram, func() (Program, error) { return textProgram(p.TextEncoder, p.TextTable) }, none, "fp16"})
	}
	if s.AudioStyle {
		jobs = append(jobs, job{p.MusicProgram, func() (Program, error) { return musicProgram(p.MusicEncoder, p.MusicPatches) }, none, "fp16"})
	}
	// what is missing: Core AI's exports not whole, the other programs without their .done
	pending := map[string]string{} // the Core AI exports to write, and their marks
	var todo []job
	for _, c := range jobs {
		if coreai {
			export, done := llm.CoreAIExport(s.Dir, exports[c.path])
			// here, or from the shared layers (looked for once an export)
			if _, ok := pending[export]; ok {
				todo = append(todo, c)
				continue
			}
			if llm.FetchExport(ctx, export, done) {
				continue
			}
			pending[export] = done
		} else if s.Backend == llm.BackendCoreML {
			// a Core ML package (an AMD machine's CPU): here, or from the shared layers by its
			// name (its slot's pin first: chat's fetch), so that a run of pinned packages
			// converts nothing and reads no recipe
			stem := strings.TrimSuffix(filepath.Base(c.path), filepath.Ext(c.path))
			if llm.ProgramReady(ctx, s.Dir, stem, c.path+".done", "") {
				// MusicCoCa's packages taken from a source come without the file the host reads
				// beside them (the text side's table, the music side's patches), which their
				// conversion writes: written from the TensorFlow Lite model (downloaded above),
				// the package not converted again
				if s.Bundle == "" { // else the export's (UseAMDBundle)
					if err := writeSide(c.path, p); err != nil {
						return p, err
					}
				}
				continue
			}
		} else if _, err := os.Stat(c.path + ".done"); err == nil {
			continue
		}
		todo = append(todo, c)
	}
	// MusicCoCa's exports' files the host reads: in the export (one made now, or one that holds
	// them), else the repository's (an export of before them)
	held := map[string][]string{} // an export's files, by its folder
	if coreai {
		take := func(to *string, program string, files []string, i int) error {
			export, _ := llm.CoreAIExport(s.Dir, exports[program])
			held[export] = files
			in := hostPart(export, files[i])
			if _, ok := pending[export]; ok {
				*to = in
				return nil
			}
			if _, err := os.Stat(in); err == nil {
				*to = in
				return nil
			}
			_, err := chat.Fetch(ctx, s.Repo, files[i], log)
			return err
		}
		if s.AudioStyle {
			if err := take(&p.AudioPreprocessor, p.MusicProgram, musicExportFiles, 0); err != nil {
				return p, err
			}
			if err := take(&p.Quantizer, p.MusicProgram, musicExportFiles, 1); err != nil {
				return p, err
			}
		}
		if s.Text {
			if err := take(&p.Mapper, p.TextProgram, textExportFiles, 0); err != nil {
				return p, err
			}
			if err := take(&p.Quantizer, p.TextProgram, textExportFiles, 1); err != nil {
				return p, err
			}
		}
	}
	if len(todo) == 0 {
		return p, nil
	}
	if (coreai || s.Backend == llm.BackendCoreML) && quant == "" {
		// a build: the language model's format and quantizer of the recipe, for what is
		// converted (its programs' jobs named by the settings' format, "" else)
		format, quant = recipeFormat()
		for i := range todo {
			if todo[i].path == p.Temporal || todo[i].path == p.Depth {
				todo[i].format = format
			}
		}
	}
	for export := range pending {
		if err := llm.StartExport(ctx, export); err != nil {
			return p, err
		}
	}
	if err := fetch(true); err != nil {
		return p, err
	}
	for export, files := range held {
		if _, ok := pending[export]; !ok {
			continue
		}
		for _, f := range files {
			if err := writeHostPart(at(f), hostPart(export, f)); err != nil {
				return p, err
			}
		}
	}
	if _, ok := pending[lmExport]; ok {
		if err := writeHost(p.Checkpoint, p.Host); err != nil {
			return p, err
		}
	}
	// written side by side (console.Jobs), the weights opened first: the jobs share them
	q := console.NewJobs(log)
	for _, c := range todo {
		w, err := c.w()
		if err != nil {
			return p, err
		}
		if !coreai {
			os.RemoveAll(c.path)
		}
		q.Add(filepath.Base(c.path), func() (string, error) {
			prog, err := c.prog()
			if err != nil {
				return "", err
			}
			opts := llm.Options{Format: c.format, Backend: s.Backend}
			if c.format == "lut8" || c.format == "lut6" || c.format == "lut4" {
				opts.Quant = quant
			}
			var lwArg llm.Weights
			if w != nil {
				lwArg = w
			}
			if err := WriteProgram(c.path, prog, lwArg, opts); err != nil {
				return "", err
			}
			if !coreai {
				if s.Backend != llm.BackendCoreML {
					return c.format, os.WriteFile(c.path+".done", nil, 0o644)
				}
				// its build record (build.json: the format it was written in, its slot) and its
				// mark, then put in the sources written back to (llm.FinishProgram), as the
				// other Core ML packages of the CPU are
				if err := llm.AddBuild(c.path, func(b *llm.Build) {
					b.SetConvert("format", c.format)
					if opts.Quant != "" {
						b.SetConvert("quant", opts.Quant)
					}
				}); err != nil {
					return "", err
				}
				stem := strings.TrimSuffix(filepath.Base(c.path), filepath.Ext(c.path))
				return c.format, llm.FinishProgram(ctx, s.Dir, stem, c.path+".done", "")
			}
			return c.format, nil
		})
	}
	// a job holds its program's weights up to ailower.SpillKeep and the tensors it reads
	if err := q.Run(2 << 30); err != nil {
		return p, err
	}
	for export, done := range pending {
		// its format (build.json): the language model's of the settings or the recipe, the
		// others' fp16 whatever the recipe's format
		err := llm.AddBuild(export, func(b *llm.Build) {
			if export == lmExport {
				b.SetConvert("format", format)
				if strings.HasPrefix(format, "lut") {
					b.SetConvert("quant", quant)
				}
				return
			}
			b.SetConvert("format", "fp16")
		})
		if err != nil {
			return p, err
		}
		if err := llm.FinishExport(export, done, filepath.Join(s.Dir, llm.BackendCoreAI)); err != nil {
			return p, err
		}
		llm.ShareExport(ctx, export)
	}
	return p, nil
}

// exportHeld reports whether f is a file of the repository MusicCoCa's Core AI exports hold
// (textExportFiles, musicExportFiles).
func exportHeld(f string) bool {
	return slices.Contains(textExportFiles, f) || slices.Contains(musicExportFiles, f)
}

// hostPart is where an export holds the repository's TensorFlow Lite model file (of
// textExportFiles, musicExportFiles) converted: NAME.onnxpart (onnx.PartExt) in it, the graph
// the host runs and its inputs' and outputs' names, which a run maps (loadHost) in place of
// converting the file again at each load.
func hostPart(export, file string) string {
	base := path.Base(file)
	return filepath.Join(export, strings.TrimSuffix(base, path.Ext(base))+onnx.PartExt)
}

// hostMeta is what a hostPart's metadata holds: a tflite.Model's names.
type hostMeta struct {
	Inputs, Outputs, InputValues, OutputValues []string
}

// writeHostPart converts the TensorFlow Lite model at from into the part file to.
func writeHostPart(from, to string) error {
	m, err := tflite.LoadLazy(from)
	if err != nil {
		return err
	}
	meta, err := json.Marshal(map[string]hostMeta{"tflite": {m.Inputs, m.Outputs, m.InputValues, m.OutputValues}})
	if err != nil {
		return err
	}
	return onnx.WritePart(to, onnx.Part{Graph: m.Graph.Subgraph(m.InputValues, m.OutputValues), Meta: meta})
}

// loadHost is the model the host runs of path: a part file of writeHostPart (mapped), else a
// TensorFlow Lite model, converted now.
func loadHost(path string) (*tflite.Model, error) {
	if filepath.Ext(path) != onnx.PartExt {
		return tflite.LoadLazy(path)
	}
	p, err := onnx.ReadPart(path)
	if err != nil {
		return nil, err
	}
	var h hostMeta
	if err := p.MetaOf("tflite", &h); err != nil || p.Graph == nil {
		return nil, fmt.Errorf("music: %s holds no TensorFlow Lite model (%v)", path, err)
	}
	return &tflite.Model{Graph: p.Graph, Inputs: h.Inputs, Outputs: h.Outputs, InputValues: h.InputValues, OutputValues: h.OutputValues}, nil
}

// decoderProgram is the decoder as a Program of one output.
type decoderProgram struct{ d *Decoder }

func (p decoderProgram) BuildCached(b *mlpackage.Builder, w llm.Weights, opts llm.Options) (ins, outs []mlpackage.Feature, err error) {
	ins, y, err := p.d.Build(b, w, opts)
	return ins, []mlpackage.Feature{y}, err
}

// Generator generates music.
type Generator struct {
	lw, sw                    *Weights
	temporal, depth, dec, enc *step
	Log                       io.Writer
	Timing                    struct{ LM, Decode, Encode time.Duration }
	// chunk are the frames a call of the decoder writes after its decodeContext (0:
	// DecodeFrames, the Core ML program's): AMD's graph takes a window of more frames
	chunk int
}

// decodeFrames are the frames a call of the decoder writes (chunk, else DecodeFrames).
func (g *Generator) decodeFrames() int { return cmp.Or(g.chunk, DecodeFrames) }

// SpectroStreamUnits are where SpectroStream's decoder and encoder run unless told: the Neural
// Engine, as everything (the GPU, "gpu", and the CPU, "cpu", for comparing).
func SpectroStreamUnits() string { return "" }

// Open loads the programs on dev (nil: the CPU interpreter); the encoder's when prepared;
// SpectroStream's on SpectroStreamUnits.
func Open(ctx context.Context, dev *bonsaiai.Device, p Paths) (*Generator, error) {
	return OpenOn(ctx, dev, p, SpectroStreamUnits())
}

// OpenOn is Open with SpectroStream's decoder and encoder on the Core ML units given ("gpu",
// "cpu"; "": the Neural Engine). Core AI takes no units: its programs run on the Neural Engine.
func OpenOn(ctx context.Context, dev *bonsaiai.Device, p Paths, ssUnits string) (*Generator, error) {
	return openOn(ctx, dev, p, ssUnits, nil)
}

// openOn is OpenOn with SpectroStream's decoder dec when not nil (p.Decoder then not opened).
func openOn(ctx context.Context, dev *bonsaiai.Device, p Paths, ssUnits string, dec *step) (*Generator, error) {
	g := &Generator{dec: dec}
	var err error
	host := cmp.Or(p.Host, p.Checkpoint)
	if g.lw, err = OpenWeights(map[string]string{host: "params/"}); err != nil {
		return nil, err
	}
	if g.sw, err = OpenWeights(map[string]string{host: "params/soundstream/"}); err != nil {
		g.Close()
		return nil, err
	}
	type prog struct {
		path, units string
		to          **step
	}
	progs := []prog{{p.Temporal, "", &g.temporal}, {p.Depth, "", &g.depth}}
	if dec == nil {
		progs = append(progs, prog{p.Decoder, ssUnits, &g.dec})
	}
	if p.Encoder != "" {
		progs = append(progs, prog{p.Encoder, ssUnits, &g.enc})
	}
	for _, s := range progs {
		if *s.to, err = openStepOn(ctx, dev, s.path, s.units); err != nil {
			g.Close()
			return nil, err
		}
	}
	// SpectroStream's programs run once on silence, so that a failure shows now and not in
	// the middle of the music
	for _, s := range []*step{g.dec, g.enc} {
		if err := g.tryOnSilence(s); err != nil {
			g.Close()
			return nil, err
		}
	}
	return g, nil
}

// tryOnSilence runs SpectroStream's decoder or encoder s (nil: none) once on silence.
func (g *Generator) tryOnSilence(s *step) error {
	if s == nil {
		return nil
	}
	W := DecodeFrames + decodeContext
	size := EmbeddingSize * W
	if s == g.enc {
		size = 4 * timeStride * W * stftBins
	}
	in := map[string][]float32{"x": make([]float32, size)}
	ssMasks(in, make([]float32, W))
	if _, err := s.run(in); err != nil {
		return fmt.Errorf("music: %s fails on the %s: %w", s.name, cmp.Or(s.units, "Neural Engine"), err)
	}
	return nil
}

// OpenEncoder loads SpectroStream's encoder of p (Setup.Encoder) on dev (nil: the CPU
// interpreter) when Open left it out (p.Encoder was ""), for continuing a clip (EncodeAudio):
// a generator that is not asked to does without it. It is the Neural Engine's on Core ML.
func (g *Generator) OpenEncoder(ctx context.Context, dev *bonsaiai.Device, p Paths) error {
	if g.enc != nil {
		return nil
	}
	if p.Encoder == "" {
		return fmt.Errorf("music: SpectroStream's encoder is not prepared")
	}
	enc, err := openStepOn(ctx, dev, p.Encoder, SpectroStreamUnits())
	if err != nil {
		return err
	}
	g.enc = enc
	if err := g.tryOnSilence(enc); err != nil {
		enc.Close()
		g.enc = nil
		return err
	}
	return nil
}

// OnNPU reports whether all the programs meant for the NPU run on it (those loaded on other
// units are not).
func (g *Generator) OnNPU() bool { return len(g.Placement()) == 0 }

// Elsewhere names the programs loaded on other units than the Neural Engine, and the units.
func (g *Generator) Elsewhere() []string {
	var out []string
	for _, s := range []*step{g.temporal, g.depth, g.dec, g.enc} {
		if s != nil && s.units != "" {
			out = append(out, s.name+" on the "+s.units)
		}
	}
	return out
}

// Placement says, for each program not all on the NPU, what Core ML puts elsewhere.
func (g *Generator) Placement() []string { return placement(g.temporal, g.depth, g.dec, g.enc) }

func placement(steps ...*step) []string {
	var out []string
	for _, s := range steps {
		if s != nil && s.units == "" && !s.onNPU {
			w := s.where
			if w == "" {
				w = "the CPU interpreter"
			}
			out = append(out, s.name+": "+w)
		}
	}
	return out
}

func (g *Generator) Close() error {
	for _, s := range []*step{g.temporal, g.depth, g.dec, g.enc} {
		if s != nil {
			s.Close()
		}
	}
	if g.lw != nil {
		g.lw.Close()
	}
	if g.sw != nil {
		g.sw.Close()
	}
	return nil
}

// Generate writes frames of music (25 a second) for a conditioning, sampling each codebook with
// pick, and returns the stereo samples at 48 kHz, interleaved, and the frames' codes.
func (g *Generator) Generate(c Conditioning, frames int, pick Sampler) ([]float32, [][]int, error) {
	s := g.NewSession()
	t0 := time.Now()
	for f := range frames {
		if _, err := s.Step(c, pick); err != nil {
			return nil, nil, err
		}
		if g.Log != nil && (f+1)%25 == 0 {
			fmt.Fprintf(g.Log, "\r%d / %d frames (%.0f ms a frame)", f+1, frames, float64(time.Since(t0).Milliseconds())/float64(f+1))
		}
	}
	if g.Log != nil {
		fmt.Fprintln(g.Log)
	}
	g.Timing.LM = time.Since(t0)
	t0 = time.Now()
	wav, err := s.Audio(true)
	g.Timing.Decode = time.Since(t0)
	return wav, s.Codes(), err
}

// Decode turns frames of codes into stereo samples, as SpectroStream's decoder and inverse STFT
// do over the whole sequence: frames T give (4T - 4) * 480 samples (the decoder's lookahead of
// one frame dropped).
func (g *Generator) Decode(codes [][]int) ([]float32, error) {
	s := g.NewSession()
	s.codes = codes
	return s.Audio(true)
}

// EncodeAudio is SpectroStream's codes (12 levels) of stereo samples at 48 kHz, interleaved, as
// its STFT, encoder and quantizer give them over the whole clip: a frame every 1920 samples, the
// samples after the last whole frame left out.
func (g *Generator) EncodeAudio(samples []float32) ([][]int, error) {
	if g.enc == nil {
		return nil, fmt.Errorf("music: SpectroStream's encoder is not prepared")
	}
	t0 := time.Now()
	defer func() { g.Timing.Encode += time.Since(t0) }()
	P := len(samples) / 2 / SamplesPerFrame
	if P == 0 {
		return nil, nil
	}
	spec, n := STFT(samples[:2*P*SamplesPerFrame])
	if n != timeStride*P {
		return nil, fmt.Errorf("music: %d STFT frames for %d frames", n, P)
	}
	W := DecodeFrames + decodeContext
	x := make([]float32, 4*timeStride*W*stftBins)
	mask := make([]float32, W)
	codes := make([][]int, P)
	for start := 0; start < P; start += DecodeFrames {
		clear(x)
		clear(mask)
		for i := range W {
			f := start - decodeContext + i
			if f < 0 || f >= P {
				continue
			}
			mask[i] = 1
			for c := range 4 {
				for s := range timeStride {
					copy(x[(c*timeStride*W+timeStride*i+s)*stftBins:][:stftBins], spec[(c*n+timeStride*f+s)*stftBins:][:stftBins])
				}
			}
		}
		in := map[string][]float32{"x": x}
		ssMasks(in, mask)
		out, err := g.enc.run(in)
		if err != nil {
			return nil, err
		}
		emb := make([]float32, EmbeddingSize)
		for i := decodeContext; i < W; i++ {
			f := start - decodeContext + i
			if f >= P {
				break
			}
			for c := range emb { // y is channels first: (256, W)
				emb[c] = out["y"][c*W+i]
			}
			if codes[f], err = Quantize(g.sw, emb, Codebooks); err != nil {
				return nil, err
			}
		}
	}
	return codes, nil
}

// writeSide writes the file the host reads beside MusicCoCa's Core ML package at path when it is
// not there (a package taken from a source): the text side's table (textProgram), the music
// side's patches (musicProgram). Nothing for the other packages.
func writeSide(path string, p Paths) error {
	var side string
	var write func() error
	switch path {
	case p.TextProgram:
		side, write = p.TextTable, func() error { _, err := textProgram(p.TextEncoder, p.TextTable); return err }
	case p.MusicProgram:
		side, write = p.MusicPatches, func() error { _, err := musicProgram(p.MusicEncoder, p.MusicPatches); return err }
	default:
		return nil
	}
	if _, err := os.Stat(side); err == nil {
		return nil
	}
	if err := write(); err != nil {
		return fmt.Errorf("music: %s: %w", filepath.Base(side), err)
	}
	return nil
}

// The files of an export of PrepareAMD the host reads beside the Core ML packages
// (writeAMDBundle): the checkpoint's tensors it reads (HostFile), MusicCoCa's TensorFlow Lite models
// it runs converted (hostPart: the mapper, the quantizer, the audio preprocessor), the text's
// SentencePiece model as it is, the text encoder's table and the music encoder's patches.
const (
	amdTableFile   = "musiccoca-text.table"
	amdPatchesFile = "musiccoca-music.patches"
)

// amdBundle are the files of an export of PrepareAMD that writeAMDBundle writes, by the path of
// Paths they stand for.
func amdBundle(dir string) map[string]string {
	return map[string]string{
		"host":               filepath.Join(dir, HostFile),
		"mapper":             hostPart(dir, TextFiles[1]),
		"quantizer":          hostPart(dir, TextFiles[2]),
		"audio-preprocessor": hostPart(dir, AudioStyleFiles[0]),
		"spm":                filepath.Join(dir, path.Base(TextFiles[3])),
		"text-table":         filepath.Join(dir, amdTableFile),
		"music-patches":      filepath.Join(dir, amdPatchesFile),
	}
}

// UseAMDBundle points p's files the host reads at the export dir's (AMDWhole), and leaves out the
// repository's files only a conversion reads.
func UseAMDBundle(dir string, p *Paths) {
	b := amdBundle(dir)
	p.Host, p.Mapper, p.Quantizer, p.AudioPreprocessor = b["host"], b["mapper"], b["quantizer"], b["audio-preprocessor"]
	p.SPM, p.TextTable, p.MusicPatches = b["spm"], b["text-table"], b["music-patches"]
	p.Checkpoint, p.TextEncoder, p.MusicEncoder, p.EncoderWeights = "", "", "", ""
}
