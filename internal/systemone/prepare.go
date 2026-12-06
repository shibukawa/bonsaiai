package systemone

import (
	"cmp"
	"context"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime/debug"
	"slices"
	"strconv"
	"strings"
	"sync"

	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/lfm3"
	"github.com/shibukawa/bonsaiai/internal/llm/lfm3audio"
	"github.com/shibukawa/bonsaiai/internal/llm/lfm3vl"
)

// Config says where the model is.
type Config struct {
	// Packages are the d1 model converted by bonsaiai-dev convert, each an .mlpackage or an
	// out.parts.json, with different -seq: a prompt runs on the shortest that holds it.
	Packages []string
	// ModelConfig is config.json, Weights the checkpoint the token embeddings and the output
	// layer's rows of the labels are read from, Tokenizer tokenizer.json and Calibration
	// calibration.json (default: next to config.json).
	ModelConfig, Weights, Tokenizer, Calibration string
	// CacheDir is the compile cache ("" for none).
	CacheDir string
	// Backend picks the device as llm.OpenDevice does (empty: BONSAIAI_BACKEND, else the NPU
	// found).
	Backend string
	// CPU runs the programs with the CPU interpreter (internal/milcpu) instead of the NPU: slow,
	// for checking the answers on a machine without one.
	CPU bool
	// Vision are the LFM3-VL vision encoder converted by bonsaiai-dev convert -arch lfm3-vision, a
	// package per image size (internal/vision); none to take no images. Its config.json and
	// image processor settings are the ones next to ModelConfig.
	Vision []string
	// Audio is the LFM3-Omni audio encoder converted by bonsaiai-dev convert -arch lfm3-audio-encoder,
	// a package per clip length (internal/audio), for d1-Omni; none to take no audio.
	Audio []string
	// Log receives what loading does (nil for none).
	Log io.Writer
	// Name is the model's name in the API (default: the first package's).
	Name string
}

// What Prepare converts for a model whose recipe (model-recipes.yaml apple.convert,
// intel.convert, qualcomm.convert: seqs, vision_format, image, audio_format, frames) does not
// say: the prompt lengths of the programs (one call reads a whole prompt, on the shortest program
// that holds it), the vision encoder's format and picture size, the audio encoder's format and
// frames.
var (
	DefaultSeqs       = []int{512}
	DefaultImage      = "512x512"
	DefaultFrames     = 3000
	DefaultPartFormat = "fp16"
)

// Setup says what Prepare downloads and converts.
type Setup struct {
	// Dir is where the checkpoint and the programs are kept; Repo is the Hugging Face repository
	// it is downloaded from when it is not there (OWNER/NAME, or OWNER/NAME@REVISION).
	Dir, Repo string
	// Name is the model of the definitions whose recipe (model-recipes.yaml apple.convert,
	// intel.convert, qualcomm.convert: format, quant) the d1 model's programs are converted by.
	Name string
	// Seqs are the prompt lengths of the programs (none: the recipe's seqs, else DefaultSeqs).
	Seqs []int
	// Format is the weight format of the d1 model's programs (empty: the recipe's, else lut8 for
	// a d1 model of no recipe, as the d1 models answer worse in 4 bit tables; int8 on Intel's NPU,
	// the graph NPU's own on the Hexagon NPU). The encoders' are the recipe's vision_format and
	// audio_format (fp16).
	Format string
	// Backend is the program format (llm.Options.Backend): Core ML packages (the default, also
	// what the CPU interpreter runs), OpenVINO IR for Intel's NPU, kept in Dir/intel, or Core AI's
	// programs, an export NAME.coreai each in Dir (chat.ProgramFile).
	Backend string
	Log     io.Writer
}

// Prepare downloads the d1 checkpoint (chat.RepoDir) unless it is there, converts its programs for
// the Neural Engine unless they are (the model for each prompt length; the vision encoder for
// images of 512x512 and, for d1-Omni, the audio encoder for clips up to 30 seconds, when the
// checkpoint has them), and writes the tables the host reads (the token embeddings and the
// output layer's rows of the answer labels), so that it runs without the checkpoint. The
// checkpoint is downloaded only when something is converted or written from it.
func Prepare(ctx context.Context, s Setup) (Config, error) {
	log := cmp.Or[io.Writer](s.Log, io.Discard)
	if err := os.MkdirAll(s.Dir, 0o755); err != nil {
		return Config{}, err
	}
	for _, f := range []string{"config.json", "calibration.json"} {
		if _, err := chat.Fetch(ctx, s.Repo, f, log); err != nil {
			return Config{}, err
		}
	}
	config := filepath.Join(chat.RepoDir(s.Repo), "config.json")
	a, model, err := llm.LoadConfig(config, "")
	if err != nil {
		return Config{}, err
	}
	cfg, ok := model.(*lfm3.Config)
	if !ok || !cfg.D1 {
		return Config{}, fmt.Errorf("systemone: %s is not a d1 model (LFM3 with architectures D1Model)", s.Repo)
	}
	checkpoint := sync.OnceValues(func() (string, error) {
		return chat.FetchWeights(ctx, s.Repo, log)
	})
	convert := func(name string, p chat.Program) (string, error) {
		out, err := chat.ProgramFile(s.Dir, name, s.Backend)
		if err != nil {
			return "", err
		}
		weights := ""
		if !chat.Converted(ctx, out) {
			if weights, err = checkpoint(); err != nil {
				return "", err
			}
		}
		p.Backend = s.Backend
		return chat.ConvertProgram(ctx, config, weights, out, p, log)
	}
	c := Config{ModelConfig: config}
	// the tokenizer as its binary file (chat.PrepareTokenizer), not the checkpoint's text
	if c.Tokenizer, err = chat.PrepareTokenizer(ctx, s.Repo, "tokenizer.json", log); err != nil {
		return Config{}, err
	}
	// on Core AI, the exports models.yaml pins for the slots of the run (Slots) when a source has
	// them, their names the pins' and not computed from the recipe; else as a build names them
	m, _ := chat.Lookup(s.Name)
	// pinned is the stem of the export models.yaml pins for slot when it is here or in a source
	// (converted: taken as it is, no recipe read), ok false else
	pinned := func(slot string) (string, bool) {
		if s.Backend != llm.BackendCoreAI || m.Kind != chat.KindDecision {
			return "", false
		}
		name, ok := chat.PinnedExport(m, slot)
		stem := strings.TrimSuffix(name, ".coreai")
		if !ok || strings.Contains(name, "/") {
			return "", false
		}
		if out, err := chat.ProgramFile(s.Dir, stem, s.Backend); err == nil && chat.Converted(ctx, out) {
			return stem, true
		}
		return "", false
	}
	// the format of a build: the definitions', else the recipe's, else lut8 on the Neural Engine
	// and Intel's NPU (int8 there), the graph NPU's own on another; read only for a program
	// converted (a pinned export holds its own)
	recipeFormat := sync.OnceValues(func() (string, string) {
		fallback := "lut8"
		if g, ok := llm.GraphNPUOf(s.Backend); ok && s.Backend != llm.BackendIntel {
			fallback = g.Format
		}
		format := cmp.Or(s.Format, chat.RecipeValue(s.Name, s.Repo, s.Backend, "format"), fallback)
		if s.Backend == llm.BackendIntel {
			format = llm.IntelFormat(format)
		}
		return format, chat.RecipeValue(s.Name, s.Repo, s.Backend, "quant")
	})
	// the prompts' lengths: the run's, else those models.yaml pins (Slot), else the recipe's,
	// else DefaultSeqs
	seqs := slices.Clone(s.Seqs)
	if len(seqs) == 0 && s.Format == "" && s.Backend == llm.BackendCoreAI {
		seqs = pinnedSeqs(m)
	}
	if len(seqs) == 0 {
		seqs = chat.RecipeInts(s.Name, s.Repo, s.Backend, "seqs")
	}
	if len(seqs) == 0 {
		seqs = slices.Clone(DefaultSeqs)
	}
	slices.Sort(seqs)
	for _, seq := range slices.Compact(seqs) {
		var path string
		var err error
		if stem, ok := pinned(Slot(seq)); ok && s.Format == "" {
			// the pin holds the format: one the user sets converts it so (the build's)
			path, err = convert(stem, chat.Program{Seq: seq, Slot: Slot(seq)})
		} else {
			format, quant := recipeFormat()
			path, err = convert(programName(a, format, seq), chat.Program{Format: format, Quant: quant, Seq: seq,
				Record: map[string]any{"format": format, "seq": seq}, Slot: Slot(seq)})
		}
		if err != nil {
			return Config{}, err
		}
		c.Packages = append(c.Packages, path)
	}
	if _, _, err := llm.LoadConfig(config, lfm3vl.Arch.Name); err == nil {
		if _, err := chat.Fetch(ctx, s.Repo, "processor_config.json", log); err != nil && !chat.NotFound(err) {
			return Config{}, err
		}
		var path string
		var err error
		if stem, ok := pinned(VisionSlot); ok {
			path, err = convert(stem, chat.Program{Arch: lfm3vl.Arch.Name, Slot: VisionSlot})
		} else {
			image := cmp.Or(chat.RecipeValue(s.Name, s.Repo, s.Backend, "image"), DefaultImage)
			vf := cmp.Or(chat.RecipeValue(s.Name, s.Repo, s.Backend, "vision_format"), DefaultPartFormat)
			path, err = convert(visionName(image), chat.Program{Arch: lfm3vl.Arch.Name, Format: vf, Params: map[string]string{"image": image},
				Record: map[string]any{"format": vf, "image": image}, Slot: VisionSlot})
		}
		if err != nil {
			return Config{}, err
		}
		c.Vision = []string{path}
	}
	if _, _, err := llm.LoadConfig(config, lfm3audio.Arch.Name); err == nil {
		var path string
		var err error
		if stem, ok := pinned(AudioSlot); ok {
			path, err = convert(stem, chat.Program{Arch: lfm3audio.Arch.Name, Slot: AudioSlot})
		} else {
			n := cmp.Or(chat.RecipeInt(s.Name, s.Repo, s.Backend, "frames", 0), DefaultFrames)
			frames := strconv.Itoa(n)
			af := cmp.Or(chat.RecipeValue(s.Name, s.Repo, s.Backend, "audio_format"), DefaultPartFormat)
			path, err = convert(audioName(frames), chat.Program{Arch: lfm3audio.Arch.Name, Format: af, Params: map[string]string{"frames": frames},
				Record: map[string]any{"format": af, "frames": n}, Slot: AudioSlot})
		}
		if err != nil {
			return Config{}, err
		}
		c.Audio = []string{path}
	}
	names := []string{cfg.Embedding(), cfg.Head()}
	slices.Sort(names)
	if c.Weights, err = chat.Tables(ctx, filepath.Join(s.Dir, chat.TablesFile), a, slices.Compact(names), checkpoint, log); err != nil {
		return Config{}, err
	}
	// a conversion reads the checkpoint into memory: give it back now
	debug.FreeOSMemory()
	return c, nil
}

// The slots of a d1 model's Core AI exports (chat.Slots): d1/sSEQ of its program of each prompt
// length, VisionSlot and AudioSlot of its encoders. A pinned export is taken as it is: the
// encoders' picture size and frames, and the programs' format, are the export's (the programs
// record them), not the recipe's. The d1 programs' pins apply to a run of no format of its own
// (Setup.Format); the prompt lengths are the run's (Setup.Seqs), each its slot.
const (
	VisionSlot = "vision"
	AudioSlot  = "audio"
)

// Slot is the slot of the d1 program of seq tokens.
func Slot(seq int) string { return fmt.Sprintf("d1/s%d", seq) }

// pinnedSeqs are the prompts' lengths of the programs models.yaml pins for model m (its slots
// d1/sSEQ), fewest first; nil for none.
func pinnedSeqs(m chat.Model) []int {
	var out []int
	for slot := range m.Slots[chat.CoreAITarget] {
		var seq int
		if n, err := fmt.Sscanf(slot, "d1/s%d", &seq); err == nil && n == 1 && Slot(seq) == slot {
			out = append(out, seq)
		}
	}
	slices.Sort(out)
	return out
}

// programName is the name of the d1 program of arch a in format of seq tokens, as a build names
// it.
func programName(a *llm.Arch, format string, seq int) string {
	return fmt.Sprintf("d1-%s%s-%s-s%d", a.Name, a.Rev(), format, seq)
}

// visionName and audioName are the encoders' programs' names, as a build names them, for
// pictures of image and clips of frames.
func visionName(image string) string { return lfm3vl.Arch.Name + lfm3vl.Arch.Rev() + "-" + image }

func audioName(frames string) string {
	return lfm3audio.Arch.Name + lfm3audio.Arch.Rev() + "-" + frames
}

func init() {
	// the Core AI exports of a d1 model by slot, as a build names them: its programs of
	// DefaultSeqs and of its recipe's seqs, and its encoders
	chat.RegisterSlots(chat.KindDecision, func(ctx context.Context, m chat.Model, chip string) (map[string]string, error) {
		config, err := chat.Fetch(ctx, m.Source(), "config.json", nil)
		if err != nil {
			return nil, nil
		}
		a, _, err := llm.LoadConfig(config, "")
		if err != nil {
			return nil, nil
		}
		backend := llm.BackendCoreAI
		format := cmp.Or(chat.RecipeValue(m.Name, m.Source(), backend, "format"), "lut8")
		out := map[string]string{}
		for _, seq := range append(slices.Clone(DefaultSeqs), chat.RecipeInts(m.Name, m.Source(), backend, "seqs")...) {
			out[Slot(seq)] = programName(a, format, seq) + ".coreai"
		}
		if _, _, err := llm.LoadConfig(config, lfm3vl.Arch.Name); err == nil {
			out[VisionSlot] = visionName(cmp.Or(chat.RecipeValue(m.Name, m.Source(), backend, "image"), DefaultImage)) + ".coreai"
		}
		if _, _, err := llm.LoadConfig(config, lfm3audio.Arch.Name); err == nil {
			out[AudioSlot] = audioName(strconv.Itoa(cmp.Or(chat.RecipeInt(m.Name, m.Source(), backend, "frames", 0), DefaultFrames))) + ".coreai"
		}
		return out, nil
	})
}
