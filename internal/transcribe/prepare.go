package transcribe

import (
	"cmp"
	"context"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime/debug"
	"strings"
	"sync"

	"github.com/shibukawa/bonsaiai/internal/cache"

	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/console"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/whisper"
)

// Config names a checkpoint's directory (config.json, generation_config.json, tokenizer.json)
// and its three programs. Weights is the file the decoder's token embeddings are read from: the
// tables Prepare writes (chat.TablesFile), or the checkpoint ("": model.safetensors in Dir).
type Config struct {
	Dir                     string
	Encoder, Cross, Decoder string
	Weights                 string
	// Tokenizer is the tokenizer to load ("": Dir's tokenizer.json, or its binary file):
	// Prepare's of chat.PrepareTokenizer.
	Tokenizer string
}

// DefaultRepo is the checkpoint bonsaiai-audio transcribe uses when not told.
const DefaultRepo = "openai/whisper-large-v3-turbo"

// Setup says what Prepare downloads and converts.
type Setup struct {
	// Name is the model's (of the definitions), whose recipe gives its formats (chat.RecipeValue);
	// "" for the model of Repo
	Name string
	// Dir is where the checkpoint and the programs are kept; Repo is the Hugging Face repository
	// it is downloaded from when it is not there.
	Dir, Repo string
	// Format is the weight format of the programs (empty: the architectures', lut8; int8 on
	// Intel's NPU, which reads no lookup tables).
	Format string
	// Backend is the program format (llm.Options.Backend): Core ML packages (the default, what
	// the CPU interpreter runs), Core AI's programs (coreai, the three in one export
	// whisper-….coreai, llm.CoreAIExport) or OpenVINO IR for Intel's NPU, kept in Dir/intel.
	Backend string
	Log     io.Writer
}

// files are the checkpoint's files besides the weights and the tokenizer (Config.Tokenizer).
var files = []string{"config.json", "generation_config.json"}

// Prepare downloads the checkpoint (chat.RepoDir) unless it is there, and converts its three
// programs for the Neural Engine (or Intel's NPU, s.Backend) unless they are: the encoder (whisper-encoder), the cross
// program (whisper-cross) and the decoder with a KV cache of every position it takes, one token
// per call.
func Prepare(ctx context.Context, s Setup) (Config, error) {
	log := cmp.Or[io.Writer](s.Log, io.Discard)
	if err := os.MkdirAll(s.Dir, 0o755); err != nil {
		return Config{}, err
	}
	for _, f := range files {
		if _, err := chat.Fetch(ctx, s.Repo, f, log); err != nil {
			return Config{}, err
		}
	}
	src := chat.RepoDir(s.Repo)
	config := filepath.Join(src, "config.json")
	raw, err := os.ReadFile(config)
	if err != nil {
		return Config{}, err
	}
	wc, err := whisper.ParseConfig(raw)
	if err != nil {
		return Config{}, err
	}
	c := Config{Dir: src}
	// the tokenizer as its binary file (chat.PrepareTokenizer), not the checkpoint's text
	if c.Tokenizer, err = chat.PrepareTokenizer(ctx, s.Repo, "tokenizer.json", log); err != nil {
		return Config{}, err
	}
	intel := s.Backend == llm.BackendIntel
	// the checkpoint is downloaded only to convert a program or write the tables from it: what
	// was converted runs without it
	checkpoint := sync.OnceValues(func() (string, error) {
		return chat.FetchWeights(ctx, s.Repo, log)
	})
	progs := []struct {
		role string // its name in the Core AI export
		arch *llm.Arch
		opts llm.Options
		path *string
	}{
		{"encoder", whisper.EncoderArch, llm.Options{}, &c.Encoder},
		{"cross", whisper.CrossArch, llm.Options{}, &c.Cross},
		{"decoder", whisper.Arch, llm.Options{Seq: 1, Cache: wc.TargetPositions}, &c.Decoder},
	}
	if s.Backend == llm.BackendCoreAI {
		// one export of the three, written side by side (as every model's Core AI programs): the
		// one models.yaml pins (ExportStem), else, or when it is neither here nor in a source, as a
		// build names it
		name, pinned := pinnedStem(ctx, s)
		if !pinned {
			name = buildStem(s, wc.TargetPositions)
		}
		export, done := llm.CoreAIExport(s.Dir, name)
		ready := llm.FetchExport(ctx, export, done)
		if !ready && pinned {
			export, done = llm.CoreAIExport(s.Dir, buildStem(s, wc.TargetPositions))
			ready = llm.FetchExport(ctx, export, done)
		}
		if !ready {
			// the format: the definitions', else the recipe's (apple.convert format), else the
			// architecture's for a model of no recipe
			recipeFormat := chat.RecipeValue(s.Name, s.Repo, s.Backend, "format")
			format := cmp.Or(s.Format, recipeFormat, whisper.Arch.Format)
			// the quantizer of a lut format (apple.convert quant)
			quant, err := chat.ConvertString(ctx, export, "quant")
			if err != nil {
				return Config{}, err
			}
			weights, err := checkpoint()
			if err != nil {
				return Config{}, err
			}
			if err := llm.StartExport(ctx, export); err != nil {
				return Config{}, err
			}
			fmt.Fprintf(log, "converting %s for the Neural Engine (Core AI, %s); this takes a minute\n", filepath.Base(export), format)
			jobs := console.NewJobs(log)
			for _, p := range progs {
				f := cmp.Or(s.Format, recipeFormat, p.arch.Format)
				p.opts.Backend, p.opts.Quant = s.Backend, quant
				jobs.Add(p.role, func() (string, error) {
					_, err := convert(config, weights, filepath.Join(export, p.role+".aimodel"), p.arch, f, p.opts, io.Discard)
					return f, err
				})
			}
			// a job holds its program's weights (up to the target's limit) and the tensors it reads
			if err := jobs.Run(4 << 30); err != nil {
				return Config{}, err
			}
			// the formats it was converted in, the definitions' settings' too (build.json)
			err = llm.AddBuild(export, func(b *llm.Build) {
				b.SetConvert("format", format)
				for _, p := range progs {
					if f := cmp.Or(s.Format, recipeFormat, p.arch.Format); f != format {
						if b.Parts == nil {
							b.Parts = map[string]llm.BuildPart{}
						}
						b.Parts[p.role] = llm.BuildPart{Format: f}
					}
				}
			})
			if err != nil {
				return Config{}, err
			}
			if err := llm.FinishExport(export, done, filepath.Join(s.Dir, llm.BackendCoreAI)); err != nil {
				return Config{}, err
			}
			llm.ShareExport(ctx, export)
		}
		for _, p := range progs {
			*p.path = exportProgram(export, p.role)
		}
	}
	for _, p := range progs {
		if s.Backend == llm.BackendCoreAI {
			break
		}
		format := cmp.Or(s.Format, chat.RecipeValue(s.Name, s.Repo, s.Backend, "format"), p.arch.Format)
		dir, ext := s.Dir, llm.ProgramExt(s.Backend)
		if intel {
			format = llm.IntelFormat(format)
			dir = filepath.Join(s.Dir, s.Backend)
			if err := os.MkdirAll(dir, 0o755); err != nil {
				return Config{}, err
			}
		}
		p.opts.Backend = s.Backend
		name := p.arch.Name + p.arch.Rev() + "-" + format
		if p.opts.Cache > 0 {
			name += fmt.Sprintf("-c%d-q%d", p.opts.Cache, p.opts.Seq)
		}
		out := filepath.Join(dir, name+ext)
		done := strings.TrimSuffix(out, ext) + ".done"
		if path, ok := cache.ReadDone(done); ok {
			*p.path = path
			continue
		}
		weights, err := checkpoint()
		if err != nil {
			return Config{}, err
		}
		path, err := convert(config, weights, out, p.arch, format, p.opts, log)
		if err != nil {
			return Config{}, err
		}
		if err := cache.WriteDone(done, path); err != nil {
			return Config{}, err
		}
		*p.path = path
	}
	// the decoder's token embeddings, which the host looks up
	_, dec, err := llm.LoadConfig(config, whisper.Arch.Name)
	if err != nil {
		return Config{}, err
	}
	if c.Weights, err = chat.Tables(ctx, filepath.Join(s.Dir, chat.TablesFile), whisper.Arch, llm.HostTables(dec), checkpoint, log); err != nil {
		return Config{}, err
	}
	// a conversion reads the checkpoint into memory: give it back now
	debug.FreeOSMemory()
	return c, nil
}

// Slot is the slot of Whisper's Core AI export (chat.RegisterSlots): its one export of the
// encoder, the cross program and the decoder.
const Slot = "model"

// ExportName is the Core AI export (llm.CoreAIExport's NAME) of the programs in format with a
// decoder of positions positions, as a build names it.
func ExportName(format string, positions int) string {
	return fmt.Sprintf("whisper-r%d.%d.%d-%s-c%d", whisper.EncoderArch.Revision, whisper.CrossArch.Revision, whisper.Arch.Revision, format, positions)
}

// buildStem is the Core AI export of s a build makes (ExportName): the definitions' format,
// else the recipe's, else the architecture's.
func buildStem(s Setup, positions int) string {
	return ExportName(cmp.Or(s.Format, chat.RecipeValue(s.Name, s.Repo, llm.BackendCoreAI, "format"), whisper.Arch.Format), positions)
}

// pinnedStem is the Core AI export models.yaml pins for Slot of the model ctx is for (else the
// one whose directory is s.Dir), ok false when it pins none or the definitions' settings name a
// format of their own (s.Format: an export of that format, made here when no source has it).
func pinnedStem(ctx context.Context, s Setup) (string, bool) {
	if s.Format != "" {
		return "", false
	}
	name, _ := chat.CoreAIStem(ctx, filepath.Join(s.Dir, "whisper"), Slot, func() (string, error) { return "", nil })
	return name, name != ""
}

// ExportStem is the Core AI export (llm.CoreAIExport's NAME) Prepare looks for first, with a
// decoder of positions positions: the one models.yaml pins (pinnedStem), else as a build names it.
func ExportStem(ctx context.Context, s Setup, positions int) string {
	if name, ok := pinnedStem(ctx, s); ok {
		return name
	}
	return buildStem(s, positions)
}

func init() {
	// Whisper's Core AI export by slot, as a build names it: its decoder's positions are the
	// checkpoint's (config.json, here once a build has fetched it; no slot before)
	chat.RegisterSlots(chat.KindTranscribe, func(ctx context.Context, m chat.Model, chip string) (map[string]string, error) {
		// its decoder's positions, of config.json (a small file, fetched when not here: a build
		// may read the network)
		path, err := chat.Fetch(chat.WithModel(ctx, m), m.Source(), "config.json", nil)
		if err != nil {
			return nil, nil
		}
		raw, err := os.ReadFile(path)
		if err != nil {
			return nil, nil
		}
		wc, err := whisper.ParseConfig(raw)
		if err != nil {
			return nil, err
		}
		return map[string]string{Slot: buildStem(Setup{Name: m.Name, Repo: m.Source()}, wc.TargetPositions) + ".coreai"}, nil
	})
}

// exportProgram is the program role of a Core AI export: role.aimodel, or role.parts.json when it
// was split under the Neural Engine's limit (llm.Convert).
func exportProgram(export, role string) string {
	if p := filepath.Join(export, role+".parts.json"); fileExists(p) {
		return p
	}
	return filepath.Join(export, role+".aimodel")
}

func fileExists(p string) bool {
	_, err := os.Stat(p)
	return err == nil
}

// convert writes one program with the converter's defaults (bonsaiai-dev convert's), the lookup tables
// fitted as bonsaiai-chat fits them.
func convert(config, weights, out string, a *llm.Arch, format string, o llm.Options, log io.Writer) (string, error) {
	_, model, err := llm.LoadConfig(config, a.Name)
	if err != nil {
		return "", err
	}
	w, err := llm.OpenWeights(weights, a)
	if err != nil {
		return "", err
	}
	defer w.Close()
	fs := flag.NewFlagSet("", flag.ContinueOnError)
	var opts llm.Options
	set := llm.BindFlags(fs, &opts, "")
	if err := fs.Parse(nil); err != nil {
		return "", err
	}
	set()
	opts.Format, opts.Seq, opts.Cache, opts.Backend = format, o.Seq, o.Cache, o.Backend
	if strings.HasPrefix(format, "lut") {
		opts.Quant = cmp.Or(o.Quant, "kmeans-minmax") // Core AI's from the recipe
	}
	target := "the Neural Engine"
	switch o.Backend {
	case llm.BackendIntel:
		target = "Intel's NPU"
	case llm.BackendCoreAI:
		target = "the Neural Engine (Core AI)"
	}
	fmt.Fprintf(log, "converting %s for %s (%s); this takes a minute\n", filepath.Base(out), target, format)
	return llm.Convert(a, model, w, out, "any", 0, opts, log)
}
