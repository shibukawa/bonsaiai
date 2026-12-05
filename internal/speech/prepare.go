package speech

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

	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/lfm3"
	"github.com/shibukawa/bonsaiai/internal/llm/lfm3gen"
	"github.com/shibukawa/bonsaiai/internal/supertonic"
)

// Config says where the model is.
type Config struct {
	// Text are the text model converted with a KV cache and -hidden-out 1, one or more packages
	// of the same cache and different -seq (1 to generate; a longer one reads the prompt fast).
	Text []string
	// Depth is the depthformer (-arch lfm3-depthformer), Codec the codec decoder (-arch
	// lfm3-codec).
	Depth, Codec string
	// Dir holds the checkpoint: config.json, model.safetensors (the text model's embeddings and
	// the depthformer's code tables), tokenizer.json, generation_config.json (optional), and
	// audio_tokenizer/config.json.
	Dir string
	// Tokenizer is the tokenizer to load ("": Dir's tokenizer.json, or its binary file):
	// Prepare's of chat.PrepareTokenizer.
	Tokenizer string
	// Weights is the file the host's tables are read from: the tables Prepare writes
	// (TablesFile), or the checkpoint ("": model.safetensors in Dir).
	Weights string
	// CacheDir is the compile cache ("" for none). CPU runs everything with the CPU interpreter.
	CacheDir string
	CPU      bool
	// Device is the device backend to run on (llm.OpenDevice's name: coreai for Core AI's
	// programs; "": BONSAIAI_BACKEND, else the NPU found).
	Device string
	// IronText is, on AMD's NPU, the text model's export of tools/amd/iron_lfm3tts.py (in place
	// of Text); Depth and Codec are then graphs of tools/amd/iron_lfm3speech.py (or Core ML
	// packages, run on the CPU interpreter).
	IronText string
	Log      io.Writer
}

// What Prepare converts for a model whose recipe (model-recipes.yaml apple.convert,
// intel.convert, qualcomm.convert) does not say: the text model's KV cache (cache: the TTS prompt
// and about two minutes of audio frames, 80 ms each, one position per frame), its programs'
// tokens per call (seqs: 1 and a chunk of the prompt), the depthformer's and the codec decoder's
// formats (depth_format, codec_format) and the codec decoder's frames per call (codec_frames).
// The run takes them from the programs.
const (
	DefaultCache       = 2048
	DefaultCodecFrames = 64
	DefaultPartFormat  = "fp16"
)

// DefaultSeqs are the text model's programs' tokens per call when the recipe gives no seqs.
var DefaultSeqs = []int{1, 64}

// Programs are what Prepare converts besides the text model's format: its KV cache and tokens
// per call ([1, N]), the depthformer's and the codec decoder's formats and the decoder's frames
// per call.
type Programs struct {
	Cache                    int
	Seqs                     []int
	DepthFormat, CodecFormat string
	CodecFrames              int
}

// ProgramsOf are the Programs of the model named name (else of repository repo) for backend:
// cache when it is not 0, else its recipe's (cache, seqs, depth_format, codec_format,
// codec_frames), else the defaults.
func ProgramsOf(name, repo, backend string, cache int) (Programs, error) {
	p := Programs{
		Cache:       cmp.Or(cache, chat.RecipeInt(name, repo, backend, "cache", 0), DefaultCache),
		Seqs:        chat.RecipeInts(name, repo, backend, "seqs"),
		DepthFormat: cmp.Or(chat.RecipeValue(name, repo, backend, "depth_format"), DefaultPartFormat),
		CodecFormat: cmp.Or(chat.RecipeValue(name, repo, backend, "codec_format"), DefaultPartFormat),
		CodecFrames: cmp.Or(chat.RecipeInt(name, repo, backend, "codec_frames", 0), DefaultCodecFrames),
	}
	if p.Seqs == nil {
		p.Seqs = DefaultSeqs
	}
	if len(p.Seqs) != 2 || p.Seqs[0] != 1 {
		return p, fmt.Errorf("speech: the recipe's seqs %v: the text model's programs are of 1 token and of a chunk ([1, N])", p.Seqs)
	}
	return p, nil
}

// TextName is the name of the text model's program of seq tokens a call in format, of the
// architecture's revision rev; Core AI's export of both is TextName's without -qN, then -q1-qN.
func (p Programs) TextName(rev, format string, seq int) string {
	return fmt.Sprintf("tts-%s%s-%s-c%d-q%d", lfm3.Arch.Name, rev, format, p.Cache, seq)
}

// DepthName and CodecName are the depthformer's and the codec decoder's programs' names.
func (p Programs) DepthName() string {
	d := lfm3gen.DepthArch
	return "tts-" + d.Name + d.Rev() + "-" + p.DepthFormat
}

func (p Programs) CodecName() string {
	c := lfm3gen.CodecArch
	return fmt.Sprintf("tts-%s%s-%s-f%d", c.Name, c.Rev(), p.CodecFormat, p.CodecFrames)
}

// TablesFile holds the tables the host reads while it speaks (the text model's token embedding,
// the depthformer's code tables, the feedback table and the mask embedding), so that it runs
// without the checkpoint. It is apart from chat.TablesFile, which bonsaiai-chat writes in the same
// directory for the same checkpoint's text model.
const TablesFile = "speech-tables.safetensors"

// Setup says what Prepare downloads and converts.
type Setup struct {
	// Name is the model's (of the definitions), whose recipe gives its formats (chat.RecipeValue);
	// "" for the model of Repo
	Name string
	// Dir is where the checkpoint and the programs are kept; Repo is the Hugging Face repository
	// it is downloaded from when it is not there (OWNER/NAME, or OWNER/NAME@REVISION).
	Dir, Repo string
	// Format is the weight format of the text model's programs (empty: the architecture's, 8
	// bit tables for LFM3-Audio, which 4 bit ones spoil); the depthformer and the codec decoder
	// stay in fp16.
	Format string
	// Cache is the text model's KV cache (0: DefaultCache).
	Cache int
	// Backend is the program format (llm.Options.Backend): Core ML packages (the default, what
	// the CPU interpreter runs), Core AI's programs (coreai, exports NAME.coreai: the text
	// model's two programs the functions of one) or OpenVINO IR for Intel's NPU, kept in
	// Dir/intel and with the text model's lookup tables as integers (llm.IntelFormat).
	Backend string
	Log     io.Writer
}

// files are the checkpoint's files besides the weights and the tokenizer (Config.Tokenizer);
// generation_config.json may be missing.
var files = []string{"config.json", "audio_tokenizer/config.json"}

// Prepare downloads the checkpoint (chat.RepoDir) unless it is there, converts the programs bonsaiai-audio tts
// runs unless they are (the text model with a KV cache and its final hidden state out, 1 and 64
// tokens per call; the depthformer; the codec decoder of 64 frames per call), and writes the
// tables the host reads. The checkpoint is downloaded only when something is converted or written
// from it.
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
	if _, err := chat.Fetch(ctx, s.Repo, "generation_config.json", log); err != nil && !chat.NotFound(err) {
		return Config{}, err
	}
	src := chat.RepoDir(s.Repo)
	config := filepath.Join(src, "config.json")
	codecConfig := filepath.Join(src, "audio_tokenizer", "config.json")
	a, tm, err := llm.LoadConfig(config, lfm3.Arch.Name)
	if err != nil {
		return Config{}, err
	}
	_, dm, err := llm.LoadConfig(config, lfm3gen.DepthArch.Name)
	if err != nil {
		return Config{}, err
	}
	checkpoint := sync.OnceValues(func() (string, error) {
		return chat.FetchWeights(ctx, s.Repo, log)
	})
	codecWeights := sync.OnceValues(func() (string, error) {
		return chat.Fetch(ctx, s.Repo, "audio_tokenizer/model.safetensors", log)
	})
	c := Config{Dir: src}
	// the tokenizer as its binary file (chat.PrepareTokenizer), not the checkpoint's text
	if c.Tokenizer, err = chat.PrepareTokenizer(ctx, s.Repo, "tokenizer.json", log); err != nil {
		return Config{}, err
	}
	// on Core AI, the exports models.yaml pins for the parts' slots, here or from a source: their
	// programs as they hold them, not as the recipe names them now (pinnedSpeech)
	pins, err := pinnedSpeech(ctx, s)
	if err != nil {
		return Config{}, err
	}
	c.Text, c.Depth, c.Codec = pins.text, pins.depth, pins.codec
	if c.Text == nil || c.Depth == "" || c.Codec == "" {
		if err := buildSpeech(ctx, &c, s, a, tm, config, codecConfig, checkpoint, codecWeights, log); err != nil {
			return Config{}, err
		}
	}
	d := dm.(*lfm3gen.Depth)
	names := append(llm.HostTables(tm), d.Feedback(), d.MaskEmbedding())
	for cb := range d.Codebooks {
		names = append(names, d.Table(cb))
	}
	slices.Sort(names)
	names = slices.Compact(names)
	if c.Weights, err = chat.Tables(ctx, filepath.Join(s.Dir, TablesFile), lfm3.Arch, names, checkpoint, log); err != nil {
		return Config{}, err
	}
	// a conversion reads the checkpoint into memory: give it back now
	debug.FreeOSMemory()
	return c, nil
}

// The slots of LFM3-Audio's Core AI exports (chat.Slots): the text model's two programs in one
// export, the depthformer's and the codec decoder's. The text model's pin applies to a run of
// no format nor cache of its own (Setup.Format, Setup.Cache): their programs, cache and tokens
// per call are the export's. The others' apply to every run.
const (
	TextSlot  = "text"
	DepthSlot = "depth"
	CodecSlot = "codec"
)

// speechPins are the programs of the exports models.yaml pins for a run of LFM3-Audio: the text
// model's manifests (by tokens per call, fewest first), the depthformer's and the codec
// decoder's programs; nil and "" for a part of no pin, or whose export no source has.
type speechPins struct {
	text         []string
	depth, codec string
}

// pinnedSpeech are the programs of the exports models.yaml pins for the slots of the run s
// (speechPins), each here or taken from a source. Nothing on another backend than Core AI.
func pinnedSpeech(ctx context.Context, s Setup) (speechPins, error) {
	var out speechPins
	m, _ := chat.Lookup(s.Name)
	if s.Backend != llm.BackendCoreAI || m.Kind != chat.KindSpeech {
		return out, nil
	}
	export := func(slot string) string {
		name, ok := chat.PinnedExport(m, slot)
		if !ok || strings.Contains(name, "/") {
			return ""
		}
		if p := filepath.Join(s.Dir, name); chat.Converted(ctx, p) {
			return p
		}
		return ""
	}
	if p := export(TextSlot); p != "" && s.Format == "" && s.Cache == 0 {
		paths, err := filepath.Glob(filepath.Join(p, "q*.parts.json"))
		if err != nil {
			return out, err
		}
		seq := func(p string) int {
			n, _ := strconv.Atoi(strings.TrimSuffix(strings.TrimPrefix(filepath.Base(p), "q"), ".parts.json"))
			return n
		}
		slices.SortFunc(paths, func(a, b string) int { return seq(a) - seq(b) })
		if len(paths) != 2 || seq(paths[0]) != 1 {
			return out, fmt.Errorf("speech: %s holds %d programs of the text model, not those of 1 token and of a chunk", p, len(paths))
		}
		out.text = paths
	}
	for _, part := range []struct {
		slot string
		path *string
	}{{DepthSlot, &out.depth}, {CodecSlot, &out.codec}} {
		if p := export(part.slot); p != "" {
			done, ok := cache.ReadDone(p + ".done")
			if !ok {
				return out, fmt.Errorf("speech: %s is not whole", p)
			}
			*part.path = done
		}
	}
	return out, nil
}

// buildSpeech converts the parts of LFM3-Audio c does not have yet (from pinned exports,
// pinnedSpeech) into s.Dir as the recipe says (ProgramsOf, its format and quant), or takes them
// from the shared layers, and sets them in c. The Core AI exports it converts record their slots
// and the values the recipe does not hold.
// hiddenOnly are the backends (program formats) whose text programs are made without the head
// (lfm3's hidden-out 2): backends.go fills it.
var hiddenOnly = map[string]bool{}

func buildSpeech(ctx context.Context, c *Config, s Setup, a *llm.Arch, tm llm.Model, config, codecConfig string, checkpoint, codecWeights func() (string, error), log io.Writer) error {
	pp, err := ProgramsOf(s.Name, s.Repo, s.Backend, s.Cache)
	if err != nil {
		return err
	}
	cache, seqs := pp.Cache, pp.Seqs
	// the text model's format: the definitions', else the recipe's (apple.convert or intel.convert
	// format), else the architecture's for a model of no recipe
	format := cmp.Or(s.Format, chat.RecipeValue(s.Name, s.Repo, s.Backend, "format"), a.DefaultFormatFor(tm, s.Backend))
	quant := chat.RecipeValue(s.Name, s.Repo, s.Backend, "quant")
	format = llm.GraphFormat(s.Backend, format) // no lookup tables on a graph NPU
	type prog struct {
		config  string
		weights func() (string, error)
		name    string
		p       chat.Program
		path    *string // where the part goes in c
	}
	// the text model's programs give h, the final hidden state, and the logits, or h alone where
	// the backend's are made without the head (hiddenOnly: the speech output reads no logits)
	hiddenOut, suffix := "1", ""
	if hiddenOnly[s.Backend] {
		hiddenOut, suffix = "2", "-h"
	}
	text := func(seq int) prog {
		return prog{config, checkpoint, pp.TextName(a.Rev(), format, seq) + suffix,
			chat.Program{Arch: lfm3.Arch.Name, Format: format, Quant: quant, Seq: seq, Cache: cache, Params: map[string]string{"hidden-out": hiddenOut}, Backend: s.Backend, Tokenizer: c.Tokenizer}, nil}
	}
	depth, codec := lfm3gen.DepthArch, lfm3gen.CodecArch
	var progs []prog
	if c.Text == nil {
		progs = append(progs, text(seqs[0]), text(seqs[1]))
	}
	if c.Depth == "" {
		progs = append(progs, prog{config, checkpoint, pp.DepthName(), chat.Program{Arch: depth.Name, Format: pp.DepthFormat, Backend: s.Backend,
			Record: map[string]any{"format": pp.DepthFormat}, Slot: DepthSlot}, &c.Depth})
	}
	if c.Codec == "" {
		progs = append(progs, prog{codecConfig, codecWeights, pp.CodecName(),
			chat.Program{Arch: codec.Name, Format: pp.CodecFormat, Params: map[string]string{"codec-frames": strconv.Itoa(pp.CodecFrames)}, Backend: s.Backend,
				Record: map[string]any{"format": pp.CodecFormat, "codec_frames": pp.CodecFrames}, Slot: CodecSlot}, &c.Codec})
	}
	if c.Text == nil && s.Backend == llm.BackendCoreAI {
		// the text model's two programs together, their parts of the same layers the functions
		// of one Core AI program: the weights once on the disk and on the Neural Engine
		var names []string
		var ps []chat.Program
		base := filepath.Join(s.Dir, strings.TrimSuffix(progs[0].name, fmt.Sprintf("-q%d", progs[0].p.Seq)))
		for _, p := range progs[:2] {
			name := fmt.Sprintf("q%d", p.p.Seq)
			names, ps, base = append(names, name), append(ps, p.p), base+"-"+name
		}
		ps[0].Record, ps[0].Slot = map[string]any{"format": format, "cache": cache, "seqs": slices.Clone(seqs)}, TextSlot
		weights := ""
		if !chat.Converted(ctx, base+".coreai") {
			if weights, err = checkpoint(); err != nil {
				return err
			}
		}
		if c.Text, err = chat.ConvertShared(ctx, config, weights, base, names, ps, log); err != nil {
			return err
		}
		progs = progs[2:]
	}
	for _, p := range progs {
		out, err := chat.ProgramFile(s.Dir, p.name, s.Backend)
		if err != nil {
			return err
		}
		weights := ""
		if !chat.Converted(ctx, out) {
			if weights, err = p.weights(); err != nil {
				return err
			}
		}
		path, err := chat.ConvertProgram(ctx, p.config, weights, out, p.p, log)
		if err != nil {
			return err
		}
		if p.path != nil {
			*p.path = path
		} else {
			c.Text = append(c.Text, path)
		}
	}
	return nil
}

func init() {
	// the Core AI exports of LFM3-Audio's TTS by slot, as a build names them (buildSpeech); none
	// for Supertonic, whose package registers its own
	chat.RegisterSlots(chat.KindSpeech, func(ctx context.Context, m chat.Model, chip string) (map[string]string, error) {
		if supertonic.IsModel(m) {
			return nil, nil
		}
		config, err := chat.Fetch(ctx, m.Source(), "config.json", nil)
		if err != nil {
			return nil, nil
		}
		a, tm, err := llm.LoadConfig(config, lfm3.Arch.Name)
		if err != nil {
			return nil, nil
		}
		if _, _, err := llm.LoadConfig(config, lfm3gen.DepthArch.Name); err != nil {
			return nil, nil // not LFM3-Audio
		}
		backend := llm.BackendCoreAI
		pp, err := ProgramsOf(m.Name, m.Source(), backend, 0)
		if err != nil {
			return nil, err
		}
		format := cmp.Or(chat.RecipeValue(m.Name, m.Source(), backend, "format"), a.DefaultFormatFor(tm, backend))
		text := strings.TrimSuffix(pp.TextName(a.Rev(), format, pp.Seqs[0]), fmt.Sprintf("-q%d", pp.Seqs[0]))
		for _, seq := range pp.Seqs {
			text += fmt.Sprintf("-q%d", seq)
		}
		return map[string]string{TextSlot: text + ".coreai", DepthSlot: pp.DepthName() + ".coreai", CodecSlot: pp.CodecName() + ".coreai"}, nil
	})
}
