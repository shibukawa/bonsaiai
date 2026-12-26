package chat

import (
	"cmp"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"maps"
	"os"
	"path/filepath"
	"runtime/debug"
	"slices"
	"strconv"
	"strings"
	"sync"

	"github.com/shibukawa/bonsaiai/internal/cache"
	devenv "github.com/shibukawa/bonsaiai/internal/dev"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/blocks"
	"github.com/shibukawa/bonsaiai/internal/llm/paged"
	"github.com/shibukawa/bonsaiai/internal/palette"
	"github.com/shibukawa/bonsaiai/internal/recipe"
	"github.com/shibukawa/bonsaiai/internal/tokenizer"
)

// DefaultContext is the longest cache the Neural Engine takes with 64 tokens per call in one
// piece: a tensor dimension goes up to llm.NeuralEngineMaxDim, and the key axis is the cache plus
// the tokens. It is the context of a model that cannot be split at its attention; one that can
// (Setup.Paged) gets the longest it was trained for.
const DefaultContext = llm.NeuralEngineMaxDim - prefillSeq

// PagedOff in Setup.Paged converts the model whole even when it can be split at its attention.
const PagedOff = -1

// prefillSeq is the tokens per call of the program that reads prompts, of a model in one piece:
// its key axis is the cache plus these (DefaultContext).
const prefillSeq = 64

// pagedPrefillSeq is that of a model split at its attention on the Neural Engine, which has no
// such bound. A call costs little more for more tokens up to about 128 (the weights are read once
// per call): on an M3, LFM3-1.7B reads 4K, 16K and 64K tokens in 3.9, 16.0 and 136 s with 128
// rather than 4.7, 25.2 and 160 s with 64, and 256 is no faster (docs/design/apple-neural-engine.md).
const pagedPrefillSeq = 128

// The values of Setup.Prefill (-prefill): whether a program of 64 tokens per call (128 for a
// model split at its attention) reads the prompts beside the one that generates.
const (
	// PrefillAuto has one unless the two programs' weights would not stay in the Neural Engine's
	// compile cache (compileCacheBytes), as Gemma 4 E4B's (2 × 3.26 GiB in lut6) do not: then
	// every start compiles them again (77 to 87 seconds on an M3) and every question pays 1 to 3
	// seconds of switching between them, while the one that generates alone starts in 4 seconds
	// and answers faster. It reads a long prompt 4.4 times slower (16K tokens in 183 seconds
	// against 42; docs/design/llm-engine.md)
	PrefillAuto = "auto"
	PrefillOn   = "on"  // always a program to read prompts
	PrefillOff  = "off" // never: the program that generates reads them
)

// The values of Setup.MTP (-mtp).
const (
	MTPAuto = "auto" // drafts from the multi-token prediction layer when the checkpoint has one
	MTPOff  = "off"  // drafts from the prompt alone
)

// mtpSeq is the tokens per call of the multi-token prediction layer's program: it reads the
// tokens the model kept in a call (up to Setup.Draft) and guesses from the last, then one at a
// time for the drafts after the first; the prompt in calls of as many.
const mtpSeq = 8

// routedMTPCache is the KV cache of the program of a multi-token prediction layer with experts
// of its own (Qwen4's): the positions it reads from where its drafts start, after which it
// starts anew from the last ones (mtpDrafter). On AMD's NPU the layer attending to the answer's
// rows alone guessed 0.67 and 0.90 of a Japanese text's and a Go program's tokens, to all the
// rows 0.71 and 0.94 (docs/design/llm-qwen.md).
const routedMTPCache = 1024

// mtpArch is the architecture of a model's multi-token prediction layer, "" for none: that of
// the arch with -mtp, when the checkpoint has its tensors. A program of the layer converted
// before in pdir says it has them, else the index of a checkpoint in several files (index: its
// path, "" for none) names them; else the checkpoint is downloaded to look (tables.go). The
// index spares a machine that takes what another converted from the sources the checkpoint's
// download (1.75 GB for Qwen3.5-0.8B, docs/design/distribution.md).
func mtpArch(config string, a *llm.Arch, pdir string, index func() string, checkpoint func() (string, error)) (string, error) {
	name := a.Name + "-mtp"
	ma, mm, err := llm.LoadConfig(config, name)
	if err != nil {
		return "", nil
	}
	if done, _ := filepath.Glob(filepath.Join(pdir, ma.Name+"*-last*.done")); len(done) > 0 {
		return name, nil
	}
	if p := index(); p != "" {
		if names, err := indexNames(p); err == nil {
			for t := range mm.Tensors() {
				if strings.HasPrefix(t, "mtp.") && strings.HasSuffix(t, "norm.weight") && !names[t] {
					return "", nil
				}
			}
			return name, nil
		}
	}
	weights, err := checkpoint()
	var nf *llm.NotFetchedError
	if errors.As(err, &nf) {
		// no checkpoint to look in (bonsaiai-dev models fetch --no-checkpoint): the layer the
		// config gives is taken as there, and its export looked for in the sources
		return name, nil
	}
	if err != nil {
		return "", err
	}
	w, err := llm.OpenWeights(weights, ma)
	if err != nil {
		return "", nil
	}
	defer w.Close()
	for t := range mm.Tensors() {
		if strings.HasPrefix(t, "mtp.") && strings.HasSuffix(t, "norm.weight") {
			if _, _, err := w.Get(t); err != nil {
				return "", nil
			}
		}
	}
	return name, nil
}

// indexNames are the tensors the index of a checkpoint in several files (its weight_map) names.
func indexNames(index string) (map[string]bool, error) {
	raw, err := os.ReadFile(index)
	if err != nil {
		return nil, err
	}
	var idx struct {
		WeightMap map[string]string `json:"weight_map"`
	}
	if err := json.Unmarshal(raw, &idx); err != nil {
		return nil, err
	}
	if len(idx.WeightMap) == 0 {
		return nil, fmt.Errorf("%s has no weight_map", index)
	}
	names := map[string]bool{}
	for n := range idx.WeightMap {
		names[n] = true
	}
	return names, nil
}

// compileCacheBytes is about what the Neural Engine's own cache of compiled programs holds
// (TierAuto), with some room to spare: on an M3 the two programs of Qwen3.5-2B (3.56 GiB in
// lut8) were compiled again at every start (4 to 5 minutes), one alone starts in 1.5 seconds
// (docs/design/llm-qwen.md). The cache is about 4 GiB.
var compileCacheBytes int64 = 7 << 29 // 3.5 GiB

// ChipLimits are what some chips' Neural Engines take less of (models.yaml chips, the definitions
// read: a run reads them, not the recipes).
var ChipLimits map[string]recipe.Chip

// chipRecipe is the machine's chip's entry of models.yaml chips: what its Neural Engine takes less
// of (the M1 Pro, Max and Ultra, with the same Neural Engine, are taken to be the M1; not
// measured). The zero recipe.Chip, everything taken, for another chip.
func chipRecipe() recipe.Chip { return ChipLimits[chipName()] }

// neuralEngineHold is what the machine's Neural Engine holds of the programs loaded together
// before every call slows down about 12 times, as if parts were loaded again on each, 0 for no
// such limit (apple.chips' hold_mib: 2.8 GiB on an M1). The programs are the same files on
// every chip, and a chip with a limit only loads fewer of them: the one that generates reads the
// prompts too (onePrograms).
var neuralEngineHold = func() int64 { return chipRecipe().Hold() }

// DefaultTiers is the --tier of bonsaiai-chat (chat, agent, serve): auto, a cache of 4096 to run on
// while a conversation is short when the model is in 4 bit tables, none otherwise (TierAuto).
const DefaultTiers = "auto"

// TierAuto in Setup.Tiers (Tiers("auto")) lets Prepare choose: a tier of 4096 for a model in
// 4 bit tables, none for 6 or 8 bits. The Neural Engine keeps its compiled programs in a cache
// of its own that holds about 4 GiB: four programs of LFM3-1.7B in lut4 (3.2 GiB) stay in it and
// load in a second each, four in lut6 (4.8 GiB) push each other out and every start compiles
// them anew, 17 seconds a part (docs/design/quantization.md); two in lut6 (2.4 GiB) stay.
const TierAuto = -1

// autoTiers is the choice TierAuto stands for, by the weight format and the backend: the cache
// that overflows is the Neural Engine's, so another NPU gets the tier whatever the format.
func autoTiers(format, backend string) []int {
	if llm.NeuralEngine(backend) && format != "lut4" {
		return nil
	}
	return []int{4096}
}

// Tiers parses a comma separated list of caches (Setup.Tiers); empty or "none" for none (an
// empty argument is hard to pass in some shells, PowerShell's).
func Tiers(s string) ([]int, error) {
	switch strings.TrimSpace(s) {
	case "auto":
		return []int{TierAuto}, nil
	case "none":
		return nil, nil
	}
	var out []int
	for _, f := range strings.Split(s, ",") {
		if f = strings.TrimSpace(f); f == "" {
			continue
		}
		n, err := strconv.Atoi(f)
		if err != nil || n <= 0 {
			return nil, fmt.Errorf("%q is not a positive number", f)
		}
		out = append(out, n)
	}
	return out, nil
}

// Setup says where the model is and how to get it.
type Setup struct {
	Dir string // holds the converted programs (ModelsDir/NAME)
	// Repo is the repository of the model's files (config.json, tokenizer.json,
	// model.safetensors), which are kept in RepoDir(Repo)
	Repo string
	// Arch is the structure to convert the model as (llm.Lookup), "" for the one config.json
	// says (Model.Arch: a distilled model whose model_type is a name of its own).
	Arch string
	// Name is what the API calls the model (Model.Name), "" for the repository's name.
	Name string
	// Context is the longest prompt and answer together; 0 for the longest the model was trained
	// for when it is split at its attention (Paged), else DefaultContext (an llm.Unpaged model's
	// own, Qwen3's 4096).
	Context int
	// Paged is the chunk length of a model split at its attention (llm.Options.Paged): a step
	// then costs in proportion to the tokens in the cache, and the cache's memory grows with the
	// conversation, so the context can be the model's longest. 0 for paged.DefaultChunk when the
	// model can be split, PagedOff for never. A model split at its attention has no tiers.
	Paged int
	// Shortest is the shortest chunk of the attention programs besides Paged's (llm.AddSmaller):
	// the host holds the cache in the shortest that covers the conversation, 1024, 2048, 4096...
	// up to Paged, as a call costs a fixed part and a part in proportion to its chunk. 0 for the
	// backend's (shortestChunk), PagedOff for none.
	Shortest int
	// Draft makes the program that generates take this many tokens per call instead of 1, for
	// checking the drafts of speculative decoding (Engine.Draft); 0 or 1 for none. It is one
	// program either way: the Neural Engine takes about 100 ms to switch between programs, so
	// generation runs on one.
	Draft int
	// MTP is MTPAuto (also for "") or MTPOff: whether the drafts come from the checkpoint's
	// multi-token prediction layer (Qwen3.5's mtp., -arch qwen35-mtp) as well as from the prompt,
	// when it has one and Draft is above 1. The programs of the model then also output their
	// final hidden states (hidden-out), which the layer reads.
	MTP string
	// Prefill is PrefillAuto (also for ""), PrefillOn or PrefillOff: whether a program of 64
	// tokens per call (128 split at its attention) reads the prompts, or the one that generates does (it must take several
	// tokens per call, Draft).
	Prefill string
	// Tiers are caches shorter than Context to run on while a conversation is short (Engine
	// tiers): the programs are converted for each, and a conversation moves up as it grows. A
	// step costs in proportion to the cache, whatever it holds.
	Tiers []int
	// Backend picks the device the programs are converted for and run on (llm.FindDevice): a
	// device backend (coreml, coreai, levelzero, openvino) or a program format (coreml, intel);
	// empty for BONSAIAI_BACKEND or the NPU found. coreai converts Core AI's programs (.aimodel, in
	// an export NAME.coreai beside the checkpoint) from the checkpoint, the parts of the same
	// layers of the programs of one cache as the functions of one (llm.ConvertAI).
	Backend string
	// Format is the weight format of the chat model's programs (llm.Options.Format); empty for the
	// architecture's for the backend (llm.Arch.DefaultFormatFor). The encoders stay in fp16.
	Format string
	// Codes is a directory of lookup tables and indices chosen against the activations
	// (tools/amd/gptq/q4_gptq.py, llm.Options.Codes) for the lutN weights it names; empty for none.
	// The programs' names carry a hash of its index (-gptq-HASH), so that other codes or none
	// convert anew.
	Codes string
	// CodesHash is the hash of the codes the definitions convert the model with (models.yaml's
	// codes, Run.Codes): the programs are named for them, as with Codes, so that a conversion with
	// them is taken from the sources; to convert here, Codes or CodesDir has them.
	CodesHash string
	// FormatFor gives some tensors another format than Format (llm.Options.FormatFor,
	// "SUBSTRING=FORMAT" entries, such as per_layer=lut8); the programs' names carry them.
	FormatFor []string
	// Drafter is the drafter the programs draft with (Run.Drafter, OWNER/NAME@COMMIT), in place
	// of the recipe's apple.convert drafter: a chip's own (models.yaml chips), which a Mac reads
	// without the recipes. "" for the recipe's.
	Drafter string
	// Experts is the format of the experts the host runs (Run.Experts: a plan of the recipe's
	// apple.experts in 2 and 3 bits, lowbitexperts.go), "" or ExpertsMXFP4 for the checkpoint's.
	Experts string
	Log     io.Writer
}

// TokenizerFiles are the files of an architecture's tokenizer in its checkpoint, the one
// tokenizer.Load reads first: PLaMo 3's tokenizer.jsonl and the thresholds of its
// tokenizer_config.json, every other model's tokenizer.json.
func TokenizerFiles(arch string) []string {
	switch arch {
	case "plamo3":
		return []string{"tokenizer.jsonl", "tokenizer_config.json"}
	case "qwen35moe":
		// the chat template tells Qwen3.6's format from Qwen3.5's (qwen36Template)
		return []string{"tokenizer.json", "chat_template.jinja"}
	}
	return []string{"tokenizer.json"}
}

// programDir is where the programs for a backend go in a model's directory: Core ML's and Core
// AI's exports next to the checkpoint (as the image models' exports), Intel's in intel/ and the
// Hexagon NPU's in qnn/, so that one directory serves all.
func programDir(dir, backend string) (string, error) {
	if llm.NeuralEngine(backend) {
		return dir, nil
	}
	d := filepath.Join(dir, backend)
	return d, os.MkdirAll(d, 0o755)
}

// programExt is the file name extension of a program for a backend. Core AI's programs are an
// export, a directory NAME.coreai (as the image models'): a program's model.aimodel or its parts
// and manifest model.parts.json (convert), or the programs of one cache together (convertShared).
func programExt(backend string) string {
	switch backend {
	case llm.BackendIntel:
		return ".xml"
	case llm.BackendCoreAI:
		return ".coreai"
	}
	return ".mlpackage"
}

// doneFile is the file that says the program or export out is whole (cache.WriteDone): NAME.done
// of a program NAME.mlpackage or NAME.xml, NAME.coreai.done of an export NAME.coreai (as the
// image models' exports).
func doneFile(out string) string {
	if filepath.Ext(out) == ".coreai" {
		return out + ".done"
	}
	return strings.TrimSuffix(out, filepath.Ext(out)) + ".done"
}

// targetName is what logs call the NPU the programs are for.
func targetName(backend string) string {
	if g, ok := llm.GraphNPUOf(backend); ok {
		return g.Name
	}
	return "the Neural Engine"
}

// Prepare makes the model ready in Dir: it downloads the checkpoint files that are missing from
// Hugging Face, and converts the programs that are missing, one of 1 token per call to generate
// and one of 64 to read prompts (128 for a model split at its attention on the Neural Engine,
// with the logits after the last token alone where the architecture can: -last), both with a
// cache of Context tokens, for the NPU found (Setup.Backend), named by the architecture, the
// weight format and the attention (lfm3-lut6-grouped-p8192-c262144-q8.mlpackage). It returns the Config that loads them.
//
// On Core AI, a run of the definitions' settings takes the exports models.yaml pins for its slots
// (chatslots.go) and reads its programs from them, not from the recipe: their names and what they
// hold are the export's. The recipe is read only when no pin applies or a pinned export is in no
// source, to convert as a build (buildChat).
func Prepare(ctx context.Context, s Setup) (Config, error) {
	switch s.Prefill {
	case "", PrefillAuto, PrefillOn, PrefillOff:
	default:
		return Config{}, fmt.Errorf("chat: -prefill %q is not auto, on or off", s.Prefill)
	}
	switch s.MTP {
	case "", MTPAuto, MTPOff:
	default:
		return Config{}, fmt.Errorf("chat: -mtp %q is not auto or off", s.MTP)
	}
	if err := os.MkdirAll(s.Dir, 0o755); err != nil {
		return Config{}, err
	}
	backend, err := llm.NativeFormat(ctx, s.Backend)
	if err != nil {
		return Config{}, err
	}
	if h := backendHooks[backend]; h.ready != nil {
		// the model ready another way for this backend, without its files (backends.go)
		if c, ok := h.ready(ctx, s, cmp.Or(s.Backend, llm.DeviceBackend(""), backend)); ok {
			return c, nil
		}
	}
	pdir, err := programDir(s.Dir, backend)
	if err != nil {
		return Config{}, err
	}
	src := RepoDir(s.Repo)
	if _, err := fetch(ctx, s.Repo, "config.json", s.Log); err != nil {
		return Config{}, err
	}
	c := Config{ModelConfig: filepath.Join(src, "config.json"), Weights: filepath.Join(src, "model.safetensors"), Name: cmp.Or(s.Name, repoName(s.Repo)), Backend: cmp.Or(s.Backend, llm.DeviceBackend(""), backend)}
	a, model, err := llm.LoadConfig(c.ModelConfig, s.Arch)
	if err != nil {
		return Config{}, err
	}
	_, hostExperts := model.(llm.HostRouted)
	if _, routed := model.(llm.Routed); routed && !hostExperts && !chipRecipe().TakesGatherND() {
		// the experts' program picks their scales with gather_nd, which the chip's Neural Engine
		// does not take (apple.chips' gather_nd: an M1's, docs/design/apple-neural-engine.md): refused
		// before the checkpoint downloads
		return Config{}, fmt.Errorf("chat: %s is a mixture of experts, which runs on an M2 or later, not on an %s's Neural Engine", c.Name, Chip())
	}
	// the tokenizer as its binary file (PrepareTokenizer: from the sources, or made here from
	// the checkpoint's), the files beside it as they are (Qwen3.6's chat template)
	files := TokenizerFiles(a.Name)
	for _, f := range files[1:] {
		if _, err := fetch(ctx, s.Repo, f, s.Log); err != nil {
			return Config{}, err
		}
	}
	if c.Tokenizer, err = PrepareTokenizer(ctx, s.Repo, files[0], s.Log); err != nil {
		return Config{}, err
	}
	// the checkpoint is downloaded only when a program or the tables are to be written from it:
	// what was converted runs without it (tables.go)
	checkpoint := sync.OnceValues(func() (string, error) {
		return FetchWeights(ctx, s.Repo, s.Log)
	})
	if hd, ok := model.(llm.HostDerived); ok {
		// the release's experts are not in the host's form (Qwen3.6's bf16, 64 GB): the
		// checkpoint is one derived from it a layer at a time (DerivedDir), not the release
		dir := DerivedDir(s.Repo)
		c.Weights = filepath.Join(dir, "model.safetensors")
		checkpoint = sync.OnceValues(func() (string, error) {
			// from the sources, else derived here and put in those written back to
			derive := func() error { return hd.Derive(ctx, s.Repo, dir, s.Log) }
			if err := SharedExport(ctx, DerivedKind, derivedKey(ctx, hd, modelNamed(c.Name), s.Repo), dir, s.Log, derive); err != nil {
				return "", err
			}
			return c.Weights, nil
		})
	}
	var lowbit *lowbitExperts
	if hostExperts {
		if lowbit, err = takeLowbit(ctx, s, modelNamed(c.Name)); err != nil {
			return Config{}, err
		}
		if lowbit == nil || !lowbit.here { // the MXFP4 pack: run, or the lowbit pack made from it
			if err := prepareHostExperts(ctx, modelNamed(c.Name), s.Repo, model, checkpoint, s.Log); err != nil {
				return Config{}, err
			}
		}
	}
	// the tables of rows the host computes from the tokens (Qwen4's n-gram table): an entry of
	// their own, not the derived checkpoint (NGramKind)
	if err := PrepareContextTables(ctx, modelNamed(c.Name), s.Log); err != nil {
		return Config{}, err
	}
	// the exports models.yaml pins for what this run is (its slots: the definitions' settings,
	// this machine's kind of chip), taken as they are, their programs read from them and not
	// computed from the recipe (takePinned); else built as the recipe says (buildChat)
	slots := slotsOfRun(s, backend)
	pinned := false
	if slots != nil {
		if pinned, err = takePinned(ctx, &c, s, a, model, pdir, slots); err != nil {
			return Config{}, err
		}
	}
	if !pinned {
		if err := buildChat(ctx, &c, s, a, model, backend, pdir, slots, checkpoint); err != nil {
			return Config{}, err
		}
	}
	shareOnce(pdir, s.Log)
	shareMade(ctx) // the exports split at their attention, their programs all added
	for _, e := range encoders {
		ea, _, err := llm.LoadConfig(c.ModelConfig, e.arch)
		if err != nil {
			continue // the checkpoint has no such encoder
		}
		for _, f := range e.files {
			if _, err := fetch(ctx, s.Repo, f, s.Log); err != nil {
				return Config{}, err
			}
		}
		out := filepath.Join(pdir, encoderName(e.arch, ea.Rev(), e.value)+programExt(backend))
		if backend == llm.BackendCoreAI {
			// the export models.yaml pins for its slot, when a source has it (pinnedEncoder)
			out = pinnedEncoder(ctx, modelNamed(c.Name), e.slot, pdir, out)
		}
		if !converted(ctx, out) {
			if err := llm.MayConvert(ctx, out); err != nil {
				return Config{}, err
			}
			if _, err := checkpoint(); err != nil {
				return Config{}, err
			}
		}
		path, err := convert(ctx, c.ModelConfig, c.Weights, out, program{backend: backend, arch: e.arch, format: "fp16", params: map[string]string{e.param: e.value},
			record: map[string]any{"format": "fp16", e.param: e.value}, slot: e.slot}, s.Log)
		if err != nil {
			return Config{}, err
		}
		*e.packages(&c) = []string{path}
	}
	if c.Weights, err = writeTables(ctx, s.Dir, a, model, checkpoint, s.Log, c.Rotated); err != nil {
		return Config{}, err
	}
	// A conversion reads the checkpoint into memory (2.4 GiB of PLaMo 3 Translate 2B left after
	// it): give it back now rather than as Go's scavenger does, a little at a time.
	debug.FreeOSMemory()
	if h := backendHooks[backend]; h.made != nil {
		if err := h.made(ctx, s, c); err != nil {
			return Config{}, err
		}
	}
	if lowbit != nil {
		if !lowbit.here {
			if err := makeLowbit(ctx, s, modelNamed(c.Name), model, c, lowbit); err != nil {
				return Config{}, err
			}
		}
		c.ExpertsPack = lowbit.pack
	}
	return c, nil
}

// sharesWeights reports whether the programs of a model run on the device backend (Config.Backend)
// share their weights on the Neural Engine: on Core AI the programs of one model's weights are
// functions of one program (internal/backend/coreai), which the Neural Engine holds once
// (LFM3-1.7B's two: 1.34 GiB against 2.56 GiB lowered apart, docs/design/apple-coreai.md).
func sharesWeights(device string) bool { return device == "coreai" }

// heldBytes is what a model's programs hold on the Neural Engine: tiers of the one that generates
// (gen bytes) and, unless one, of the one that reads prompts (read); once gen when they share
// their weights (the one that reads prompts has a part of the other's: sharesWeights).
func heldBytes(gen, read int64, tiers int, one, shared bool) int64 {
	if shared {
		return gen
	}
	held := int64(tiers) * gen
	if !one {
		held += int64(tiers) * read
	}
	return held
}

// onePrograms decides Setup.Prefill: whether the program that generates (of draft tokens per
// call) reads the prompts too, instead of a pair of programs for each of tiers cache lengths, and
// why. The one that reads prompts has the model's weights in format, or with kvOnly those of the
// layers that write the caches (llm.Options.KVOnly). Two are too many when they would not stay
// in the Neural Engine's compile cache (compileCacheBytes), or, with the others loaded beside
// them (bytes of weights), would hold more than the machine's Neural Engine holds before it slows
// down (neuralEngineHold, an M1's). Programs that share their weights (shared, sharesWeights)
// hold no more for the one that reads prompts, and Core AI keeps what it compiles in a cache of
// its own on the disk: they are never too many.
func onePrograms(model llm.Model, format, backend, prefill string, draft, tiers int, kvOnly, shared bool, others int64) (bool, string) {
	return oneProgramsHold(model, format, backend, prefill, draft, tiers, kvOnly, shared, others, neuralEngineHold())
}

// oneProgramsHold is onePrograms on a chip whose Neural Engine holds hold bytes before it slows
// down (0: no limit), as a build for another chip than this machine's computes it (Slots).
func oneProgramsHold(model llm.Model, format, backend, prefill string, draft, tiers int, kvOnly, shared bool, others, hold int64, formatFor ...string) (bool, string) {
	switch {
	case prefill == PrefillOff:
		return true, "prefill off (--prefill, or the model's definition for this machine's memory)"
	case prefill == PrefillOn || draft <= 1 || !llm.NeuralEngine(backend) || shared:
		return false, "" // reading prompts one token per call would be far slower; the cache is the Neural Engine's
	}
	gen, read := programBytes(model, format, kvOnly, formatFor...)
	total := heldBytes(gen, read, tiers, false, false)
	if hold > 0 && total+others > hold {
		why := fmt.Sprintf("%d programs would hold %.2f GiB on the Neural Engine", 2*tiers, float64(total)/(1<<30))
		if others > 0 {
			why += fmt.Sprintf(" with the %.2f GiB of the programs beside them", float64(others)/(1<<30))
		}
		return true, why + fmt.Sprintf(", over the %.1f GiB an M1 holds before every call slows down about 12 times", float64(hold)/(1<<30))
	}
	if total <= compileCacheBytes {
		return false, ""
	}
	return true, fmt.Sprintf("%d programs would hold %.2f GiB of weights, over the about %.1f GiB the Neural Engine keeps compiled, so every start would compile them again and every question switch between them", 2*tiers, float64(total)/(1<<30), float64(compileCacheBytes)/(1<<30))
}

// programBytes estimates the weights of a model's program that generates and of the one that
// reads prompts, in format (formatFor's rules for some tensors, llm.Options.FormatFor); with
// kvOnly the latter has only the layers that write the caches and no output layer.
func programBytes(model llm.Model, format string, kvOnly bool, formatFor ...string) (gen, read int64) {
	pre, layers, post := estimate(model, format, formatFor...)
	n := len(layers) // the layers of the program that reads prompts
	if kvOnly {
		n = model.(llm.CacheWriters).CacheLayers()
	}
	gen, read = pre+post, pre
	if !kvOnly {
		read += post
	}
	for i, l := range layers {
		gen += l
		if i < n {
			read += l
		}
	}
	return gen, read
}

// estimate is llm.EstimateBytes with the converter's defaults and the weights in format.
func estimate(model llm.Model, format string, formatFor ...string) (pre int64, layers []int64, post int64) {
	var o llm.Options
	set := llm.BindFlags(flag.NewFlagSet("", flag.ContinueOnError), &o, "")
	set()
	o.Format, o.FormatFor = format, formatFor
	return llm.EstimateBytes(model, o)
}

// besideBytes estimates the weights of the programs Prepare converts beside a model's and the
// engine loads with them: the multi-token prediction layer's (arch mtp, "" for none, in format or
// its default) and the encoders' of a multimodal checkpoint (fp16).
func besideBytes(config, mtp, format, backend string) int64 {
	var n int64
	add := func(m llm.Model, f string) {
		pre, layers, post := estimate(m, f)
		n += pre + post
		for _, l := range layers {
			n += l
		}
	}
	if mtp != "" {
		if ma, mm, err := llm.LoadConfig(config, mtp); err == nil {
			add(mm, cmp.Or(format, ma.DefaultFormatFor(mm, backend)))
		}
	}
	for _, e := range encoders {
		if _, em, err := llm.LoadConfig(config, e.arch); err == nil {
			add(em, "fp16")
		}
	}
	return n
}

// shortestChunk is the shortest chunk of the attention programs of a model split at its attention
// besides its own (Setup.Shortest; llm.AddSmaller), 0 for none: want, else the backend's. On an
// M3's Neural Engine with Core AI and LFM3-1.7B, a call over a chunk of 1024 took 0.50 ms a
// layer, 2048 0.63, 4096 0.93 and 8192 1.49: a conversation of 150 tokens went from 44.1 to 53.7
// tokens a second. Core ML puts the attention of 8 tokens a call over chunks under 4096 on the
// CPU (the chain leaves such a program out), so it starts at 4096: 42.4 to 47.9. Intel's NPU is
// not measured; the Hexagon NPU from 512 (docs/design/llm-engine.md).
func shortestChunk(backend string, want int) int {
	switch {
	case want == PagedOff:
		return 0
	case want > 0:
		return want
	case backend == llm.BackendCoreAI:
		return 1024
	case backend == "" || backend == llm.BackendCoreML:
		return 4096
	}
	g, _ := llm.GraphNPUOf(backend) // (llm/backends.go)
	return g.ShortestChunk
}

// wholeLayerBytes is the most bytes of keys and values a layer of a whole program's caches holds
// (wholeTiers): a call copies all of them into Core AI's arrays and attends over them. On an M3's
// Neural Engine with Core AI, LFM3-1.7B (8 kv heads of 64, 2 KiB a position) generated 64, 62, 59
// and 52 tokens a second whole with caches of 512 to 4096 against 55 split at its attention, and
// Qwen3-0.6B (8 of 128, 4 KiB) 68, 53, 35 and 20 against 34 to 40: both even at about 4 MiB a
// layer (docs/design/apple-coreai.md).
const wholeLayerBytes = 4 << 20

// wholeHold is the most weights the whole program and those split at their attention hold on
// the Neural Engine together (wholeTiers): each has its own Core AI programs (in one with the
// others, or with a whole program of another cache, a whole program ran at half its speed,
// docs/design/apple-coreai.md). An M1 slows down about 12 times past 2.9 GiB (docs/design/apple-neural-engine.md).
const wholeHold = 5 << 29 // 2.5 GiB

// minRingTier is the shortest context worth programs of their own (ringTiers): a conversation
// passes a shorter one at once.
const minRingTier = 256

// ringTiers is the context of the programs that a model whose other layers attend over a window
// (llm.Windowed) runs on with Core AI while the conversation is short, before it moves to the
// ones of the model's context (decode.Session.Migrate): a quarter of the window, when that is
// minRingTier at least. A program is given its window layers' caches whole at every call, rings
// of the window in the programs of the model's context: PLaMo 3 Translate 2B's 21 rings of 2048
// are 84 MiB, and a step of them 76 ms on an M1 where the same programs for a context of 512
// (21 MiB of caches) take 52 (docs/design/llm-engine.md). They are split at the attention as the
// others and functions of the same Core AI programs, so the weights are held once. None for a
// model without a window, or with a short one (Gemma 4's 512: a context of 256 runs no faster).
func ringTiers(model llm.Model) []int {
	w, ok := model.(llm.Windowed)
	if _, paged := model.(llm.Paged); !ok || !paged {
		return nil
	}
	if c := w.RingWindow() / 4; c >= minRingTier {
		return []int{c}
	}
	return nil
}

// wholeSlower reports whether this machine runs the whole program slower than the one split at
// its attention, so that a model has no whole programs (wholeTiers): an M1's. Its Neural Engine
// takes the caches a whole program is given at each call more slowly than an M3's: LFM3-1.7B
// with a whole program of 2048 generated 33.6 and 37.0 tokens a second (a call 36 ms, the caches
// of 27 MiB among it) where the split programs alone, their attention over chunks of 1024,
// generated 39.9 and 43.6 (31 ms), the same drafts kept (docs/design/apple-coreai.md). The split
// programs alone also hold the weights once (1.4 against 2.6 GiB, under what an M1 holds at full
// speed, neuralEngineHold) and compile in half the time. apple.chips' whole: false says it.
var wholeSlower = func() bool { return !chipRecipe().WholePrograms() }

// wholeTiers is the cache of the whole program (its caches inside, none of its attention on the
// host) a model split at its attention runs on with Core AI while the conversation is short,
// before it moves to the one split at its attention (decode.Session.Migrate): the longest of 512,
// 1024, 2048 and 4096 whose keys and values a layer are at most wholeLayerBytes. None for a model
// whose weights (gen bytes) twice are over wholeHold, and none on an M1 (wholeSlower).
func wholeTiers(model llm.Model, gen int64) []int { return wholeTiersOn(model, gen, wholeSlower()) }

// wholeTiersOn is wholeTiers on a chip that runs whole programs slower (slow) or not, as a build
// for another chip than this machine's computes it (Slots).
func wholeTiersOn(model llm.Model, gen int64, slow bool) []int {
	pm, ok := model.(llm.Paged)
	if !ok || 2*gen > wholeHold || len(pm.PagedLayers()) == 0 || slow {
		return nil
	}
	sh := pm.PagedShape()
	row := 2 * 2 * sh.KVHeads * sh.HeadDim // fp16 keys and values of a position
	longest := 0
	for _, c := range []int{512, 1024, 2048, 4096} {
		if row > 0 && c*row <= wholeLayerBytes {
			longest = c
		}
	}
	if longest == 0 {
		return nil
	}
	return []int{longest}
}

// wholeLayers is the most layers a part of a Core AI whole program (its caches inside, the
// shorter caches' beside the programs split at the attention) holds: the recipe's
// apple.convert.whole_layers of the model, 0 (as its weights allow) without one. The M3 refused
// Qwen3.5-0.8B's whole program of 24 layers, and of 12, from h15g programs (ANEProgramCreate 0x13)
// and took those of 8 (docs/known-issues.md)
func wholeLayers(name string) int {
	conv, by, err := AppleConvert(name)
	if err != nil {
		return 0
	}
	if _, ok := conv["whole_layers"]; !ok {
		return 0
	}
	n, err := conv.Int(by, "whole_layers")
	if err != nil {
		return 0
	}
	return n
}

// pagedChunk is the chunk length to split the model at its attention with (Setup.Paged), 0 for
// none: the model must be Paged (LFM3 and its VL, Audio and Omni checkpoints, Gemma 4), on any
// NPU, and an Unpaged one (Qwen3) is split only when Setup.Paged asks, but with Core AI, where it
// runs faster split (with the attention over shorter chunks, shortestChunk; docs/design/llm-engine.md).
func pagedChunk(model llm.Model, want int, backend string) int {
	pm, ok := model.(llm.Paged)
	if !ok || want < 0 || len(pm.PagedLayers()) == 0 {
		return 0
	}
	if _, whole := model.(llm.Unpaged); whole && want == 0 && backend != llm.BackendCoreAI {
		return 0 // split only when told (Qwen3)
	}
	return cmp.Or(want, paged.DefaultChunk)
}

// encoders are the programs of the multimodal checkpoints besides the text model, converted when
// config.json has them: LFM3-VL's and LFM3-Omni's vision encoder for one image size (an image is
// stretched to it), LFM3-Audio's and LFM3-Omni's audio encoder for clips of up to 30 seconds. They
// stay in fp16 as bonsaiai-dev convert's examples convert them (docs/design/llm-models.md); files are
// what else of the repository they read.
var encoders = []struct {
	// slot is the encoder's Core AI export's slot (Slots): the same on every chip and form
	arch, param, value, slot string
	files                    []string
	packages                 func(*Config) *[]string
}{
	{"lfm3-vision", "image", "512x512", "vision", []string{"processor_config.json"}, func(c *Config) *[]string { return &c.Vision }},
	{"lfm3-audio-encoder", "frames", "3000", "audio", nil, func(c *Config) *[]string { return &c.Audio }},
}

// program is what convert writes: the program of arch (empty: the one config.json names) for
// backend (llm.Options.Backend) with the weights in format (empty: the architecture's default for
// the backend) and the architecture's own settings in params; seq tokens per call, in parts (0:
// one) and with a KV cache of cache tokens (0: none).
type program struct {
	backend           string
	arch, format      string
	params            map[string]string
	seq, parts, cache int
	maxLayers         int      // llm.AIProgram.MaxLayers
	paged             int      // llm.Options.Paged
	lastRow           bool     // llm.Options.LastRow
	hidden            bool     // llm.Options.Hidden (omit lm_head; CPU DraftScan scores h)
	kvOnly            bool     // llm.Options.KVOnly
	codes             string   // llm.Options.Codes
	tokenizer         string   // the tokenizer, for a backend's hook (backendHook.converted)
	quant             string   // llm.Options.Quant of a lookup table format on the Neural Engine ("": kmeans-minmax)
	recipeFor         []string // the recipe's rules of llm.Options.FormatFor, ahead of formatFor's
	formatFor         []string // llm.Options.FormatFor
	headRows          []int32  // llm.Options.HeadRows, listed in a Core AI export (draftVocabFile)
	// packExperts: the experts the program's parts run on the host go in its export as a pack
	// (llm.PackExperts: a multi-token prediction layer's own, Qwen4's)
	packExperts bool
	// scanVocab: the tokenizer whose draft vocabulary (draftVocab; every token when that is no
	// part of it) a program without its output layer (hidden) is scored over on the CPU, the
	// rows' index written into its export with their list (DraftScan, draftVocabFile): of a model
	// whose output layer is not in the host's tables (Qwen4's, not tied to its embeddings). ""
	// for none. Read when the program is converted, not when its name is computed (a slot's:
	// chatSlots has no tokenizer)
	scanVocab string
	// record are the values a Core AI export of the program records in its build (llm.AddBuild)
	// beyond the recipe's, and slot its slot ("" for the one slotOf finds): written before its
	// mark when it is converted here, not when it is taken from a source
	record map[string]any
	slot   string
}

// encoderName is the name of an encoder's program (its export's on Core AI, without .coreai) of
// architecture arch of revision rev for value of its setting (512x512, 3000).
func encoderName(arch, rev, value string) string { return fmt.Sprintf("%s%s-%s", arch, rev, value) }

// recordBuild records in the Core AI export out what its program p took beyond the recipe's
// values (p.record) and its slot (p.slot), before its mark completes the record (llm.AddBuild).
func recordBuild(out string, p program) error {
	if len(p.record) == 0 && p.slot == "" {
		return nil
	}
	return llm.AddBuild(out, func(b *llm.Build) {
		for k, v := range p.record {
			b.SetConvert(k, v)
		}
		if p.slot != "" {
			b.Slot = p.slot
		}
	})
}

// CodesDir is where Prepare looks for the codes of a hash (Setup.CodesHash) in a model's
// directory: codes-HASH beside its programs.
func CodesDir(dir, hash string) string { return filepath.Join(dir, "codes-"+hash) }

// codesHash names a codes directory (llm.Options.Codes) by its index.json: the first 8 hex
// digits of its SHA-256. The index has each weight's key, a hash of its values.
func codesHash(dir string) (string, error) {
	b, err := os.ReadFile(filepath.Join(dir, "index.json"))
	if err != nil {
		return "", fmt.Errorf("chat: -codes: %w", err)
	}
	h := sha256.Sum256(b)
	return hex.EncodeToString(h[:4]), nil
}

// convert writes the program of the model (config.json and the checkpoint) unless it is there,
// and returns its path. NAME.done, written last, holds the path (relative to it, cache.WriteDone), so that a conversion cut off is
// done again.
func convert(ctx context.Context, config, weights, out string, p program, log io.Writer) (string, error) {
	done := doneFile(out)
	if p.backend == llm.BackendCoreAI {
		converted(ctx, out) // from the shared layers when one has it
	}
	if p, ok := cache.ReadDone(done); ok {
		return p, nil
	}
	if err := llm.MayConvert(ctx, out); err != nil {
		return "", err
	}
	if llm.Starting != nil {
		llm.Starting(ctx, out) // the model its build record is of (folders some models share)
	}
	unlock, err := cache.Lock(ctx, out, filepath.Base(out), log)
	if err != nil {
		return "", err
	}
	defer unlock()
	if p, ok := cache.ReadDone(done); ok { // another process converted it meanwhile
		return p, nil
	}
	if err := ctx.Err(); err != nil {
		return "", err
	}
	a, model, err := llm.LoadConfig(config, p.arch)
	if err != nil {
		return "", err
	}
	w, err := llm.OpenWeights(weights, a)
	if err != nil {
		return "", err
	}
	defer w.Close()
	opts, err := programOptions(a, model, p)
	if err != nil {
		return "", err
	}
	npu := targetName(p.backend)
	switch {
	case p.paged > 0:
		fmt.Fprintf(log, "converting %s for %s (split at its attention, a context of %d held by the host in chunks of %d, %d per call, %s); this takes a few minutes\n", filepath.Base(out), npu, p.cache, p.paged, p.seq, opts.Format)
	case p.cache > 0:
		fmt.Fprintf(log, "converting %s for %s (cache %d, %d per call, %s); this takes a minute or two\n", filepath.Base(out), npu, p.cache, p.seq, opts.Format)
	case p.seq > 0:
		fmt.Fprintf(log, "converting %s for %s (%d tokens, %s); this takes a minute or two\n", filepath.Base(out), npu, p.seq, opts.Format)
	default:
		fmt.Fprintf(log, "converting %s for %s (%s); this takes a minute or two\n", filepath.Base(out), npu, opts.Format)
	}
	var codes *palette.Codes
	hits := 0
	if p.codes != "" {
		if codes, err = blocks.LoadCodes(p.codes); err != nil {
			return "", err
		}
		hits = codes.Hits()
	}
	dst := out
	if p.backend == llm.BackendCoreAI { // an export: its program, or its parts and manifest, inside
		if err := freshDir(out); err != nil {
			return "", err
		}
		dst = filepath.Join(out, "model.aimodel")
	}
	path, err := llm.Convert(a, model, w, dst, "any", p.parts, opts, log)
	if err != nil {
		return "", err
	}
	if p.packExperts {
		if err := llm.PackExperts(path); err != nil {
			return "", err
		}
	}
	if p.scanVocab != "" {
		tok, err := tokenizer.Load(p.scanVocab)
		if err != nil {
			return "", err
		}
		rows := draftVocab(tok)
		if rows == nil {
			rows = make([]int32, tok.VocabSize())
			for i := range rows {
				rows[i] = int32(i)
			}
		}
		if err := writeDraftScan(out, model, w, rows); err != nil {
			return "", err
		}
	}
	if codes != nil && log != nil {
		fmt.Fprintf(log, "-codes: %d weights took the chosen tables (%d in %s)\n", codes.Hits()-hits, codes.Len(), p.codes)
	}
	if h := backendHooks[p.backend]; h.converted != nil && p.tokenizer != "" { // a chat model's programs
		if err := h.converted(ctx, p.tokenizer, out, model, w, opts, log); err != nil {
			return "", err
		}
	}
	if len(p.headRows) > 0 {
		if p.backend != llm.BackendCoreAI {
			return "", fmt.Errorf("chat: a part of the vocabulary is listed in a Core AI export alone")
		}
		if err := writeDraftVocab(out, p.headRows); err != nil {
			return "", err
		}
	}
	if p.backend == llm.BackendCoreAI {
		if err := recordBuild(out, p); err != nil {
			return "", err
		}
	}
	if err := cache.WriteDone(done, path); err != nil {
		return "", err
	}
	if p.backend == llm.BackendCoreAI {
		shareExport(ctx, out, p.paged > 0)
	}
	return path, nil
}

// programOptions are the converter's options for p: its defaults and the architecture's format,
// with the table fitting that keeps LFM3's answers as they were on the Neural Engine (also used
// for the embedding model); the integer formats keep the converter's scale search.
func programOptions(a *llm.Arch, model llm.Model, p program) (llm.Options, error) {
	fs := flag.NewFlagSet("", flag.ContinueOnError)
	var opts llm.Options
	set := llm.BindFlags(fs, &opts, "")
	if err := fs.Parse(nil); err != nil {
		return opts, err
	}
	set()
	opts.Backend = p.backend
	opts.Format = cmp.Or(p.format, a.DefaultFormatFor(model, p.backend))
	if llm.NeuralEngine(p.backend) && !strings.HasPrefix(opts.Format, "int") {
		opts.Quant = cmp.Or(p.quant, "kmeans-minmax") // the recipe's (quant), else for a model of none
	}
	opts.Seq, opts.Cache, opts.Paged, opts.LastRow, opts.Hidden, opts.KVOnly = p.seq, p.cache, p.paged, p.lastRow, p.hidden, p.kvOnly
	opts.Codes, opts.FormatFor, opts.HeadRows = p.codes, append(slices.Clip(p.recipeFor), p.formatFor...), p.headRows
	for k, v := range p.params {
		opts.Params[k] = v
	}
	return opts, nil
}

// convertShared writes the programs ps of one model for Core AI together (llm.ConvertAI) into the
// export base.coreai, the parts of the same layers as the functions of one Core AI program
// model.partK.aimodel and each program's manifest NAME.parts.json (names[i]), unless they are
// there, and returns the manifests' paths. base.coreai.done, written last, says they are; a
// conversion cut off is done again, as a whole since the programs share files.
func convertShared(ctx context.Context, config, weights, base string, names []string, ps []program, log io.Writer) ([]string, error) {
	export := base + programExt(llm.BackendCoreAI)
	done := doneFile(export)
	manifests := make([]string, len(names))
	for i, n := range names {
		manifests[i] = filepath.Join(export, n+".parts.json")
	}
	converted(ctx, export) // from the shared layers when one has it
	if _, ok := cache.ReadDone(done); ok {
		return manifests, nil
	}
	if err := llm.MayConvert(ctx, export); err != nil {
		return nil, err
	}
	if llm.Starting != nil {
		llm.Starting(ctx, export) // the model its build record is of (folders some models share)
	}
	unlock, err := cache.Lock(ctx, export, filepath.Base(export), log)
	if err != nil {
		return nil, err
	}
	defer unlock()
	if _, ok := cache.ReadDone(done); ok { // another process converted them meanwhile
		return manifests, nil
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	a, model, err := llm.LoadConfig(config, ps[0].arch)
	if err != nil {
		return nil, err
	}
	w, err := llm.OpenWeights(weights, a)
	if err != nil {
		return nil, err
	}
	defer w.Close()
	if err := freshDir(export); err != nil {
		return nil, err
	}
	var progs []llm.AIProgram
	for i, p := range ps {
		opts, err := programOptions(a, model, p)
		if err != nil {
			return nil, err
		}
		progs = append(progs, llm.AIProgram{Out: filepath.Join(export, names[i]), Name: names[i], Parts: p.parts, MaxLayers: p.maxLayers, Options: opts})
	}
	p := ps[0]
	if p.paged > 0 {
		fmt.Fprintf(log, "converting %s for the Neural Engine (Core AI, %s; split at its attention, a context of %d held by the host in chunks of %d, %s per call); this takes a few minutes\n", filepath.Base(export), progs[0].Options.Format, p.cache, p.paged, strings.Join(names, " and "))
	} else {
		fmt.Fprintf(log, "converting %s for the Neural Engine (Core AI, %s; cache %d, %s per call); this takes a few minutes\n", filepath.Base(export), progs[0].Options.Format, p.cache, strings.Join(names, " and "))
	}
	paths, err := llm.ConvertAI(a, model, w, filepath.Join(export, "model"), "any", progs, log)
	if err != nil {
		return nil, err
	}
	if err := recordBuild(export, ps[0]); err != nil {
		return nil, err
	}
	if err := cache.WriteDone(done, paths[0]); err != nil {
		return nil, err
	}
	// paged when any program is: the first (the shortest cache) may be whole while the longer
	// ones are split at their attention, and AddSmaller changes their manifests after this
	paged := false
	for _, p := range ps {
		paged = paged || p.paged > 0
	}
	shareExport(ctx, export, paged)
	return paths, nil
}

// freshDir makes dir an empty directory: what a conversion cut off left in an export is removed.
func freshDir(dir string) error {
	if err := os.RemoveAll(dir); err != nil {
		return err
	}
	return os.MkdirAll(dir, 0o755)
}

// repoName is a repository's name: NAME of OWNER/NAME or OWNER/NAME@REVISION.
func repoName(repo string) string {
	repo, _, _ = strings.Cut(repo, "@")
	return filepath.Base(repo)
}

// DerivedKind is the kind of entry of a checkpoint derived from a release (llm.HostDerived), which
// the sources hold as they hold a conversion: a machine that runs the model fetches it in place of
// the release it is derived from.
const DerivedKind = "derived"

// derivedVersion is the version of what llm.HostDerived's Derive writes (Qwen3.6's experts in
// MXFP4), part of the derived checkpoint's key: bumped by hand when what it writes changes.
const derivedVersion = 1

// derivedKey is the key of the checkpoint itself derived from model m's release repo: derivedRecipe
// and the version of the model's own derivation (llm.DeriveVersioned), which the keys made from
// derivedRecipe (the experts' packs, the n-gram table) do not take, as what they are made from is
// the same.
func derivedKey(ctx context.Context, hd llm.HostDerived, m Model, repo string) map[string]string {
	r := derivedRecipe(ctx, m, repo)
	if dv, ok := hd.(llm.DeriveVersioned); ok && r != nil && dv.DeriveVersion() > 0 {
		r["derive"] = fmt.Sprint(dv.DeriveVersion())
	}
	return r
}

// derivedRecipe is the key of the checkpoint derived from model m's release repo: the model, the
// release's repository and commit (and the SHA-256 the definitions pin) and derivedVersion. nil
// when the commit is not known (nothing is looked for: it is derived here).
func derivedRecipe(ctx context.Context, m Model, repo string) map[string]string {
	if m.Repo == "" {
		m.Repo = repo
	}
	commit := sourceCommit(ctx, m)
	if commit == "" {
		return nil
	}
	base, _, _ := strings.Cut(repo, "@")
	r := map[string]string{"model": m.Name, "source": base, "commit": commit, "derived": fmt.Sprint(derivedVersion)}
	for f, d := range m.SHA256 {
		r["sha256:"+f] = strings.ToLower(d)
	}
	return r
}

// DerivedDir is where the checkpoint derived from repo's release goes (llm.HostDerived): the
// cache's derived/OWNER/NAME (with @REVISION when there is one).
func DerivedDir(repo string) string {
	return cache.Sub("derived", filepath.FromSlash(repo))
}

// rotatable reports whether a's model can be built rotated (llm.RotateParam): the architecture
// has the setting, the model's Rotation holds (not a mixture of experts) and its hidden size has a
// Hadamard block of 64 or more.
func rotatable(a *llm.Arch, model llm.Model) bool {
	has := false
	for _, p := range a.Params {
		has = has || p.Name == llm.RotateParam
	}
	r, ok := model.(llm.Rotator)
	if !has || !ok {
		return false
	}
	rot, err := r.Rotation()
	if err != nil {
		return false
	}
	_, err = llm.Unrotate(rot.Dim, llm.RotationSeed) // a hidden size with a Hadamard block of 64
	return err == nil
}

// chatProg is a program of a chat model Prepare converts for each cache: its tokens per call,
// its parts (0: as many as the target's size takes), the most layers of a Core AI part (0: as
// its weights allow), and whether it computes the logits after the last token alone or only
// writes the caches.
type chatProg struct {
	seq, parts, maxLayers int
	lastRow, kvOnly       bool
}

// tierProgs are the programs of one cache: each one's file without its extension, function name
// (Core AI) and settings, and the export of them together (Core AI, base.coreai).
type tierProgs struct {
	outs, names []string
	ps          []program
	base        string
}

// chipLimits are what a chip's Neural Engine takes less of, which change the programs Prepare
// converts: the most weights it holds before it slows down (neuralEngineHold, 0 for no limit),
// and whether it runs whole programs slower than those split at their attention (wholeSlower).
type chipLimits struct {
	hold      int64
	wholeSlow bool
}

// limitsHere are this machine's chipLimits.
func limitsHere() chipLimits { return chipLimits{hold: neuralEngineHold(), wholeSlow: wholeSlower()} }

// chatPlan is what Prepare converts of a chat model, as a build computes it from the setup, the
// recipe (model-recipes.yaml: format, quant, format_for, mtp_format) and the chip's limits: the
// programs of each cache and their exports, and the multi-token prediction layer's. Only the
// build path computes it (buildChat); a run of pinned exports reads them instead (takePinned).
type chatPlan struct {
	format, quant string
	recipeFor     []string
	// codes is the directory of the codes the programs are converted with ("" for none, or
	// not here yet), codesHash their hash ("" for none)
	codes, codesHash string
	rotated          bool
	chunk, context   int
	// caches are the shorter caches (tiers) the programs are converted for besides context
	caches []int
	// one says the program that generates reads the prompts too (Setup.Prefill)
	one    bool
	hybrid bool
	tps    []tierProgs
	// all are every tier's programs, of a model split at its attention with tiers on Core AI
	// (hybrid): one export
	all tierProgs
	// mtp is the multi-token prediction layer's architecture ("" for none), mout its program
	// (or export) and p its settings
	mtp  string
	mout string
	mp   program
	// drafter is the block drafter's export (nil for none, dflashbuild.go)
	drafter *drafterPlan
}

// exports are the Core AI exports of the plan's programs of the model, by their names relative
// to the programs' folder: those of the caches (one, of a model split at its attention with
// tiers; else one a cache, the longest last), the multi-token prediction layer's and the block
// drafter's ("" for none).
func (p *chatPlan) exports() (model []string, mtp, drafter string) {
	if p.hybrid {
		model = []string{filepath.Base(p.all.base) + programExt(llm.BackendCoreAI)}
	} else {
		for _, tp := range p.tps {
			model = append(model, filepath.Base(tp.base)+programExt(llm.BackendCoreAI))
		}
	}
	if p.mout != "" {
		mtp = filepath.Base(p.mout)
	}
	if p.drafter != nil {
		drafter = filepath.Base(p.drafter.out)
	}
	return model, mtp, drafter
}

// planChat computes the programs Prepare converts of the model (a, model; c's config.json and
// tokenizer) for backend into pdir on a chip of limits lim, by their names: what the programs
// are, the format always (a change of the defaults, LFM3 to lut6 and the grouped attention in
// 2026-11, must convert anew instead of loading what an earlier version wrote) and the attention
// where the architecture has the setting. It converts nothing; checkpoint is read only to tell
// whether the checkpoint has a multi-token prediction layer (mtpArch). It logs to s.Log what the
// choices leave out.
func planChat(ctx context.Context, s Setup, c Config, a *llm.Arch, model llm.Model, backend, pdir string, lim chipLimits, checkpoint func() (string, error)) (*chatPlan, error) {
	if _, routed := model.(llm.Routed); routed && s.Draft > 1 {
		// a call's experts run row by row (llm.Routed): checking 7 drafts costs 8 rows of them,
		// for the few a model accepts (LFM2-8B-A1B: 13 of 95, 2.3 tokens/s against 15). A model
		// whose experts the host runs may check a few, as its recipe's routed_draft says
		// (apple.convert; none gives it now: Qwen4-35B-A3B's state the host replays,
		// llm.StateReplayer, but its prose was slower): a call without a draft runs its experts on
		// its row alone (chain's stepRows)
		d := 1
		if _, host := model.(llm.HostRouted); host {
			// (a number of the recipe's: RecipeValue reads strings alone)
			v := RecipeInt(s.Name, s.Repo, backend, "routed_draft", 1)
			if dv, err := strconv.Atoi(devenv.Value("routed.draft")); err == nil {
				v = dv
			}
			d = max(v, 1)
		}
		s.Draft = min(s.Draft, d)
	}
	p := &chatPlan{}
	// the format: the definitions' (settings), else the recipe's (apple.convert or intel.convert:
	// RecipeValue), else the architecture's, for a model of no recipe
	format := cmp.Or(s.Format, RecipeValue(s.Name, s.Repo, backend, "format"), a.DefaultFormatFor(model, backend))
	// what the recipe's conversion takes beside the format, not in the programs' names (the
	// values are the ones the code took before them): the tables' fitting, and rules of formats
	// for some tensors ahead of those asked for (Setup.FormatFor, in the names)
	quant, recipeFor := RecipeValue(s.Name, s.Repo, backend, "quant"), RecipeList(s.Name, s.Repo, backend, "format_for")
	p.format, p.quant, p.recipeFor = format, quant, recipeFor
	// the rules the programs' weights are written with, for the estimates of what they hold
	formatFor := append(slices.Clip(recipeFor), s.FormatFor...)
	kind := a.Name + a.Rev() + "-" + format
	if devenv.On("moe.parallel-shared") && a.Name == "qwen35moe" {
		kind += "-ps"
	}
	if attn := a.Param(llm.Options{}, "attn"); attn != "" {
		kind += "-" + attn
	}
	// the codes: a directory given, or the definitions' hash of them (CodesHash), whose directory
	// is needed only to convert (CodesDir): a conversion with them is taken from the sources
	codes := s.Codes
	if s.Codes != "" || s.CodesHash != "" {
		if !strings.HasPrefix(format, "lut") {
			return nil, fmt.Errorf("chat: -codes are lookup tables, for the lutN formats, not %s", format)
		}
		h := s.CodesHash
		if s.Codes != "" {
			var err error
			if h, err = codesHash(s.Codes); err != nil {
				return nil, err
			}
		} else if d := CodesDir(s.Dir, h); exists(filepath.Join(d, "index.json")) {
			if dh, err := codesHash(d); err == nil && dh == h {
				codes = d
			}
		}
		kind += "-gptq-" + h
		p.codesHash = h
	}
	p.codes = codes
	for _, r := range s.FormatFor {
		sub, f, ok := strings.Cut(r, "=")
		if !ok || sub == "" || f == "" || strings.ContainsAny(r, "/\\ ") {
			return nil, fmt.Errorf("chat: -format-for %q is not SUBSTRING=FORMAT", r)
		}
		kind += "-" + sub + "." + f
	}
	// with drafts from the multi-token prediction layer, the programs also output their final
	// hidden states, which the layer reads: other programs, named -h
	var mtp string
	params := map[string]string{}
	if s.Draft > 1 && s.MTP != MTPOff && backend != llm.BackendIntel {
		index := func() string {
			p, err := fetch(ctx, s.Repo, "model.safetensors.index.json", s.Log)
			if err != nil {
				return ""
			}
			return p
		}
		var err error
		if mtp, err = mtpArch(c.ModelConfig, a, pdir, index, checkpoint); err != nil {
			return nil, err
		}
		if mtp != "" {
			kind += "-h"
			params["hidden-out"] = "1"
		}
	}
	p.mtp = mtp
	// with drafts from the recipe's block drafter (dflashbuild.go), the programs also output the
	// model's features it reads (the Arch param taps): other programs, named -taps…
	drafter, err := planDrafter(ctx, s, a, backend, mtp, pdir)
	if err != nil {
		return nil, err
	}
	switch {
	case drafter != nil && drafter.spec.a4 != nil:
		// Gemma 4's MTP assistant reads the final hidden state after the norm (and the keys and
		// values the programs already hold, assist.go): other programs, named -h
		params["hidden-out"] = "1"
		kind += "-h"
	case drafter != nil:
		taps := drafter.spec.tapsParam()
		params["taps"] = taps
		kind += "-taps" + strings.ReplaceAll(taps, ",", ".")
	}
	p.drafter = drafter
	// with drafts, the program that checks them, of a model whose state a step replaces as a
	// whole (Qwen3.5's Gated DeltaNet), also outputs what each row adds to it, so that keeping a
	// beginning of the drafts does not run them again (llm.StateReplayer): another program,
	// named -sr
	stateRows := s.Draft > 1 && a.Param(llm.Options{}, "state-rows") != ""
	// on the Neural Engine, a model that can be rotated is (llm.Rotate) when its tables have 6
	// bits or fewer: lut6's error about halves (Qwen3.5-2B, docs/design/moe.md), while lut8's was
	// within the Neural Engine's own (0.8B and 4B: the same answers, 0 to 3.5 % faster), which
	// is not worth converting again. Other programs, named -rot, and their own tables.
	if rotatable(a, model) && (backend == llm.BackendCoreAI || backend == llm.BackendCoreML) &&
		(format == "lut6" || format == "lut4") {
		kind += "-rot"
		params[llm.RotateParam] = "1"
		p.rotated = true
	}
	chunk, context := pagedChunk(model, s.Paged, backend), s.Context
	if context <= 0 {
		context = DefaultContext
		if pm, ok := model.(llm.Paged); ok && chunk > 0 && pm.MaxContext() > 0 {
			context = pm.MaxContext()
		} else if u, ok := model.(llm.Unpaged); ok && chunk == 0 {
			context = u.UnpagedContext()
		}
	}
	if chunk > 0 {
		chunk = min(chunk, context)
		kind += fmt.Sprintf("-p%d", chunk)
	}
	p.chunk, p.context = chunk, context
	// the Neural Engine's program of one token per call is in two parts; Intel's is whole, since
	// each part is a graph its driver compiles, slowly for a large one, and no limit is known to
	// call for parts
	// the program that reads prompts computes the logits after the last token alone where the
	// architecture can (llm.Options.LastRow): the output layer is the model's widest. Split at
	// its attention, a model whose later layers write no cache (Gemma 4's shared layers) has one
	// that only writes the caches (llm.Options.KVOnly), without those layers and the output layer,
	// and the program that generates reads the last tokens of a prompt
	pre := chatProg{seq: prefillSeq, lastRow: a.LastRow && backend != llm.BackendIntel}
	// the recipe's prompt_rows: fewer rows a call for the program that reads prompts. A
	// function of 128 rows beside the one that generates holds Neural Engine memory beyond the
	// weights: on an M1 the parts together went over what it keeps and every call reloaded them
	// (Qwen4-35B-A3B: 0.6 tokens/s, 9.1 with 32 rows and 840 tokens of prompt in 24 s, 64 rows no
	// faster; FrogNano-4B in lut6: 2.96 GiB held, 1.5 tokens/s, 2.82 GiB and 6.0 without it)
	rows := RecipeInt(s.Name, s.Repo, backend, "prompt_rows", 0)
	if _, routed := model.(llm.Routed); routed || rows > 0 {
		// a routed prompt's call reads each expert its rows chose once (experts.BuildRows),
		// whatever the rows: more rows a call, fewer reads a token
		pre.seq = cmp.Or(rows, pagedPrefillSeq)
	}
	if chunk > 0 && backend != llm.BackendIntel {
		seq := pagedPrefillSeq
		if _, routed := model.(llm.Routed); routed || rows > 0 {
			seq = pre.seq // the recipe's prompt_rows, split at its attention too
		}
		pre.seq = min(seq, chunk) // a call's tokens fit in a chunk
		// (with BONSAIAI_DEV=dflash.prompt=rows, a prompt's rows give the drafter their features:
		// the program of the last row's logits, which computes every row up to the last tap)
		if cw, ok := model.(llm.CacheWriters); ok && cw.CacheLayers() < model.Layers() && !dflashPromptRows(drafter) {
			pre.lastRow, pre.kvOnly = false, true
		}
	}
	progs := []chatProg{{seq: 1, parts: 2}, pre}
	if !llm.NeuralEngine(backend) {
		progs[0].parts = 0 // as many parts as the target's size takes
	}
	if s.Draft > 1 {
		progs[0] = chatProg{seq: s.Draft}
		if _, host := model.(llm.HostRouted); host && a.LastRow && llm.NeuralEngine(backend) {
			// a model whose experts the host runs checks its few drafts (routed_draft) a row at a
			// time: the output layer for the row asked for (decode.Program.RunTail), the second
			// when the first kept its draft. Qwen4-35B-A3B's two rows at once took 29.5 ms of a
			// call on an M1, a row 8 (docs/design/llm-qwen.md)
			progs[0].lastRow = true
		}
	}
	tiers := s.Tiers
	// rings: the shorter caches are of programs split at their attention too, for a short
	// context (ringTiers), not of whole programs
	rings := false
	switch {
	case chunk > 0 && backend == llm.BackendCoreAI:
		// programs with shorter caches before the ones split at the attention with the model's
		// context: of a model whose other layers see a window, the same programs for a short
		// context, their caches shorter than the window's rings (ringTiers); of another, whole
		// programs (their caches inside), a step in fewer calls (wholeTiers)
		if slices.Contains(tiers, TierAuto) {
			if tiers = ringTiers(model); len(tiers) > 0 {
				rings = true
			} else {
				gen, _ := programBytes(model, format, false, formatFor...)
				tiers = wholeTiersOn(model, gen, lim.wholeSlow)
			}
		}
	case chunk > 0:
		// the cost follows the tokens used, not the cache: no shorter caches to run on
		if len(tiers) > 0 && !slices.Contains(tiers, TierAuto) && s.Log != nil {
			fmt.Fprintf(s.Log, "no cache tiers for %s: split at its attention, a step costs in proportion to the conversation, not to the context of %d\n", c.Name, context)
		}
		tiers = nil
	}
	_, routed := model.(llm.Routed)
	if _, host := model.(llm.HostRouted); routed && !host {
		// the experts are a file of the export, several GiB: one export, of one cache (the host's
		// experts are a pack of their own, which every tier's programs share)
		tiers = nil
	}
	if slices.Contains(tiers, TierAuto) {
		tiers = autoTiers(format, backend)
		if len(tiers) == 0 && s.Log != nil {
			fmt.Fprintf(s.Log, "no shorter cache tier for %s: its programs are %s, and four of them would not stay in the Neural Engine's compile cache (-tier 4096 to have one anyway)\n", c.Name, format)
		}
	}
	var caches []int
	for _, t := range tiers {
		if t > 0 && t < context {
			caches = append(caches, t)
		}
	}
	slices.Sort(caches)
	caches = slices.Compact(caches)
	p.caches = caches
	// the programs loaded beside the model's, which the Neural Engine holds too where it holds
	// only so much (neuralEngineHold): the multi-token prediction layer's and the encoders'
	var others int64
	if lim.hold > 0 && backend != llm.BackendIntel {
		others = besideBytes(c.ModelConfig, mtp, cmp.Or(s.Format, RecipeValue(s.Name, s.Repo, backend, "mtp_format")), backend)
		if drafter != nil {
			vocab, _ := model.Output()
			others += drafter.spec.bytes(drafter.rows(vocab))
		}
	}
	shared := sharesWeights(c.Backend)
	one, why := oneProgramsHold(model, format, backend, s.Prefill, s.Draft, len(caches)+1, pre.kvOnly, shared, others, lim.hold, formatFor...)
	if one {
		progs = progs[:1]
		if s.Log != nil {
			fmt.Fprintf(s.Log, "one program for %s, which reads the prompts %d tokens per call too: %s (-prefill on for one of %d to read long prompts faster)\n", c.Name, s.Draft, why, pre.seq)
		}
	}
	p.one = one
	if gen, read := programBytes(model, format, pre.kvOnly, formatFor...); lim.hold > 0 && backend != llm.BackendIntel && s.Log != nil {
		if held := heldBytes(gen, read, len(caches)+1, one, shared) + others; held > lim.hold {
			fmt.Fprintf(s.Log, "%s's programs hold %.2f GiB on the Neural Engine, over the %.1f GiB an M1 holds before every call slows down about 12 times: expect it to be slow on this machine (a smaller -format holds less)\n", c.Name, float64(held)/(1<<30), float64(lim.hold)/(1<<30))
		}
	}
	// the programs of each cache: each one's file without its extension, function name (Core AI)
	// and settings. A model split at its attention with tiers has whole programs (their caches
	// inside) for the shorter caches: on Core AI all of them are written together, so that the
	// whole programs' parts share the weights of the split ones' in one Core AI program
	hybrid := chunk > 0 && len(caches) > 0
	p.hybrid = hybrid
	for _, cache := range append(caches, context) {
		var outs, names []string
		var ps []program
		tkind, tchunk, tprogs := kind, chunk, progs
		switch {
		case hybrid && cache < context && rings:
			// the same programs for the short context, in chunks of it at most
			tchunk = min(chunk, cache)
			tprogs = slices.Clone(progs)
			for i := range tprogs {
				tprogs[i].seq = min(tprogs[i].seq, tchunk)
			}
		case hybrid && cache < context:
			tkind, tchunk = strings.Replace(kind, fmt.Sprintf("-p%d", chunk), "", 1), 0
			tprogs = []chatProg{progs[0]}
			if len(progs) > 1 {
				tprogs = append(tprogs, chatProg{seq: min(prefillSeq, cache), lastRow: a.LastRow})
			}
			if backend == llm.BackendCoreAI {
				tprogs = slices.Clone(tprogs)
				for i := range tprogs {
					tprogs[i].maxLayers = wholeLayers(c.Name)
				}
			}
		}
		base := filepath.Join(pdir, fmt.Sprintf("%s-c%d", tkind, cache))
		for i, pr := range tprogs {
			last := ""
			switch {
			case pr.lastRow:
				last = "-last"
			case pr.kvOnly:
				last = "-kv"
			}
			pk, pp, name := tkind, params, fmt.Sprintf("q%d%s", pr.seq, last)
			if i == 0 && stateRows {
				pk, pp, name = tkind+"-sr", maps.Clone(params), "sr-"+name
				pp["state-rows"] = "1"
			}
			if hybrid {
				name = fmt.Sprintf("c%d-%s", cache, name) // the functions of all the caches together
			}
			out := filepath.Join(pdir, fmt.Sprintf("%s-c%d-q%d%s", pk, cache, pr.seq, last))
			outs, names, base = append(outs, out), append(names, name), base+"-"+name
			ps = append(ps, program{backend: backend, arch: s.Arch, format: format, quant: quant, recipeFor: recipeFor, codes: codes, tokenizer: c.Tokenizer, formatFor: s.FormatFor, params: pp, seq: pr.seq, parts: pr.parts, maxLayers: pr.maxLayers, cache: cache, paged: tchunk, lastRow: pr.lastRow, kvOnly: pr.kvOnly})
		}
		p.tps = append(p.tps, tierProgs{outs, names, ps, base})
	}
	if hybrid && backend == llm.BackendCoreAI {
		p.all.base = filepath.Join(pdir, kind)
		for _, tp := range p.tps {
			p.all.outs, p.all.ps = append(p.all.outs, tp.outs...), append(p.all.ps, tp.ps...)
			for _, n := range tp.names {
				p.all.names, p.all.base = append(p.all.names, n), p.all.base+"-"+n
			}
		}
	}
	// what the export records beyond the recipe's values (llm.Build, docs/design/self-contained-exports.md):
	// what this run chose, which a run of the pinned export reads from its manifests instead
	record := map[string]any{"format": format, "context": context, "draft": progs[0].seq, "rotate": p.rotated}
	if chunk > 0 {
		record["paged"] = chunk
	}
	if len(caches) > 0 {
		record["tiers"] = slices.Clone(caches)
	}
	if one {
		record["prefill"] = PrefillOff
	}
	if mtp != "" {
		record["mtp"] = mtp
	}
	if drafter != nil {
		record["drafter"] = drafter.repo
	}
	if p.codesHash != "" {
		record["codes"] = p.codesHash
	}
	if len(s.FormatFor) > 0 {
		record["format_for"] = append(slices.Clip(recipeFor), s.FormatFor...)
	}
	if hybrid && backend == llm.BackendCoreAI {
		p.all.ps[0].record = record
	} else {
		for i := range p.tps {
			p.tps[i].ps[0].record = record
		}
	}
	if mtp != "" {
		if err := p.planMTP(s, c, backend, pdir); err != nil {
			return nil, err
		}
	}
	return p, nil
}

// planMTP computes the program of the multi-token prediction layer (p.mtp) with a cache of the
// context: it reads the model's hidden states from where it starts, and only the last row's
// logits are drafts.
func (p *chatPlan) planMTP(s Setup, c Config, backend, pdir string) error {
	ma, mm, err := llm.LoadConfig(c.ModelConfig, p.mtp)
	if err != nil {
		return err
	}
	mformat := cmp.Or(s.Format, RecipeValue(s.Name, s.Repo, backend, "mtp_format"), ma.DefaultFormatFor(mm, backend))
	mkind := ma.Name + ma.Rev() + "-" + mformat
	// a layer with a mixture of experts of its own (Qwen4's, llm.HostRouted) is cut at them, its
	// attention in its program over a short cache of its own that starts where the drafts do
	// (routedMTPCache), a call of as many rows as the model keeps a call; its experts a pack of
	// its export
	_, routed := mm.(llm.HostRouted)
	chunk, context, seq := p.chunk, p.context, mtpSeq
	if routed {
		chunk, context, seq = 0, routedMTPCache, p.tps[0].ps[0].seq
	}
	if chunk > 0 {
		mkind += fmt.Sprintf("-p%d", chunk)
	}
	// Core AI's qwen35-mtp omits lm_head from the NPU (Options.Hidden) and scores the full
	// vocabulary on CPU via DraftScan (0% OOV, 0.26-0.68 GiB less ANE memory). Set
	// BONSAIAI_DEV=mtp.draftscan=0 to fall back to the partial-vocabulary draftVocab (dv2) head.
	// Qwen4's layer too, over the draft vocabulary's rows: its output layer is not the host's
	// embedding table, so the index is made with the program and goes in its export (scanRows);
	// on an M1 the layer's two programs with the output layer of 74272 rows took 27 ms a draft on
	// the CPU (docs/design/llm-qwen.md)
	var rows []int32
	var hidden bool
	scanVocab := ""
	if mtpHostHead(backend, p.mtp) {
		scan := devenv.Value("mtp.draftscan") != "0"
		switch {
		case p.mtp == "qwen35-mtp" && scan:
			hidden = true
			mkind += "-ds1"
		case routed && scan:
			// the name says the rule of the rows, which the conversion reads the tokenizer for
			hidden, scanVocab = true, c.Tokenizer
			mkind += "-" + draftVocabRule + "-ds1"
		default:
			tok, err := tokenizer.Load(c.Tokenizer)
			if err != nil {
				return err
			}
			if rows = draftVocab(tok); rows != nil {
				mkind += "-" + draftVocabRule
			}
		}
	}
	p.mout = filepath.Join(pdir, fmt.Sprintf("%s-c%d-q%d-last%s", mkind, context, seq, programExt(backend)))
	record := map[string]any{"format": mformat, "context": context}
	if chunk > 0 {
		record["paged"] = chunk
	}
	p.mp = program{backend: backend, arch: p.mtp, format: mformat, quant: p.quant, recipeFor: p.recipeFor, seq: seq, cache: context, paged: chunk, lastRow: true, hidden: hidden, headRows: rows, packExperts: routed, scanVocab: scanVocab, record: record}
	return nil
}

// buildChat converts the programs of the chat model (a, model) for backend into pdir as plan
// computes them (the build path: no export pinned for the run, slots nil or of no pin), or takes
// them from the shared layers, and sets c's Tiers, Packages, MTP and Rotated. The Core AI exports
// it converts record slots' slot (llm.Build.Slot) when the run is of the definitions' form.
func buildChat(ctx context.Context, c *Config, s Setup, a *llm.Arch, model llm.Model, backend, pdir string, slots *runSlots, checkpoint func() (string, error)) error {
	p, err := planChat(ctx, s, *c, a, model, backend, pdir, limitsHere(), checkpoint)
	if err != nil {
		return err
	}
	if slots != nil && backend == llm.BackendCoreAI {
		slots.record(p)
	}
	codes := p.codes
	if codes != "" && p.codesHash == s.CodesHash {
		// the definitions' codes, which this machine has: in the shared layers once (their
		// entry.json says they were put or came from there), so that another machine, or
		// this one after a change of what is written, converts again without them
		shareCodes(ctx, s.Dir, p.codesHash, codes)
	}
	chunk, tps, all, hybrid := p.chunk, p.tps, p.all, p.hybrid
	c.Rotated = p.rotated
	missing := false
	var first string // the first export missing, which bonsaiai-dev models fetch lists
	var noRoom error // of fetching a missing export (llm.FetchFailed)
	switch {
	case hybrid && backend == llm.BackendCoreAI:
		missing, first = !converted(ctx, all.base+programExt(backend)), all.base+programExt(backend)
		if missing {
			noRoom = llm.FetchFailed(all.base + programExt(backend))
		}
	case backend == llm.BackendCoreAI:
		for _, tp := range tps {
			if !converted(ctx, tp.base+programExt(backend)) {
				missing, first = true, tp.base+programExt(backend)
				if noRoom = llm.FetchFailed(tp.base + programExt(backend)); noRoom != nil {
					break
				}
			}
		}
	default:
		for _, tp := range tps {
			for _, out := range tp.outs {
				if !converted(ctx, out+programExt(backend)) && !missing {
					missing, first = true, out+programExt(backend)
				}
			}
		}
	}
	if noRoom != nil {
		// a source has the export, which the cache has no room for: the checkpoint to convert it
		// here would need more
		return noRoom
	}
	if missing {
		// nothing converted now (bonsaiai-dev models fetch): neither the codes nor the checkpoint
		if err := llm.MayConvert(ctx, first); err != nil {
			return err
		}
		if s.CodesHash != "" && codes == "" {
			// the codes are needed only now, to convert: from the shared layers when one has them
			if d := CodesDir(s.Dir, s.CodesHash); fetchCodes(ctx, s.Dir, s.CodesHash, d) {
				codes = d
				for ti := range tps {
					for i := range tps[ti].ps {
						tps[ti].ps[i].codes = d
					}
				}
				for i := range all.ps {
					all.ps[i].codes = d
				}
			}
		}
		if s.CodesHash != "" && codes == "" {
			return fmt.Errorf("chat: %s's programs are converted with the lookup tables %s (models.yaml's codes), which neither the sources nor %s have: --codes DIR, or a models.yaml of your own without codes", c.Name, s.CodesHash, CodesDir(s.Dir, s.CodesHash))
		}
		if _, err := checkpoint(); err != nil {
			return err
		}
	}
	if hybrid && backend == llm.BackendCoreAI {
		pkgs, err := convertShared(ctx, c.ModelConfig, c.Weights, all.base, all.names, all.ps, s.Log)
		if err != nil {
			return err
		}
		for i := range tps {
			n := len(tps[i].outs)
			tps[i].outs, pkgs = pkgs[:n], pkgs[n:] // the manifests in place of the files
		}
	}
	for ti, tp := range tps {
		outs, names, ps, base := tp.outs, tp.names, tp.ps, tp.base
		var pkgs []string
		switch {
		case hybrid && backend == llm.BackendCoreAI:
			pkgs = outs
		case backend == llm.BackendCoreAI:
			// the programs of one cache together, their parts of the same layers the functions
			// of one Core AI program: the weights once on the disk and on the Neural Engine
			if pkgs, err = convertShared(ctx, c.ModelConfig, c.Weights, base, names, ps, s.Log); err != nil {
				return err
			}
		default:
			for i, p := range ps {
				path, err := convert(ctx, c.ModelConfig, c.Weights, outs[i]+programExt(backend), p, s.Log)
				if err != nil {
					return err
				}
				pkgs = append(pkgs, path)
			}
		}
		if chunk > 0 && (!hybrid || ti == len(tps)-1) {
			for _, path := range pkgs {
				if err := finishPaged(path, a, model, backend, s.Shortest); err != nil {
					return err
				}
			}
		}
		c.Tiers = append(c.Tiers, pkgs)
	}
	c.Packages = c.Tiers[len(c.Tiers)-1]
	if p.mtp != "" {
		if !converted(ctx, p.mout) {
			if err := llm.MayConvert(ctx, p.mout); err != nil {
				return err
			}
			if _, err := checkpoint(); err != nil {
				return err
			}
		}
		weights := c.Weights
		if !converted(ctx, p.mout) {
			// a layer whose weights are a file of their own beside the checkpoint (Qwen4's, which
			// the derived checkpoint leaves out): made when it is not there
			if _, mm, err := llm.LoadConfig(c.ModelConfig, p.mtp); err == nil {
				if sw, ok := mm.(sideWeights); ok {
					if weights, err = sw.SideWeights(ctx, s.Repo, filepath.Dir(c.Weights), s.Log); err != nil {
						return err
					}
				}
			}
		}
		path, err := convert(ctx, c.ModelConfig, weights, p.mout, p.mp, s.Log)
		if err != nil {
			return err
		}
		if err := finishMTP(path, c.ModelConfig, p.mtp, backend, p.chunk > 0, s.Shortest); err != nil {
			return err
		}
		c.MTP = []string{path}
	}
	if p.drafter != nil {
		path, err := convertDrafter(ctx, p.drafter, a, c.Weights, c.Tokenizer, checkpoint, s.Log)
		if err != nil {
			return err
		}
		c.Drafter = path
	}
	return nil
}

// sideWeights is a model converted from a file of its own beside the checkpoint of the model it
// belongs to, which it writes there when it is missing (qwen4.MTP: the multi-token prediction
// layer, which the checkpoint derived from the release leaves out).
type sideWeights interface {
	SideWeights(ctx context.Context, repo, dir string, log io.Writer) (string, error)
}

// finishPaged completes the program (its manifest at path) of a model split at its attention
// with the programs without weights a conversion from before them lacks: the mass program of the
// two-level attention, the attention in the form the backend runs fastest (Core AI: a kv head at
// a time), and the attention over shorter chunks (shortestChunk) in the backend's form
// (smallerForm). A program that has them is left as it is.
func finishPaged(path string, a *llm.Arch, model llm.Model, backend string, shortest int) error {
	form, sh := cmp.Or(a.Param(llm.Options{}, "attn"), "grouped"), model.(llm.Paged).PagedShape()
	if err := llm.AddMass(path, form, sh.Scale); err != nil {
		return err
	}
	if err := llm.RefreshAttention(path, form, sh); err != nil {
		return err
	}
	return llm.AddSmaller(path, smallerForm(form, backend), sh, shortestChunk(backend, shortest))
}

// finishMTP completes the program of the multi-token prediction layer (arch mtp of config, at
// path) of a model split at its attention (paged) as finishPaged the model's: its attention over
// shorter chunks too, as the model's (without weights); over the whole chunk it took 3 of its 9 ms
// a call (Qwen3.5-4B, docs/design/llm-decoding.md).
func finishMTP(path, config, mtp, backend string, paged bool, shortest int) error {
	if !paged {
		return nil
	}
	ma, mm, err := llm.LoadConfig(config, mtp)
	if err != nil {
		return err
	}
	pm, ok := mm.(llm.Paged)
	if !ok {
		return nil
	}
	mform := cmp.Or(ma.Param(llm.Options{}, "attn"), "grouped")
	if err := llm.RefreshAttention(path, mform, pm.PagedShape()); err != nil {
		return err
	}
	return llm.AddSmaller(path, smallerForm(mform, backend), pm.PagedShape(), shortestChunk(backend, shortest))
}
