package llm

import (
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/llm/paged"
	"github.com/shibukawa/bonsaiai/internal/npuspec"
)

// The NPUs whose drivers compile whole graphs (Intel's, Qualcomm's Hexagon NPU) differ from the
// Neural Engine (Core ML's and Core AI's programs) in a few ways the conversions and the chat
// models' preparation ask about. Those differences are here, in a file the Core AI versions do
// not hash (model-recipes.yaml apple.code, internal/recipe CodeHash): a change for one of these
// NPUs changes no Core AI export and must not ask for a new version of every chat model's (the
// Qualcomm backend's first changes to convert.go and internal/chat/model.go did, 24 models,
// 2026-12-02). Code for such an NPU goes here, or in files of its own, not in the files the
// Core AI versions hash: those ask GraphNPUOf or NeuralEngine.

// GraphNPU is how the programs for an NPU that compiles whole graphs differ from the Neural
// Engine's.
type GraphNPU struct {
	// Name is what logs call it (npuspec.Format's Display).
	Name string
	// Format is the weight format a model is converted in when none is asked for, "" for the
	// architecture's (Arch.DefaultFormatFor).
	Format string
	// SmallerForm is the form of the attention programs over the chunks that hold a whole
	// sequence (AddSmaller), "" for the model's.
	SmallerForm string
	// ShortestChunk is the shortest chunk of the attention programs of a model split at its
	// attention besides its own (internal/chat shortestChunk), 0 for none.
	ShortestChunk int
	// DeltaChunk is the most rows of a chunk of a Gated DeltaNet's delta rule (internal/llm/qwen35's
	// deltaRuleChunks) in its programs, 0 for the architecture's (8, the Neural Engine's): the
	// chunks in the batch axis, their triangular systems solved once (deltaRuleWide).
	DeltaChunk int
	// CheckFormats refuses the weight formats it does not run (nil: any).
	CheckFormats func(Options) error
	// Target is its size limit of a part (Targets).
	Target Target
	// Parts says its programs are folders that hold the part files of what a run reads besides
	// the program (HoldsParts): the Hexagon NPU's are Core ML packages, which the sources hold
	// as the CPU's (cache.CoreMLTarget), so a machine with one takes them and reads no ONNX
	// file. Without it a Snapdragon downloaded the ONNX files of YuNet, EfficientSAM, PP-OCR
	// and Supertonic beside the packages that held their parts (2026-12-10).
	Parts bool
	// ConvertRouted, when not nil, converts a mixture of experts model (Routed) for it, in place
	// of ConvertTiers, which takes one for Core AI alone; as ConvertTiers, it returns the path
	// that loads the whole.
	ConvertRouted func(a *Arch, model Model, w Weights, out, targetName string, opts Options, log io.Writer) (string, error)
}

// graphNPUs are the NPUs that compile whole graphs, by their program format (Options.Backend),
// in the order Targets lists them.
var graphNPUs = []struct {
	backend string
	npu     GraphNPU
}{
	{BackendIntel, GraphNPU{CheckFormats: checkIntelFormats,
		Target: Target{Name: "intel", Backend: BackendIntel, MaxBytes: 2 << 30, Note: "assumed; the NPU shares the system memory, so the driver compiler's time and memory are the likelier limit. To be measured with bonsaiai-dev probe limit"}}},
	// fp16 but for the architectures checked on the HTP's integer path: int8 weights with 16 bit
	// activations, their ranges measured when converted (internal/llm/calib). LFM3-1.7B on a
	// Snapdragon X2 Plus 38.9 → 22.0 ms a token, KL 0.014 against fp16; Qwen3-0.6B's activations
	// reach 6388 and lose more on it (KL 0.12 / 0.61), so it stays fp16 (docs/design/quantization.md).
	// The attention from chunks of 512 (each call copied its chunk's keys and values in, as client
	// buffers, at first: LFM3-1.7B answering 120 tokens took 11.1 tokens a second over 8192 alone,
	// 14.5 from 1024, 15.3 from 512 and from 256)
	// The delta rule in chunks of up to 64 rows (deltaRuleWide, as Qualcomm AI Hub's Qwen3.5) in
	// programs of more rows than a chunk of 8: a prompt program of 128 rows is 2 chunks a layer,
	// not 16 (FrogNano-4B: a part of 4 layers 37 → 27 ms). The generating program of 4 rows keeps
	// deltaRuleChunks: the wide form made it slower (21.6 → 13.9 tokens/s)
	{BackendQNN, GraphNPU{Format: "fp16", ShortestChunk: 512, SmallerForm: paged.Single, DeltaChunk: 64, CheckFormats: checkQNNFormats, Parts: true,
		Target: Target{Name: "qnn", Backend: BackendQNN, MaxBytes: 2 << 30, Note: "assumed: the Hexagon NPU Runtime Driver compiles and runs one graph of LFM3-1.7B's 3.4 GB of fp16 weights (1m38s on a Snapdragon X2 Plus) and of its 1.8 GB in int8; a part a call costs a call's fixed time (0.3 to 2 ms by the power vote)"}}},
}

func init() {
	for i, g := range graphNPUs {
		f, _ := npuspec.FormatOf(g.backend)
		graphNPUs[i].npu.Name = f.Display
		Targets = append(Targets, g.npu.Target)
		if g.backend == BackendQNN {
			// the experts on the CPU in MXFP4, one file beside the programs for all of them
			// (ConvertRoutedGraph): the HTP takes no expert's weights at run time fast enough
			graphNPUs[i].npu.ConvertRouted = func(a *Arch, model Model, w Weights, out, targetName string, opts Options, log io.Writer) (string, error) {
				experts := filepath.Join(filepath.Dir(out), a.Name+a.Rev()+"-experts-mxfp4.safetensors")
				return ConvertRoutedGraph(a, model, w, out, experts, targetName, opts, log)
			}
		}
	}
}

// GraphNPUOf is the NPU of the program format backend (Options.Backend) when its driver compiles
// whole graphs; false for the Neural Engine's (coreml, coreai, "") and an unknown one.
func GraphNPUOf(backend string) (GraphNPU, bool) {
	i := slices.IndexFunc(graphNPUs, func(g struct {
		backend string
		npu     GraphNPU
	}) bool {
		return g.backend == backend
	})
	if i < 0 {
		return GraphNPU{}, false
	}
	return graphNPUs[i].npu, true
}

// NeuralEngine reports whether the programs of backend run on Apple's Neural Engine (Core ML's,
// Core AI's), with its limits and caches: every format but a GraphNPU's.
func NeuralEngine(backend string) bool {
	_, graph := GraphNPUOf(backend)
	return !graph
}

// checkBackend refuses a program format no converter writes, and the weight formats a graph NPU
// does not run.
func checkBackend(o Options) error {
	switch o.Backend {
	case "", "coreml":
		return nil
	}
	g, ok := GraphNPUOf(o.Backend)
	if !ok {
		names := []string{"coreml"}
		for _, g := range graphNPUs {
			names = append(names, g.backend)
		}
		return fmt.Errorf("llm: unknown backend %q (%s)", o.Backend, strings.Join(names, ", "))
	}
	if g.CheckFormats != nil {
		return g.CheckFormats(o)
	}
	return nil
}

// checkQNNFormats refuses weight formats internal/qnn/qnnlower does not lower: fp16, and int8
// and int4 with a scale a row (the HTP's driver takes no scales over blocks of a row:
// docs/design/quantization.md).
func checkQNNFormats(o Options) error {
	formats := []string{o.Format}
	for _, r := range o.FormatFor {
		_, f, _ := strings.Cut(r, "=")
		formats = append(formats, f)
	}
	for _, f := range formats {
		if f != "fp16" && f != "int8" && f != "int4" {
			return fmt.Errorf("llm: weight format %q does not run on the Hexagon NPU; use fp16, int8 or int4", f)
		}
	}
	return nil
}

// GraphFormat is the weight format a program asked in format (the definitions', the recipe's or
// the architecture's: a lookup table's for the Neural Engine) is converted in for backend: on
// Intel's NPU the integers of IntelFormat, on another graph NPU its own default (GraphNPU.Format:
// the Hexagon NPU's fp16) for a format it does not run; format itself on the Neural Engine and
// for a format the NPU runs (a recipe's int8).
func GraphFormat(backend, format string) string {
	if backend == BackendIntel {
		return IntelFormat(format)
	}
	g, ok := GraphNPUOf(backend)
	if !ok || g.Format == "" || g.CheckFormats == nil {
		return format
	}
	if g.CheckFormats(Options{Format: format}) != nil {
		return g.Format
	}
	return format
}

// ProgramDir is the folder of dir that backend's programs are kept in, made: dir itself for the
// Neural Engine's, dir/BACKEND for a graph NPU's (dir/intel, dir/qnn), whose programs of the same
// names differ from Core ML's.
func ProgramDir(dir, backend string) (string, error) {
	if NeuralEngine(backend) {
		return dir, nil
	}
	d := filepath.Join(dir, backend)
	return d, os.MkdirAll(d, 0o755)
}

// TargetName is what logs call backend's NPU: the Neural Engine, or the graph NPU's name.
func TargetName(backend string) string {
	if f, ok := npuspec.FormatOf(backend); ok {
		return f.Display
	}
	return "the Neural Engine"
}

// AudioOptions are the device options of the audio models (speech, transcription, music, sound
// effects, pitch and notes) on device (a device backend's name): on the Hexagon NPU its highest
// clocks while the model is open, as Anima's (the default vote polls the RPC and leaves the clocks
// to the driver, which held them low over these graphs: on a Snapdragon X2 Plus Whisper's encoder
// took about 870 ms a window so, 375 to 395 with burst; a group of MOSS-SoundEffect's DiT 328 →
// 171 ms; LFM3-Audio's speech 2.5 → 2.6 to 3.0 times real time). None elsewhere.
func AudioOptions(device string) []bonsaiai.Option {
	if device == BackendQNN {
		return []bonsaiai.Option{bonsaiai.WithPowerPolicy(bonsaiai.PowerPerformance)}
	}
	return nil
}
