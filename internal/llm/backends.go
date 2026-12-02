package llm

import (
	"fmt"
	"slices"
	"strings"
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
	// Name is what logs call it.
	Name string
	// Format is the weight format a model is converted in when none is asked for, "" for the
	// architecture's (Arch.DefaultFormatFor).
	Format string
	// ShortestChunk is the shortest chunk of the attention programs of a model split at its
	// attention besides its own (internal/chat shortestChunk), 0 for none.
	ShortestChunk int
	// CheckFormats refuses the weight formats it does not run (nil: any).
	CheckFormats func(Options) error
	// Target is its size limit of a part (Targets).
	Target Target
}

// graphNPUs are the NPUs that compile whole graphs, by their program format (Options.Backend),
// in the order Targets lists them.
var graphNPUs = []struct {
	backend string
	npu     GraphNPU
}{
	{BackendIntel, GraphNPU{Name: "Intel's NPU", CheckFormats: checkIntelFormats,
		Target: Target{Name: "intel", Backend: BackendIntel, MaxBytes: 2 << 30, Note: "assumed; the NPU shares the system memory, so the driver compiler's time and memory are the likelier limit. To be measured with bonsaiai-dev probe limit"}}},
	// fp16, the one format internal/qnn/qnnlower lowered at first; each call copies its chunk's
	// keys and values in (client buffers): on a Snapdragon X2 Plus, LFM3-1.7B answering 120 tokens
	// took 11.1 tokens a second over 8192 alone, 14.5 from 1024, 15.3 from 512 and from 256
	{BackendQNN, GraphNPU{Name: "the Hexagon NPU", Format: "fp16", ShortestChunk: 512, CheckFormats: checkQNNFormats,
		Target: Target{Name: "qnn", Backend: BackendQNN, MaxBytes: 1 << 30, Note: "assumed: the Hexagon NPU Runtime Driver compiles a graph of 1 GiB of fp16 weights in about half a minute (LFM3-1.7B whole: 1m38s on a Snapdragon X2 Plus)"}}},
}

func init() {
	for _, g := range graphNPUs {
		Targets = append(Targets, g.npu.Target)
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
