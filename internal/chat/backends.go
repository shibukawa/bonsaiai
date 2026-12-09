package chat

import (
	"context"
	"io"

	"github.com/shibukawa/bonsaiai/internal/llm"
)

// backendHook is what a backend's NPU does around Prepare beside converting its programs: ready
// has the model ready another way, without its files (the Hexagon NPU's packages compiled for its
// HTP: qnnPrebuilt), and made follows a preparation that converted (qnnMade). Kept out of
// model.go, which the Core AI versions hash (model-recipes.yaml apple.code): a change for another
// NPU changes no Core AI export (as internal/llm/backends.go).
type backendHook struct {
	ready func(ctx context.Context, s Setup, device string) (Config, bool)
	made  func(ctx context.Context, s Setup, c Config) error
	// converted follows the conversion of a chat model's program out (convert), before it is
	// marked done: the Hexagon NPU's measures the activations' ranges into it (calibrateQNN).
	converted func(ctx context.Context, tokenizer, out string, model llm.Model, w llm.Weights, opts llm.Options, log io.Writer) error
}

// smallerForm is the form of the attention programs over the chunks that hold a whole sequence
// (llm.AddSmaller): the backend's (llm.GraphNPU.SmallerForm), else the model's.
func smallerForm(form, backend string) string {
	if g, ok := llm.GraphNPUOf(backend); ok && g.SmallerForm != "" {
		return g.SmallerForm
	}
	return form
}

// backendHooks are the hooks of the program formats (llm.NativeFormat) that have some.
var backendHooks = map[string]backendHook{}

// PrefillFor is Setup.Prefill for backend's programs of the model name of repo on this machine:
// prefill, as the command or the definitions give it, but off where they give none ("" or auto)
// for a model whose recipe for the NPU says from how much memory a program to read prompts fits
// beside the one that generates (convert's prefill_from, GB) on a machine of less: memory, the
// GB the model's form is for (catalog.Model.RunsOn), else this machine's (MachineMemory). The Hexagon NPU holds each program apart, and more than its weights: on a
// machine of 16 GB Qwen4-35B-A3B's second program (6.6 GB of the system's memory, beside 12.3 GB
// of experts) left Windows 0.2 to 0.3 GB (docs/design/qualcomm.md 17); its one program runs there.
func PrefillFor(name, repo, backend, prefill string, memory int) string {
	if prefill != "" && prefill != PrefillAuto {
		return prefill
	}
	if memory <= 0 {
		memory = MachineMemory()
	}
	if from := RecipeInt(name, repo, backend, "prefill_from", 0); from > 0 && memory < from {
		return PrefillOff
	}
	return prefill
}
