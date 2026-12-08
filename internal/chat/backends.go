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
