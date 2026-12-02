package chat

import "context"

// backendHook is what a backend's NPU does around Prepare beside converting its programs: ready
// has the model ready another way, without its files (the Hexagon NPU's packages compiled for its
// HTP: qnnPrebuilt), and made follows a preparation that converted (qnnMade). Kept out of
// model.go, which the Core AI versions hash (model-recipes.yaml apple.code): a change for another
// NPU changes no Core AI export (as internal/llm/backends.go).
type backendHook struct {
	ready func(ctx context.Context, s Setup, device string) (Config, bool)
	made  func(ctx context.Context, s Setup, c Config) error
}

// backendHooks are the hooks of the program formats (llm.NativeFormat) that have some.
var backendHooks = map[string]backendHook{}
