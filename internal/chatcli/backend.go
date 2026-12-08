package chatcli

import (
	"context"
	"os"
	"runtime"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/chatcmd"
)

// The names of the backends bonsaiai-chat runs on, and the variable that names one (internal/llm's
// BackendCoreML, BackendCoreAI and BackendEnv).
const (
	backendEnv    = "BONSAIAI_BACKEND"
	backendCoreML = "coreml"
	backendCoreAI = "coreai"
)

// chatDevice is the device backend bonsaiai-chat converts for and runs on for the one a command names
// (name, else BONSAIAI_BACKEND, else the NPU found): on a Mac Core AI's, whatever names Apple's Neural
// Engine (coreml included, as BONSAIAI_BACKEND may for the other commands); Core ML is not used. Its
// chat and embedding models are converted for Core AI from their checkpoints (docs/design/apple-coreai.md).
func chatDevice(name string) string {
	if name == "" {
		name = strings.TrimSpace(os.Getenv(backendEnv))
	}
	if runtime.GOOS == "darwin" {
		switch name {
		case "", backendCoreML, backendCoreAI:
			return backendCoreAI
		}
	}
	return name
}

// resolveBackend is chatDevice(name), checked on a Mac by bonsaiaid, where the models run: Core AI
// needs macOS 27.
func resolveBackend(ctx context.Context, name string) (string, error) {
	d := chatDevice(name)
	if d == backendCoreAI {
		if err := chatcmd.Device(ctx, d); err != nil {
			return "", err
		}
	}
	return d, nil
}
