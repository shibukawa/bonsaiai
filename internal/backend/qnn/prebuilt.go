//go:build windows && arm64

package qnn

import (
	"encoding/json"
	"fmt"
	"os"

	"github.com/shibukawa/bonsaiai/internal/mapped"
	"github.com/shibukawa/bonsaiai/internal/qnn"
	"github.com/shibukawa/bonsaiai/internal/qnn/qnnlower"
)

// HTPArch is the architecture of this machine's HTP as the prebuilt contexts are named for it
// (v81: a Snapdragon X2), "" when there is no Hexagon NPU (as Enumerate finds it) or QnnHtp.dll
// does not open.
func HTPArch() string {
	// as Enumerate finds the NPU: QnnHtp.dll named, else the one linked in where the
	// Snapdragon's driver brought the Hexagon NPU Runtime Driver
	if os.Getenv(qnn.LibEnv) == "" && (!qnn.Linked() || !hnrdInstalled()) {
		return ""
	}
	_, b, err := loadRuntime()
	if err != nil || len(b.Info) == 0 || b.Info[0].Arch == 0 {
		return ""
	}
	return fmt.Sprintf("v%d", b.Info[0].Arch)
}

// ValidateContext reports whether this machine's driver takes the compiled context at path
// (QnnContext_validateBinary): one of another SoC or of a driver it is not compatible with
// is refused.
func ValidateContext(path string) error {
	b, release, err := holdRuntime()
	if err != nil {
		return err
	}
	defer release()
	f, err := mapped.View(path)
	if err != nil {
		return err
	}
	defer f.Close()
	return b.ValidateBinary(f.Bytes())
}

// loadContext reads the compiled context at path and its description beside it (MetaExt).
func loadContext(b *qnn.Backend, path string) (*qnnlower.Model, error) {
	raw, err := os.ReadFile(path + ".json")
	if err != nil {
		return nil, err
	}
	var meta qnnlower.Meta
	if err := json.Unmarshal(raw, &meta); err != nil {
		return nil, fmt.Errorf("qnn: %s.json: %w", path, err)
	}
	f, err := mapped.View(path) // not into Go's heap (cached in provider.go)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	bin := f.Bytes()
	if err := b.ValidateBinary(bin); err != nil {
		return nil, fmt.Errorf("qnn: %s is not a context this driver takes (%w): BONSAIAI_QNN_PREBUILT=off converts and compiles the model here", path, err)
	}
	return qnnlower.LoadBinary(b, bin, meta)
}
