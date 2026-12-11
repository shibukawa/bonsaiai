package cache

import (
	"os"
	"path/filepath"
	"strings"

	devenv "github.com/shibukawa/bonsaiai/internal/dev"
)

// The targets of AMD's NPU by generation (docs/model-table.md 4.1).
const (
	AMDXDNA1Target = "amd-xdna1"
	AMDXDNA2Target = "amd-xdna2"
)

// machineAMDTarget is the target of this machine's AMD NPU: amd-xdna1 for the NPU of PCI id
// 0x1502 (amdxdna's npu1), else amd-xdna2 (also without an AMD NPU: what is made for others);
// the developers' switch amd.target over it (BONSAIAI_DEV=amd.target=amd-xdna1).
// It reads sysfs as internal/backend/amd's Generation does, which this package cannot import.
func machineAMDTarget() string {
	switch t := devenv.Value("amd.target"); t {
	case AMDXDNA1Target, AMDXDNA2Target:
		return t
	}
	ids, _ := filepath.Glob("/sys/class/accel/accel*/device/device")
	for _, p := range ids {
		b, err := os.ReadFile(p)
		if err != nil {
			continue
		}
		if strings.EqualFold(strings.TrimSpace(string(b)), "0x1502") {
			return AMDXDNA1Target
		}
	}
	return AMDXDNA2Target
}

// SetAMDTarget makes target (amd-xdna1, amd-xdna2) AMDTarget until the function it returns is
// called: a builder making another generation's exports (bonsaiai-dev models package
// MODEL/amd-xdna1 on an XDNA 2 machine). Not for concurrent use.
func SetAMDTarget(target string) (restore func()) {
	old := AMDTarget
	AMDTarget = target
	return func() { AMDTarget = old }
}

// AMDExportStem is what the names of the exports for AMD's NPU of target carry after the model's
// (NAME.amd-npu2-q4): .amd-npu1 for amd-xdna1, .amd-npu2 for the others.
func AMDExportStem(target string) string {
	if target == AMDXDNA1Target {
		return ".amd-npu1"
	}
	return ".amd-npu2"
}
