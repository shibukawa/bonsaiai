package chat

import (
	"fmt"
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/llm"
)

// TestVendorNamesUnchanged pins the vendor BONSAIAI_BACKEND names (hereVendor) and where a model
// converted from ONNX runs by the vendor (ConvertedDevice), as before their tables moved to
// internal/npuspec (2026-12-06).
func TestVendorNamesUnchanged(t *testing.T) {
	t.Setenv("BONSAIAI_DEVICE", "")
	var b strings.Builder
	// "" enumerates the devices, which differ by machine
	for _, n := range []string{"coreml", "coreai", "intel", "levelzero", "openvino", "qnn"} {
		t.Setenv(llm.BackendEnv, n)
		fmt.Fprintf(&b, "BONSAIAI_BACKEND=%s: %s\n", n, hereVendor())
	}
	models := []Model{{Name: "plain"}, {Name: "qualcomm-npu"}, {Name: "amd-cpu"}}
	models[1].Device = map[string]string{"qualcomm": "npu"}
	models[2].Device = map[string]string{"amd": "cpu"}
	for _, m := range models {
		for _, v := range []string{"", "amd", "apple", "intel", "qualcomm"} {
			for _, flag := range []string{"", "npu", "cpu"} {
				d, why, err := ConvertedDevice(m, v, flag)
				fmt.Fprintf(&b, "%s vendor=%q flag=%q: %s (%s) %v\n", m.Name, v, flag, d, why, err)
			}
		}
	}
	got := b.String()
	if testing.Verbose() {
		t.Log("\n" + got)
	}
	want := `BONSAIAI_BACKEND=coreml: apple
BONSAIAI_BACKEND=coreai: apple
BONSAIAI_BACKEND=intel: intel
BONSAIAI_BACKEND=levelzero: intel
BONSAIAI_BACKEND=openvino: intel
BONSAIAI_BACKEND=qnn: qualcomm
`
	if !strings.HasPrefix(got, want) {
		t.Errorf("got\n%s\nwant it to start with\n%s", got, want)
	}
	for _, line := range []string{
		`plain vendor="" flag="": cpu (no converted form of plain for this NPU (none)) <nil>`,
		`plain vendor="amd" flag="": cpu (no converted form of plain for this NPU (amd)) <nil>`,
		`plain vendor="amd" flag="npu": npu (--device) <nil>`,
		`plain vendor="apple" flag="": npu (the default) <nil>`,
		`plain vendor="intel" flag="": npu (the default) <nil>`,
		`plain vendor="qualcomm" flag="": cpu (no converted form of plain for this NPU (qualcomm)) <nil>`,
		`qualcomm-npu vendor="qualcomm" flag="": npu (models.yaml (qualcomm)) <nil>`,
		`amd-cpu vendor="amd" flag="": cpu (models.yaml (amd)) <nil>`,
		`amd-cpu vendor="amd" flag="npu": npu (--device) <nil>`,
	} {
		if !strings.Contains(got, line+"\n") {
			t.Errorf("no line %s in\n%s", line, got)
		}
	}
}
