package airole

import (
	"fmt"
	"strings"
	"testing"
)

// TestForTargetUnchanged pins the NPU of each target, as before its table moved to
// internal/npuspec (2026-12-06).
func TestForTargetUnchanged(t *testing.T) {
	var b strings.Builder
	for _, target := range []string{"amd-xdna2", "coreai", "coreml", "qnn-v81", "qnn-v73", "qnn", "qnn-", "intel", "coreai-h17", ""} {
		n, err := ForTarget(target)
		fmt.Fprintf(&b, "%q: %+v %v\n", target, n, err)
	}
	want := `"amd-xdna2": {Vendor:amd Target:amd-xdna2 Device: Format:} <nil>
"coreai": {Vendor:apple Target:coreai Device:coreai Format:coreai} <nil>
"coreml": {Vendor: Target:coreml Device: Format:coreml} <nil>
"qnn-v81": {Vendor:qualcomm Target:qnn Device:qnn Format:qnn} <nil>
"qnn-v73": {Vendor:qualcomm Target:qnn Device:qnn Format:qnn} <nil>
"qnn": {Vendor: Target: Device: Format:} ai: no target "qnn" to prepare models for (amd-xdna2, coreai, coreml, qnn-ARCH)
"qnn-": {Vendor:qualcomm Target:qnn Device:qnn Format:qnn} <nil>
"intel": {Vendor: Target: Device: Format:} ai: no target "intel" to prepare models for (amd-xdna2, coreai, coreml, qnn-ARCH)
"coreai-h17": {Vendor: Target: Device: Format:} ai: no target "coreai-h17" to prepare models for (amd-xdna2, coreai, coreml, qnn-ARCH)
"": {Vendor: Target: Device: Format:} ai: no target "" to prepare models for (amd-xdna2, coreai, coreml, qnn-ARCH)
`
	if got := b.String(); got != want {
		t.Errorf("got\n%s\nwant\n%s", got, want)
	}
}
