package llm

import (
	"context"
	"fmt"
	"os"
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/npuspec"
)

// compatNames are the names a command's --backend, BONSAIAI_BACKEND or a recipe may give: the
// device backends, the program formats and names of neither.
var compatNames = []string{"", "coreml", "coreai", "intel", "levelzero", "openvino", "qnn", "xdna", "amd", "amd-xdna2", "CoreML", "bogus"}

// TestDeviceNamesUnchanged pins what the functions of device.go and backends.go answer for every
// name, as they answered before their tables moved to internal/npuspec (2026-12-06).
func TestDeviceNamesUnchanged(t *testing.T) {
	t.Setenv(BackendEnv, "")
	var b strings.Builder
	for _, n := range compatNames {
		order, err := deviceBackends(n)
		fmt.Fprintf(&b, "%q: ProgramBackend=%q deviceBackends=%q,%v DeviceBackend=%q ProgramExt=%q AppleFormat=%v NeuralEngine=%v TargetName=%q GraphFormat(int4)=%q GraphFormat(q4)=%q",
			n, ProgramBackend(n), order, err, DeviceBackend(n), ProgramExt(n), AppleFormat(n), NeuralEngine(n), TargetName(n), GraphFormat(n, "int4"), GraphFormat(n, "q4"))
		for _, f := range compatNames {
			fmt.Fprintf(&b, " ExportDevice(%q)=%q", f, ExportDevice(f, n))
		}
		// ProgramFormat and NativeFormat look for a device only for a name that is neither a
		// format nor a device backend's
		if ProgramBackend(n) != "" {
			pf, err1 := ProgramFormat(context.Background(), n)
			nf, err2 := NativeFormat(context.Background(), n)
			fmt.Fprintf(&b, " ProgramFormat=%q,%v NativeFormat=%q,%v", pf, err1, nf, err2)
		}
		b.WriteString("\n")
	}
	compareGolden(t, "testdata/device-names.txt", b.String())
}

// compareGolden fails when got differs from the file golden; BONSAIAI_UPDATE_GOLDEN=1 writes it.
func compareGolden(t *testing.T, golden, got string) {
	t.Helper()
	if os.Getenv("BONSAIAI_UPDATE_GOLDEN") == "1" {
		if err := os.WriteFile(golden, []byte(got), 0o644); err != nil {
			t.Fatal(err)
		}
		return
	}
	want, err := os.ReadFile(golden)
	if err != nil {
		t.Fatal(err)
	}
	if got != string(want) {
		gl, wl := strings.Split(got, "\n"), strings.Split(string(want), "\n")
		for i := range min(len(gl), len(wl)) {
			if gl[i] != wl[i] {
				t.Fatalf("%s line %d:\n got %s\nwant %s", golden, i+1, gl[i], wl[i])
			}
		}
		t.Fatalf("%s: %d lines, want %d", golden, len(gl), len(wl))
	}
}

// TestGraphNPUsAreGraphFormats checks that the graph NPUs here are the formats npuspec says
// compile whole graphs, and that the constants name its formats.
func TestGraphNPUsAreGraphFormats(t *testing.T) {
	for _, f := range npuspec.Formats {
		g, ok := GraphNPUOf(f.Name)
		if ok != f.Graph {
			t.Errorf("format %s: GraphNPUOf %v, npuspec Graph %v", f.Name, ok, f.Graph)
		}
		if ok && g.Name == "" {
			t.Errorf("format %s: no name", f.Name)
		}
	}
	for _, c := range []string{BackendCoreML, BackendCoreAI, BackendIntel, BackendQNN} {
		if _, ok := npuspec.FormatOf(c); !ok {
			t.Errorf("no format %s in npuspec", c)
		}
	}
}
