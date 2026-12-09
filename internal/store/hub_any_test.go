package store

import (
	"runtime"
	"testing"
)

// The entries of any are read at the commit of the machine's conversions, else at the
// repository's any (a model that runs on the CPU alone has no other).
func TestHubPinAny(t *testing.T) {
	if got := HubPin(map[string]string{"any": "c-any"}, "any", ""); got != "c-any" {
		t.Errorf("any alone: %q", got)
	}
	want := "c-amd"
	if runtime.GOOS == "darwin" {
		want = "c-apple"
	}
	if got := HubPin(map[string]string{"any": "c-any", "amd-xdna2": "c-amd", "apple": "c-apple"}, "any", ""); got != want {
		t.Errorf("with conversions: %q, want %q", got, want)
	}
	// a Mac whose model runs Core ML packages alone (Supertonic): their commit
	want = "c-amd"
	if runtime.GOOS == "darwin" {
		want = "c-coreml"
	}
	if got := HubPin(map[string]string{"amd-xdna2": "c-amd", "coreml": "c-coreml"}, "any", ""); got != want {
		t.Errorf("Core ML alone: %q, want %q", got, want)
	}
	if got := HubPin(map[string]string{"amd-xdna2": "c-amd", "coreml": "c-coreml"}, "any", "h14g"); got != "c-coreml" {
		t.Errorf("Core ML alone on a Mac: %q", got)
	}
}
