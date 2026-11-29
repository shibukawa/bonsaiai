package chat

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/shibukawa/hwnpu/internal/backend/coreai"
	"github.com/shibukawa/hwnpu/internal/catalog"
)

// The built-in models.yaml leaves the M1, M2 and M3 to the device (prebuilt.not_on); a file of
// one's own gives another list, and a name that is no chip is refused.
func TestPrebuiltNotOn(t *testing.T) {
	defer func(f func() string) { catalog.ChipName = f }(catalog.ChipName)
	defer LoadModels(nil, false, nil)
	if err := LoadModels(nil, false, nil); err != nil {
		t.Fatal(err)
	}
	for chip, off := range map[string]bool{"M1": true, "M2": true, "M3": true, "M4": false, "": false} {
		catalog.ChipName = func() string { return chip }
		if got := coreai.PrebuiltNotHere(); got != off {
			t.Errorf("%q: not here %v, want %v", chip, got, off)
		}
	}
	dir := t.TempDir()
	t.Setenv("XDG_CONFIG_HOME", dir) // no file of this machine's
	t.Setenv(ModelsEnv, "")
	own := filepath.Join(dir, "own.yaml")
	os.WriteFile(own, []byte("version: 1\nprebuilt:\n  not_on: [M1]\n"), 0o644)
	if err := LoadModels([]string{own}, true, nil); err != nil {
		t.Fatal(err)
	}
	catalog.ChipName = func() string { return "M2" }
	if coreai.PrebuiltNotHere() {
		t.Error("M2 left to the device after a file of one's own gave [M1]")
	}
	bad := filepath.Join(dir, "bad.yaml")
	os.WriteFile(bad, []byte("version: 1\nprebuilt:\n  not_on: [h13g]\n"), 0o644)
	if err := LoadModels([]string{bad}, true, nil); err == nil {
		t.Error("not_on [h13g] taken")
	}
}
