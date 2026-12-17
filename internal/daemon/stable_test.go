package daemon

import (
	"os"
	"path/filepath"
	"testing"
)

func TestStableHomebrew(t *testing.T) {
	prefix := t.TempDir()
	cellar := filepath.Join(prefix, "Cellar", "bonsaiai", "0.6.0", "bin", "bonsaiaid")
	if err := os.MkdirAll(filepath.Dir(cellar), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(cellar, []byte("x"), 0o755); err != nil {
		t.Fatal(err)
	}
	// no opt link yet: as it is
	if got := Stable(cellar); got != cellar {
		t.Errorf("Stable without opt = %s, want %s", got, cellar)
	}
	if err := os.MkdirAll(filepath.Join(prefix, "opt"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(filepath.Join("..", "Cellar", "bonsaiai", "0.6.0"), filepath.Join(prefix, "opt", "bonsaiai")); err != nil {
		t.Fatal(err)
	}
	want := filepath.Join(prefix, "opt", "bonsaiai", "bin", "bonsaiaid")
	if got := Stable(cellar); got != want {
		t.Errorf("Stable = %s, want %s", got, want)
	}
	// opt linking another version: not the same file, as it is
	other := filepath.Join(prefix, "Cellar", "bonsaiai", "0.5.0", "bin", "bonsaiaid")
	os.MkdirAll(filepath.Dir(other), 0o755)
	os.WriteFile(other, []byte("y"), 0o755)
	if got := Stable(other); got != other {
		t.Errorf("Stable of another version = %s, want %s", got, other)
	}
	// not Homebrew's
	if got := Stable("/usr/local/bin/bonsaiaid"); got != "/usr/local/bin/bonsaiaid" {
		t.Errorf("Stable = %s", got)
	}
}
