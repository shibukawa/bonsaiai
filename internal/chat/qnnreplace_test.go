package chat

import (
	"os"
	"path/filepath"
	"testing"
)

// A package made again takes the place of the one before, and what an earlier replace moved aside
// goes.
func TestReplaceDir(t *testing.T) {
	root := t.TempDir()
	dir := filepath.Join(root, "chat")
	for _, d := range []string{dir, dir + ".old-1", dir + ".new"} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join(dir, "a.qnn"), []byte("before"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir+".new", "b.qnn"), []byte("after"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := replaceDir(dir+".new", dir); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(dir, "a.qnn")); !os.IsNotExist(err) {
		t.Errorf("the package before is left: %v", err)
	}
	if raw, err := os.ReadFile(filepath.Join(dir, "b.qnn")); err != nil || string(raw) != "after" {
		t.Errorf("the new package: %q %v", raw, err)
	}
	for _, d := range []string{dir + ".old-1", dir + ".new"} {
		if _, err := os.Stat(d); !os.IsNotExist(err) {
			t.Errorf("%s is left: %v", filepath.Base(d), err)
		}
	}
}
