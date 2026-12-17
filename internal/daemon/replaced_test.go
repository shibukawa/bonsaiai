package daemon

import (
	"os"
	"path/filepath"
	"testing"
	"time"
)

// TestExecutableReplaced: what replaces the supervisor's executable, as go install, an installer
// and a package manager do it, is seen; the file left as it was is not.
func TestExecutableReplaced(t *testing.T) {
	dir := t.TempDir()
	exe := filepath.Join(dir, "bonsaiaid")
	write := func(path string) {
		t.Helper()
		if err := os.WriteFile(path, []byte("x"), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	start := func() os.FileInfo {
		t.Helper()
		write(exe)
		fi, err := os.Stat(exe)
		if err != nil {
			t.Fatal(err)
		}
		return fi
	}

	fi := start()
	if executableReplaced(exe, fi) {
		t.Error("the same file: replaced")
	}
	if executableReplaced(exe, nil) {
		t.Error("not known at the start: replaced")
	}

	// another file renamed over it (dpkg, rpm, go install), its time kept as the package's
	fi = start()
	next := exe + ".new"
	write(next)
	if err := os.Chtimes(next, fi.ModTime(), fi.ModTime()); err != nil {
		t.Fatal(err)
	}
	if err := os.Rename(next, exe); err != nil {
		t.Fatal(err)
	}
	if !executableReplaced(exe, fi) {
		t.Error("another file with the same time: not replaced")
	}

	// the same file written again
	fi = start()
	later := fi.ModTime().Add(time.Minute)
	if err := os.Chtimes(exe, later, later); err != nil {
		t.Fatal(err)
	}
	if !executableReplaced(exe, fi) {
		t.Error("written again: not replaced")
	}

	// removed (the package removed)
	fi = start()
	if err := os.Remove(exe); err != nil {
		t.Fatal(err)
	}
	if !executableReplaced(exe, fi) {
		t.Error("removed: not replaced")
	}
}
