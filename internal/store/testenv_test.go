package store

import (
	"os"
	"path/filepath"
	"testing"
)

// A test binary starts with no source of its shell: init took out SourceEnv's variables, and
// clearSourceEnv takes out any set since (SourceEnv_N too, not another variable of the prefix).
func TestNoShellSource(t *testing.T) {
	if v := os.Getenv(SourceEnv); v != "" {
		t.Errorf("%s=%q in a test binary", SourceEnv, v)
	}
	t.Setenv(SourceEnv, "file:///nas")
	t.Setenv(SourceEnv+"_2", "file:///nas2")
	t.Setenv(SourceEnv+"S", "kept")
	clearSourceEnv()
	for _, k := range []string{SourceEnv, SourceEnv + "_2"} {
		if v, ok := os.LookupEnv(k); ok {
			t.Errorf("%s=%q left", k, v)
		}
	}
	if os.Getenv(SourceEnv+"S") != "kept" {
		t.Errorf("%sS taken out too", SourceEnv)
	}
	if len(Sources()) != 0 && !IsHub(Sources()[0]) {
		t.Errorf("sources %v", Sources())
	}
}

// TestSource skips without TestSourceEnv and gives the source it names.
func TestTestSource(t *testing.T) {
	t.Setenv(TestSourceEnv, "file:///"+filepath.ToSlash(t.TempDir()))
	if s := TestSource(t); s.String() == "" {
		t.Errorf("source %v", s)
	}
	t.Run("unset", func(t *testing.T) {
		t.Setenv(TestSourceEnv, "")
		TestSource(t)
		t.Error("not skipped")
	})
}
