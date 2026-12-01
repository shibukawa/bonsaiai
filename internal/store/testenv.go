package store

import (
	"os"
	"strings"
	"testing"
)

// TestSourceEnv names, in a test binary, a real source a test may read (a NAS's URL, as
// SourceEnv takes it): the tests that need one take it from here and skip without it, as the S3
// test takes BONSAIAI_TEST_S3_ENDPOINT.
const TestSourceEnv = "BONSAIAI_TEST_SOURCE"

// A test binary reaches no source of the shell it runs in: the variables of SourceEnv it was
// started with (a developer's NAS, written back to: ?writeback=true) are taken out before any
// test runs, so that no test reads from it, or writes to it, unless it sets a source itself
// (t.Setenv, a folder or a server of its own), and every test runs alike with or without one.
// The .env files are not read in a test binary either (internal/envfile).
func init() {
	if testing.Testing() {
		clearSourceEnv()
	}
}

// clearSourceEnv unsets the variables of SourceEnv (SourceEnv, SourceEnv_1, ...) and forgets the
// sources set from them.
func clearSourceEnv() {
	for _, kv := range os.Environ() {
		k, _, _ := strings.Cut(kv, "=")
		if k == SourceEnv || strings.HasPrefix(k, SourceEnv+"_") {
			os.Unsetenv(k)
		}
	}
	SetSources(nil, HuggingFace())
}

// TestSource is the source TestSourceEnv names for a test that reads a real one; it skips the
// test when the variable is not set (no NAS here), and fails it when the value is not a source.
func TestSource(t testing.TB) Source {
	t.Helper()
	v := os.Getenv(TestSourceEnv)
	if strings.TrimSpace(v) == "" {
		t.Skipf("%s is not set: no real source to read", TestSourceEnv)
	}
	s, err := ParseSource(TestSourceEnv, v)
	if err != nil {
		t.Fatal(err)
	}
	return s
}
