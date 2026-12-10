package daemon

import (
	"context"
	"io"
	"path/filepath"
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/aieng"
)

// withEngine runs the test as a process with the engine (ai/engine imported) or without one.
func withEngine(t *testing.T, has bool) {
	t.Helper()
	was := aieng.E
	t.Cleanup(func() { aieng.E = was })
	aieng.E = nil
	if has {
		aieng.E = struct{ aieng.Engine }{}
	}
}

// A message names BONSAIAI_DAEMON=off as a way around bonsaiaid only to a process that has the engine
// to run the models in: without one off is an error too.
func TestOffInMessages(t *testing.T) {
	defer func(b [][]byte) { Builtin = b }(Builtin)
	Builtin = [][]byte{[]byte("models"), []byte("recipes")}
	t.Setenv(SocketEnv, filepath.Join(shortDir(t), "none.sock"))
	t.Setenv(ModeEnv, "on")
	const off, engine = ModeEnv + "=off", "ai/engine"
	for _, has := range []bool{true, false} {
		withEngine(t, has)
		_, err := Use(context.Background(), "on", io.Discard)
		if err == nil || !strings.Contains(err.Error(), "bonsaiai service install") {
			t.Fatalf("engine %v: on without a daemon: %v", has, err)
		}
		if got := strings.Contains(err.Error(), off); got != has {
			t.Errorf("engine %v: on without a daemon names %s: %v (%v)", has, off, got, err)
		}
		note := VersionNote(Hello{Build: "b", Definitions: "0123456789ab"})
		if !strings.Contains(note, "bonsaiai service restart") || strings.Contains(note, off) != has {
			t.Errorf("engine %v: the note of other definitions: %q", has, note)
		}
		if got := InProcess(); !strings.HasPrefix(got, off) || strings.Contains(got, engine) == has {
			t.Errorf("engine %v: InProcess: %q", has, got)
		}
	}
}
