package coding

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// TestSandbox runs commands the guard cannot read (a script that deletes, a variable it
// cannot see the value of) and checks that the sandbox stops them outside the directory.
func TestSandbox(t *testing.T) {
	if !Sandboxed() {
		t.Skip("no Landlock")
	}
	outside := filepath.Join(t.TempDir(), "keep")
	os.WriteFile(outside, []byte("x"), 0o644)
	c := &Config{Dir: t.TempDir()}
	c.defaults()
	os.WriteFile(filepath.Join(c.Dir, "del.sh"), []byte("rm -f \"$1\"; echo written > \"$1.new\"\n"), 0o755)
	out := c.bash(t.Context(), map[string]any{"command": "sh del.sh " + outside}).Text
	if _, err := os.Stat(outside); err != nil {
		t.Fatalf("the sandbox let a script delete %s: %s", outside, out)
	}
	if _, err := os.Stat(outside + ".new"); err == nil {
		t.Errorf("the sandbox let a script write beside it: %s", out)
	}
	out = c.bash(t.Context(), map[string]any{"command": "echo hi > in.txt && mkdir -p d && mv in.txt d/ && cat d/in.txt && t=$(mktemp) && echo tmp > $t && cat $t && echo ok > /dev/null"}).Text
	if !strings.Contains(out, "hi") || !strings.Contains(out, "tmp") || strings.Contains(out, "exit status") {
		t.Errorf("work inside the directory failed: %q", out)
	}
	if strings.HasPrefix(os.Getenv("TMPDIR"), c.Dir) {
		t.Error("the agent's own TMPDIR changed")
	}
	// the agent's own process is not confined
	if err := os.WriteFile(outside+".mine", []byte("y"), 0o644); err != nil {
		t.Errorf("the agent itself was confined: %v", err)
	}
}
