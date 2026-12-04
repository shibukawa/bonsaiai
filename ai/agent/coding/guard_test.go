package coding

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestOutsideChange(t *testing.T) {
	c := &Config{Dir: t.TempDir()}
	c.defaults()
	for _, cmd := range []string{
		"rm -rf /tmp", "rm -rf /tmp/*", "rm -rf ~/x", "rm -rf ../x", "cd . && rm -r $HOME/a", "true; rm -rf /tmp",
		"echo hi > /tmp/f", "echo hi >/tmp/f", "ls 2>/var/log/x", "echo x >> ~/.bashrc", "mv a.txt /tmp/", "mv /tmp/a b",
		"cp a.txt ~/b", "find /tmp -name x -delete", `find / -exec rm {} \;`, "sudo rm -rf /", "dd if=/dev/zero of=/tmp/x",
		"FOO=1 rm /etc/x", `rm 'a b' "/tmp/c"`, "ls | xargs rm -f /tmp/y", "rm $(ls)", "tee /tmp/out < in", "(rm -rf /tmp)",
	} {
		if c.outsideChange(cmd, true) == "" {
			t.Errorf("%q was let through", cmd)
		}
	}
	for _, cmd := range []string{
		"rm -rf tmp", "rm -rf ./build", "echo hi > out.txt", "go test ./... 2>&1", "ls > /dev/null 2>&1", "cp /etc/hosts hosts.txt",
		"find . -name '*.o' -delete", "find /tmp -name x", "cat /tmp/x", "grep -r foo /tmp", "echo '> /tmp/x'", `echo "rm -rf /"`,
		"go build -o bin/app .", "ln -s /usr/bin/python3 py", "mkdir -p a/b && mv a/b c", "git status", "make check",
	} {
		if why := c.outsideChange(cmd, true); why != "" {
			t.Errorf("%q refused: %s", cmd, why)
		}
	}
	// with a sandbox, a variable's path is left to it; an explicit one is still refused
	if why := c.outsideChange("t=$(mktemp) && echo x > $t", false); why != "" {
		t.Errorf("a variable refused with a sandbox: %s", why)
	}
	if c.outsideChange("rm -rf /tmp", false) == "" {
		t.Error("rm -rf /tmp let through with a sandbox")
	}
}

// On Windows commands run in cmd: its own commands and switches, drives, paths from \ and Git's
// /c/x, and NUL.
func TestOutsideChangeWindows(t *testing.T) {
	if !windows {
		t.Skip("cmd's")
	}
	c := &Config{Dir: t.TempDir()}
	c.defaults()
	for _, cmd := range []string{
		`del /q C:\Windows\x`, `rd /s /q \Users`, `copy a.txt D:\x`, `move a.txt ..\b`, `rm -rf /c/Users`,
		`echo x > C:\x.txt`, `RM.EXE -rf /tmp`, `erase "C:\a b\c"`,
	} {
		if c.outsideChange(cmd, true) == "" {
			t.Errorf("%q was let through", cmd)
		}
	}
	for _, cmd := range []string{
		`del /q build\x.o`, `rd /s /q build`, `echo x > NUL`, `copy C:\Windows\win.ini w.ini`, `move a.txt b\c.txt`,
		`rm -rf ` + filepath.Join(c.Dir, "build"),
	} {
		if why := c.outsideChange(cmd, true); why != "" {
			t.Errorf("%q refused: %s", cmd, why)
		}
	}
}

func TestBashRefusesOutside(t *testing.T) {
	outside := filepath.Join(t.TempDir(), "keep")
	os.WriteFile(outside, []byte("x"), 0o644)
	c := &Config{Dir: t.TempDir()}
	c.defaults()
	out := c.bash(t.Context(), map[string]any{"command": "rm -f " + outside}).Text
	if !strings.HasPrefix(out, "Not run:") {
		t.Errorf("bash: %q", out)
	}
	if _, err := os.Stat(outside); err != nil {
		t.Error("the file outside was deleted")
	}
	c.Unconfined = true
	c.bash(t.Context(), map[string]any{"command": "rm -f " + outside})
	if _, err := os.Stat(outside); err == nil {
		t.Error("Unconfined did not run the command")
	}
}
