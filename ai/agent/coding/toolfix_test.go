package coding

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/ai/text"
)

// Calls written as text in other models' formats are read: Qwen3-Coder's XML (LFM3-1.7B's answer
// of 2026-12-18, a tool that does not exist) and Hermes' JSON; prose alone is no call.
func TestTextCalls(t *testing.T) {
	cases := []struct {
		answer, name, args, rest string
	}{
		{"<function=list_dir>\n<parameter=path>\n/root\n</parameter>\n</function>\n</tool_call>", "list_dir", `{"path":"/root"}`, ""},
		{"Let me look.\n<tool_call>\n<function=read>\n<parameter=path>\nmain.go\n</parameter>\n</function>\n</tool_call>", "read", `{"path":"main.go"}`, "Let me look."},
		{`<tool_call>{"name": "bash", "arguments": {"command": "go test ./..."}}</tool_call>`, "bash", `{"command": "go test ./..."}`, ""},
	}
	for _, c := range cases {
		got, rest := textCalls(c.answer)
		if len(got) != 1 || got[0].Name != c.name || rest != c.rest {
			t.Errorf("%q: %+v, rest %q", c.answer, got, rest)
			continue
		}
		var a, b any
		_ = json.Unmarshal([]byte(got[0].Arguments), &a)
		_ = json.Unmarshal([]byte(c.args), &b)
		if ja, _ := json.Marshal(a); string(ja) != func() string { jb, _ := json.Marshal(b); return string(jb) }() {
			t.Errorf("%q: arguments %s, want %s", c.answer, got[0].Arguments, c.args)
		}
	}
	if got, _ := textCalls("Done: the function parameters are fine."); got != nil {
		t.Errorf("prose read as calls: %+v", got)
	}
}

// A call written as text in the answer runs (here a tool that does not exist, which is said with
// the tools there are) and the task goes on to its real answer, not ending at the text.
func TestRunTextCall(t *testing.T) {
	dir := project(t)
	m := &script{answers: []text.Answer{
		said("<function=list_dir>\n<parameter=path>\n/root\n</parameter>\n</function>\n</tool_call>"),
		said("Listed nothing; done."),
	}}
	s, err := New(m, Config{Dir: dir})
	if err != nil {
		t.Fatal(err)
	}
	got, err := s.Run(context.Background(), "list the files", Events{})
	if err != nil || got != "Listed nothing; done." {
		t.Fatalf("Run = %q, %v", got, err)
	}
	last := m.seen[len(m.seen)-1]
	tool := last[len(last)-1]
	if tool.Role != "tool" || !strings.Contains(tool.Text, `There is no tool "list_dir"`) {
		t.Errorf("the call's result: %+v", tool)
	}
}

// bash's command given as gpt-oss-20b's training had it ("cmd", an array) is the command.
func TestNormalizeArgs(t *testing.T) {
	for _, c := range []struct {
		args map[string]any
		want string
	}{
		{map[string]any{"cmd": []any{"bash", "-lc", "ls -R"}}, "ls -R"},
		{map[string]any{"cmd": "go test ./..."}, "go test ./..."},
		{map[string]any{"command": []any{"ls", "-la", "my dir"}}, "ls -la 'my dir'"},
		{map[string]any{"command": "pwd"}, "pwd"},
	} {
		normalizeArgs("bash", c.args)
		if got := c.args["command"]; got != c.want {
			t.Errorf("%v: command %q, want %q", c.args, got, c.want)
		}
		if _, ok := c.args["cmd"]; ok {
			t.Errorf("%v: cmd left", c.args)
		}
	}
}

// read's line_start and line_end are its offset and limit.
func TestNormalizeRead(t *testing.T) {
	args := map[string]any{"path": "a.go", "line_start": 3.0, "line_end": 7.0}
	normalizeArgs("read", args)
	if args["offset"] != 3.0 || args["limit"] != 5.0 || args["line_start"] != nil || args["line_end"] != nil {
		t.Errorf("read: %v", args)
	}
}

// A call of bash in gpt-oss-20b's form runs; a read of a directory lists it.
func TestCmdAndDirRead(t *testing.T) {
	skipShell(t)
	dir := project(t)
	cfg := Config{Dir: dir}
	if got := run(t, cfg, call("bash", map[string]any{"cmd": []any{"bash", "-lc", "echo hi"}})); !strings.Contains(got, "hi") {
		t.Errorf("cmd: %q", got)
	}
	if err := os.MkdirAll(filepath.Join(dir, "sub", "inner"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "sub", "a.go"), []byte("package sub\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if got := run(t, cfg, call("read", map[string]any{"path": "sub"})); got != "sub is a directory of 2 entries:\na.go\ninner/" {
		t.Errorf("read of a directory: %q", got)
	}
}

// A path under another root names the working directory's file (LFM3-1.7B's /root, FrogNano-4B's
// /testbed); a new file only under a project root, not /tmp.
func TestForeignRoot(t *testing.T) {
	dir := project(t)
	c := &Config{Dir: dir}
	if got := c.resolve("/root/main.go", false); got != filepath.Join(dir, "main.go") {
		t.Errorf("/root/main.go: %s", got)
	}
	if got := c.resolve("/testbed/x/y/main.go", false); got != filepath.Join(dir, "main.go") {
		t.Errorf("deeper: %s", got)
	}
	if got := c.resolve("/testbed/new.go", true); got != filepath.Join(dir, "new.go") {
		t.Errorf("new under /testbed: %s", got)
	}
	if got := c.resolve("/tmp/zz_new.go", true); strings.HasPrefix(got, dir) {
		t.Errorf("/tmp taken in: %s", got)
	}
	if got := c.resolve("/root/none.go", false); strings.HasPrefix(got, dir) {
		t.Errorf("a missing file taken in: %s", got)
	}
}

// The alias learned from a file found under another root (/root/mahjong) places new files and
// commands in the working directory, not in a subdirectory that shares the alias's last name.
func TestAlias(t *testing.T) {
	dir := project(t)
	if err := os.MkdirAll(filepath.Join(dir, "mahjong"), 0o755); err != nil {
		t.Fatal(err)
	}
	c := &Config{Dir: dir}
	if got := c.resolve("/root/mahjong/main.go", false); got != filepath.Join(dir, "main.go") || c.alias != "/root/mahjong" {
		t.Fatalf("read: %s, alias %q", got, c.alias)
	}
	if got := c.resolve("/root/mahjong/web/index.html", true); got != filepath.Join(dir, "web", "index.html") {
		t.Errorf("new file: %s", got)
	}
	if got := c.unalias("cd /root/mahjong && go test ./... && ls /root/mahjong/web /root/mahjongx"); got != "cd "+dir+" && go test ./... && ls "+dir+"/web /root/mahjongx" {
		t.Errorf("command: %q", got)
	}
}
