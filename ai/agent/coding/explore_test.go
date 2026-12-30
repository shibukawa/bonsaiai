package coding

import (
	"context"
	"github.com/shibukawa/bonsaiai/ai/text"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// explore shows a function of the directory with its uses, and the file counts as read: edit
// changes it with no read before.
func TestExplore(t *testing.T) {
	dir := project(t)
	s := sess(t, Config{Dir: dir, Tools: []string{"read", "edit", "explore"}})
	got, _ := s.call(context.Background(), call("explore", map[string]any{"query": "add"}), Events{})
	for _, want := range []string{"main.go lines 5-7, func add:\nfunc add(a, b int) int {\n\treturn a - b\n}\n", "Used by: main (main.go:10)"} {
		if !strings.Contains(got, want) {
			t.Errorf("no %q in\n%s", want, got)
		}
	}
	if got, _ := s.call(context.Background(), call("edit", map[string]any{"path": "main.go", "old": "return a - b", "new": "return a + b"}), Events{}); got != "Edited main.go at line 6." {
		t.Errorf("edit after explore: %q", got)
	}
	// the change is seen at the next call
	if got, _ := s.call(context.Background(), call("explore", map[string]any{"query": "add"}), Events{}); !strings.Contains(got, "return a + b") {
		t.Errorf("after the edit:\n%s", got)
	}
	if got, _ := s.call(context.Background(), call("explore", map[string]any{}), Events{}); !strings.Contains(got, "query") {
		t.Errorf("no query: %q", got)
	}
	if !strings.Contains(s.System(), "- To find code, call explore") {
		t.Errorf("no rule:\n%s", s.System())
	}
}

// CodeMap puts the map of the code in the system prompt.
func TestCodeMap(t *testing.T) {
	dir := project(t)
	if got := sess(t, Config{Dir: dir}).System(); strings.Contains(got, "Code (") {
		t.Errorf("a map without CodeMap:\n%s", got)
	}
	if got := sess(t, Config{Dir: dir, CodeMap: 500}).System(); !strings.Contains(got, "\n\nCode (each file with its declarations):\nmain.go: add(a, b int) int; main()\n") {
		t.Errorf("no map:\n%s", got)
	}
}

func TestGrepName(t *testing.T) {
	for cmd, want := range map[string]string{
		`grep -rn "AddComment" internal`:             "AddComment",
		`grep -rn 'func liftToTop' . --include=*.go`: "liftToTop",
		`git grep -n Store.Save`:                     "Store.Save",
		`rg -n authed internal/api`:                  "authed",
		`grep -rn "auth.Can\|auth.Require" .`:        "",
		`grep -n "func.*authed" internal/api/*.go`:   "",
		`find . -name '*.go' | xargs grep -l viewer`: "viewer",
		`ls internal`:                    "",
		`grep -C 3 -n moveItem items.go`: "moveItem",
	} {
		if got := grepName(cmd); got != want {
			t.Errorf("grepName(%q) = %q, want %q", cmd, got, want)
		}
	}
}

// A grep for a name the code defines is followed by a hint of explore, twice a task at most;
// not without explore, nor for a name the code does not define.
func TestGrepHint(t *testing.T) {
	dir := project(t)
	s := sess(t, Config{Dir: dir, Tools: []string{"bash", "explore"}})
	if got := s.grepHint("grep -n add main.go"); !strings.Contains(got, "explore add shows add's source") {
		t.Errorf("hint: %q", got)
	}
	if got := s.grepHint("grep -n nothing main.go"); got != "" {
		t.Errorf("an unknown name: %q", got)
	}
	s.grepHint("grep -n main main.go")
	if got := s.grepHint("grep -n add main.go"); got != "" {
		t.Errorf("a third hint: %q", got)
	}
	if got := sess(t, Config{Dir: dir, Tools: []string{"bash"}}).grepHint("grep -n add main.go"); got != "" {
		t.Errorf("without explore: %q", got)
	}
}

// With CodeHints, ls of a directory of Go code is followed by its files' declarations and a grep
// of a name by where it is defined, each once a task.
func TestCodeHints(t *testing.T) {
	skipShell(t)
	dir := project(t)
	os.MkdirAll(filepath.Join(dir, "calc"), 0o755)
	os.WriteFile(filepath.Join(dir, "calc", "calc.go"), []byte("package calc\n\n// Sum adds.\nfunc Sum(a, b int) int { return a + b }\n"), 0o644)
	s := sess(t, Config{Dir: dir, Tools: []string{"bash"}, CodeHints: true})
	ls := func(cmd string) string {
		out, _ := s.call(context.Background(), call("bash", map[string]any{"command": cmd}), Events{})
		return out
	}
	if got := ls("ls -F calc/"); !strings.Contains(got, "calc.go\n[Code in calc (package calc):\ncalc.go: Sum]") {
		t.Errorf("ls: %q", got)
	}
	if got := ls("ls calc"); strings.Contains(got, "[Go code") {
		t.Errorf("ls again: %q", got)
	}
	if got := ls("grep -rn add ."); !strings.Contains(got, "[add is defined at main.go:5: func add(a, b int) int. Used by main (main.go:10)]") {
		t.Errorf("grep: %q", got)
	}
	if got := ls("ls"); !strings.Contains(got, "[Code in . (package main):\nmain.go: add, main]") {
		t.Errorf("ls of the root: %q", got)
	}
	// without CodeHints nothing follows
	if got, _ := sess(t, Config{Dir: dir, Tools: []string{"bash"}}).call(context.Background(), call("bash", map[string]any{"command": "ls calc"}), Events{}); strings.Contains(got, "[") {
		t.Errorf("without CodeHints: %q", got)
	}
}

func TestLsDirs(t *testing.T) {
	for cmd, want := range map[string][]string{
		"ls":                    {"."},
		"ls -F internal/ web/":  {"internal", "web"},
		"ls -la ./internal/api": {"internal/api"},
		"cd x && ls internal":   {"internal"},
		"ls internal | grep go": nil,
		"ls ../other":           nil,
		"grep -rn ls .":         nil,
	} {
		if got := lsDirs(cmd); !slices.Equal(got, want) {
			t.Errorf("lsDirs(%q) = %q, want %q", cmd, got, want)
		}
	}
}

// Whatever the code search: a grep for the definition of a name Go predeclares says so, once,
// and the third search for one pattern says that it finds the same lines.
func TestSearchHints(t *testing.T) {
	skipShell(t)
	dir := project(t)
	os.WriteFile(filepath.Join(dir, "go.mod"), []byte("module m\n\ngo 1.24\n"), 0o644)
	os.WriteFile(filepath.Join(dir, "size.go"), []byte("package main\n\nfunc size(s []int) int { return len(s) }\n"), 0o644)
	s := sess(t, Config{Dir: dir, Tools: []string{"bash"}})
	run := func(cmd string) string {
		out, _ := s.call(context.Background(), call("bash", map[string]any{"command": cmd}), Events{})
		return out
	}
	if got := run(`grep -rn "func min" .`); !strings.Contains(got, "[min is predeclared in Go: a builtin since Go 1.21") {
		t.Errorf("func min: %q", got)
	}
	if got := run(`grep -rn "func min" . --include=*.go`); strings.Contains(got, "predeclared") {
		t.Errorf("twice: %q", got)
	}
	if got := run(`grep -n len size.go`); strings.Contains(got, "predeclared") {
		t.Errorf("a grep of uses: %q", got)
	}
	if got := run(`grep -rn 'func min' internal`); !strings.Contains(got, `[This is search 3 for "func min" in this task`) {
		t.Errorf("the third: %q", got)
	}
	if got := run(`grep -rn "func min" .`); strings.Contains(got, "This is search") {
		t.Errorf("the fourth: %q", got)
	}
}

func TestGrepPattern(t *testing.T) {
	for cmd, want := range map[string]string{
		`grep -rn "func min" . --include='*.go'`:                 "func min",
		`find . -name '*.go' | xargs grep -n "move" 2>/dev/null`: "move",
		`grep -n shift internal/service/ranking.go -A 20`:        "shift",
		`git grep -n 'liftToTop'`:                                "liftToTop",
		`ls internal`:                                            "",
	} {
		if got := grepPattern(cmd); got != want {
			t.Errorf("grepPattern(%q) = %q, want %q", cmd, got, want)
		}
	}
}

// An old that occurs more than once is answered with where, and in which declarations.
func TestEditOccurs(t *testing.T) {
	dir := t.TempDir()
	src := "package main\n\nfunc a() int {\n\treturn 1\n}\n\nfunc b() int {\n\treturn 1\n}\n"
	os.WriteFile(filepath.Join(dir, "x.go"), []byte(src), 0o644)
	s := sess(t, Config{Dir: dir})
	s.call(context.Background(), call("read", map[string]any{"path": "x.go"}), Events{})
	got, _ := s.call(context.Background(), call("edit", map[string]any{"path": "x.go", "old": "\treturn 1", "new": "\treturn 2"}), Events{})
	if !strings.Contains(got, "old occurs 2 times in x.go: at line 4 (in a), line 8 (in b).") {
		t.Errorf("edit: %q", got)
	}
}

// line says which occurrence of old to change; an old not found is answered with the lines most
// like it.
func TestEditLineAndClosest(t *testing.T) {
	dir := t.TempDir()
	src := "package main\n\nfunc a() int {\n\treturn 1\n}\n\nfunc b(x int) int {\n\tif x > 0 {\n\t\treturn 1\n\t} else if x < 0 {\n\t\treturn -1\n\t}\n\treturn 0\n}\n"
	os.WriteFile(filepath.Join(dir, "x.go"), []byte(src), 0o644)
	s := sess(t, Config{Dir: dir})
	s.call(context.Background(), call("read", map[string]any{"path": "x.go"}), Events{})
	edit := func(args map[string]any) string {
		args["path"] = "x.go"
		out, _ := s.call(context.Background(), call("edit", args), Events{})
		return out
	}
	if got := edit(map[string]any{"old": "return 1", "new": "return 2", "line": 9}); got != "Edited x.go at line 9." {
		t.Errorf("line: %q", got)
	}
	if b, _ := os.ReadFile(filepath.Join(dir, "x.go")); !strings.Contains(string(b), "\treturn 1\n}\n\nfunc b") || !strings.Contains(string(b), "\t\treturn 2\n") {
		t.Errorf("file:\n%s", b)
	}
	// the "} " of the line left out
	got := edit(map[string]any{"old": "\telse if x < 0 {\n\t\treturn -1\n\t}", "new": "x"})
	if !strings.Contains(got, "The lines most like it are lines 10-12, as the file has them:\n\t} else if x < 0 {\n\t\treturn -1\n\t}\n") {
		t.Errorf("closest: %q", got)
	}
	if got := edit(map[string]any{"old": "nothing like it at all", "new": "x"}); !strings.HasSuffix(got, "Read the file and copy the text exactly, with its indentation.") {
		t.Errorf("none alike: %q", got)
	}
}

// An answer with a call that could not be read is sent back, twice at most.
func TestBrokenCallSentBack(t *testing.T) {
	dir := project(t)
	broken := text.Answer{Raw: "<|channel|>commentary to=functions.explore<|constrain|>??", Text: "", Finish: "stop"}
	m := &script{answers: []text.Answer{broken, broken, broken}}
	s, _ := New(m, Config{Dir: dir})
	s.Run(context.Background(), "fix add", Events{})
	if len(m.seen) != 3 || !strings.Contains(m.seen[1][len(m.seen[1])-1].Text, "could not be read") {
		t.Errorf("requests %d", len(m.seen))
	}
}
