package coding

import (
	"context"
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
