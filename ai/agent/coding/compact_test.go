package coding

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/ai/text"
)

// Past ContextLimit, with nothing left to fold, the rounds before the latest call become the
// notes the model writes: the next request has the system prompt, the task with the notes, and
// the latest call with its result; the task goes on to its answer.
func TestCompact(t *testing.T) {
	dir := project(t)
	line := strings.Repeat("x", 79) + "\n"
	for name, n := range map[string]int{"small.txt": 20, "big.txt": 25} { // 400 and 500 tokens
		if err := os.WriteFile(filepath.Join(dir, name), []byte(strings.Repeat(line, n)), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	m := &script{answers: []text.Answer{
		calls(call("read", map[string]any{"path": "small.txt"})),
		calls(call("read", map[string]any{"path": "big.txt"})),
		said("NOTES: small.txt and big.txt are lines of x."),
		said("done"),
	}}
	s, err := New(m, Config{Dir: dir, Reserve: 1})
	if err != nil {
		t.Fatal(err)
	}
	base, _ := s.Count(context.Background())
	s.cfg.ContextLimit = base + 900 // the two reads do not fit, the latest alone does
	var notes []string
	got, err := s.Run(context.Background(), "read the two files", Events{Note: func(n string) { notes = append(notes, n) }})
	if err != nil || got != "done" {
		t.Fatalf("Run = %q, %v (notes %q)", got, err, notes)
	}
	if len(m.seen) != 4 || m.seen[2][len(m.seen[2])-1].Text != compactAsk {
		t.Fatalf("the third request is not the notes': %d requests", len(m.seen))
	}
	last := m.seen[3]
	if len(last) != 4 || last[0].Role != "system" || !strings.Contains(last[1].Text, "NOTES: small.txt") ||
		last[2].Role != "assistant" || last[3].Role != "tool" || strings.Count(last[3].Text, "xxxx") < 20 {
		var roles []string
		for _, m := range last {
			roles = append(roles, m.Role)
		}
		t.Errorf("after the compaction: %q", roles)
	}
	if len(notes) == 0 || !strings.Contains(notes[len(notes)-1], "compacted") {
		t.Errorf("notes: %q", notes)
	}
}

// The window is the model's context, at most ContextLimit; below 0 the model's whole.
func TestWindow(t *testing.T) {
	s := &Session{m: &script{context: 131072}}
	for _, c := range []struct{ limit, want int }{{32768, 32768}, {-1, 131072}, {200000, 131072}} {
		s.cfg.ContextLimit = c.limit
		if got := s.window(); got != c.want {
			t.Errorf("limit %d: %d, want %d", c.limit, got, c.want)
		}
	}
}
