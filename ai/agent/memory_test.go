package agent

import (
	"context"
	"path/filepath"
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/ai/agent/memory"
	"github.com/shibukawa/bonsaiai/ai/text"
)

func TestMemory(t *testing.T) {
	ctx := context.Background()
	store, err := memory.OpenFile(filepath.Join(t.TempDir(), "notes.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	store.Add(ctx, "The user's dog is called Pochi.")
	for i := range 30 {
		store.Add(ctx, strings.Repeat("filler ", 8)+string(rune('a'+i)))
	}
	m := &script{answers: []text.Answer{
		{ToolCalls: []text.ToolCall{{ID: "1", Name: "remember", Arguments: `{"note": "The user wakes up at 6."}`}}},
		{Text: "覚えました。"},
		{Text: "ポチです。"},
	}}
	a := New(m, Config{System: "You are an assistant.", Memory: store, CoreChars: 300})
	system := a.System()
	if !strings.HasPrefix(system, "You are an assistant.\n\n"+memory.RememberRule) || strings.Contains(system, "Pochi") || !strings.Contains(system, "filler") {
		t.Fatalf("system prompt:\n%s", system)
	}
	if _, err := a.Turn(ctx, "Remember that I wake up at 6.", TurnOptions{}); err != nil {
		t.Fatal(err)
	}
	if got := m.read[0][len(m.read[0])-1].Text; !strings.HasSuffix(got, memory.Hint) {
		t.Errorf("no hint: %q", got)
	}
	if got := m.read[1][len(m.read[1])-1].Text; got != "Kept as note [32]." {
		t.Errorf("remember: %q", got)
	}
	if a.System() != system {
		t.Error("the system prompt changed within the conversation")
	}
	if _, err := a.Turn(ctx, "What is my dog called?", TurnOptions{}); err != nil {
		t.Fatal(err)
	}
	if got := m.read[2][len(m.read[2])-1].Text; !strings.Contains(got, "[1] The user's dog is called Pochi.") {
		t.Errorf("the note was not found: %q", got)
	}
	a.Reset()
	if !strings.Contains(a.System(), "[32] The user wakes up at 6.") {
		t.Errorf("the new note is not in the next conversation:\n%s", a.System())
	}
	if plain := New(m, Config{System: "S"}); plain.System() != "S" || len(plain.opts.Tools) != 0 {
		t.Errorf("without a memory: %q, %d tools", plain.System(), len(plain.opts.Tools))
	}
}
