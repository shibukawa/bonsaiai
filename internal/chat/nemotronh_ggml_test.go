package chat

import (
	"context"
	"encoding/json"
	"os"
	"testing"
)

// TestNemotronHGGMLChat runs Nemotron-Labs-Cascade-3-30B-A3B's ggml-hexagon package at
// BONSAIAI_TEST_NEMOTRONH_GGML (a folder of model.gguf and the tokenizer) through the engine:
// an answer without thinking, one with it, a tool call, and the next turn after the call's
// response (the conversation's prefix read again from the kept state).
func TestNemotronHGGMLChat(t *testing.T) {
	dir := os.Getenv("BONSAIAI_TEST_NEMOTRONH_GGML")
	if dir == "" || !GGMLHere() {
		t.Skip("BONSAIAI_TEST_NEMOTRONH_GGML not set, or no ggml's graphs here")
	}
	ctx := context.Background()
	e, err := Load(ctx, Config{GGML: dir, Name: "Nemotron-Labs-Cascade-3-30B-A3B", GGMLContext: 8192, Log: testLog{t}})
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	var weather []Tool
	if err := json.Unmarshal([]byte(`[{"type": "function", "function": {"name": "get_weather", "description": "Gets the weather of a city.",
		"parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "The city's name"}}, "required": ["city"]}}}]`), &weather); err != nil {
		t.Fatal(err)
	}
	user := func(s string) Message { return Message{Role: "user", Content: Content{Text: s}} }
	greedy := Sampling{}
	run := func(name string, msgs []Message, tools []Tool, o Options, n int) Completion {
		c, err := e.Complete(ctx, msgs, tools, o, greedy, n, 0, nil)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		t.Logf("%s: reasoning %q\ncontent %q\ncalls %+v\n%+v", name, c.Reasoning, c.Content, c.ToolCalls, c.Stats)
		return c
	}
	run("no thinking", []Message{user("What is the capital of Japan? Answer in one sentence.")}, nil, Options{NoThink: true}, 64)
	c := run("thinking", []Message{user("日本で一番高い山は？短く答えて。")}, nil, Options{}, 1024)
	if c.Content == "" {
		t.Error("no answer after the thinking")
	}
	msgs := []Message{user("What's the weather in Tokyo?")}
	c = run("tool call", msgs, weather, Options{}, 1024)
	if len(c.ToolCalls) != 1 || c.ToolCalls[0].Function.Name != "get_weather" {
		t.Fatalf("calls %+v, want one of get_weather", c.ToolCalls)
	}
	msgs = append(msgs, Message{Role: "assistant", Content: Content{Text: c.Content}, ToolCalls: c.ToolCalls},
		Message{Role: "tool", ToolCallID: c.ToolCalls[0].ID, Content: Content{Text: "Sunny, 18 C"}})
	c = run("after the response", msgs, weather, Options{}, 1024)
	if c.Content == "" || len(c.ToolCalls) > 0 {
		t.Errorf("content %q, calls %+v: want an answer", c.Content, c.ToolCalls)
	}
}

// TestNemotronHGGMLDrafts times an answer that copies most of its prompt (a Go function with a
// variable renamed), where the prompt's drafts pay, and one of prose, where they seldom do: the
// tokens a second and the drafts kept (BONSAIAI_DEV=ggml.drafts=0 for none).
func TestNemotronHGGMLDrafts(t *testing.T) {
	dir := os.Getenv("BONSAIAI_TEST_NEMOTRONH_GGML")
	if dir == "" || !GGMLHere() {
		t.Skip("BONSAIAI_TEST_NEMOTRONH_GGML not set, or no ggml's graphs here")
	}
	ctx := context.Background()
	e, err := Load(ctx, Config{GGML: dir, Name: "Nemotron-Labs-Cascade-3-30B-A3B", GGMLContext: 8192, Log: testLog{t}})
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	code := "```go\nfunc sum(xs []int) int {\n\ttotal := 0\n\tfor _, x := range xs {\n\t\tif x < 0 {\n\t\t\tcontinue\n\t\t}\n\t\ttotal += x\n\t}\n\treturn total\n}\n\nfunc mean(xs []int) float64 {\n\tif len(xs) == 0 {\n\t\treturn 0\n\t}\n\ttotal := sum(xs)\n\treturn float64(total) / float64(len(xs))\n}\n```"
	for i, q := range []string{"Rename the variable total to acc in this Go code and output the whole code only:\n\n" + code,
		"Explain in about 150 words why the sky is blue."} {
		msgs := []Message{{Role: "user", Content: Content{Text: q}}}
		c, err := e.Complete(ctx, msgs, nil, Options{NoThink: true}, Sampling{}, 400, 0, nil)
		if err != nil {
			t.Fatal(err)
		}
		tps := float64(c.Generated) / c.Decode.Seconds()
		t.Logf("run %d: %d tokens at %.1f tokens/s, %d drafted, %d kept, %d calls\n%s", i, c.Generated, tps, c.Drafted, c.Accepted, c.Calls, c.Content)
	}
}
