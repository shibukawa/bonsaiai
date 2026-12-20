package openai

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/shibukawa/bonsaiai/ai/text"
	"github.com/shibukawa/bonsaiai/internal/catalog"
)

// fake is a chat model that gives its answers in turn, streaming the thinking and the text, and
// keeps what it was asked.
type fake struct {
	name    string
	mu      sync.Mutex
	answers []text.Answer
	asked   [][]text.Message
	opts    []text.ChatOptions
}

func (f *fake) Name() string            { return f.name }
func (f *fake) Model() string           { return strings.TrimSuffix(f.name, ".amd-npu2-q4") }
func (f *fake) Features() []string      { return []string{"tools"} }
func (f *fake) Thinks() bool            { return true }
func (f *fake) Sampling() text.Sampling { return text.DefaultSampling }
func (f *fake) Context() int            { return 4096 }
func (f *fake) Images() bool            { return false }
func (f *fake) Audio() bool             { return false }

func (f *fake) Count(ctx context.Context, msgs []text.Message, o text.ChatOptions) (int, error) {
	return 10 * len(msgs), nil
}

func (f *fake) Reply(ctx context.Context, msgs []text.Message, o text.ChatOptions, fn func(text.Delta) bool) (text.Answer, error) {
	f.mu.Lock()
	f.asked, f.opts = append(f.asked, msgs), append(f.opts, o)
	a := text.Answer{Text: "ok", Finish: "stop"}
	if len(f.answers) > 0 {
		a, f.answers = f.answers[0], f.answers[1:]
	}
	f.mu.Unlock()
	if fn != nil {
		for _, r := range strings.SplitAfter(a.Reasoning, " ") {
			if r != "" {
				fn(text.Delta{Reasoning: r})
			}
		}
		for _, t := range strings.SplitAfter(a.Text, " ") {
			if t != "" {
				fn(text.Delta{Text: t})
			}
		}
	}
	a.Stats = text.Stats{Prompt: 10 * len(msgs), Generated: 3}
	return a, nil
}

// server serves the entries.
func server(t *testing.T, s *Server, list ...*entry) *httptest.Server {
	t.Helper()
	s.list = list
	srv := httptest.NewServer(s.Handler())
	t.Cleanup(srv.Close)
	return srv
}

func post(t *testing.T, srv *httptest.Server, path, body string) (int, map[string]any) {
	t.Helper()
	r, err := http.Post(srv.URL+path, "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	defer r.Body.Close()
	var out map[string]any
	json.NewDecoder(r.Body).Decode(&out)
	return r.StatusCode, out
}

// lazy is an entry of a chat model loaded when asked for, counting its loads and releases.
func lazy(f *fake, loads, releases *atomic.Int32) *entry {
	return &entry{name: f.name, kind: catalog.KindChat,
		get:     func(context.Context) (any, error) { loads.Add(1); return f, nil },
		release: func() error { releases.Add(1); return nil }}
}

// The list has the models loaded, those loaded when asked for and those not available; a
// request goes to the one it names, to the default when it names none, and is refused for a
// model not available or of the other kind. A model loaded when asked for is let go after Idle.
func TestModels(t *testing.T) {
	pinned, other := &fake{name: "LFM3-1.7B"}, &fake{name: "Qwen3.5-0.8B"}
	var loads, releases atomic.Int32
	s := &Server{Idle: 50 * time.Millisecond}
	srv := server(t, s,
		&entry{name: "LFM3-1.7B", kind: catalog.KindChat, pinned: true, v: pinned},
		lazy(other, &loads, &releases),
		&entry{name: "gemma-4-E2B-it", kind: catalog.KindChat, why: "not downloaded"},
		&entry{name: "plamo-embedding-1b", kind: catalog.KindEmbed, why: "not prepared"})
	r, err := http.Get(srv.URL + "/v1/models")
	if err != nil {
		t.Fatal(err)
	}
	var list struct {
		Data []struct {
			ID        string
			Available bool
			Loaded    bool
			Status    string
			Default   bool
		}
	}
	json.NewDecoder(r.Body).Decode(&list)
	r.Body.Close()
	var got []string
	for _, m := range list.Data {
		got = append(got, m.ID+" "+m.Status)
	}
	want := []string{"LFM3-1.7B loaded", "Qwen3.5-0.8B loaded at its first request", "gemma-4-E2B-it not available: not downloaded", "plamo-embedding-1b not available: not prepared"}
	if strings.Join(got, "|") != strings.Join(want, "|") || !list.Data[0].Default || list.Data[1].Default || list.Data[2].Available {
		t.Errorf("models %+v", list.Data)
	}
	chat := func(model string) (int, map[string]any) {
		return post(t, srv, "/v1/chat/completions", `{"model": "`+model+`", "messages": [{"role": "user", "content": "hi"}]}`)
	}
	if code, out := chat(""); code != 200 || out["model"] != "LFM3-1.7B" {
		t.Errorf("the default: %d %v", code, out)
	}
	if code, out := chat("qwen3.5-0.8b"); code != 200 || out["model"] != "Qwen3.5-0.8B" || loads.Load() != 1 {
		t.Errorf("loaded when asked for: %d %v, %d loads", code, out, loads.Load())
	}
	chat("Qwen3.5-0.8B")
	if loads.Load() != 1 {
		t.Errorf("loaded %d times for two requests", loads.Load())
	}
	if code, out := chat("gemma-4-E2B-it"); code != 404 || !strings.Contains(out["error"].(map[string]any)["message"].(string), "not downloaded") {
		t.Errorf("not available: %d %v", code, out)
	}
	if code, _ := chat("plamo-embedding-1b"); code != 400 {
		t.Errorf("of the other kind: %d", code)
	}
	if code, _ := chat("gpt-4"); code != 404 {
		t.Errorf("an unknown name among several: %d", code)
	}
	deadline := time.Now().Add(2 * time.Second)
	for releases.Load() == 0 && time.Now().Before(deadline) {
		time.Sleep(10 * time.Millisecond)
	}
	other.mu.Lock()
	n := len(other.asked)
	other.mu.Unlock()
	if releases.Load() != 1 || n != 2 {
		t.Fatalf("%d releases after Idle, %d requests", releases.Load(), n)
	}
	if code, _ := chat("Qwen3.5-0.8B"); code != 200 || loads.Load() != 2 {
		t.Errorf("loaded again after its release: %d, %d loads", code, loads.Load())
	}
	s.Close()
	time.Sleep(100 * time.Millisecond)
	if releases.Load() != 1 {
		t.Errorf("released after Close: %d", releases.Load())
	}
}

// Defaults name the default, which may be one loaded when asked for.
func TestDefault(t *testing.T) {
	var loads, releases atomic.Int32
	s := &Server{Defaults: map[catalog.Kind]string{catalog.KindChat: "Qwen3.5-0.8B"}}
	srv := server(t, s, &entry{name: "LFM3-1.7B", kind: catalog.KindChat, pinned: true, v: &fake{name: "LFM3-1.7B"}}, lazy(&fake{name: "Qwen3.5-0.8B"}, &loads, &releases))
	if code, out := post(t, srv, "/v1/chat/completions", `{"messages": [{"role": "user", "content": "hi"}]}`); code != 200 || out["model"] != "Qwen3.5-0.8B" {
		t.Errorf("%d %v", code, out)
	}
}

// The Responses API: the input and the instructions become the conversation, the output has
// the reasoning, the message and the calls, and previous_response_id goes on from a response.
func TestResponses(t *testing.T) {
	f := &fake{name: "LFM3-1.7B", answers: []text.Answer{
		{Reasoning: "look it up", ToolCalls: []text.ToolCall{{ID: "c1", Name: "weather", Arguments: `{"city":"Tokyo"}`}}, Finish: "tool_calls"},
		{Reasoning: "it rains", Text: "It rains in Tokyo.", Finish: "stop"},
	}}
	srv := server(t, &Server{}, &entry{name: "LFM3-1.7B", kind: catalog.KindChat, pinned: true, v: f})
	code, out := post(t, srv, "/v1/responses", `{"model": "LFM3-1.7B", "instructions": "be brief",
		"input": [{"role": "developer", "content": "answer in English"}, {"role": "user", "content": [{"type": "input_text", "text": "weather in Tokyo?"}]}],
		"tools": [{"type": "function", "name": "weather", "parameters": {"type": "object"}}, {"type": "web_search"}],
		"max_output_tokens": 50, "reasoning": {"effort": "high"}}`)
	if code != 200 || out["status"] != "completed" || out["object"] != "response" {
		t.Fatalf("%d %v", code, out)
	}
	output := out["output"].([]any)
	types := []string{}
	for _, it := range output {
		types = append(types, it.(map[string]any)["type"].(string))
	}
	if strings.Join(types, ",") != "reasoning,function_call" {
		t.Errorf("output %v", output)
	}
	if fc := output[1].(map[string]any); fc["call_id"] != "c1" || fc["name"] != "weather" || fc["arguments"] != `{"city":"Tokyo"}` {
		t.Errorf("call %v", fc)
	}
	f.mu.Lock()
	msgs, o := f.asked[0], f.opts[0]
	f.mu.Unlock()
	if len(msgs) != 2 || msgs[0].Role != "system" || msgs[0].Text != "be brief\n\nanswer in English" || msgs[1].Text != "weather in Tokyo?" {
		t.Errorf("messages %+v", msgs)
	}
	if len(o.Tools) != 1 || o.Tools[0].Name != "weather" || o.MaxTokens != 50 || !*o.Think {
		t.Errorf("options %+v", o)
	}
	// the tool's output, after the previous response
	code, out = post(t, srv, "/v1/responses", `{"model": "LFM3-1.7B", "previous_response_id": "`+out["id"].(string)+`",
		"input": [{"type": "function_call_output", "call_id": "c1", "output": "rain"}]}`)
	if code != 200 {
		t.Fatalf("%d %v", code, out)
	}
	output = out["output"].([]any)
	if m := output[len(output)-1].(map[string]any); m["type"] != "message" || m["content"].([]any)[0].(map[string]any)["text"] != "It rains in Tokyo." {
		t.Errorf("output %v", output)
	}
	f.mu.Lock()
	msgs = f.asked[1]
	f.mu.Unlock()
	roles := []string{}
	for _, m := range msgs {
		roles = append(roles, m.Role)
	}
	if strings.Join(roles, ",") != "user,assistant,tool" || msgs[1].ToolCalls[0].ID != "c1" || msgs[1].Reasoning != "look it up" || msgs[2].Name != "weather" || msgs[2].Text != "rain" {
		t.Errorf("continued conversation %+v", msgs)
	}
	if r, err := http.Get(srv.URL + "/v1/responses/" + out["id"].(string)); err != nil || r.StatusCode != 200 {
		t.Errorf("GET the response: %v %v", r, err)
	}
	if code, _ := post(t, srv, "/v1/responses", `{"previous_response_id": "resp_none", "input": "hi"}`); code != 404 {
		t.Errorf("an unknown previous response: %d", code)
	}
	if code, _ := post(t, srv, "/v1/responses", `{"input": [{"type": "computer_call"}]}`); code != 400 {
		t.Errorf("an item not taken: %d", code)
	}
}

// The input of Codex: reasoning, an assistant message and a call in one assistant turn.
func TestConversation(t *testing.T) {
	msgs, err := conversation("", json.RawMessage(`[
		{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "fix it"}, {"type": "input_image", "image_url": "data:image/png;base64,AA"}]},
		{"type": "reasoning", "summary": [], "content": [{"type": "reasoning_text", "text": "read first"}]},
		{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Reading."}]},
		{"type": "function_call", "call_id": "a", "name": "shell", "arguments": "{}"},
		{"type": "function_call", "call_id": "b", "name": "shell", "arguments": "{}"},
		{"type": "function_call_output", "call_id": "a", "output": "x"},
		{"type": "function_call_output", "call_id": "b", "output": [{"type": "input_text", "text": "y"}]},
		{"type": "reasoning", "summary": [{"type": "summary_text", "text": "done"}]},
		{"type": "message", "role": "assistant", "content": "Fixed."}]`), nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(msgs) != 5 {
		t.Fatalf("%d messages: %+v", len(msgs), msgs)
	}
	if len(msgs[0].Parts) != 2 || msgs[0].Parts[1].Media == nil {
		t.Errorf("user %+v", msgs[0])
	}
	if a := msgs[1]; a.Reasoning != "read first" || a.Text != "Reading." || len(a.ToolCalls) != 2 {
		t.Errorf("assistant %+v", a)
	}
	if msgs[2].Text != "x" || msgs[3].Text != "y" || msgs[3].ToolCallID != "b" {
		t.Errorf("tools %+v %+v", msgs[2], msgs[3])
	}
	if a := msgs[4]; a.Reasoning != "done" || a.Text != "Fixed." {
		t.Errorf("last %+v", a)
	}
}

// events reads a stream of server-sent events: their types, and the data of each.
func events_(t *testing.T, r io.Reader) ([]string, []map[string]any) {
	t.Helper()
	var types []string
	var data []map[string]any
	sc := bufio.NewScanner(r)
	for sc.Scan() {
		line := sc.Text()
		switch {
		case strings.HasPrefix(line, "event: "):
			types = append(types, strings.TrimPrefix(line, "event: "))
		case strings.HasPrefix(line, "data: "):
			var d map[string]any
			json.Unmarshal([]byte(strings.TrimPrefix(line, "data: ")), &d)
			data = append(data, d)
		}
	}
	return types, data
}

// Streamed, a response is its events in order, numbered, the text in deltas.
func TestResponsesStream(t *testing.T) {
	f := &fake{name: "LFM3-1.7B", answers: []text.Answer{{Reasoning: "so so", Text: "It rains.", ToolCalls: []text.ToolCall{{ID: "c", Name: "note", Arguments: "{}"}}, Finish: "tool_calls"}}}
	srv := server(t, &Server{}, &entry{name: "LFM3-1.7B", kind: catalog.KindChat, pinned: true, v: f})
	r, err := http.Post(srv.URL+"/v1/responses", "application/json", strings.NewReader(`{"input": "weather?", "stream": true, "store": false, "tools": [{"type": "function", "name": "note"}]}`))
	if err != nil {
		t.Fatal(err)
	}
	types, data := events_(t, r.Body)
	r.Body.Close()
	want := []string{"response.created", "response.in_progress",
		"response.output_item.added", "response.reasoning_text.delta", "response.reasoning_text.delta",
		"response.reasoning_text.done", "response.output_item.done",
		"response.output_item.added", "response.content_part.added", "response.output_text.delta", "response.output_text.delta",
		"response.output_text.done", "response.content_part.done", "response.output_item.done",
		"response.output_item.added", "response.function_call_arguments.delta", "response.function_call_arguments.done", "response.output_item.done",
		"response.completed"}
	if strings.Join(types, "\n") != strings.Join(want, "\n") {
		t.Fatalf("events\n%s\nwant\n%s", strings.Join(types, "\n"), strings.Join(want, "\n"))
	}
	var said strings.Builder
	for i, d := range data {
		if d["sequence_number"] != float64(i) || d["type"] != types[i] {
			t.Errorf("event %d: %v", i, d)
		}
		if d["type"] == "response.output_text.delta" {
			said.WriteString(d["delta"].(string))
		}
	}
	if said.String() != "It rains." || data[14]["output_index"] != float64(2) {
		t.Errorf("said %q; the call's event %v", said.String(), data[14])
	}
	final := data[len(data)-1]["response"].(map[string]any)
	if len(final["output"].([]any)) != 3 || final["usage"].(map[string]any)["output_tokens"] != float64(3) {
		t.Errorf("final %v", final)
	}
}

// The completions continue the prompt as it is (Raw), echo it when asked, and refuse what they
// do not do.
func TestCompletions(t *testing.T) {
	f := &fake{name: "LFM3-1.7B", answers: []text.Answer{{Text: " world", Finish: "length"}, {Text: " there", Finish: "stop"}}}
	srv := server(t, &Server{}, &entry{name: "LFM3-1.7B", kind: catalog.KindChat, pinned: true, v: f})
	code, out := post(t, srv, "/v1/completions", `{"model": "LFM3-1.7B", "prompt": "hello", "echo": true, "stop": ["\n"]}`)
	if code != 200 || out["object"] != "text_completion" {
		t.Fatalf("%d %v", code, out)
	}
	ch := out["choices"].([]any)[0].(map[string]any)
	if ch["text"] != "hello world" || ch["finish_reason"] != "length" {
		t.Errorf("choice %v", ch)
	}
	f.mu.Lock()
	msgs, o := f.asked[0], f.opts[0]
	f.mu.Unlock()
	if len(msgs) != 1 || msgs[0].Text != "hello" || !o.Raw || *o.Think || o.MaxTokens != 16 || len(o.Stop) != 1 {
		t.Errorf("asked %+v with %+v", msgs, o)
	}
	r, err := http.Post(srv.URL+"/v1/completions", "application/json", strings.NewReader(`{"prompt": ["hi"], "stream": true, "max_tokens": -1}`))
	if err != nil {
		t.Fatal(err)
	}
	b, _ := io.ReadAll(r.Body)
	r.Body.Close()
	if !strings.Contains(string(b), `"text":"there"`) || !strings.HasSuffix(string(b), "data: [DONE]\n\n") {
		t.Errorf("stream %s", b)
	}
	if f.opts[1].MaxTokens != text.Unlimited {
		t.Errorf("max_tokens -1: %d", f.opts[1].MaxTokens)
	}
	for _, body := range []string{`{"prompt": "a", "suffix": "b"}`, `{"prompt": "a", "n": 2}`, `{"prompt": ["a", "b"]}`, `{"prompt": [1, 2]}`, `{"prompt": "a", "logprobs": 3}`} {
		if code, _ := post(t, srv, "/v1/completions", body); code != 400 {
			t.Errorf("%s: %d", body, code)
		}
	}
}

// SetDefault takes a model of either kind by its name, and refuses one not available or unknown.
func TestSetDefault(t *testing.T) {
	s := &Server{}
	s.list = []*entry{{name: "LFM3-1.7B", kind: catalog.KindChat, pinned: true, v: &fake{name: "LFM3-1.7B"}},
		{name: "Qwen3.5-0.8B", kind: catalog.KindChat, get: func(context.Context) (any, error) { return &fake{}, nil }},
		{name: "plamo-embedding-1b", kind: catalog.KindEmbed, get: func(context.Context) (any, error) { return nil, nil }},
		{name: "gemma-4-E2B-it", kind: catalog.KindChat, why: "not downloaded"}}
	s.once.Do(func() {})
	if err := s.SetDefault("qwen3.5-0.8b"); err != nil || s.Defaults[catalog.KindChat] != "Qwen3.5-0.8B" {
		t.Errorf("chat: %v %q", err, s.Defaults[catalog.KindChat])
	}
	if err := s.SetDefault("plamo-embedding-1b"); err != nil || s.Defaults[catalog.KindEmbed] != "plamo-embedding-1b" {
		t.Errorf("embedding: %v %q", err, s.Defaults[catalog.KindEmbed])
	}
	if err := s.SetDefault("gemma-4-E2B-it"); err == nil || !strings.Contains(err.Error(), "not downloaded") {
		t.Errorf("not available: %v", err)
	}
	if err := s.SetDefault("gpt-4"); err == nil {
		t.Error("an unknown model")
	}
}

// A model that calls itself by its export's name is named by the definitions' name too.
func TestAlias(t *testing.T) {
	var loads, releases atomic.Int32
	f := &fake{name: "LFM3-1.7B.amd-npu2-q4"}
	s := &Server{}
	srv := server(t, s, &entry{name: f.Name(), alias: alias(f.Name(), f.Model()), kind: catalog.KindChat, pinned: true, v: f},
		lazy(&fake{name: "Qwen3-0.6B"}, &loads, &releases))
	if code, out := post(t, srv, "/v1/chat/completions", `{"model": "lfm3-1.7b", "messages": [{"role": "user", "content": "hi"}]}`); code != 200 || out["model"] != "LFM3-1.7B.amd-npu2-q4" {
		t.Errorf("%d %v", code, out)
	}
	if err := s.SetDefault("LFM3-1.7B"); err != nil || s.Defaults[catalog.KindChat] != "LFM3-1.7B.amd-npu2-q4" {
		t.Errorf("SetDefault: %v %q", err, s.Defaults[catalog.KindChat])
	}
	if d := s.defaultOf(catalog.KindChat); d == nil || d.name != "LFM3-1.7B.amd-npu2-q4" {
		t.Errorf("the default %+v", d)
	}
}

// A conversation of more images than a prompt holds (a client that sends it all each time) goes
// to the model with the latest text.MaxMedia, the older ones a note, and the log says so.
func TestKeepMedia(t *testing.T) {
	f := &fake{name: "LFM3-Omni-2B"}
	var log strings.Builder
	srv := server(t, &Server{Log: &log}, &entry{name: f.name, kind: catalog.KindChat, pinned: true, v: f})
	var msgs []string
	for i := range text.MaxMedia + 2 {
		msgs = append(msgs, fmt.Sprintf(`{"role": "user", "content": [{"type": "text", "text": "%d"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,%c"}}]}`, i, 'A'+i))
	}
	code, out := post(t, srv, "/v1/chat/completions", `{"messages": [`+strings.Join(msgs, ",")+`]}`)
	if code != 200 {
		t.Fatalf("%d %v", code, out)
	}
	n := 0
	for _, m := range f.asked[0] {
		for _, p := range m.Parts {
			if p.Media != nil {
				n++
			}
		}
	}
	if n != text.MaxMedia || f.asked[0][0].Parts[1].Text != "[an image no longer shown]" || !strings.Contains(log.String(), "2 older images and clips") {
		t.Errorf("%d images sent, first message %+v, log %q", n, f.asked[0][0], log.String())
	}
}
