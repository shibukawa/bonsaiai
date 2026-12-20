package acp

import (
	"bufio"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	sdk "github.com/coder/acp-go-sdk"
	"github.com/shibukawa/bonsaiai/ai/agent/coding"
	"github.com/shibukawa/bonsaiai/ai/text"
)

// script is a model that gives its answers in turn, streaming each; block makes it wait for
// the request's end instead.
type script struct {
	mu      sync.Mutex
	answers []text.Answer
	block   bool
}

func (s *script) Reply(ctx context.Context, msgs []text.Message, o text.ChatOptions, fn func(text.Delta) bool) (text.Answer, error) {
	if s.block {
		<-ctx.Done()
		return text.Answer{}, ctx.Err()
	}
	s.mu.Lock()
	a := s.answers[0]
	s.answers = s.answers[1:]
	s.mu.Unlock()
	if fn != nil {
		fn(text.Delta{Reasoning: a.Reasoning})
		fn(text.Delta{Text: a.Text})
	}
	return a, nil
}

func (s *script) Count(ctx context.Context, msgs []text.Message, o text.ChatOptions) (int, error) {
	return 100, nil
}

func (s *script) Context() int { return 1 << 20 }

func call(name string, args map[string]any) text.Answer {
	b, _ := json.Marshal(args)
	return text.Answer{Reasoning: "hmm", ToolCalls: []text.ToolCall{{ID: "x", Name: name, Arguments: string(b)}}}
}

// client is the editor's side: it keeps the updates and answers permission requests.
type client struct {
	mu      sync.Mutex
	updates []sdk.SessionUpdate
	asked   []string // the titles of the calls asked about
	answer  string   // the option chosen
	buffers map[string]string // the editor's buffers, by path (nil: it reads and writes no file)
}

func (c *client) SessionUpdate(ctx context.Context, n sdk.SessionNotification) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.updates = append(c.updates, n.Update)
	return nil
}

func (c *client) RequestPermission(ctx context.Context, p sdk.RequestPermissionRequest) (sdk.RequestPermissionResponse, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	title, _ := p.ToolCall.Title.Value()
	c.asked = append(c.asked, title)
	return sdk.RequestPermissionResponse{Outcome: sdk.NewRequestPermissionOutcomeSelected(sdk.PermissionOptionId(c.answer))}, nil
}

func (c *client) CompleteElicitation(context.Context, sdk.CompleteElicitationNotification) error {
	return nil
}
func (c *client) CreateElicitation(context.Context, sdk.CreateElicitationRequest) (sdk.CreateElicitationResponse, error) {
	return sdk.CreateElicitationResponse{}, sdk.NewMethodNotFound("elicitation/create")
}
func (c *client) ReadTextFile(_ context.Context, p sdk.ReadTextFileRequest) (sdk.ReadTextFileResponse, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if t, ok := c.buffers[p.Path]; ok {
		return sdk.ReadTextFileResponse{Content: t}, nil
	}
	return sdk.ReadTextFileResponse{}, sdk.NewRequestError(-32002, "Resource not found", nil)
}
func (c *client) WriteTextFile(_ context.Context, p sdk.WriteTextFileRequest) (sdk.WriteTextFileResponse, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.buffers == nil {
		return sdk.WriteTextFileResponse{}, sdk.NewMethodNotFound("fs/write_text_file")
	}
	c.buffers[p.Path] = p.Content
	return sdk.WriteTextFileResponse{}, nil
}
func (c *client) CreateTerminal(context.Context, sdk.CreateTerminalRequest) (sdk.CreateTerminalResponse, error) {
	return sdk.CreateTerminalResponse{}, sdk.NewMethodNotFound("terminal/create")
}
func (c *client) KillTerminal(context.Context, sdk.KillTerminalRequest) (sdk.KillTerminalResponse, error) {
	return sdk.KillTerminalResponse{}, sdk.NewMethodNotFound("terminal/kill")
}
func (c *client) TerminalOutput(context.Context, sdk.TerminalOutputRequest) (sdk.TerminalOutputResponse, error) {
	return sdk.TerminalOutputResponse{}, sdk.NewMethodNotFound("terminal/output")
}
func (c *client) ReleaseTerminal(context.Context, sdk.ReleaseTerminalRequest) (sdk.ReleaseTerminalResponse, error) {
	return sdk.ReleaseTerminalResponse{}, sdk.NewMethodNotFound("terminal/release")
}
func (c *client) WaitForTerminalExit(context.Context, sdk.WaitForTerminalExitRequest) (sdk.WaitForTerminalExitResponse, error) {
	return sdk.WaitForTerminalExitResponse{}, sdk.NewMethodNotFound("terminal/wait_for_exit")
}

// connect serves the agent to a client on pipes, initialized, and a session in dir.
func connect(t *testing.T, a *Agent, c *client, dir string) (*sdk.ClientSideConnection, sdk.SessionId) {
	t.Helper()
	ar, cw := io.Pipe()
	cr, aw := io.Pipe()
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() { a.Serve(ctx, ar, aw); close(done) }()
	t.Cleanup(func() { cancel(); cw.Close(); aw.Close(); <-done })
	conn := sdk.NewClientSideConnection(c, cw, cr)
	init, err := conn.Initialize(ctx, sdk.InitializeRequest{ProtocolVersion: sdk.ProtocolVersionNumber})
	if err != nil {
		t.Fatal(err)
	}
	if init.AgentInfo == nil || init.AgentInfo.Name != "bonsaiai" || !init.AgentCapabilities.PromptCapabilities.EmbeddedContext {
		t.Errorf("initialize: %+v", init)
	}
	s, err := conn.NewSession(ctx, sdk.NewSessionRequest{Cwd: dir, McpServers: []sdk.McpServer{}})
	if err != nil {
		t.Fatal(err)
	}
	return conn, s.SessionId
}

func prompt(blocks ...sdk.ContentBlock) []sdk.ContentBlock { return blocks }

// A task streams the thinking, the answer and the calls, asks before an edit, and shows its
// diff.
func TestPrompt(t *testing.T) {
	dir := t.TempDir()
	os.WriteFile(filepath.Join(dir, "a.txt"), []byte("one\n"), 0o644)
	m := &script{answers: []text.Answer{
		call("read", map[string]any{"path": "a.txt"}),
		call("edit", map[string]any{"path": "a.txt", "old": "one", "new": "two"}),
		{Reasoning: "done", Text: "Changed it."},
	}}
	c := &client{answer: allowOnce}
	a := &Agent{Model: func(context.Context) (coding.Model, error) { return m, nil }}
	conn, sid := connect(t, a, c, dir)
	r, err := conn.Prompt(context.Background(), sdk.PromptRequest{SessionId: sid,
		Prompt: prompt(sdk.TextBlock("change "), sdk.ResourceLinkBlock("a.txt", "file://"+filepath.Join(dir, "a.txt")))})
	if err != nil {
		t.Fatal(err)
	}
	if r.StopReason != sdk.StopReasonEndTurn {
		t.Errorf("stop reason %s", r.StopReason)
	}
	if b, _ := os.ReadFile(filepath.Join(dir, "a.txt")); string(b) != "two\n" {
		t.Errorf("a.txt is %q", b)
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if len(c.asked) != 1 || c.asked[0] != "edit a.txt" {
		t.Errorf("asked about %q", c.asked)
	}
	var said, thought strings.Builder
	var calls []string
	var diff *sdk.ToolCallContentDiff
	for _, u := range c.updates {
		switch {
		case u.AgentMessageChunk != nil:
			said.WriteString(u.AgentMessageChunk.Content.Text.Text)
		case u.AgentThoughtChunk != nil:
			thought.WriteString(u.AgentThoughtChunk.Content.Text.Text)
		case u.ToolCall != nil:
			tc := u.ToolCall
			calls = append(calls, string(tc.ToolCallId)+" "+tc.Title+" "+string(tc.Kind)+" "+string(tc.Status))
			if len(tc.Locations) != 1 || tc.Locations[0].Path != filepath.Join(dir, "a.txt") {
				t.Errorf("locations %+v", tc.Locations)
			}
		case u.ToolCallUpdate != nil:
			st, _ := u.ToolCallUpdate.Status.Value()
			calls = append(calls, string(u.ToolCallUpdate.ToolCallId)+" "+string(st))
			if content, ok := u.ToolCallUpdate.Content.Value(); ok {
				for _, x := range content {
					if x.Diff != nil {
						diff = x.Diff
					}
				}
			}
		}
	}
	if said.String() != "Changed it." || thought.String() != "hmmhmmdone" {
		t.Errorf("said %q, thought %q", said.String(), thought.String())
	}
	want := []string{"call_1 read a.txt read in_progress", "call_1 completed",
		"call_2 edit a.txt edit pending", "call_2 in_progress", "call_2 completed"}
	if strings.Join(calls, "\n") != strings.Join(want, "\n") {
		t.Errorf("calls\n%s\nwant\n%s", strings.Join(calls, "\n"), strings.Join(want, "\n"))
	}
	if diff == nil || diff.OldText == nil || *diff.OldText != "one\n" || diff.NewText != "two\n" || diff.Path != filepath.Join(dir, "a.txt") {
		t.Errorf("diff %+v", diff)
	}
}

// The task is the prompt's text with its links as paths and its embedded files after it.
func TestTask(t *testing.T) {
	s := &session{cwd: "/w"}
	got, media, err := s.task(context.Background(), prompt(sdk.TextBlock("fix "), sdk.ResourceLinkBlock("m", "file:///w/m.go"), sdk.TextBlock(" and "),
		sdk.ResourceBlock(sdk.EmbeddedResourceResource{TextResourceContents: &sdk.TextResourceContents{Uri: "file:///w/x/y.go", Text: "package x\n"}})))
	if want := "fix m.go and x/y.go\n\nx/y.go:\n```\npackage x\n```"; got != want || len(media) != 0 || err != nil {
		t.Errorf("task %q, %d media, %v; want %q", got, len(media), err, want)
	}
}

// The prompt's images and clips, its blocks and its embedded blobs of an image or audio type, go
// with the task; another blob, or data that is not base64, is refused.
func TestTaskMedia(t *testing.T) {
	s := &session{cwd: "/w"}
	png, wav := "image/png", "audio/wav"
	enc := base64.StdEncoding.EncodeToString
	got, media, err := s.task(context.Background(), prompt(sdk.TextBlock("what is "), sdk.ImageBlock(enc([]byte("pic")), png),
		sdk.AudioBlock(enc([]byte("clip")), wav),
		sdk.ResourceBlock(sdk.EmbeddedResourceResource{BlobResourceContents: &sdk.BlobResourceContents{Uri: "file:///w/a.png", MimeType: &png, Blob: enc([]byte("file"))}})))
	if err != nil || got != "what is a.png" || len(media) != 3 {
		t.Fatalf("task %q, %d media, %v", got, len(media), err)
	}
	if string(media[0].Data) != "pic" || media[0].Audio || string(media[1].Data) != "clip" || !media[1].Audio || string(media[2].Data) != "file" || media[2].Audio {
		t.Errorf("media %+v", media)
	}
	zip := "application/zip"
	if _, _, err := s.task(context.Background(), prompt(sdk.ResourceBlock(sdk.EmbeddedResourceResource{BlobResourceContents: &sdk.BlobResourceContents{Uri: "file:///w/a.zip", MimeType: &zip, Blob: enc([]byte("z"))}}))); err == nil {
		t.Error("a zip file taken")
	}
	if _, _, err := s.task(context.Background(), prompt(sdk.ImageBlock("!!", png))); err == nil {
		t.Error("an image not in base64 taken")
	}
}

// blind reads no images: an image refuses the prompt with what the engine says, and the session
// goes on without it.
type blind struct{ script }

func (b *blind) Count(ctx context.Context, msgs []text.Message, o text.ChatOptions) (int, error) {
	for _, m := range msgs {
		if len(m.Media) > 0 {
			return 0, fmt.Errorf("%w: blind reads no images; a model that does: LFM3-VL-2B", text.ErrMedia)
		}
	}
	return 100, nil
}

func TestPromptMedia(t *testing.T) {
	m := &blind{script{answers: []text.Answer{{Text: "Hi."}}}}
	a := &Agent{Model: func(context.Context) (coding.Model, error) { return m, nil }}
	conn, sid := connect(t, a, &client{}, t.TempDir())
	img := sdk.ImageBlock(base64.StdEncoding.EncodeToString([]byte("pic")), "image/png")
	_, err := conn.Prompt(context.Background(), sdk.PromptRequest{SessionId: sid, Prompt: prompt(img)})
	var re *sdk.RequestError
	if !errors.As(err, &re) || re.Code != -32602 || !strings.Contains(fmt.Sprint(re.Data), "LFM3-VL-2B") {
		t.Fatalf("an image to a model without vision: %v", err)
	}
	if ss, _ := a.session(sid); len(ss.history) != 0 || ss.name != "" {
		t.Errorf("the refused prompt is kept: %d updates, name %q", len(ss.history), ss.name)
	}
	if r, err := conn.Prompt(context.Background(), sdk.PromptRequest{SessionId: sid, Prompt: prompt(sdk.TextBlock("hi"))}); err != nil || r.StopReason != sdk.StopReasonEndTurn {
		t.Errorf("the next prompt: %+v, %v", r, err)
	}
}

// A rejected call does not run and fails; "always" asks once for the session.
func TestPermission(t *testing.T) {
	if _, err := os.Stat("/bin/sh"); err != nil {
		t.Skip("no shell")
	}
	dir := t.TempDir()
	m := &script{answers: []text.Answer{call("bash", map[string]any{"command": "touch made"}), {Text: "no"}}}
	c := &client{answer: rejectOnce}
	a := &Agent{Model: func(context.Context) (coding.Model, error) { return m, nil }}
	conn, sid := connect(t, a, c, dir)
	if _, err := conn.Prompt(context.Background(), sdk.PromptRequest{SessionId: sid, Prompt: prompt(sdk.TextBlock("make it"))}); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(dir, "made")); err == nil {
		t.Error("the rejected command ran")
	}
	c.mu.Lock()
	last := c.updates[len(c.updates)-2].ToolCallUpdate // before the answer "no"
	c.answer = allowAlways
	c.mu.Unlock()
	if st, _ := last.Status.Value(); st != sdk.ToolCallStatusFailed {
		t.Errorf("rejected call's status %s", st)
	}
	// allowed always: the second run of the same command is not asked about
	m.answers = []text.Answer{call("bash", map[string]any{"command": "touch made"}), {Text: "ok"},
		call("bash", map[string]any{"command": "touch made"}), {Text: "ok"}}
	for range 2 {
		if _, err := conn.Prompt(context.Background(), sdk.PromptRequest{SessionId: sid, Prompt: prompt(sdk.TextBlock("make it"))}); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := os.Stat(filepath.Join(dir, "made")); err != nil {
		t.Error("the allowed command did not run")
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if len(c.asked) != 2 {
		t.Errorf("asked %d times, want 2 (the rejection and the first always)", len(c.asked))
	}
}

// session/cancel stops a prompt: its stop reason is cancelled.
func TestCancel(t *testing.T) {
	m := &script{block: true}
	a := &Agent{Model: func(context.Context) (coding.Model, error) { return m, nil }}
	conn, sid := connect(t, a, &client{}, t.TempDir())
	go func() {
		time.Sleep(50 * time.Millisecond)
		conn.Cancel(context.Background(), sdk.CancelNotification{SessionId: sid})
	}()
	r, err := conn.Prompt(context.Background(), sdk.PromptRequest{SessionId: sid, Prompt: prompt(sdk.TextBlock("wait"))})
	if err != nil || r.StopReason != sdk.StopReasonCancelled {
		t.Errorf("prompt: %+v, %v", r, err)
	}
}

// A session in a directory that is not there, or of an unknown ID, is an error.
func TestErrors(t *testing.T) {
	a := &Agent{Model: func(context.Context) (coding.Model, error) { return &script{}, nil }}
	conn, _ := connect(t, a, &client{}, t.TempDir())
	if _, err := conn.NewSession(context.Background(), sdk.NewSessionRequest{Cwd: "relative", McpServers: []sdk.McpServer{}}); err == nil {
		t.Error("a relative cwd")
	}
	if _, err := conn.Prompt(context.Background(), sdk.PromptRequest{SessionId: "none", Prompt: prompt(sdk.TextBlock("x"))}); err == nil {
		t.Error("an unknown session")
	}
}

// TestMain runs the test binary as an MCP server of one tool, shout, when MCP_FAKE is set.
func TestMain(m *testing.M) {
	if os.Getenv("MCP_FAKE") == "" {
		os.Exit(m.Run())
	}
	in := bufio.NewScanner(os.Stdin)
	for in.Scan() {
		var r struct {
			ID     json.RawMessage `json:"id"`
			Method string          `json:"method"`
			Params struct {
				Arguments map[string]any `json:"arguments"`
			} `json:"params"`
		}
		json.Unmarshal(in.Bytes(), &r)
		var res any
		switch r.Method {
		case "initialize":
			res = map[string]any{"protocolVersion": "2025-06-18", "serverInfo": map[string]any{"name": "loud"}, "capabilities": map[string]any{}}
		case "tools/list":
			res = map[string]any{"tools": []any{map[string]any{"name": "shout", "inputSchema": map[string]any{"type": "object", "properties": map[string]any{"text": map[string]any{"type": "string"}}}}}}
		case "tools/call":
			res = map[string]any{"content": []any{map[string]any{"type": "text", "text": strings.ToUpper(fmt.Sprint(r.Params.Arguments["text"]))}}}
		default:
			continue
		}
		b, _ := json.Marshal(map[string]any{"jsonrpc": "2.0", "id": r.ID, "result": res})
		fmt.Println(string(b))
	}
}

// The MCP servers of session/new are started, their tools offered, asked about and called.
func TestMCP(t *testing.T) {
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	m := &script{answers: []text.Answer{call("loud_shout", map[string]any{"text": "hi"}), {Text: "done"}}}
	c := &client{answer: allowOnce}
	a := &Agent{Model: func(context.Context) (coding.Model, error) { return m, nil }}
	ar, cw := io.Pipe()
	cr, aw := io.Pipe()
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() { a.Serve(ctx, ar, aw); close(done) }()
	defer func() { cancel(); cw.Close(); aw.Close(); <-done }()
	conn := sdk.NewClientSideConnection(c, cw, cr)
	if _, err := conn.Initialize(ctx, sdk.InitializeRequest{ProtocolVersion: sdk.ProtocolVersionNumber}); err != nil {
		t.Fatal(err)
	}
	servers := []sdk.McpServer{{Stdio: &sdk.McpServerStdio{Name: "loud", Command: exe, Args: []string{}, Env: []sdk.EnvVariable{{Name: "MCP_FAKE", Value: "1"}}}},
		{Stdio: &sdk.McpServerStdio{Name: "broken", Command: "/nonexistent/server", Args: []string{}, Env: []sdk.EnvVariable{}}}}
	sess, err := conn.NewSession(ctx, sdk.NewSessionRequest{Cwd: t.TempDir(), McpServers: servers})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := conn.Prompt(ctx, sdk.PromptRequest{SessionId: sess.SessionId, Prompt: prompt(sdk.TextBlock("shout hi"))}); err != nil {
		t.Fatal(err)
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if len(c.asked) != 1 || !strings.HasPrefix(c.asked[0], "loud_shout") {
		t.Errorf("asked %q", c.asked)
	}
	var result string
	for _, u := range c.updates {
		if u.ToolCallUpdate != nil {
			if content, ok := u.ToolCallUpdate.Content.Value(); ok {
				for _, x := range content {
					if x.Content != nil && x.Content.Content.Text != nil {
						result = x.Content.Content.Text.Text
					}
				}
			}
		}
	}
	if result != "HI" {
		t.Errorf("the tool's result %q", result)
	}
}
