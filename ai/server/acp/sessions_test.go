package acp

import (
	"context"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	sdk "github.com/coder/acp-go-sdk"
	"github.com/shibukawa/bonsaiai/ai/agent/coding"
	"github.com/shibukawa/bonsaiai/ai/text"
)

// dial serves the agent to a client on pipes and initializes it with the client's capabilities.
func dial(t *testing.T, a *Agent, c *client, caps sdk.ClientCapabilities) (*sdk.ClientSideConnection, sdk.InitializeResponse) {
	t.Helper()
	ar, cw := io.Pipe()
	cr, aw := io.Pipe()
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() { a.Serve(ctx, ar, aw); close(done) }()
	t.Cleanup(func() { cancel(); cw.Close(); aw.Close(); <-done })
	conn := sdk.NewClientSideConnection(c, cw, cr)
	init, err := conn.Initialize(ctx, sdk.InitializeRequest{ProtocolVersion: sdk.ProtocolVersionNumber, ClientCapabilities: caps})
	if err != nil {
		t.Fatal(err)
	}
	return conn, init
}

func newSession(t *testing.T, conn *sdk.ClientSideConnection, dir string) sdk.NewSessionResponse {
	t.Helper()
	s, err := conn.NewSession(context.Background(), sdk.NewSessionRequest{Cwd: dir, McpServers: []sdk.McpServer{}})
	if err != nil {
		t.Fatal(err)
	}
	return s
}

func run(t *testing.T, conn *sdk.ClientSideConnection, sid sdk.SessionId, words string) {
	t.Helper()
	if _, err := conn.Prompt(context.Background(), sdk.PromptRequest{SessionId: sid, Prompt: prompt(sdk.TextBlock(words))}); err != nil {
		t.Fatal(err)
	}
}

// In edit mode files change without asking and commands are asked about; in yes nothing is.
func TestModes(t *testing.T) {
	if _, err := os.Stat("/bin/sh"); err != nil {
		t.Skip("no shell")
	}
	dir := t.TempDir()
	os.WriteFile(filepath.Join(dir, "a.txt"), []byte("one\n"), 0o644)
	m := &script{}
	c := &client{answer: allowOnce}
	conn, _ := dial(t, &Agent{Model: func(context.Context) (coding.Model, error) { return m, nil }}, c, sdk.ClientCapabilities{})
	s := newSession(t, conn, dir)
	if s.Modes == nil || s.Modes.CurrentModeId != modeAsk || len(s.Modes.AvailableModes) != 3 {
		t.Fatalf("modes %+v", s.Modes)
	}
	ctx := context.Background()
	if _, err := conn.SetSessionMode(ctx, sdk.SetSessionModeRequest{SessionId: s.SessionId, ModeId: modeEdit}); err != nil {
		t.Fatal(err)
	}
	m.answers = []text.Answer{call("read", map[string]any{"path": "a.txt"}), call("edit", map[string]any{"path": "a.txt", "old": "one", "new": "two"}),
		call("bash", map[string]any{"command": "touch made"}), {Text: "done"}}
	run(t, conn, s.SessionId, "change it and make a file")
	c.mu.Lock()
	asked := append([]string{}, c.asked...)
	c.mu.Unlock()
	if len(asked) != 1 || asked[0] != "touch made" {
		t.Errorf("edit mode asked about %q", asked)
	}
	if b, _ := os.ReadFile(filepath.Join(dir, "a.txt")); string(b) != "two\n" {
		t.Errorf("a.txt %q", b)
	}
	if _, err := conn.SetSessionMode(ctx, sdk.SetSessionModeRequest{SessionId: s.SessionId, ModeId: modeYes}); err != nil {
		t.Fatal(err)
	}
	m.answers = []text.Answer{call("bash", map[string]any{"command": "touch again"}), {Text: "done"}}
	run(t, conn, s.SessionId, "make another")
	c.mu.Lock()
	n := len(c.asked)
	c.mu.Unlock()
	if _, err := os.Stat(filepath.Join(dir, "again")); err != nil || n != 1 {
		t.Errorf("yes mode: %v, asked %d times", err, n)
	}
	if _, err := conn.SetSessionMode(ctx, sdk.SetSessionModeRequest{SessionId: s.SessionId, ModeId: "wild"}); err == nil {
		t.Error("an unknown mode")
	}
	// Agent.Yes: a new session is in yes
	conn2, _ := dial(t, &Agent{Yes: true, Model: func(context.Context) (coding.Model, error) { return m, nil }}, &client{}, sdk.ClientCapabilities{})
	if s := newSession(t, conn2, dir); s.Modes.CurrentModeId != modeYes {
		t.Errorf("Yes: mode %s", s.Modes.CurrentModeId)
	}
}

// A session kept in the store is listed, loaded by another agent (what the client was shown
// is shown again, the model has the conversation), resumed without the replay, and deleted.
func TestStore(t *testing.T) {
	store, dir, other := t.TempDir(), t.TempDir(), t.TempDir()
	m := &script{answers: []text.Answer{{Reasoning: "easy", Text: "Hello there."}}}
	model := func(context.Context) (coding.Model, error) { return m, nil }
	conn, init := dial(t, &Agent{Store: store, Model: model}, &client{}, sdk.ClientCapabilities{})
	sc := init.AgentCapabilities.SessionCapabilities
	if !init.AgentCapabilities.LoadSession || sc.List == nil || sc.Resume == nil || sc.Delete == nil || sc.Close == nil {
		t.Fatalf("capabilities %+v", init.AgentCapabilities)
	}
	s := newSession(t, conn, dir)
	newSession(t, conn, other) // no prompt: not kept
	run(t, conn, s.SessionId, "say hello")
	ctx := context.Background()
	list, err := conn.ListSessions(ctx, sdk.ListSessionsRequest{})
	if err != nil || len(list.Sessions) != 1 || list.Sessions[0].SessionId != s.SessionId || *list.Sessions[0].Title != "say hello" || list.Sessions[0].Cwd != dir {
		t.Fatalf("list %+v, %v", list, err)
	}
	if l, _ := conn.ListSessions(ctx, sdk.ListSessionsRequest{Cwd: &other}); len(l.Sessions) != 0 {
		t.Errorf("list of another cwd %+v", l)
	}
	// another agent, as after a restart
	m2 := &script{answers: []text.Answer{{Text: "Again."}}}
	c2 := &client{}
	conn2, _ := dial(t, &Agent{Store: store, Model: func(context.Context) (coding.Model, error) { return m2, nil }}, c2, sdk.ClientCapabilities{})
	loaded, err := conn2.LoadSession(ctx, sdk.LoadSessionRequest{SessionId: s.SessionId, Cwd: dir, McpServers: []sdk.McpServer{}})
	if err != nil || loaded.Modes == nil || loaded.Modes.CurrentModeId != modeAsk {
		t.Fatalf("load %+v, %v", loaded, err)
	}
	c2.mu.Lock()
	var shown []string
	for _, u := range c2.updates {
		switch {
		case u.UserMessageChunk != nil:
			shown = append(shown, "user: "+u.UserMessageChunk.Content.Text.Text)
		case u.AgentMessageChunk != nil:
			shown = append(shown, "agent: "+u.AgentMessageChunk.Content.Text.Text)
		}
	}
	c2.mu.Unlock()
	if strings.Join(shown, "|") != "user: say hello|agent: Hello there." {
		t.Errorf("replayed %q", shown)
	}
	run(t, conn2, s.SessionId, "once more")
	// resume in a third agent: no replay
	c3 := &client{}
	conn3, _ := dial(t, &Agent{Store: store, Model: model}, c3, sdk.ClientCapabilities{})
	if _, err := conn3.ResumeSession(ctx, sdk.ResumeSessionRequest{SessionId: s.SessionId, Cwd: dir}); err != nil {
		t.Fatal(err)
	}
	c3.mu.Lock()
	n := len(c3.updates)
	c3.mu.Unlock()
	if n != 0 {
		t.Errorf("resume replayed %d updates", n)
	}
	if _, err := conn3.LoadSession(ctx, sdk.LoadSessionRequest{SessionId: "hw-none", Cwd: dir, McpServers: []sdk.McpServer{}}); err == nil {
		t.Error("an unknown session loaded")
	}
	if _, err := conn3.CloseSession(ctx, sdk.CloseSessionRequest{SessionId: s.SessionId}); err != nil {
		t.Fatal(err)
	}
	if _, err := conn3.Prompt(ctx, sdk.PromptRequest{SessionId: s.SessionId, Prompt: prompt(sdk.TextBlock("x"))}); err == nil {
		t.Error("a prompt to a closed session")
	}
	if _, err := conn3.DeleteSession(ctx, sdk.DeleteSessionRequest{SessionId: s.SessionId}); err != nil {
		t.Fatal(err)
	}
	if l, _ := conn3.ListSessions(ctx, sdk.ListSessionsRequest{}); len(l.Sessions) != 0 {
		t.Errorf("after delete %+v", l)
	}
}

// The model has the conversation of a loaded session.
func TestLoadedConversation(t *testing.T) {
	store, dir := t.TempDir(), t.TempDir()
	m := &recorder{script: script{answers: []text.Answer{{Text: "It is 4."}}}}
	conn, _ := dial(t, &Agent{Store: store, Model: func(context.Context) (coding.Model, error) { return m, nil }}, &client{}, sdk.ClientCapabilities{})
	s := newSession(t, conn, dir)
	run(t, conn, s.SessionId, "what is 2+2?")
	m2 := &recorder{script: script{answers: []text.Answer{{Text: "8."}}}}
	conn2, _ := dial(t, &Agent{Store: store, Model: func(context.Context) (coding.Model, error) { return m2, nil }}, &client{}, sdk.ClientCapabilities{})
	if _, err := conn2.ResumeSession(context.Background(), sdk.ResumeSessionRequest{SessionId: s.SessionId, Cwd: dir}); err != nil {
		t.Fatal(err)
	}
	run(t, conn2, s.SessionId, "and twice that?")
	var roles []string
	for _, msg := range m2.last {
		roles = append(roles, msg.Role+": "+msg.Text)
	}
	if len(roles) != 4 || roles[1] != "user: what is 2+2?" || roles[2] != "assistant: It is 4." || roles[3] != "user: and twice that?" {
		t.Errorf("the model saw %q", roles)
	}
}

// recorder is a script that keeps the last conversation it was asked.
type recorder struct {
	script
	last []text.Message
}

func (r *recorder) Reply(ctx context.Context, msgs []text.Message, o text.ChatOptions, fn func(text.Delta) bool) (text.Answer, error) {
	r.last = append([]text.Message{}, msgs...)
	return r.script.Reply(ctx, msgs, o, fn)
}

// With a client that reads and writes files, read sees its buffer and edit goes into it.
func TestEditorFiles(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "a.txt")
	os.WriteFile(path, []byte("saved\n"), 0o644)
	m := &recorder{script: script{answers: []text.Answer{call("read", map[string]any{"path": "a.txt"}),
		call("edit", map[string]any{"path": "a.txt", "old": "unsaved", "new": "edited"}), {Text: "ok"}}}}
	c := &client{answer: allowOnce, buffers: map[string]string{path: "unsaved\n"}}
	conn, _ := dial(t, &Agent{Model: func(context.Context) (coding.Model, error) { return m, nil }}, c,
		sdk.ClientCapabilities{Fs: sdk.FileSystemCapabilities{ReadTextFile: true, WriteTextFile: true}})
	s := newSession(t, conn, dir)
	run(t, conn, s.SessionId, "edit it")
	c.mu.Lock()
	buf := c.buffers[path]
	c.mu.Unlock()
	if buf != "edited\n" {
		t.Errorf("buffer %q", buf)
	}
	if b, _ := os.ReadFile(path); string(b) != "saved\n" {
		t.Errorf("the disk was written: %q", b)
	}
	if got := m.last[3].Text; got != "unsaved" { // the read's result, in the last request
		t.Errorf("read %q", got)
	}
}
