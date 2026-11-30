// Package acp serves the coding agent (ai/agent/coding) with the Agent Client Protocol
// (agentclientprotocol.com), as an editor such as Zed runs an agent: the editor starts the
// program and talks JSON-RPC on its standard input and output (hwnpu-chat acp uses it).
//
// Each session/new is a coding.Session working in the session's cwd, all on one chat model.
// A prompt is a task: the model's thinking and answer are streamed as agent_thought_chunk and
// agent_message_chunk, each tool call as a tool_call (its kind, the file it reads or changes)
// and a tool_call_update when it ends (completed or failed, what the model was told, the diff
// of an edit or a write). Before a call that changes files or runs a command the client is asked
// (session/request_permission: allow once, allow always, reject), unless Agent.Yes; "always"
// holds for the rest of the session, for a command that command, for edit or write the tool.
// session/cancel stops the task (stopReason cancelled), and the conversation is left as it was
// before the prompt.
//
// The prompt's text, its resource links (as the path, relative to the cwd) and its embedded
// resources (the text with its path) are the task; images and audio are not read.
//
// The MCP servers of session/new (stdio; the agent offers no HTTP or SSE ones) are started in
// the session's cwd (ai/agent/mcp), and their tools offered after the agent's own, named
// SERVER_TOOL: one the server does not mark read only is asked about as a command is. A server
// that does not start is logged and left out. They are stopped when the connection ends.
//
// Not supported: session/load and the other session methods, modes and config options, and the
// client's file system and terminals (the agent reads and writes the files and runs the commands
// itself, confined as coding.Config says).
package acp

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/url"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"

	sdk "github.com/coder/acp-go-sdk"
	"github.com/shibukawa/hwnpu/ai/agent/coding"
	"github.com/shibukawa/hwnpu/ai/agent/mcp"
)

// Agent serves coding sessions with the protocol.
type Agent struct {
	// Name and Version are what initialize says the agent is.
	Name, Version string
	// Model is the chat model of the sessions, called at each session/new (which waits for
	// it): a program answers initialize at once and loads the model meanwhile.
	Model func(ctx context.Context) (coding.Model, error)
	// Config is the config of a session working in cwd (an absolute directory); nil for the
	// zero config. Dir is set to cwd, and Allow to asking the client unless Yes.
	Config func(ctx context.Context, cwd string) (coding.Config, error)
	// Yes runs commands and changes files without asking.
	Yes bool
	// Log receives a line for each session and each prompt (nil for none).
	Log io.Writer

	conn     *sdk.AgentSideConnection
	mu       sync.Mutex
	sessions map[string]*session
	n        int // sessions made, for their IDs
}

// session is a session/new's conversation.
type session struct {
	id, cwd string
	s       *coding.Session
	run     sync.Mutex // one prompt at a time: the next waits for the one before to stop

	mu      sync.Mutex
	cancel  context.CancelFunc // the prompt at hand's
	always  map[string]bool    // calls allowed for the rest of the session (permit)
	servers []*mcp.Client      // the session's MCP servers
}

var _ sdk.Agent = (*Agent)(nil)

// Serve answers the client on in and out until it closes them or ctx ends; the prompts at hand
// are stopped then.
func (a *Agent) Serve(ctx context.Context, in io.Reader, out io.Writer) error {
	a.mu.Lock()
	a.sessions = map[string]*session{}
	a.conn = sdk.NewAgentSideConnection(a, out, in)
	done := a.conn.Done()
	a.mu.Unlock()
	select {
	case <-done:
	case <-ctx.Done():
	}
	a.mu.Lock()
	sessions := a.sessions
	a.sessions = map[string]*session{}
	a.mu.Unlock()
	for _, s := range sessions {
		s.stop()
		for _, c := range s.servers {
			c.Close()
		}
	}
	return ctx.Err()
}

// client is the connection to the client.
func (a *Agent) client() *sdk.AgentSideConnection {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.conn
}

func (a *Agent) logf(format string, args ...any) {
	if a.Log != nil {
		fmt.Fprintf(a.Log, format+"\n", args...)
	}
}

// Initialize says the protocol's version, the agent and what its prompts may hold.
func (a *Agent) Initialize(ctx context.Context, p sdk.InitializeRequest) (sdk.InitializeResponse, error) {
	info := &sdk.Implementation{Name: a.Name, Version: a.Version}
	if info.Name == "" {
		info.Name = "hwnpu"
	}
	return sdk.InitializeResponse{
		ProtocolVersion: sdk.ProtocolVersionNumber,
		AgentInfo:       info,
		AuthMethods:     []sdk.AuthMethod{},
		AgentCapabilities: sdk.AgentCapabilities{
			PromptCapabilities: sdk.PromptCapabilities{EmbeddedContext: true},
		},
	}, nil
}

// Authenticate has nothing to do: the agent runs here, with no account.
func (a *Agent) Authenticate(ctx context.Context, p sdk.AuthenticateRequest) (sdk.AuthenticateResponse, error) {
	return sdk.AuthenticateResponse{}, nil
}

// NewSession makes a coding session working in the request's cwd.
func (a *Agent) NewSession(ctx context.Context, p sdk.NewSessionRequest) (sdk.NewSessionResponse, error) {
	if !filepath.IsAbs(p.Cwd) {
		return sdk.NewSessionResponse{}, sdk.NewInvalidParams(map[string]any{"error": "cwd must be an absolute path", "cwd": p.Cwd})
	}
	if st, err := os.Stat(p.Cwd); err != nil || !st.IsDir() {
		return sdk.NewSessionResponse{}, sdk.NewInvalidParams(map[string]any{"error": "cwd is not a directory", "cwd": p.Cwd})
	}
	m, err := a.Model(ctx)
	if err != nil {
		return sdk.NewSessionResponse{}, err
	}
	var cfg coding.Config
	if a.Config != nil {
		if cfg, err = a.Config(ctx, p.Cwd); err != nil {
			return sdk.NewSessionResponse{}, err
		}
	}
	a.mu.Lock()
	a.n++
	s := &session{id: fmt.Sprintf("sess_%d", a.n), cwd: p.Cwd, always: map[string]bool{}}
	a.mu.Unlock()
	cfg.Dir, cfg.Allow = p.Cwd, nil
	if !a.Yes {
		cfg.Allow = func(ctx context.Context, c coding.Call) bool { return a.permit(ctx, s, c) }
	}
	s.servers, cfg.Extra = a.servers(ctx, p.Cwd, p.McpServers, cfg.Extra)
	if s.s, err = coding.New(m, cfg); err != nil {
		for _, c := range s.servers {
			c.Close()
		}
		return sdk.NewSessionResponse{}, err
	}
	a.mu.Lock()
	a.sessions[s.id] = s
	a.mu.Unlock()
	a.logf("acp: %s in %s", s.id, s.cwd)
	return sdk.NewSessionResponse{SessionId: sdk.SessionId(s.id)}, nil
}

// servers starts the stdio MCP servers of a session/new in cwd, and returns them with their
// tools after extra; a server that does not start, or of another transport, is logged and left
// out.
func (a *Agent) servers(ctx context.Context, cwd string, list []sdk.McpServer, extra []*coding.Tool) ([]*mcp.Client, []*coding.Tool) {
	var out []*mcp.Client
	for _, srv := range list {
		st := srv.Stdio
		if st == nil {
			a.logf("acp: an MCP server not over stdio is left out (not offered)")
			continue
		}
		var env []string
		for _, e := range st.Env {
			env = append(env, e.Name+"="+e.Value)
		}
		c, err := mcp.Start(ctx, mcp.Server{Name: st.Name, Command: st.Command, Args: st.Args, Env: env, Dir: cwd}, a.Log)
		if err != nil {
			a.logf("acp: MCP server %s: %v", st.Name, err)
			continue
		}
		tools, err := c.CodingTools(ctx)
		if err != nil {
			a.logf("acp: MCP server %s: %v", st.Name, err)
			c.Close()
			continue
		}
		taken := map[string]bool{}
		for _, n := range append(slices.Clone(coding.Names), "remember", "forget") {
			taken[n] = true
		}
		for _, t := range extra {
			taken[t.Name] = true
		}
		n := 0
		for _, t := range tools {
			if !taken[t.Name] {
				extra, taken[t.Name] = append(extra, t), true
				n++
			}
		}
		a.logf("acp: MCP server %s: %d tools", c.Name, n)
		out = append(out, c)
	}
	return out, extra
}

// session is the session of the ID, or the protocol's error for an unknown one.
func (a *Agent) session(id sdk.SessionId) (*session, error) {
	a.mu.Lock()
	defer a.mu.Unlock()
	if s := a.sessions[string(id)]; s != nil {
		return s, nil
	}
	return nil, sdk.NewRequestError(-32002, "Resource not found", map[string]any{"sessionId": id})
}

// Prompt runs the prompt as a task of the session, and says why it stopped.
func (a *Agent) Prompt(ctx context.Context, p sdk.PromptRequest) (sdk.PromptResponse, error) {
	s, err := a.session(p.SessionId)
	if err != nil {
		return sdk.PromptResponse{}, err
	}
	task := s.task(p.Prompt)
	if strings.TrimSpace(task) == "" {
		return sdk.PromptResponse{}, sdk.NewInvalidParams(map[string]any{"error": "the prompt has no text"})
	}
	s.stop() // a prompt that is still running (the SDK cancels it too)
	s.run.Lock()
	defer s.run.Unlock()
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	s.mu.Lock()
	s.cancel = cancel
	s.mu.Unlock()
	a.logf("acp: %s: %s", s.id, oneLine(task, 80))
	_, err = s.s.Run(ctx, task, a.events(ctx, s))
	switch {
	case ctx.Err() != nil:
		return sdk.PromptResponse{StopReason: sdk.StopReasonCancelled}, nil
	case errors.Is(err, coding.ErrCut):
		return sdk.PromptResponse{StopReason: sdk.StopReasonMaxTokens}, nil
	case errors.Is(err, coding.ErrSteps):
		return sdk.PromptResponse{StopReason: sdk.StopReasonMaxTurnRequests}, nil
	case errors.Is(err, coding.ErrLoop), errors.Is(err, coding.ErrSearches):
		a.send(ctx, s, sdk.UpdateAgentMessageText("\n\n("+err.Error()+")"))
		return sdk.PromptResponse{StopReason: sdk.StopReasonEndTurn}, nil
	case err != nil:
		return sdk.PromptResponse{}, sdk.NewInternalError(map[string]any{"error": err.Error()})
	}
	return sdk.PromptResponse{StopReason: sdk.StopReasonEndTurn}, nil
}

// Cancel stops the session's prompt at hand.
func (a *Agent) Cancel(ctx context.Context, p sdk.CancelNotification) error {
	if s, err := a.session(p.SessionId); err == nil {
		s.stop()
	}
	return nil
}

// stop cancels the prompt at hand, if any.
func (s *session) stop() {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.cancel != nil {
		s.cancel()
		s.cancel = nil
	}
}

// send sends an update of the session; an error (the client has gone) is logged, and ends the
// prompt through its context.
func (a *Agent) send(ctx context.Context, s *session, u sdk.SessionUpdate) {
	if err := a.client().SessionUpdate(ctx, sdk.SessionNotification{SessionId: sdk.SessionId(s.id), Update: u}); err != nil && ctx.Err() == nil {
		a.logf("acp: %s: %v", s.id, err)
	}
}

// events streams a task's answers and calls to the client.
func (a *Agent) events(ctx context.Context, s *session) coding.Events {
	return coding.Events{
		Delta: func(reasoning, content string) {
			if reasoning != "" {
				a.send(ctx, s, sdk.UpdateAgentThoughtText(reasoning))
			}
			if content != "" {
				a.send(ctx, s, sdk.UpdateAgentMessageText(content))
			}
		},
		Call: func(c coding.Call) {
			status := sdk.ToolCallStatusInProgress
			if c.Writes && !a.Yes {
				status = sdk.ToolCallStatusPending // until it is allowed
			}
			opts := []sdk.ToolCallStartOpt{sdk.WithStartName(c.Name), sdk.WithStartKind(kind(c.Name)),
				sdk.WithStartStatus(status), sdk.WithStartRawInput(c.Args)}
			if c.Path != "" {
				opts = append(opts, sdk.WithStartLocations([]sdk.ToolCallLocation{{Path: c.Path}}))
			}
			a.send(ctx, s, sdk.StartToolCall(sdk.ToolCallId(c.ID), s.title(c), opts...))
		},
		Result: func(c coding.Call, o coding.Outcome) {
			status := sdk.ToolCallStatusCompleted
			if o.Failed {
				status = sdk.ToolCallStatusFailed
			}
			content := []sdk.ToolCallContent{}
			if ch := o.Change; ch != nil {
				if ch.Created {
					content = append(content, sdk.ToolDiffContent(ch.Path, ch.New))
				} else {
					content = append(content, sdk.ToolDiffContent(ch.Path, ch.New, ch.Old))
				}
			}
			content = append(content, sdk.ToolContent(sdk.TextBlock(o.Text)))
			a.send(ctx, s, sdk.UpdateToolCall(sdk.ToolCallId(c.ID), sdk.WithUpdateStatus(status), sdk.WithUpdateContent(content)))
		},
		Note: func(text string) {
			a.send(ctx, s, sdk.UpdateAgentThoughtText("\n["+text+"]\n"))
		},
	}
}

// The options of a permission request.
const (
	allowOnce   = "allow"
	allowAlways = "always"
	rejectOnce  = "reject"
)

// permit asks the client whether the call may run, unless an earlier answer allowed it for the
// session: a command alike, edit or write any file.
func (a *Agent) permit(ctx context.Context, s *session, c coding.Call) bool {
	key, always := c.Name, "Always allow "+c.Name
	if c.Name == "bash" {
		key, always = "bash\x00"+c.What, "Always allow this command"
	}
	s.mu.Lock()
	ok := s.always[key]
	s.mu.Unlock()
	if !ok {
		update := sdk.ToolCallUpdate{ToolCallId: sdk.ToolCallId(c.ID), Title: sdk.PatchSet(s.title(c)),
			Kind: sdk.PatchSet(kind(c.Name)), Status: sdk.PatchSet(sdk.ToolCallStatusPending)}
		if c.Path != "" {
			update.Locations = sdk.PatchSet([]sdk.ToolCallLocation{{Path: c.Path}})
		}
		r, err := a.client().RequestPermission(ctx, sdk.RequestPermissionRequest{
			SessionId: sdk.SessionId(s.id),
			ToolCall:  update,
			Options: []sdk.PermissionOption{
				{Kind: sdk.PermissionOptionKindAllowOnce, Name: "Allow", OptionId: allowOnce},
				{Kind: sdk.PermissionOptionKindAllowAlways, Name: always, OptionId: allowAlways},
				{Kind: sdk.PermissionOptionKindRejectOnce, Name: "Reject", OptionId: rejectOnce},
			},
		})
		if err != nil {
			if ctx.Err() == nil {
				a.logf("acp: %s: permission: %v", s.id, err)
			}
			return false
		}
		if r.Outcome.Selected == nil { // cancelled: the prompt is, too
			return false
		}
		switch r.Outcome.Selected.OptionId {
		case allowAlways:
			s.mu.Lock()
			s.always[key] = true
			s.mu.Unlock()
		case allowOnce:
		default:
			return false
		}
	}
	a.send(ctx, s, sdk.UpdateToolCall(sdk.ToolCallId(c.ID), sdk.WithUpdateStatus(sdk.ToolCallStatusInProgress)))
	return true
}

// kind is the protocol's kind of a tool, for the client's icon.
func kind(tool string) sdk.ToolKind {
	switch tool {
	case "read":
		return sdk.ToolKindRead
	case "edit", "write":
		return sdk.ToolKindEdit
	case "bash":
		return sdk.ToolKindExecute
	case "search":
		return sdk.ToolKindSearch
	case "fetch":
		return sdk.ToolKindFetch
	}
	return sdk.ToolKindOther
}

// title is what the client shows for a call: the command, or the tool and its file.
func (s *session) title(c coding.Call) string {
	switch {
	case c.Name == "bash":
		return c.What
	case c.Path != "":
		return c.Name + " " + s.rel(c.Path)
	}
	return strings.TrimSpace(c.Name + " " + c.What)
}

// rel is a path relative to the session's directory when it is inside it.
func (s *session) rel(path string) string {
	if r, err := filepath.Rel(s.cwd, path); err == nil && r != ".." && !strings.HasPrefix(r, ".."+string(filepath.Separator)) {
		return r
	}
	return path
}

// task is the text of a prompt: its text blocks, the paths of its resource links where they
// are, and its embedded resources' text after it.
func (s *session) task(blocks []sdk.ContentBlock) string {
	var sb, after strings.Builder
	for _, b := range blocks {
		switch {
		case b.Text != nil:
			sb.WriteString(b.Text.Text)
		case b.ResourceLink != nil:
			sb.WriteString(s.path(b.ResourceLink.Uri))
		case b.Resource != nil && b.Resource.Resource.TextResourceContents != nil:
			r := b.Resource.Resource.TextResourceContents
			p := s.path(r.Uri)
			sb.WriteString(p)
			fmt.Fprintf(&after, "\n\n%s:\n```\n%s\n```", p, strings.TrimRight(r.Text, "\n"))
		}
	}
	return sb.String() + after.String()
}

// path is a file:// URI as a path relative to the session's directory (inside it), any other
// URI as it is.
func (s *session) path(uri string) string {
	u, err := url.Parse(uri)
	if err != nil || u.Scheme != "file" {
		return uri
	}
	return s.rel(filepath.FromSlash(u.Path))
}

// oneLine is s on one line of at most n characters, for the log.
func oneLine(s string, n int) string {
	s = strings.Join(strings.Fields(s), " ")
	if r := []rune(s); len(r) > n {
		return string(r[:n-1]) + "…"
	}
	return s
}

// The methods of the protocol the agent does not offer (its capabilities do not name them).

func (a *Agent) Logout(ctx context.Context, p sdk.LogoutRequest) (sdk.LogoutResponse, error) {
	return sdk.LogoutResponse{}, sdk.NewMethodNotFound(sdk.AgentMethodLogout)
}

func (a *Agent) CloseSession(ctx context.Context, p sdk.CloseSessionRequest) (sdk.CloseSessionResponse, error) {
	return sdk.CloseSessionResponse{}, sdk.NewMethodNotFound(sdk.AgentMethodSessionClose)
}

func (a *Agent) DeleteSession(ctx context.Context, p sdk.DeleteSessionRequest) (sdk.DeleteSessionResponse, error) {
	return sdk.DeleteSessionResponse{}, sdk.NewMethodNotFound(sdk.AgentMethodSessionDelete)
}

func (a *Agent) ListSessions(ctx context.Context, p sdk.ListSessionsRequest) (sdk.ListSessionsResponse, error) {
	return sdk.ListSessionsResponse{}, sdk.NewMethodNotFound(sdk.AgentMethodSessionList)
}

func (a *Agent) ResumeSession(ctx context.Context, p sdk.ResumeSessionRequest) (sdk.ResumeSessionResponse, error) {
	return sdk.ResumeSessionResponse{}, sdk.NewMethodNotFound(sdk.AgentMethodSessionResume)
}

func (a *Agent) SetSessionConfigOption(ctx context.Context, p sdk.SetSessionConfigOptionRequest) (sdk.SetSessionConfigOptionResponse, error) {
	return sdk.SetSessionConfigOptionResponse{}, sdk.NewMethodNotFound(sdk.AgentMethodSessionSetConfigOption)
}

func (a *Agent) SetSessionMode(ctx context.Context, p sdk.SetSessionModeRequest) (sdk.SetSessionModeResponse, error) {
	return sdk.SetSessionModeResponse{}, sdk.NewMethodNotFound(sdk.AgentMethodSessionSetMode)
}
