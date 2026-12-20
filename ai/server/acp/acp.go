// Package acp serves the coding agent (ai/agent/coding) with the Agent Client Protocol
// (agentclientprotocol.com), as an editor such as Zed runs an agent: the editor starts the
// program and talks JSON-RPC on its standard input and output (bonsaiai-agent acp uses it).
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
// A session has a mode (session/set_mode): ask, the default, asks before each command and each
// change to a file; edit changes files without asking and asks before commands; yes asks before
// nothing (Agent.Yes makes it the default). The commands stay confined as coding.Config says in
// every mode.
//
// With Agent.Store, a session is kept there as it goes (sessions.go): session/list lists them,
// session/load puts one back and replays what the client was shown, session/resume puts it back
// without, session/close lets it go (its MCP servers stop) and session/delete removes it.
//
// When the client reads and writes text files (fs.readTextFile, fs.writeTextFile), read, edit and
// write go through it: a file open in the editor is read as it is there, unsaved changes and all,
// and a change goes into its buffer.
//
// The prompt's text, its resource links (as the path, relative to the cwd) and its embedded
// resources (the text with its path) are the task; its images and audio clips (image and audio
// blocks, and embedded blobs of an image or audio type) go with it to the model, and an embedded
// video (video/*) as pictures spread over it (internal/mediafile), its sound left out. initialize says
// both are taken whatever the model, as it answers before the model loads: a model that does not
// read them refuses the prompt (invalid params), naming models that do.
//
// The MCP servers of session/new (stdio; the agent offers no HTTP or SSE ones) are started in
// the session's cwd (ai/agent/mcp), and their tools offered after the agent's own, named
// SERVER_TOOL: one the server does not mark read only is asked about as a command is. A server
// that does not start is logged and left out. They are stopped when the connection ends.
//
// Not supported: config options (such as a model to choose), and the client's terminals (the
// agent runs the commands itself, confined as coding.Config says).
package acp

import (
	"cmp"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/url"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync"
	"time"

	sdk "github.com/coder/acp-go-sdk"
	"github.com/shibukawa/bonsaiai/ai/agent/coding"
	"github.com/shibukawa/bonsaiai/ai/agent/mcp"
	"github.com/shibukawa/bonsaiai/ai/text"
	"github.com/shibukawa/bonsaiai/internal/mediafile"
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
	// Yes makes yes the mode of a new session: commands run and files change without asking.
	Yes bool
	// Store is the directory the sessions are kept in, for session/list, load, resume and
	// delete ("" for none: a session is gone with the connection).
	Store string
	// Log receives a line for each session and each prompt (nil for none).
	Log io.Writer

	conn     *sdk.AgentSideConnection
	mu       sync.Mutex
	sessions map[string]*session
	// the client's file system (Initialize's clientCapabilities.fs)
	fsRead, fsWrite bool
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
	mode    string             // ask, edit or yes
	name    string             // the first prompt, on a line (the session's title)
	updated time.Time
	history []json.RawMessage // the updates sent, which session/load replays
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
		s.close()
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
		info.Name = "bonsaiai"
	}
	a.mu.Lock()
	a.fsRead, a.fsWrite = p.ClientCapabilities.Fs.ReadTextFile, p.ClientCapabilities.Fs.WriteTextFile
	a.mu.Unlock()
	caps := sdk.AgentCapabilities{
		PromptCapabilities:  sdk.PromptCapabilities{EmbeddedContext: true, Image: true, Audio: true},
		SessionCapabilities: sdk.SessionCapabilities{Close: &sdk.SessionCloseCapabilities{}},
	}
	if a.Store != "" {
		caps.LoadSession = true
		caps.SessionCapabilities.List = &sdk.SessionListCapabilities{}
		caps.SessionCapabilities.Resume = &sdk.SessionResumeCapabilities{}
		caps.SessionCapabilities.Delete = &sdk.SessionDeleteCapabilities{}
	}
	return sdk.InitializeResponse{ProtocolVersion: sdk.ProtocolVersionNumber, AgentInfo: info, AuthMethods: []sdk.AuthMethod{}, AgentCapabilities: caps}, nil
}

// Authenticate has nothing to do: the agent runs here, with no account.
func (a *Agent) Authenticate(ctx context.Context, p sdk.AuthenticateRequest) (sdk.AuthenticateResponse, error) {
	return sdk.AuthenticateResponse{}, nil
}

// NewSession makes a coding session working in the request's cwd.
func (a *Agent) NewSession(ctx context.Context, p sdk.NewSessionRequest) (sdk.NewSessionResponse, error) {
	mode := modeAsk
	if a.Yes {
		mode = modeYes
	}
	s, err := a.open(ctx, newID(), p.Cwd, p.McpServers, mode)
	if err != nil {
		return sdk.NewSessionResponse{}, err
	}
	return sdk.NewSessionResponse{SessionId: sdk.SessionId(s.id), Modes: s.modes()}, nil
}

// open makes the session id working in cwd, with its MCP servers started, and keeps it among
// the sessions.
func (a *Agent) open(ctx context.Context, id, cwd string, servers []sdk.McpServer, mode string) (*session, error) {
	if !filepath.IsAbs(cwd) {
		return nil, sdk.NewInvalidParams(map[string]any{"error": "cwd must be an absolute path", "cwd": cwd})
	}
	if st, err := os.Stat(cwd); err != nil || !st.IsDir() {
		return nil, sdk.NewInvalidParams(map[string]any{"error": "cwd is not a directory", "cwd": cwd})
	}
	m, err := a.Model(ctx)
	if err != nil {
		return nil, err
	}
	var cfg coding.Config
	if a.Config != nil {
		if cfg, err = a.Config(ctx, cwd); err != nil {
			return nil, err
		}
	}
	s := &session{id: id, cwd: cwd, always: map[string]bool{}, mode: mode, updated: time.Now()}
	cfg.Dir = cwd
	cfg.Allow = func(ctx context.Context, c coding.Call) bool { return a.permit(ctx, s, c) }
	a.mu.Lock()
	read, write := a.fsRead, a.fsWrite
	a.mu.Unlock()
	if read || write {
		cfg.Files = &editorFiles{a: a, s: s, read: read, write: write}
	}
	s.servers, cfg.Extra = a.servers(ctx, cwd, servers, cfg.Extra)
	if s.s, err = coding.New(m, cfg); err != nil {
		s.close()
		return nil, err
	}
	a.mu.Lock()
	a.sessions[s.id] = s
	a.mu.Unlock()
	a.logf("acp: %s in %s", s.id, s.cwd)
	return s, nil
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
	task, media, err := s.task(ctx, p.Prompt)
	if err != nil {
		return sdk.PromptResponse{}, sdk.NewInvalidParams(map[string]any{"error": err.Error()})
	}
	if strings.TrimSpace(task) == "" && len(media) == 0 {
		return sdk.PromptResponse{}, sdk.NewInvalidParams(map[string]any{"error": "the prompt has no text"})
	}
	s.stop() // a prompt that is still running (the SDK cancels it too)
	s.run.Lock()
	defer s.run.Unlock()
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	s.mu.Lock()
	s.cancel = cancel
	name, recorded := s.name, len(s.history) // as they were, for a prompt the model refuses
	if s.name == "" {
		s.name = oneLine(task, 80)
	}
	for _, b := range p.Prompt {
		s.record(sdk.UpdateUserMessage(b))
	}
	s.mu.Unlock()
	defer a.save(s)
	a.logf("acp: %s: %s", s.id, oneLine(task, 80))
	_, err = s.s.RunMedia(ctx, task, media, a.events(ctx, s))
	switch {
	case ctx.Err() != nil:
		return sdk.PromptResponse{StopReason: sdk.StopReasonCancelled}, nil
	case errors.Is(err, text.ErrMedia):
		// an image or a clip the model does not read: the error names the models that do. The
		// conversation does not hold the prompt (coding.Session.RunMedia), nor does the session
		// kept for session/load
		s.mu.Lock()
		s.name, s.history = name, s.history[:recorded]
		s.mu.Unlock()
		return sdk.PromptResponse{}, sdk.NewInvalidParams(map[string]any{"error": err.Error()})
	case errors.Is(err, coding.ErrCut):
		return sdk.PromptResponse{StopReason: sdk.StopReasonMaxTokens}, nil
	case errors.Is(err, coding.ErrSteps):
		return sdk.PromptResponse{StopReason: sdk.StopReasonMaxTurnRequests}, nil
	case errors.Is(err, coding.ErrLoop), errors.Is(err, coding.ErrSearches), errors.Is(err, coding.ErrCheck):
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

// close stops the prompt at hand and the session's MCP servers.
func (s *session) close() {
	s.stop()
	s.mu.Lock()
	servers := s.servers
	s.servers = nil
	s.mu.Unlock()
	for _, c := range servers {
		c.Close()
	}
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
	s.mu.Lock()
	s.record(u)
	s.mu.Unlock()
	a.replay(ctx, s, u)
}

// replay sends an update without keeping it (session/load's).
func (a *Agent) replay(ctx context.Context, s *session, u sdk.SessionUpdate) {
	if err := a.client().SessionUpdate(ctx, sdk.SessionNotification{SessionId: sdk.SessionId(s.id), Update: u}); err != nil && ctx.Err() == nil {
		a.logf("acp: %s: %v", s.id, err)
	}
}

// record keeps an update in the session's history. The caller holds s.mu.
func (s *session) record(u sdk.SessionUpdate) {
	if b, err := json.Marshal(u); err == nil {
		s.history = append(s.history, b)
	}
	s.updated = time.Now()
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
			if s.asks(c) {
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

// The modes of a session.
const (
	modeAsk  = "ask"
	modeEdit = "edit"
	modeYes  = "yes"
)

// modes are the session's modes, its own the current one.
func (s *session) modes() *sdk.SessionModeState {
	about := func(t string) *string { return &t }
	s.mu.Lock()
	defer s.mu.Unlock()
	return &sdk.SessionModeState{CurrentModeId: sdk.SessionModeId(s.mode), AvailableModes: []sdk.SessionMode{
		{Id: modeAsk, Name: "Ask", Description: about("Ask before each command and each change to a file")},
		{Id: modeEdit, Name: "Edit", Description: about("Change files without asking; ask before commands")},
		{Id: modeYes, Name: "Yes", Description: about("Run commands and change files without asking (the commands stay confined to the directory)")},
	}}
}

// asks reports whether the session's mode asks before the call runs (one that writes; the
// agent's allow list and the answers "always" are permit's).
func (s *session) asks(c coding.Call) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	switch {
	case !c.Writes || s.mode == modeYes:
		return false
	case s.mode == modeEdit:
		return c.Name != "edit" && c.Name != "write"
	}
	return true
}

// SetSessionMode changes the session's mode.
func (a *Agent) SetSessionMode(ctx context.Context, p sdk.SetSessionModeRequest) (sdk.SetSessionModeResponse, error) {
	s, err := a.session(p.SessionId)
	if err != nil {
		return sdk.SetSessionModeResponse{}, err
	}
	switch m := string(p.ModeId); m {
	case modeAsk, modeEdit, modeYes:
		s.mu.Lock()
		s.mode = m
		s.mu.Unlock()
	default:
		return sdk.SetSessionModeResponse{}, sdk.NewInvalidParams(map[string]any{"error": "no mode " + m + ": ask, edit or yes"})
	}
	a.save(s)
	a.logf("acp: %s: mode %s", s.id, p.ModeId)
	return sdk.SetSessionModeResponse{}, nil
}

// permit asks the client whether the call may run, unless the session's mode lets it or an
// earlier answer allowed it for the session: a command alike, edit or write any file.
func (a *Agent) permit(ctx context.Context, s *session, c coding.Call) bool {
	key, always := c.Name, "Always allow "+c.Name
	if c.Name == "bash" || c.Name == "check" {
		key, always = c.Name+"\x00"+c.What, "Always allow this command"
	}
	if !s.asks(c) {
		return true // the tool call was in progress from the start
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
	case "bash", "check":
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
	case c.Name == "check":
		return "check: " + c.What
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
// are, and its embedded resources' text after it; and its images and clips.
func (s *session) task(ctx context.Context, blocks []sdk.ContentBlock) (string, []text.Media, error) {
	var sb, after strings.Builder
	var media []text.Media
	add := func(data, mime, what string) error {
		raw, err := base64.StdEncoding.DecodeString(data)
		if err != nil {
			return fmt.Errorf("%s: its data is not base64: %v", what, err)
		}
		media = append(media, text.Media{Audio: strings.HasPrefix(mime, "audio/"), Data: raw})
		return nil
	}
	for _, b := range blocks {
		switch {
		case b.Image != nil:
			if err := add(b.Image.Data, "image/", "an image"); err != nil {
				return "", nil, err
			}
		case b.Audio != nil:
			if err := add(b.Audio.Data, "audio/", "a clip"); err != nil {
				return "", nil, err
			}
		case b.Resource != nil && b.Resource.Resource.BlobResourceContents != nil:
			r := b.Resource.Resource.BlobResourceContents
			mime := ""
			if r.MimeType != nil {
				mime = *r.MimeType
			}
			if strings.HasPrefix(mime, "video/") {
				// its pictures (mediafile.Pictures), not its sound
				raw, err := base64.StdEncoding.DecodeString(r.Blob)
				if err != nil {
					return "", nil, fmt.Errorf("%s: its data is not base64: %v", s.path(r.Uri), err)
				}
				pics, what, err := mediafile.Pictures(ctx, raw, mediafile.DefaultFrames)
				if err != nil {
					return "", nil, fmt.Errorf("%s: %v", s.path(r.Uri), err)
				}
				for _, p := range pics {
					media = append(media, text.Media{Data: p})
				}
				fmt.Fprintf(&sb, "%s (%s)", s.path(r.Uri), what)
				continue
			}
			if !strings.HasPrefix(mime, "image/") && !strings.HasPrefix(mime, "audio/") {
				return "", nil, fmt.Errorf("%s is %s: an embedded file is text, an image, a video or a clip", s.path(r.Uri), cmp.Or(mime, "of no type"))
			}
			sb.WriteString(s.path(r.Uri))
			if err := add(r.Blob, mime, s.path(r.Uri)); err != nil {
				return "", nil, err
			}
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
	return sb.String() + after.String(), media, nil
}

// path is a file:// URI as a path relative to the session's directory (inside it, with / as the
// coding agent's tools take on every system), any other URI as it is.
func (s *session) path(uri string) string {
	u, err := url.Parse(uri)
	if err != nil || u.Scheme != "file" {
		return uri
	}
	p := u.Path
	if runtime.GOOS == "windows" && len(p) > 2 && p[0] == '/' && p[2] == ':' {
		p = p[1:] // file:///C:/x
	}
	r := s.rel(filepath.FromSlash(p))
	if !filepath.IsAbs(r) {
		r = filepath.ToSlash(r)
	}
	return r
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

func (a *Agent) SetSessionConfigOption(ctx context.Context, p sdk.SetSessionConfigOptionRequest) (sdk.SetSessionConfigOptionResponse, error) {
	return sdk.SetSessionConfigOptionResponse{}, sdk.NewMethodNotFound(sdk.AgentMethodSessionSetConfigOption)
}
