package acp

// The sessions kept in Agent.Store: a file NAME.json for each, written after each prompt and
// each change of mode, with the conversation as the model has it (coding.Session.Messages, its
// count of calls), the mode, and every update the client was shown, which session/load replays.

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"time"

	sdk "github.com/coder/acp-go-sdk"
	"github.com/shibukawa/bonsaiai/ai/text"
)

// stored is a session as Agent.Store keeps it.
type stored struct {
	ID       string            `json:"id"`
	Cwd      string            `json:"cwd"`
	Title    string            `json:"title"`
	Mode     string            `json:"mode"`
	Updated  time.Time         `json:"updated"`
	Calls    int               `json:"calls"`
	Messages []text.Message    `json:"messages"`
	Updates  []json.RawMessage `json:"updates"`
}

// newID is a session's ID: random, so that a session of an earlier run keeps its own.
func newID() string {
	b := make([]byte, 12)
	rand.Read(b)
	return "hw-" + hex.EncodeToString(b)
}

// file is the session's file in the store ("" for an ID that names none: an ID is the agent's
// own letters, never a path).
func (a *Agent) file(id string) string {
	if a.Store == "" || id == "" || strings.ContainsAny(id, `/\.`) {
		return ""
	}
	return filepath.Join(a.Store, id+".json")
}

// save writes the session to the store (with none, nothing), the conversation of its last prompt
// included; an error is logged.
func (a *Agent) save(s *session) {
	path := a.file(s.id)
	if path == "" {
		return
	}
	s.mu.Lock()
	st := stored{ID: s.id, Cwd: s.cwd, Title: s.name, Mode: s.mode, Updated: s.updated, Updates: slices.Clone(s.history)}
	s.mu.Unlock()
	if st.Title == "" { // no prompt yet: nothing to keep
		return
	}
	st.Messages, st.Calls = s.s.Messages(), s.s.Calls()
	b, err := json.Marshal(st)
	if err == nil {
		err = os.MkdirAll(a.Store, 0o700)
	}
	if err == nil {
		tmp := path + ".tmp"
		if err = os.WriteFile(tmp, b, 0o600); err == nil {
			err = os.Rename(tmp, path)
		}
	}
	if err != nil {
		a.logf("acp: %s: keeping the session: %v", s.id, err)
	}
}

// read is the session id of the store.
func (a *Agent) read(id string) (stored, error) {
	path := a.file(id)
	if path == "" {
		return stored{}, notFound(id)
	}
	b, err := os.ReadFile(path)
	if errors.Is(err, fs.ErrNotExist) {
		return stored{}, notFound(id)
	} else if err != nil {
		return stored{}, err
	}
	var st stored
	if err := json.Unmarshal(b, &st); err != nil {
		return stored{}, err
	}
	return st, nil
}

func notFound(id string) error {
	return sdk.NewRequestError(-32002, "Resource not found", map[string]any{"sessionId": id})
}

// reopen is the session id: the one open, else the store's put back in cwd (its conversation,
// its mode, its updates). replay says whether the client is shown its updates again.
func (a *Agent) reopen(ctx context.Context, id, cwd string, servers []sdk.McpServer, replay bool) (*session, error) {
	a.mu.Lock()
	s := a.sessions[id]
	a.mu.Unlock()
	if s == nil {
		st, err := a.read(id)
		if err != nil {
			return nil, err
		}
		mode := st.Mode
		if mode == "" {
			mode = modeAsk
		}
		if s, err = a.open(ctx, id, cwd, servers, mode); err != nil {
			return nil, err
		}
		s.s.Restore(st.Messages, st.Calls)
		s.mu.Lock()
		s.name, s.updated, s.history = st.Title, st.Updated, st.Updates
		s.mu.Unlock()
	}
	if replay {
		s.mu.Lock()
		history := slices.Clone(s.history)
		s.mu.Unlock()
		for _, raw := range history {
			var u sdk.SessionUpdate
			if err := json.Unmarshal(raw, &u); err == nil {
				a.replay(ctx, s, u)
			}
		}
	}
	return s, nil
}

// LoadSession puts a session back and shows the client what it was shown.
func (a *Agent) LoadSession(ctx context.Context, p sdk.LoadSessionRequest) (sdk.LoadSessionResponse, error) {
	s, err := a.reopen(ctx, string(p.SessionId), p.Cwd, p.McpServers, true)
	if err != nil {
		return sdk.LoadSessionResponse{}, err
	}
	a.logf("acp: %s loaded", s.id)
	return sdk.LoadSessionResponse{Modes: s.modes()}, nil
}

// ResumeSession puts a session back, without showing what it was shown.
func (a *Agent) ResumeSession(ctx context.Context, p sdk.ResumeSessionRequest) (sdk.ResumeSessionResponse, error) {
	s, err := a.reopen(ctx, string(p.SessionId), p.Cwd, p.McpServers, false)
	if err != nil {
		return sdk.ResumeSessionResponse{}, err
	}
	a.logf("acp: %s resumed", s.id)
	return sdk.ResumeSessionResponse{Modes: s.modes()}, nil
}

// sessionsPage is how many sessions a page of session/list has.
const sessionsPage = 50

// ListSessions lists the sessions of the store (of a cwd when the request names one), the
// latest first, a page at a time.
func (a *Agent) ListSessions(ctx context.Context, p sdk.ListSessionsRequest) (sdk.ListSessionsResponse, error) {
	out := sdk.ListSessionsResponse{Sessions: []sdk.SessionInfo{}}
	if a.Store == "" {
		return out, nil
	}
	files, err := filepath.Glob(filepath.Join(a.Store, "*.json"))
	if err != nil {
		return out, err
	}
	var all []stored
	for _, f := range files {
		b, err := os.ReadFile(f)
		if err != nil {
			continue
		}
		var st struct {
			ID, Cwd, Title string
			Updated        time.Time
		}
		if json.Unmarshal(b, &st) != nil || (p.Cwd != nil && *p.Cwd != st.Cwd) {
			continue
		}
		all = append(all, stored{ID: st.ID, Cwd: st.Cwd, Title: st.Title, Updated: st.Updated})
	}
	slices.SortFunc(all, func(x, y stored) int { return y.Updated.Compare(x.Updated) })
	from := 0
	if p.Cursor != nil {
		from, _ = strconv.Atoi(*p.Cursor)
		from = max(0, min(from, len(all)))
	}
	to := min(from+sessionsPage, len(all))
	for _, st := range all[from:to] {
		title, at := st.Title, st.Updated.UTC().Format(time.RFC3339)
		out.Sessions = append(out.Sessions, sdk.SessionInfo{SessionId: sdk.SessionId(st.ID), Cwd: st.Cwd, Title: &title, UpdatedAt: &at})
	}
	if to < len(all) {
		next := strconv.Itoa(to)
		out.NextCursor = &next
	}
	return out, nil
}

// CloseSession lets a session go: its prompt stops, its MCP servers stop; the store keeps it.
func (a *Agent) CloseSession(ctx context.Context, p sdk.CloseSessionRequest) (sdk.CloseSessionResponse, error) {
	a.mu.Lock()
	s := a.sessions[string(p.SessionId)]
	delete(a.sessions, string(p.SessionId))
	a.mu.Unlock()
	if s != nil {
		s.close()
		a.logf("acp: %s closed", s.id)
	}
	return sdk.CloseSessionResponse{}, nil
}

// DeleteSession closes a session and removes it from the store (an unknown one too, as the
// protocol asks).
func (a *Agent) DeleteSession(ctx context.Context, p sdk.DeleteSessionRequest) (sdk.DeleteSessionResponse, error) {
	a.CloseSession(ctx, sdk.CloseSessionRequest{SessionId: p.SessionId})
	if path := a.file(string(p.SessionId)); path != "" {
		if err := os.Remove(path); err != nil && !errors.Is(err, fs.ErrNotExist) {
			return sdk.DeleteSessionResponse{}, err
		}
	}
	return sdk.DeleteSessionResponse{}, nil
}
