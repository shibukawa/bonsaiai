// Package memory is the notes an agent keeps between conversations: what the user asked it to
// remember (a preference, a command of the project, a fact). Where they are kept is a Store,
// an interface an app implements for its own place (a file, a database, a server); File is a
// file of JSON lines and Dir a directory of named sets of them, which bonsaiai-chat agent keeps
// in the user's settings (DefaultDir), out of the cache.
//
// The notes reach a model in two ways, both without asking it anything (docs/design/agent-memory.md).
// The newest that fit a budget are in the system prompt, as they were when the conversation
// began (Core, Prompt): a note added later waits for the next conversation, so that the
// beginning of the prompt the engine reuses between requests stays the same. The others are
// found for each request by its words (Search, BM25 over words and pairs of Japanese
// characters) and the best few go with the request (Attach). A small model does not decide
// well when to search its memory, and a tool for it would cost a declaration in every request.
package memory

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"time"
)

// Note is one note.
type Note struct {
	ID   int       `json:"id"`
	Text string    `json:"text,omitempty"`
	Time time.Time `json:"time,omitzero"`
}

// Store keeps notes. Its methods may be called from several goroutines.
type Store interface {
	// Notes are the notes kept, the oldest first.
	Notes(ctx context.Context) ([]Note, error)
	// Add keeps a note (Clean has made it one line of at most MaxNote characters) and
	// returns it with its ID. A note that says what a kept one says may return that one.
	Add(ctx context.Context, text string) (Note, error)
	// Forget drops the note id; ErrNoNote when there is none.
	Forget(ctx context.Context, id int) error
}

// Sets are named sets of notes, such as one for each project: bonsaiai-chat agent's /session.
type Sets interface {
	// Names are the sets there are, in order.
	Names(ctx context.Context) ([]string, error)
	// Open is the set name, made when it is first added to.
	Open(ctx context.Context, name string) (Store, error)
}

// MaxNote is the most characters of one note.
const MaxNote = 300

// ErrNoNote says that there is no note of an ID.
var ErrNoNote = errors.New("memory: no such note")

// Clean makes a text a note: one line, its spaces single, at most MaxNote characters.
func Clean(text string) (string, error) {
	text = strings.Join(strings.Fields(text), " ")
	if text == "" {
		return "", errors.New("the note is empty")
	}
	if r := []rune(text); len(r) > MaxNote {
		return "", fmt.Errorf("the note has %d characters; keep it under %d", len(r), MaxNote)
	}
	return text, nil
}

// Core splits notes into those of the system prompt, the newest that fit in chars characters
// (in the order they were added), and the rest.
func Core(notes []Note, chars int) (core, rest []Note) {
	used, cut := 0, len(notes)
	for i := len(notes) - 1; i >= 0; i-- {
		n := len([]rune(notes[i].Text)) + 8
		if used+n > chars {
			break
		}
		used += n
		cut = i
	}
	return notes[cut:], notes[:cut]
}

// Prompt is the part of a system prompt with the core notes ("" for none), to append to it.
func Prompt(core []Note) string {
	if len(core) == 0 {
		return ""
	}
	var sb strings.Builder
	sb.WriteString("\n\nNotes kept from earlier conversations (follow them):")
	for _, n := range core {
		fmt.Fprintf(&sb, "\n- [%d] %s", n.ID, n.Text)
	}
	return sb.String()
}

// Attach adds the notes found for a request to it.
func Attach(request string, found []Note) string {
	if len(found) == 0 {
		return request
	}
	var sb strings.Builder
	sb.WriteString(request)
	sb.WriteString("\n\n(Notes from memory that may help:")
	for _, n := range found {
		fmt.Fprintf(&sb, "\n- [%d] %s", n.ID, n.Text)
	}
	sb.WriteString(")")
	return sb.String()
}

// AsksToRemember reports whether a request asks to keep something: a small model takes
// "remember that the tests run with make check" for a task about the tests half the time, and
// a line of Hint after it makes it call remember every time (measured with LFM3-1.7B).
func AsksToRemember(request string) bool {
	t := strings.ToLower(request)
	for _, w := range rememberWords {
		if strings.Contains(t, w) {
			return true
		}
	}
	return false
}

// rememberWords are the words of a request to keep a note, in English and Japanese.
var rememberWords = []string{"remember", "keep in mind", "don't forget", "do not forget", "make a note", "note for",
	"覚えて", "記憶して", "忘れないで", "メモして", "メモしておいて", "覚えといて"}

// Hint goes after a request that asks to keep something.
const Hint = "(The user asks you to keep a note: call remember with it first.)"

// The declarations of the tools remember and forget, and the rules they add to a system prompt.
const (
	RememberDescription = "Keep a note for later conversations."
	RememberParameters  = `{"type": "object", "properties": {
  "note": {"type": "string", "description": "The note: one short sentence that makes sense on its own"}},
  "required": ["note"]}`
	RememberRule      = "When the user asks you to remember something (a preference, a command or a fact), call remember with it in one short sentence."
	ForgetDescription = "Drop a note kept earlier."
	ForgetParameters  = `{"type": "object", "properties": {
  "id": {"type": "integer", "description": "The number of the note, as in [3]"}},
  "required": ["id"]}`
	ForgetRule = "When the user says a note is wrong or asks you to forget it, call forget with its number."
)

// Remember runs the tool remember: what the model is told.
func Remember(ctx context.Context, s Store, note string) string {
	text, err := Clean(note)
	if err == nil {
		var n Note
		if n, err = s.Add(ctx, text); err == nil {
			return fmt.Sprintf("Kept as note [%d].", n.ID)
		}
	}
	return "Not kept: " + err.Error()
}

// Forget runs the tool forget: what the model is told.
func Forget(ctx context.Context, s Store, id int) string {
	if err := s.Forget(ctx, id); err != nil {
		if errors.Is(err, ErrNoNote) {
			return fmt.Sprintf("There is no note [%d].", id)
		}
		return "Not dropped: " + err.Error()
	}
	return fmt.Sprintf("Note [%d] dropped.", id)
}
