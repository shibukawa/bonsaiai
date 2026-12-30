// Package coding is a coding agent of four tools, read, edit, write and bash, on a chat model
// called in this process (ai/text's Chatter): the loop of Pi (pi.dev) without its harness. The
// model gets a system prompt of a few lines and the four declarations, well under 1K tokens,
// calls tools one round at a time, and ends a task by answering without a call. A fifth
// tool, search (Wikipedia, or the web through SearXNG or Brave), makes it an assistant that
// looks facts up instead of recalling them, which a 1.7B model does badly; with SearchFirst
// the search is not left to the model. The
// conversation is kept within the model's context by folding old tool results, not by asking
// the model for a summary; a folded result keeps the lines that share the task's words. With a
// Memory, notes kept by the tools remember and forget reach later conversations: the newest in
// the system prompt, the others found for each task by its words (docs/design/agent-memory.md).
//
// A small model needs guards more than rules: edit and write want the file read first, the
// thinking is closed at a budget, a call made again is not run, and an answer repeated is the
// end of the task. A check (Config.Check, or a command the model registers with the tool
// check) runs after every round that changed a file, its result goes with that round's, an
// answer while it fails is sent back once (after parmanu, github.com/dadwritestech/parmanu),
// and a task that ends while it fails says so (ErrCheck).
package coding

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/shibukawa/bonsaiai/ai/agent/memory"
	"github.com/shibukawa/bonsaiai/ai/codegraph"
	"github.com/shibukawa/bonsaiai/ai/text"
)

// Model answers a conversation: *text.Chatter, or a fake in tests.
type Model interface {
	Reply(ctx context.Context, msgs []text.Message, o text.ChatOptions, fn func(text.Delta) bool) (text.Answer, error)
	Count(ctx context.Context, msgs []text.Message, o text.ChatOptions) (int, error)
	Context() int
}

// Config says how the agent works.
type Config struct {
	// alias is where the model put the working directory (/root/mahjong, its training's project
	// root): learned from a path of a file here under it (foreignRoot), then taken for this
	// directory in new files' paths and in commands
	alias string
	// Dir is the working directory: paths are relative to it, commands run in it, and files
	// outside it are not written. Default: the process's.
	Dir string
	// Tools names the tools to offer, of Names. Default: DefaultTools, the four coding tools.
	Tools []string
	// Search is the search tool's backend: Wikipedia, SearXNG or Brave. Default: Wikipedia.
	Search Searcher
	// SearchFirst makes the first round of each task a search, when search is offered: when
	// the model answers instead (from memory, which a small model does badly) or calls another
	// tool, that round is dropped and a search for the task's words takes its place. The
	// model then answers with the results in front of it every time.
	SearchFirst bool
	// Searches is the most searches of one task: at the next the model is asked to answer
	// from the results it has (a small model searches on, with the answer in front of it).
	// Default 4.
	Searches int
	// Results is the most results a search returns. Default 5.
	Results int
	// FetchChars is the most characters of a page fetch returns. Default 6000 (about 2K
	// tokens of Japanese, 1.5K of English).
	FetchChars int
	// System replaces the opening of the system prompt (DefaultSystem).
	System string
	// Instructions are the project's (AGENTS.md), appended to the system prompt.
	Instructions string
	// Rules are lines added to the rules of the system prompt, after the tools' and the agent's
	// own: a model's (its definition's agent rules), for the ways it fails a task.
	Rules []string
	// Think lets the model think before each answer; KeepThinking keeps the thinking of earlier
	// rounds of a task in the conversation (it costs context).
	Think, KeepThinking bool
	// ThinkBudget is the most tokens of thinking before an answer: past it the thinking is
	// closed (ai/text's ThinkBudget) and the model answers from what it has thought. Default 1024;
	// negative for no limit.
	ThinkBudget int
	Sampling    text.Sampling
	// MaxTokens is the most tokens of one answer (0: until the cache is full).
	MaxTokens int
	// Steps is the most rounds (answers of the model) of one task. Default 30.
	Steps int
	// Reserve is the tokens kept free for the answer when the conversation is folded to fit the
	// context. Default 2048.
	Reserve int
	// ContextLimit is the most tokens the conversation takes, below the model's context: past it
	// old tool results are folded, then the rounds before the latest are compacted into notes
	// the model writes (compact.go). A long context is slow to read and to generate after (AMD's
	// gpt-oss-20b: a decode step 55 ms at 256 tokens, 68 at 32K, 102 at 128K; a prompt 127, 71
	// and 34 tokens/s). Default DefaultContextLimit; below 0 the model's whole context.
	ContextLimit int
	// Keep is how many of the latest tool results are never folded. Default 4.
	Keep int
	// FoldMatches is the most lines of a folded result kept besides its first: those that
	// share the most words with the task (BM25), such as "release code: 3fa2" for "tell me
	// the release code". Default 3; negative for none.
	FoldMatches int
	// ReadLines and ReadBytes limit what read returns; TailLines and TailBytes what bash
	// returns (its last lines). Defaults 200 lines and 8 KB, 100 lines and 8 KB.
	ReadLines, ReadBytes, TailLines, TailBytes int
	// Timeout is the default time a command may take. Default 60 seconds.
	Timeout time.Duration
	// Check is a command that tells whether the work is right, such as go test ./...: it runs
	// after every round of calls that changed a file, and its result goes with theirs. An answer
	// while it fails is sent back once, to fix the code or say why the check is wrong. A task
	// that ends while it fails returns ErrCheck with the answer. The tool check lets the model
	// register its own for a task. Default: none.
	Check string
	// CheckFound says that nobody gave Check: it was found for the directory (DetectCheck).
	// Allow is then asked before its first run, as before a command of bash, and a check that
	// is not allowed, or does not finish in Timeout, is not run again in the session.
	CheckFound bool
	// Allow is asked before a tool that writes or runs anything runs, with the call; nil allows
	// everything. ctx is the task's: it ends when the task is stopped.
	Allow func(ctx context.Context, c Call) bool
	// AllowList are patterns of commands that run without asking Allow, such as "go *" or
	// "ls*" (see Allowed).
	AllowList []string
	// Unconfined lets commands write outside the working directory. By default a command that
	// names a file outside it to delete, move or write (rm /tmp/x, > ~/f) is not run, whatever
	// Allow says, and on Linux with Landlock every command runs confined: it writes beneath the
	// working directory, a TMPDIR of its own, the Go caches and Writable alone (Sandboxed).
	Unconfined bool
	// Writable are more paths confined commands may write beneath (a package manager's cache).
	Writable []string
	// Files reads and writes the files of read, edit and write (nil: the disk).
	Files Files
	// Extra are more tools, offered after those of Tools (an MCP server's): a Writes tool is
	// asked about as the others are (Allow). Their names must not be those of Names.
	Extra []*Tool
	// Memory keeps notes between conversations (nil for none): the tools remember and forget
	// are offered to write it, the newest notes that fit CoreChars are in the system prompt as
	// it was when the conversation began, and the Found best of the others for a task's words
	// go with the task. Session.SetMemory switches it.
	Memory memory.Store
	// CoreChars is the most characters of notes in the system prompt. Default 1200 (about 300
	// tokens of English).
	CoreChars int
	// Found is the most notes found for a task. Default 3; negative for none.
	Found int
	// Dump is a directory where each request is written as JSON ("" for none), made when it
	// is not there.
	Dump string
	// Frames are the pictures of a video read opens that a model that reads images is shown,
	// spread over it (0: internal/mediafile.DefaultFrames).
	Frames int
	// Log receives warnings (nil for none).
	Log io.Writer
	// CodeMap is the most characters of the map of the working directory's code in the system
	// prompt (ai/codegraph: each file with the declarations others use most); 0 for none.
	CodeMap int
	// codeMap is that map, made by New
	codeMap string
	// CodeHints follows commands' output with what the map of the code knows of them: after ls
	// of a directory of code (Go, JavaScript, TypeScript, Python) its files' declarations, after a grep of a name where it is
	// defined and who uses it (explore.go). It brings explore's answers to a model that does
	// not call explore.
	CodeHints bool
}

func (c *Config) defaults() error {
	if c.Dir == "" {
		c.Dir = "."
	}
	dir, err := filepath.Abs(c.Dir)
	if err != nil {
		return err
	}
	c.Dir = dir
	def := func(p *int, v int) {
		if *p <= 0 {
			*p = v
		}
	}
	def(&c.Steps, 30)
	def(&c.Reserve, 2048)
	if c.ContextLimit == 0 {
		c.ContextLimit = DefaultContextLimit
	}
	def(&c.Keep, 4)
	def(&c.ReadLines, 200)
	def(&c.ReadBytes, 8192)
	def(&c.TailLines, 100)
	def(&c.TailBytes, 8192)
	def(&c.Results, 5)
	def(&c.Searches, 4)
	def(&c.FetchChars, 6000)
	def(&c.CoreChars, 1200)
	if c.FoldMatches == 0 {
		c.FoldMatches = 3 // negative: none
	}
	if c.Found == 0 {
		c.Found = 3 // negative: none
	}
	if c.Search == nil {
		c.Search = &Wikipedia{}
	}
	if c.ThinkBudget == 0 {
		c.ThinkBudget = 1024
	}
	if c.Timeout <= 0 {
		c.Timeout = time.Minute
	}
	return nil
}

// Call is a call of a tool as Events and Config.Allow see it.
type Call struct {
	// ID tells the session's calls apart: call_1, call_2, ... (the model's own IDs repeat).
	ID string
	// Name is the tool's, What what the call does in a few words (the command, the path).
	Name, What string
	// Args are the arguments the model wrote.
	Args map[string]any
	// Path is the absolute path of the file the call reads or changes ("" for none).
	Path string
	// Writes says that the tool changes files or runs commands (Tool.Writes).
	Writes bool
}

// Events are called as a task runs (any may be nil).
type Events struct {
	// Delta gets what the answer adds to its reasoning and its content, as it is generated.
	Delta func(reasoning, content string)
	// Call is called before a tool runs (and before Config.Allow is asked).
	Call func(c Call)
	// Result is called after the call, with what it did (Outcome.Text is what the model is
	// told); a call that Config.Allow refused has Failed set.
	Result func(c Call, o Outcome)
	// Done is called after each answer of the model, with its stats.
	Done func(a text.Answer)
	// Note is called when the agent steps in, such as cutting the thinking.
	Note func(text string)
}

var (
	// ErrSteps says that the task used all its rounds.
	ErrSteps = errors.New("coding: the task did not end within the rounds allowed")
	// ErrCut says that the last answer was cut by MaxTokens or the context.
	ErrCut = errors.New("coding: the answer was cut short")
	// ErrLoop says that the model made the same call three times in a row.
	ErrLoop = errors.New("coding: the model repeats the same call")
	// ErrSearches says that the task used all its searches without an answer.
	ErrSearches = errors.New("coding: the model kept searching")
	// ErrCheck says that the task ended while its check failed (Config.Check, or the one the
	// model registered): the answer is returned with it, and is not to be believed where it
	// says that the work is done.
	ErrCheck = errors.New("coding: the check still fails")
)

// maxLost is how many requests of a task are asked again after the model lost its state
// (text.ErrState).
const maxLost = 2

// maxBroken is how many answers of a task with a call that could not be read are sent back.
const maxBroken = 2

// afterBroken sends back an answer whose tool call could not be read.
const afterBroken = "Your last tool call could not be read: its arguments were not a JSON object. Make the call again, with its arguments as JSON."

// maxCuts is how many calls cut at the answer limit in a row (no file written between them) are
// sent back to be written in parts.
const maxCuts = 2

// afterCut asks for the next step when the model answered without a call right after its
// thinking was cut (ThinkBudget).
const afterCut = "Your thinking was cut short. If the task is not done, call a tool now for the next step (put code only in write and edit calls). If it is done, answer with a short summary."

// wellFormed is the calls as the conversation keeps them: a call whose arguments are not a JSON
// object keeps {} (the result of its call says why), since the next prompt renders the calls'
// arguments again and a model's broken JSON (gpt-oss-20b: a newline inside a string) would end
// the task.
// argsWhole says that a call's arguments are a whole JSON object (or none).
func argsWhole(tc text.ToolCall) bool {
	a := strings.TrimSpace(tc.Arguments)
	var args map[string]any
	return a == "" || a == "null" || json.Unmarshal([]byte(a), &args) == nil
}

func wellFormed(tcs []text.ToolCall) []text.ToolCall {
	var out []text.ToolCall
	for i, tc := range tcs {
		var args map[string]any
		if a := strings.TrimSpace(tc.Arguments); a != "" && a != "null" && json.Unmarshal([]byte(a), &args) != nil {
			if out == nil {
				out = slices.Clone(tcs)
			}
			out[i].Arguments = "{}"
		}
	}
	if out == nil {
		return tcs
	}
	return out
}

// nudge is the result of a call the model just made, the second time.
const nudge = "Same call as the one before; the result would be the same. If the task is done, answer without calling a tool."

// closing asks for the answer when the rounds run out or the model repeats itself: a request
// without tools, so that it can only answer.
const closing = "Stop using tools. Answer now with a short summary of what you did and whether it worked."

// closingSearch asks for the answer when the searches of a task are used up.
const closingSearch = "Stop searching. Answer from the results above, in the language of the question, or say that you could not find it."

// searchesUp is the result of a search past Config.Searches.
const searchesUp = "No more searches in this task. Answer from the results above, or say that you could not find it."

// Session is a conversation with the agent: a task and the tasks after it share it until
// Reset.
type Session struct {
	cfg       Config
	m         Model
	tools     []*Tool
	decls     []text.Tool
	msgs      []text.Message
	folded    map[int]bool    // tool messages shortened to fit the context
	core      []memory.Note   // the notes in the system prompt
	task      string          // the task at hand, whose words pick the lines a fold keeps
	seen      map[string]bool // files read (or written) in this conversation, by absolute path
	check     string          // the task's check command ("" for none)
	failed    string          // the check's last result when it failed ("" when it passed or has not run)
	asked     bool            // Allow has been asked for the found check (Config.CheckFound)
	dropped   bool            // the found check does not run in this session any more
	change    bool            // a call of the round changed a file
	start     time.Time
	taskAt    int          // the index of the task's request in msgs (compact moves it)
	taskMsg   string       // the task's request as Run made it, before compact added notes to it
	compacted int          // compactions in this task
	note      func(string) // Events.Note of the task's Run
	// shortcutsAt are the shortcuts the working directory had when the task began (a check that
	// passes with others fails: shortcut.go); nil without a check
	shortcutsAt map[string]bool
	// checkFinished: the check has run to its end in this session (a timeout after it is the
	// change's: a loop that never ends, not a check too slow to run)
	checkFinished bool
	// passedAtStart are the tests the check passed when the task began (regress.go)
	passedAtStart map[string]bool
	n             int // requests, for Dump
	calls         int // tool calls run, for Call.ID
	// graph is the map of the working directory's code, for explore and CodeMap (built when
	// first wanted: explore.go)
	graph *codegraph.Graph
	// grepHints are the hints of explore given after a grep in this task, codeHinted the hints of
	// the code's map after a command (CodeHints) and hinted what they were of (explore.go)
	grepHints, codeHinted int
	hinted                map[string]bool
	// grepped counts the searches of each pattern in this task (explore.go's searchHints)
	grepped map[string]int
}

// New makes a session of the model with the config.
func New(m Model, cfg Config) (*Session, error) {
	if err := cfg.defaults(); err != nil {
		return nil, err
	}
	s := &Session{cfg: cfg, m: m, start: time.Now()}
	tools, err := s.buildTools()
	if err != nil {
		return nil, err
	}
	s.tools = tools
	for _, t := range tools {
		s.decls = append(s.decls, t.Decl)
	}
	if s.cfg.CodeMap > 0 {
		if g := s.codeGraph(); g != nil {
			s.cfg.codeMap = g.Map(s.cfg.CodeMap)
		}
	}
	s.Reset()
	return s, nil
}

// Restore puts back a conversation of this session's kind (Messages of an earlier session,
// with or without its system message) and the count of its calls (Calls), from which Call.ID
// goes on: the system prompt is this config's, and the files read in it are to be read again
// before edit or write change them.
func (s *Session) Restore(msgs []text.Message, calls int) {
	s.Reset()
	if len(msgs) > 0 && msgs[0].Role == "system" {
		msgs = msgs[1:]
	}
	s.msgs = append(s.msgs, msgs...)
	s.calls = max(s.calls, calls)
}

// Calls is the count of the calls run in the session (the last Call.ID's number).
func (s *Session) Calls() int { return s.calls }

// Reset forgets the conversation.
func (s *Session) Reset() {
	system := Prompt(s.cfg, s.tools)
	s.core = nil
	if s.cfg.Memory != nil {
		notes, err := s.cfg.Memory.Notes(context.Background())
		if err != nil {
			s.warn("the notes: %v", err)
		}
		s.core, _ = memory.Core(notes, s.cfg.CoreChars)
		system += memory.Prompt(s.core)
	}
	s.msgs = []text.Message{{Role: "system", Text: system}}
	s.folded = map[int]bool{}
	s.seen = map[string]bool{}
}

// SetMemory switches the notes to another store (a set of /session) and starts a new
// conversation with its notes. The session must have been made with a Memory: the tools
// remember and forget are offered from the start.
func (s *Session) SetMemory(m memory.Store) error {
	if s.cfg.Memory == nil || m == nil {
		return errors.New("coding: the session was made without a memory")
	}
	s.cfg.Memory = m
	s.Reset()
	return nil
}

// Memory is the store of the notes (nil for none).
func (s *Session) Memory() memory.Store { return s.cfg.Memory }

// Core are the notes in the system prompt of this conversation.
func (s *Session) Core() []memory.Note { return slices.Clone(s.core) }

// warn writes a warning to Config.Log.
func (s *Session) warn(format string, args ...any) {
	if s.cfg.Log != nil {
		fmt.Fprintf(s.cfg.Log, "coding: "+format+"\n", args...)
	}
}

// System is the system prompt.
func (s *Session) System() string { return s.msgs[0].Text }

// Messages is the conversation so far.
func (s *Session) Messages() []text.Message { return slices.Clone(s.msgs) }

// Tools are the declarations sent with each request.
func (s *Session) Tools() []text.Tool { return s.decls }

// Count is the tokens the conversation takes.
func (s *Session) Count(ctx context.Context) (int, error) {
	return s.m.Count(ctx, s.msgs, s.options(s.decls))
}

// Run gives the model a task and runs its tool calls until it answers without one, and returns
// that answer. The task and the rounds stay in the conversation, except when the context is
// cancelled: then they are dropped.
//
// A small model does not always stop: it writes its final answer and adds a call anyway, round
// after round, or makes one call again and again. An answer much like the one before it ends
// the task without its calls; a call made a second time is not run but answered with a hint to
// stop, and a third time, like the last round, is followed by one request without tools for the
// answer (ErrLoop or ErrSteps when even that gives none).
func (s *Session) Run(ctx context.Context, task string, ev Events) (string, error) {
	return s.RunMedia(ctx, task, nil, ev)
}

// RunMedia is Run with images and clips sent with the task, before its text (text.Message's
// Media). A model that does not read them answers text.ErrMedia, naming models that do, and the
// task is dropped from the conversation: nothing turns them into text for it.
func (s *Session) RunMedia(ctx context.Context, task string, media []text.Media, ev Events) (string, error) {
	s.taskAt, s.compacted, s.note = len(s.msgs), 0, ev.Note
	s.task, s.grepHints, s.codeHinted, s.hinted, s.grepped = task, 0, 0, map[string]bool{}, map[string]int{}
	s.taskMsg = s.request(ctx, task)
	s.msgs = append(s.msgs, text.Message{Role: "user", Text: s.taskMsg, Media: media})
	var prev, prevCall string                     // the content and the call of the round before
	same := 0                                     // rounds the call has been made in a row
	first := s.cfg.SearchFirst && s.has("search") // the round to come must be a search
	searches := 0                                 // searches run in this task
	s.check, s.failed = s.cfg.Check, ""
	if s.dropped {
		s.check = ""
	}
	s.shortcutsAt, s.passedAtStart = nil, nil
	if s.check != "" {
		s.shortcutsAt = shortcuts(s.cfg.Dir)
		s.passedAtStart = s.baseline(ctx) // the tests that pass before the task's changes (regress.go)
	}
	namedSent := false // an answer while files the task names are missing has been sent back
	sentBack := false  // an answer while the check failed has been sent back
	checked := false   // the check has run in this task
	nudged := false    // an answer right after a cut thinking has been sent back
	announced := false // an answer that says its next step and calls nothing has been sent back
	broken := 0        // answers with a call that could not be read, sent back
	lost := 0          // requests asked again after the model lost its state
	cuts := 0          // calls cut at the answer limit, sent back to be written in parts
	for range s.cfg.Steps {
		if err := s.fit(ctx); err != nil {
			if errors.Is(err, text.ErrMedia) {
				s.msgs = s.msgs[:s.taskAt] // Count reads the media first
			}
			return "", err
		}
		c, err := s.complete(ctx, s.decls, ev)
		if err != nil && errors.Is(err, text.ErrState) && lost < maxLost && ctx.Err() == nil {
			// the model started over (its logits were not numbers): the same request again
			lost++
			if ev.Note != nil {
				ev.Note("the model lost its state; the request is asked again")
			}
			continue
		}
		if err != nil {
			if ctx.Err() != nil || errors.Is(err, text.ErrMedia) {
				s.msgs = s.msgs[:s.taskAt]
			}
			return "", err
		}
		if first {
			first = false
			if !hasCall(c.ToolCalls, "search") {
				// an answer from memory, or another tool: the round is dropped and a search
				// for the task's words takes its place
				if ev.Note != nil {
					ev.Note("the first round was not a search; searching for the task")
				}
				tc := searchCall(firstLine(task))
				out, _ := s.call(ctx, tc, ev) // a search returns no media
				s.msgs = append(s.msgs, text.Message{Role: "assistant", ToolCalls: []text.ToolCall{tc}},
					text.Message{Role: "tool", Name: "search", ToolCallID: tc.ID, Text: out})
				prevCall, searches = signature([]text.ToolCall{tc}), 1
				continue
			}
		}
		if len(c.ToolCalls) == 0 {
			// calls written in the answer's text in another model's format (toolfix.go): run,
			// not taken for the answer that ends the task
			if calls, rest := textCalls(c.Text); len(calls) > 0 {
				for i := range calls {
					calls[i].ID = fmt.Sprintf("text_call_%d_%d", len(s.msgs), i)
				}
				c.ToolCalls, c.Text = calls, rest
				if ev.Note != nil {
					ev.Note(fmt.Sprintf("%d tool calls written as text in the answer; run as calls", len(calls)))
				}
			}
		}
		// an answer with calls is tool_calls though the limit cut it (ai/text/engine): its tokens tell
		limited := c.Finish == "length" || (s.cfg.MaxTokens > 0 && c.Stats.Generated >= s.cfg.MaxTokens)
		if limited && len(c.ToolCalls) > 0 && !argsWhole(c.ToolCalls[len(c.ToolCalls)-1]) {
			// the last call cut at the answer limit, its arguments not whole (gpt-oss-20b writes
			// a file of 300 lines in one write, cut at 2048 tokens: run with {} it was "write
			// with no content", 5 times a task; agentbench's scrum track, 2026-12-26): not run,
			// but sent back to be written in parts, as a call cut before it was parsed
			c.ToolCalls = c.ToolCalls[:len(c.ToolCalls)-1]
			if len(c.ToolCalls) == 0 {
				c.Finish = "length"
				c.Raw += "<tool_call>" // callCut: a call was cut
			}
		}
		msg := text.Message{Role: "assistant", Text: c.Text, ToolCalls: wellFormed(c.ToolCalls)}
		if s.cfg.KeepThinking {
			msg.Reasoning = c.Reasoning
		}
		if len(c.ToolCalls) > 0 && similar(c.Text, prev) {
			msg.ToolCalls = nil // the answer is final; the calls are a habit
			s.msgs = append(s.msgs, msg)
			return s.end(c.Text)
		}
		s.msgs = append(s.msgs, msg)
		if len(c.ToolCalls) == 0 {
			if c.Finish == "length" {
				if callCut(c.Raw) && cuts < maxCuts && s.cfg.MaxTokens > 0 {
					// cut in the middle of a call (a whole file in one write): in parts
					cuts++
					if ev.Note != nil {
						ev.Note("a call cut at the answer limit; asked to write in parts")
					}
					s.msgs = append(s.msgs, text.Message{Role: "user", Text: cutCall(s.cfg.MaxTokens)})
					prev = ""
					continue
				}
				return c.Text, ErrCut
			}
			if c.Stats.ThinkCut && !nudged {
				// its thinking was cut where it meant to call a tool (gpt-oss-20b, Gemma 4
				// E2B): the answer that follows says what it would do, and the task ended there
				nudged = true
				if ev.Note != nil {
					ev.Note("an answer right after the thinking was cut; sent back")
				}
				s.msgs = append(s.msgs, text.Message{Role: "user", Text: afterCut})
				prev = ""
				continue
			}
			if c.Finish != "length" && broken < maxBroken && ctx.Err() == nil && callCut(c.Raw) {
				// a call begun whose arguments could not be read (gpt-oss-20b:
				// "to=functions.explore<|constrain|>??"): the task ended on it in 4 of 66 runs
				// (agentbench's scrum track, 2026-12-30). Sent back to be made again
				broken++
				if ev.Note != nil {
					ev.Note("a tool call that could not be read; sent back")
				}
				s.msgs = append(s.msgs, text.Message{Role: "user", Text: afterBroken})
				prev = ""
				continue
			}
			if !announced && ctx.Err() == nil && announces(c.Text) {
				// the answer says what it does next and calls nothing (gpt-oss-20b: "Open
				// internal/api/items.go." and the task ended in 4 rounds): sent back once
				announced = true
				if ev.Note != nil {
					ev.Note("an answer that says its next step without a call; sent back")
				}
				s.msgs = append(s.msgs, text.Message{Role: "user", Text: afterAnnounce})
				prev = ""
				continue
			}
			if !namedSent && ctx.Err() == nil {
				// the task's files not made (Gemma 4 E2B ended tasks in 3 requests without its
				// test file, which no check misses): sent back once (regress.go)
				if miss := s.namedMissing(s.task); len(miss) > 0 {
					namedSent = true
					if ev.Note != nil {
						ev.Note("files the task names are missing; the answer is sent back")
					}
					s.msgs = append(s.msgs, text.Message{Role: "user", Text: "The task names " + strings.Join(miss, ", ") +
						", which do not exist yet. Make them as the task asks, then check your work."})
					prev = ""
					continue
				}
			}
			if s.check != "" && !checked && s.failed == "" && ctx.Err() == nil {
				// no change ran the check: a task that ends without one (an answer that the
				// work is done, the code not touched) is checked once before it ends
				checked = true
				if out := s.runCheck(ctx, ev); s.failed != "" && !sentBack {
					sentBack = true
					if ev.Note != nil {
						ev.Note("the check fails at the end of the task; the answer is sent back")
					}
					s.msgs = append(s.msgs, text.Message{Role: "user", Text: out + "\n\n" + fmt.Sprintf(stillFails, s.check)})
					prev = ""
					continue
				}
			}
			if s.failed != "" && !sentBack {
				// a small model says that its change works without reading the check's result.
				// Sent back once: allowed again after each change (3 times at most), Gemma 4
				// E2B was sent back a second time in 1 of 13 tasks and came to a passing check
				// in 1 of them, no more than with one (2 of 9).
				sentBack = true
				if ev.Note != nil {
					ev.Note("the check still fails; the answer is sent back")
				}
				s.msgs = append(s.msgs, text.Message{Role: "user", Text: fmt.Sprintf(stillFails, s.check)})
				prev = ""
				continue
			}
			return s.end(c.Text)
		}
		prev = c.Text
		if sig := signature(c.ToolCalls); sig == prevCall {
			same++
		} else {
			prevCall, same = sig, 0
		}
		refused := false // a search past the limit
		s.change = false
		var shown []shownMedia // the media the round's calls returned
		for _, tc := range c.ToolCalls {
			if ctx.Err() != nil {
				s.msgs = s.msgs[:s.taskAt]
				return "", ctx.Err()
			}
			out := nudge
			search := tc.Name == "search"
			switch {
			case search && searches >= s.cfg.Searches:
				out, refused = searchesUp, true
			case same == 0:
				var media []text.Media
				out, media = s.call(ctx, tc, ev)
				if search {
					searches++
				}
				if len(media) > 0 {
					shown = append(shown, shownMedia{at: len(s.msgs), tool: tc.Name, file: pathArg(tc.Arguments), media: media})
				}
			}
			s.msgs = append(s.msgs, text.Message{Role: "tool", Name: tc.Name, ToolCallID: tc.ID, Text: out})
		}
		if s.change {
			// a file written: the parts come; the cuts counted are those in a row
			// (gpt-oss-20b, sent back twice, wrote its first part, then was cut a third
			// time and the task ended: agentbench's scrum track, 2026-12-27)
			cuts = 0
		}
		if s.change && s.check != "" && ctx.Err() == nil {
			s.msgs[len(s.msgs)-1].Text += "\n\n" + s.runCheck(ctx, ev)
			checked = true
		}
		if len(shown) > 0 {
			s.show(ctx, shown, ev)
		}
		if same >= 2 {
			return s.close(ctx, ev, closing, ErrLoop)
		}
		if refused {
			return s.close(ctx, ev, closingSearch, ErrSearches)
		}
	}
	return s.close(ctx, ev, closing, ErrSteps)
}

// complete asks the model for the next answer, with its thinking bounded by ThinkBudget.
func (s *Session) complete(ctx context.Context, tools []text.Tool, ev Events) (text.Answer, error) {
	var fn func(text.Delta) bool
	if ev.Delta != nil {
		fn = func(d text.Delta) bool {
			ev.Delta(d.Reasoning, d.Text)
			return true
		}
	}
	c, err := s.m.Reply(ctx, s.msgs, s.options(tools), fn)
	if err != nil {
		return c, err
	}
	s.dump(c)
	if ev.Done != nil {
		ev.Done(c)
	}
	if c.Stats.ThinkCut && ev.Note != nil {
		ev.Note(fmt.Sprintf("thinking cut at %d tokens", s.cfg.ThinkBudget))
	}
	if c.Stats.ThinkLooped && ev.Note != nil {
		ev.Note("thinking cut going round in circles")
	}
	return c, nil
}

// close asks for the answer without tools, with text; cause is the error when there is none.
func (s *Session) close(ctx context.Context, ev Events, ask string, cause error) (string, error) {
	s.msgs = append(s.msgs, text.Message{Role: "user", Text: ask})
	c, err := s.complete(ctx, nil, ev)
	if err != nil {
		return "", err
	}
	s.msgs = append(s.msgs, text.Message{Role: "assistant", Text: c.Text})
	if strings.TrimSpace(c.Text) == "" {
		return "", cause
	}
	return s.end(c.Text)
}

// end is what Run returns with the task's answer: ErrCheck while the check fails.
func (s *Session) end(answer string) (string, error) {
	if s.failed != "" {
		return answer, fmt.Errorf("%w (%s)", ErrCheck, s.check)
	}
	return answer, nil
}

// options are the request's: the tools, the thinking and its budget, the sampling and the
// length of the answer.
func (s *Session) options(tools []text.Tool) text.ChatOptions {
	think := s.cfg.Think
	o := text.ChatOptions{Tools: tools, Think: &think, KeepThinking: s.cfg.KeepThinking, ThinkBudget: s.cfg.ThinkBudget,
		MaxTokens: s.cfg.MaxTokens, Sampling: &s.cfg.Sampling}
	if o.MaxTokens <= 0 {
		o.MaxTokens = text.Unlimited // until the cache is full
	}
	return o
}

// signature tells the calls of a round apart.
func signature(calls []text.ToolCall) string {
	var sb strings.Builder
	for _, tc := range calls {
		sb.WriteString(tc.Name + "(" + tc.Arguments + ")\n")
	}
	return sb.String()
}

// similar reports whether two answers say the same: both are at least 20 words long and share
// at least 70% of their words (the model rewords its final answer a little each round).
func similar(a, b string) bool {
	wa, wb := strings.Fields(a), strings.Fields(b)
	if len(wa) < 20 || len(wb) < 20 {
		return false
	}
	set := map[string]bool{}
	for _, w := range wa {
		set[w] = true
	}
	both := map[string]bool{}
	for _, w := range wb {
		if set[w] {
			both[w] = true
		}
	}
	all := len(set)
	for _, w := range wb {
		if !set[w] {
			set[w] = true
			all++
		}
	}
	return len(both)*10 >= all*7
}

// call runs one tool call and returns what the model is told, and the images and clips the
// call returned.
func (s *Session) call(ctx context.Context, tc text.ToolCall, ev Events) (string, []text.Media) {
	args := map[string]any{}
	var argsErr error
	a := strings.TrimSpace(tc.Arguments)
	if a != "" && a != "null" {
		argsErr = json.Unmarshal([]byte(a), &args)
	}
	var t *Tool
	for _, u := range s.tools {
		if u.Name == tc.Name {
			t = u
		}
	}
	if argsErr != nil {
		// a quote or bracket out of place in a long string: read by the tool's parameter
		// names (regress.go), else said
		la, ok := map[string]any(nil), false
		if t != nil {
			la, ok = lenientArgs(t, a)
		}
		if !ok {
			return "The arguments are not a JSON object: " + argsErr.Error(), nil
		}
		args = la
	}
	if t == nil {
		var names []string
		for _, u := range s.tools {
			names = append(names, u.Name)
		}
		return fmt.Sprintf("There is no tool %q. The tools are %s.", tc.Name, strings.Join(names, ", ")), nil
	}
	normalizeArgs(t.Name, args)
	if msg := missingArgs(t, args); msg != "" { // how to call it again, not "command is required."
		return msg, nil
	}
	s.calls++
	c := Call{ID: fmt.Sprintf("call_%d", s.calls), Name: t.Name, What: t.Describe(args), Args: args, Writes: t.Writes}
	if p := str(args, "path"); p != "" {
		c.Path = s.cfg.resolve(p, t.Name == "write")
	}
	if ev.Call != nil {
		ev.Call(c)
	}
	ask := t.Writes && s.cfg.Allow != nil
	if (t.Name == "bash" || t.Name == "check") && Allowed(c.What, s.cfg.AllowList) {
		ask = false
	}
	var out Outcome
	if ask && !s.cfg.Allow(ctx, c) {
		out = failed("Not allowed by the user.")
	} else {
		out = t.Run(ctx, args)
		if t.Name == "bash" {
			out.Text += s.codeHints(str(args, "command"), out.Text) // explore.go
		}
		if t.Name == "bash" && !out.Failed {
			// files printed with cat, head, sed -n...: read, as with read (smallfix.go)
			for _, f := range s.cfg.shownFiles(str(args, "command")) {
				s.seen[f] = true
			}
		}
	}
	if ev.Result != nil {
		ev.Result(c, out)
	}
	s.change = s.change || out.Change != nil
	return out.Text, out.Media
}

// fit folds old tool results until the conversation leaves Reserve tokens of the context for
// the answer: each becomes its first line and a count of the rest, the oldest first, the
// latest Keep untouched. A conversation that does not fit even so is an error (text.ErrContext).
func (s *Session) fit(ctx context.Context) error {
	s.keepMedia()
	// the answer's room is at most half the context: a long answer limit (a model's agent
	// max_tokens) must not leave a small context's conversation no room (gpt-oss-20b: 6144 of
	// 8192 left 2048)
	w := s.window()
	limit := w - min(s.cfg.Reserve, w/2)
	n, err := s.Count(ctx)
	if err != nil || n <= limit {
		return err
	}
	var idx []int
	for i, m := range s.msgs {
		if m.Role == "tool" && !s.folded[i] {
			idx = append(idx, i)
		}
	}
	if len(idx) <= s.cfg.Keep {
		idx = nil
	} else {
		idx = idx[:len(idx)-s.cfg.Keep]
	}
	for _, i := range idx {
		s.msgs[i].Text = s.fold(s.msgs[i].Text)
		s.folded[i] = true
		if n, err = s.Count(ctx); err != nil || n <= limit {
			return err
		}
	}
	// the rounds before the latest into notes (compact.go)
	if ok, err := s.compact(ctx, n); err != nil {
		return err
	} else if ok {
		if n, err = s.Count(ctx); err != nil || n <= limit {
			return err
		}
	}
	return fmt.Errorf("%w: the conversation takes %d tokens, %d are allowed (/reset starts over)", text.ErrContext, n, limit)
}

// fold keeps the first line of a tool result, counts the rest, and keeps the lines of the rest
// that share the most words with the task (FoldMatches): a small model asked about an old
// result answers from what is left of it, and does not call a tool to see it again.
func (s *Session) fold(text string) string {
	first, rest, ok := strings.Cut(text, "\n")
	if !ok {
		return text
	}
	n := strings.Count(rest, "\n") + 1
	out := fmt.Sprintf("%s\n[... %d more lines omitted]", first, n)
	if s.cfg.FoldMatches > 0 && s.task != "" {
		lines := strings.Split(strings.TrimRight(rest, "\n"), "\n")
		docs := make([]memory.Note, len(lines))
		for i, l := range lines {
			docs[i] = memory.Note{ID: i + 2, Text: l}
		}
		hits := memory.Search(docs, s.task, s.cfg.FoldMatches)
		slices.SortFunc(hits, func(a, b memory.Note) int { return a.ID - b.ID })
		for _, h := range hits {
			r := []rune(h.Text)
			if len(r) > 200 {
				r = append(r[:200], '…')
			}
			out += fmt.Sprintf("\nline %d: %s", h.ID, string(r))
		}
	}
	return out
}

// request is the user message of a task: with a hint to call remember when it asks for that,
// and the notes found for it besides those of the system prompt.
func (s *Session) request(ctx context.Context, task string) string {
	if s.cfg.Memory == nil {
		return task
	}
	out := task
	if memory.AsksToRemember(task) {
		out += "\n\n" + memory.Hint
	}
	if s.cfg.Found < 0 {
		return out
	}
	notes, err := s.cfg.Memory.Notes(ctx)
	if err != nil {
		s.warn("the notes: %v", err)
	}
	notes = slices.DeleteFunc(notes, func(n memory.Note) bool {
		return slices.ContainsFunc(s.core, func(c memory.Note) bool { return c.ID == n.ID })
	})
	return memory.Attach(out, memory.Search(notes, task, s.cfg.Found)) // the task's words, not the hint's
}

// dump writes the request and the answer to Config.Dump.
func (s *Session) dump(c text.Answer) {
	if s.cfg.Dump == "" {
		return
	}
	s.n++
	b, _ := json.MarshalIndent(map[string]any{"messages": s.msgs, "prompt": c.Prompt, "generated": c.Raw, "stats": c.Stats}, "", " ")
	name := filepath.Join(s.cfg.Dump, fmt.Sprintf("agent-%d-%03d.json", s.start.Unix(), s.n))
	err := os.MkdirAll(s.cfg.Dump, 0o755)
	if err == nil {
		err = os.WriteFile(name, b, 0o644)
	}
	if err != nil && s.cfg.Log != nil {
		fmt.Fprintln(s.cfg.Log, "coding:", err)
	}
}

// has reports whether a tool is offered.
func (s *Session) has(name string) bool {
	for _, t := range s.tools {
		if t.Name == name {
			return true
		}
	}
	return false
}

// hasCall reports whether a tool is among the calls.
func hasCall(tcs []text.ToolCall, name string) bool {
	for _, tc := range tcs {
		if tc.Name == name {
			return true
		}
	}
	return false
}

// searchCall is a call of search with the query, as the model would make it.
func searchCall(query string) text.ToolCall {
	args, _ := json.Marshal(map[string]string{"query": query})
	return text.ToolCall{ID: "call_search", Name: "search", Arguments: string(args)}
}

// firstLine is the first line of a task, cut to 100 characters: the query of the search made
// for it.
func firstLine(task string) string {
	line, _, _ := strings.Cut(strings.TrimSpace(task), "\n")
	if r := []rune(line); len(r) > 100 {
		line = string(r[:100])
	}
	return line
}
