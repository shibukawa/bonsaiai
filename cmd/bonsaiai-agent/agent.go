package main

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"github.com/alecthomas/kong"
	"os"
	"os/signal"
	"path/filepath"
	"slices"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/chatcli"

	"github.com/shibukawa/bonsaiai/ai"
	"github.com/shibukawa/bonsaiai/ai/agent/coding"
	"github.com/shibukawa/bonsaiai/ai/agent/memory"
	"github.com/shibukawa/bonsaiai/ai/text"
	"github.com/shibukawa/bonsaiai/internal/console"
)

// AgentCmd is "bonsaiai-agent [run]": a coding agent, a chat model with four tools, read, edit, write
// and bash, in the loop of Pi (pi.dev) written in Go on the chat engine. Its system prompt and
// tool declarations take well under 1K tokens (OpenCode's take 7.4K), and it makes no side
// requests, so a task starts at once.
//
// With a task on the command line it runs that task and exits (0 when the model answered, 1
// otherwise); without one it takes tasks in the terminal, one conversation (/reset starts over,
// /exit quits, Ctrl-C stops the task at hand). The agent works in -C (the current directory):
// paths are relative to it, commands run in it, and it writes no file outside it. AGENTS.md
// there, if any, goes into the system prompt. Before a command or a change to a file it asks on
// the terminal, unless --yes or the command matches --allow (e.g. --allow "go *,ls*"); without a
// terminal and without --yes it runs nothing else.
//
// After every round that changes a file a check runs, and the model sees its result: --check's
// command, else the one found for the directory (go test ./... for a go.mod, ...; asked for
// before its first run), unless --no-check. A task that ends while it fails exits with 1.
//
// The model must read a file before edit or write changes it, its thinking is closed at
// --think-budget tokens so that it answers, a call it makes twice is not run again, and an answer
// it repeats ends the task.
//
// A fifth tool, search, looks facts up, which a 1.7B model recalls badly: --tools search alone
// makes an assistant that answers from what it finds, and --search-first searches before the
// model answers each task, with a query it writes for the task, so that the search is not left
// to its judgment. --search picks Wikipedia (no key), the Brave Search API (BRAVE_API_KEY) or a
// SearXNG instance for the web, and fetch reads a page of the results as text.
//
//	bonsaiai-agent --tools search,fetch --search-first --no-think
type AgentCmd struct {
	Task    []string `arg:"" optional:"" help:"The task; without it, tasks are taken in the terminal."`
	WorkDir string   `short:"C" name:"C" default:"." type:"existingdir" placeholder:"DIR" help:"The working directory of the agent."`
	Session string   `placeholder:"NAME" help:"The set of notes (default: the one /session chose for the working directory, else the directory's name)."`
	Image   []string `type:"existingfile" placeholder:"FILE" help:"An image to send with the task: PNG, JPEG, GIF, or HEIC and AVIF with a hardware decoder (a model that reads images: LFM3-VL-2B, LFM3-Omni-2B)."`
	Video   []string `type:"existingfile" placeholder:"FILE" help:"A video to send with the task as --frames pictures spread over it: MP4 or MOV of H.264, HEVC or AV1, or WebM of AV1, with a hardware decoder (a model that reads images). Its sound is not sent: --audio FILE sends it."`
	Audio   []string `type:"existingfile" placeholder:"FILE" help:"A clip to send with the task: WAV, MP3, FLAC or Ogg Vorbis; Ogg Opus, WebM, M4A or AAC with the system's codecs (a model that reads audio: LFM3-Audio-2B, LFM3-Omni-2B)."`
	agentFlags
	// the tasks' last answers said (--speak, --speak-out)
	chatcli.SpeakFlags
}

// agentFlags are the coding agent's model and how it works (agent, acp).
type agentFlags struct {
	Model       string `short:"m" default:"agent" placeholder:"NAME|EXPORT" help:"The chat model, one with tool calls: a name of bonsaiai-agent models, agent (the default) for the one models.yaml recommends for coding on the machine's memory and NPU, chat for the chat one, a family with or without a tag (gemma4, gemma4:e4b), a Hugging Face repository OWNER/NAME, or an export's directory (AMD)."`
	Tools       string `default:"read,edit,write,bash" help:"The tools to offer, comma separated: read, edit, write, bash, search, fetch, check, explore (search alone makes an assistant that looks facts up; check lets the model register a command that runs after every change; explore shows a function's or type's source with what uses it, what it uses and its tests, from a map of the code: Go); remember and forget follow them unless --no-notes."`
	Check       string `placeholder:"COMMAND" xor:"check" help:"The command that checks the work, such as \"go test ./...\": it runs after every round that changes a file and the model sees its result; an answer while it fails is sent back once, and a task that ends while it fails is an error. Without it, the command is found for the working directory: go test ./... (go.mod), cargo test (Cargo.toml), npm test (a test script in package.json), Python's unittest or pytest (test_*.py, *_test.py), make test (a Makefile's test); that one is asked for before its first run (not with --yes or --allow) and dropped when it does not finish in time."`
	NoCheck     bool   `name:"no-check" xor:"check" help:"Run no check found for the working directory."`
	Frames      int    `default:"4" placeholder:"N" help:"The pictures of a video sent (--video, /video) and shown when read opens one, for a model that reads images (an editor's embedded video under acp: 4)."`
	Search      string `default:"wikipedia" help:"What the search tool searches: wikipedia, brave (the key in BRAVE_API_KEY), or the URL of a SearXNG instance such as http://localhost:8888."`
	SearchFirst bool   `help:"Search before the model answers each task, with a query it writes for the task, so that the facts are in front of it (search must be among --tools)."`
	System      string `type:"existingfile" placeholder:"FILE" help:"A file whose text replaces the opening of the system prompt."`
	Yes         bool   `short:"y" help:"Run commands and change files without asking."`
	Unconfined  bool   `help:"Let commands write outside the working directory. Without it a command that deletes, moves or writes a file outside it (rm -rf /tmp, > ~/f) is not run, even with --yes, and on Linux every command runs confined to the directory, a TMPDIR of its own and the Go caches (Landlock)."`
	Writable    string `placeholder:"PATHS" help:"More paths confined commands may write beneath, comma separated (a package manager's cache)."`
	Allow       string `placeholder:"PATTERNS" help:"Commands that run without asking, comma separated, with * for any text, e.g. \"go *,ls*,cat *\" (each part of a command joined with && or ; must match)."`
	Keep        bool   `name:"keep-thinking" help:"Keep the thinking of earlier rounds of a task in the conversation (costs context)."`
	Steps       int    `default:"30" help:"Most rounds of one task."`
	CompactAt   int    `default:"32768" placeholder:"TOKENS" help:"Tokens the conversation may take, below the model's context: past them old tool results are folded, then the earlier rounds are replaced by notes the model writes (a long context is slow to read and to answer after); 0 for the model's whole context."`
	N           int    `short:"n" default:"2048" placeholder:"TOKENS" help:"Most tokens of one answer; also the tokens kept free when old tool results are folded to fit the context."`
	Dump        string `type:"path" placeholder:"DIR" help:"Write each request, its prompt and the generated text to this directory."`
	Notes       bool   `default:"true" negatable:"" help:"Keep notes between conversations: the tools remember and forget are offered, the newest notes are in the system prompt and the others are found for each task by its words. They are kept in the user's settings (~/.config/bonsaiai/memory), a set for each working directory (/session switches)."`
	CoreChars   int    `default:"1200" placeholder:"CHARS" help:"Most characters of notes in the system prompt."`
	Found       int    `default:"3" placeholder:"N" help:"Most notes found for each task besides those of the system prompt (-1 for none)."`
	CodeSearch  string `name:"code-search" enum:",explore,hints,grep" default:"" placeholder:"HOW" help:"How the model finds code: explore (the tool explore, a name's source, uses and tests from a map of the code, and that map's hints after ls and grep), hints (the hints alone: ls of a directory of code (Go, JavaScript, TypeScript, Python) followed by its files' declarations, a grep of a name by where it is defined; no new tool), grep (neither). Default: the model's agent settings (models.yaml's code_search), else grep."`
	CodeMap     int    `name:"code-map" default:"0" placeholder:"CHARS" help:"Most characters of a map of the working directory's code in the system prompt: each file with the declarations others use most (Go); 0 for none."`
	FoldMatches int    `default:"3" placeholder:"N" help:"Most lines of an old tool result kept when it is folded to fit the context, besides its first: those that share the most words with the task (-1 for none)."`
	chatcli.LoadFlags
	chatcli.ConvertFlags
	chatcli.SamplingFlags

	// typed are the flags given on the command line, by name: those the model's agent settings
	// do not replace (typedFlags)
	typed map[string]bool
}

// typedFlags are the flags of the command line kctx parsed, by name (nil kctx: none).
func typedFlags(kctx *kong.Context) map[string]bool {
	set := map[string]bool{}
	if kctx == nil {
		return set
	}
	for _, p := range kctx.Path {
		if p.Flag != nil {
			set[p.Flag.Name] = true
		}
	}
	return set
}

// Run loads the model and runs the task, or takes tasks in the terminal.
func (c *AgentCmd) Run(ctx context.Context, stop context.CancelFunc, kctx *kong.Context) error {
	c.typed = typedFlags(kctx)
	work, err := filepath.Abs(c.WorkDir)
	if err != nil {
		return err
	}
	if err := c.check(); err != nil {
		return err
	}
	var ns *notes
	var store memory.Store
	if c.Notes {
		if ns, store, err = openNotes(ctx, memory.DefaultDir(), work, c.Session); err != nil {
			return err
		}
	}
	e, rt, err := c.load(ctx)
	if err != nil {
		return err
	}
	defer rt.Close()
	// the speech model that says each task's last answer (--speak, --speak-out)
	if spoken, err = chatcli.OpenVoice(ctx, &c.LoadFlags, &c.SpeakFlags, false); err != nil {
		return err
	}
	defer spoken.Close()
	stop()

	ed := console.NewEditor("agent")
	cfg, err := c.config(e, work)
	if err != nil {
		return err
	}
	switch {
	case c.Yes:
	case console.Terminal(os.Stdin):
		cfg.Allow = func(_ context.Context, c coding.Call) bool {
			line, _ := ed.Ask(fmt.Sprintf("%s%s %s%s [y/N] ", bold, c.Name, c.What, reset))
			line = strings.ToLower(strings.TrimSpace(line))
			return line == "y" || line == "yes"
		}
	default:
		cfg.Allow = func(context.Context, coding.Call) bool { return false }
		fmt.Fprintln(os.Stderr, "no terminal: the agent runs no command and changes no file without --yes")
	}
	if store != nil {
		cfg.Memory = store
	}
	s, err := coding.New(e, cfg)
	if err != nil {
		return err
	}
	if n, err := s.Count(context.Background()); err == nil {
		fmt.Fprintf(chatcli.Logw(), "%s, context %d tokens, %d for the system prompt and the tools\n", e.Name(), e.Context(), n)
		if l := compactAt(c.CompactAt); l > 0 && l < e.Context() {
			fmt.Fprintf(chatcli.Logw(), "the conversation is compacted past %d tokens (--compact-at)\n", l)
		}
	}
	switch {
	case c.Unconfined:
		fmt.Fprintf(chatcli.Logw(), "commands may write anywhere (--unconfined)\n")
	case coding.Sandboxed():
		fmt.Fprintf(chatcli.Logw(), "commands write in %s alone (Landlock)\n", work)
	default:
		fmt.Fprintf(chatcli.Logw(), "commands that name files outside %s to change are not run (no sandbox on this system)\n", work)
	}
	if task := strings.TrimSpace(strings.Join(c.Task, " ")); task != "" {
		var media []text.Media
		for _, f := range c.Image {
			m, err := chatcli.MediaFile(f, false)
			if err != nil {
				return err
			}
			media = append(media, m)
		}
		for _, f := range c.Video {
			ms, what, err := chatcli.VideoFile(context.Background(), f, c.Frames) // ctx ended with the loading (stop)
			if err != nil {
				return err
			}
			console.Notef("[%s: %s]\n", f, what)
			media = append(media, ms...)
		}
		for _, f := range c.Audio {
			m, err := chatcli.MediaFile(f, true)
			if err != nil {
				return err
			}
			media = append(media, m)
		}
		return runTask(s, task, media)
	}
	if len(c.Image)+len(c.Audio)+len(c.Video) > 0 {
		return errors.New("--image, --audio and --video go with a task (in the terminal: /image FILE [task], /audio FILE [task], /video FILE [task])")
	}
	console.Notef("/reset starts a new conversation, /exit (or Ctrl-D) quits, /help lists the commands; Ctrl-C stops the task, ↑ ↓ go through what was typed\n")
	if ns != nil {
		all, _ := store.Notes(ctx)
		console.Notef("notes: session %s, %d notes (/memory shows them, /session switches)\n", ns.name, len(all))
	}
	media := func(kind string) func(string) bool {
		return func(arg string) bool {
			task, ms, err := chatcli.MediaCommand(context.Background(), arg, kind, c.Frames)
			if err == nil {
				err = runTask(s, task, ms)
			}
			if err != nil {
				chatcli.PrintError(err)
			}
			return false
		}
	}
	cs := chatcli.Commands{
		{Names: []string{"reset", "clear", "new"}, About: "start a new conversation", Run: func(string) bool {
			s.Reset()
			console.Notef("[conversation cleared]\n")
			return false
		}},
		{Names: []string{"image"}, Args: "FILE [task]", About: "send an image with the task (a model that reads images)", Run: media("image")},
		{Names: []string{"video"}, Args: "FILE [task]", About: "send pictures of a video (--frames of them) with the task (a model that reads images)", Run: media("video")},
		{Names: []string{"audio"}, Args: "FILE [task]", About: "send a clip with the task (a model that reads audio)", Run: media("audio")},
	}
	if ns != nil {
		cs = append(cs, ns.commands(s)...)
	}
	cs = append(cs, chatcli.QuitCommand())
	for {
		text, ok := chatcli.Read(ed)
		if !ok {
			return nil
		}
		if text == "" {
			continue
		}
		if handled, quit := cs.Do(text); handled {
			if quit {
				return nil
			}
			continue
		}
		if err := runTask(s, text, nil); err != nil {
			chatcli.PrintError(err)
		}
	}
}

// check checks the flags before the model is loaded.
func (f *agentFlags) check() error {
	for _, t := range chatcli.Split(f.Tools) {
		if !slices.Contains(coding.Names, t) {
			return fmt.Errorf("--tools: no tool %q (%s)", t, strings.Join(coding.Names, ", "))
		}
	}
	if f.SearchFirst && !slices.Contains(chatcli.Split(f.Tools), "search") {
		return errors.New("--search-first needs search among --tools")
	}
	_, err := coding.NewSearcher(f.Search, os.Getenv("BRAVE_API_KEY"))
	return err
}

// load loads the chat model (one with tool calls), on the Runtime returned, which the caller
// closes.
func (f *agentFlags) load(ctx context.Context) (*text.Chatter, *ai.Runtime, error) {
	st, cat, err := f.LoadFlags.Prepare(ctx)
	if err != nil {
		return nil, nil, err
	}
	cm, err := chatcli.ChatModelOf(st, cat, f.Model, &f.ConvertFlags, nil)
	if err != nil {
		return nil, nil, err
	}
	st.Definitions = cm.Defs
	app := ai.NewApp(chatcli.Name, cm.Chat)
	app.Store = st
	rt, err := chatcli.Open(ctx, app, chatcli.Options(&f.LoadFlags, &f.ConvertFlags, "agent")...)
	if err != nil {
		return nil, nil, err
	}
	e, err := cm.Chat.Get(ctx, rt)
	if err != nil {
		rt.Close()
		return nil, nil, err
	}
	chatcli.Prepared(rt)
	cm.Keep(ctx)
	if f := e.Features(); len(f) > 0 && !slices.Contains(f, "tools") {
		rt.Close()
		return nil, nil, fmt.Errorf("%s has no tool calls; the agent needs a model with the tools feature (bonsaiai-agent models)", cm.Base)
	}
	return e, rt, nil
}

// checkOf is the command that checks the work in the directory work: --check's, else the one
// found for the directory, with the file it was found by (coding.DetectCheck), unless --no-check
// or the tools change no file. A check cuts the answers that say the work is done while it is
// not, so it is on without being asked for.
func (f *agentFlags) checkOf(work string) (command, from string) {
	tools := chatcli.Split(f.Tools)
	if f.Check != "" || f.NoCheck || !slices.Contains(tools, "edit") && !slices.Contains(tools, "write") {
		return f.Check, ""
	}
	return coding.DetectCheck(work)
}

// config is the agent's config for the working directory work: its AGENTS.md, the flags; no
// Allow and no Memory.
func (f *agentFlags) config(e *text.Chatter, work string) (coding.Config, error) {
	// the model's own (models.yaml's agent) where the command line does not say
	ma := e.Agent()
	opening := ma.System
	if f.System != "" {
		b, err := os.ReadFile(f.System)
		if err != nil {
			return coding.Config{}, err
		}
		opening = string(b)
	}
	instructions := ""
	if b, err := os.ReadFile(filepath.Join(work, "AGENTS.md")); err == nil {
		instructions = string(b)
	}
	searcher, err := coding.NewSearcher(f.Search, os.Getenv("BRAVE_API_KEY"))
	if err != nil {
		return coding.Config{}, err
	}
	budget, maxTokens, steps := f.ThinkBudget, f.N, f.Steps
	if ma.ThinkBudget != 0 && !f.typed["think-budget"] {
		budget = ma.ThinkBudget
	}
	if ma.MaxTokens > 0 && !f.typed["n"] {
		maxTokens = ma.MaxTokens
	}
	if ma.Steps > 0 && !f.typed["steps"] {
		steps = ma.Steps
	}
	if budget <= 0 {
		budget = -1 // no limit
	}
	tools, hints := chatcli.Split(f.Tools), false
	search := f.CodeSearch
	if search == "" {
		search = ma.CodeSearch
	}
	switch search {
	case "explore":
		if !slices.Contains(tools, "explore") {
			if len(tools) == 0 {
				tools = slices.Clone(coding.DefaultTools)
			}
			tools = append(tools, "explore")
		}
		hints = true
	case "hints":
		hints = true
	case "", "grep":
	default:
		return coding.Config{}, fmt.Errorf("%s's agent settings: code_search %q is none of explore, hints, grep", e.Model(), search)
	}
	think := f.Thinks(e)
	if f.Think == nil && ma.Think != nil {
		think = *ma.Think
	}
	if ma.System != "" || len(ma.Rules) > 0 || ma.Think != nil || ma.ThinkBudget != 0 || ma.MaxTokens > 0 || ma.Steps > 0 || ma.CodeSearch != "" {
		fmt.Fprintf(chatcli.Logw(), "%s's agent settings: thinking %v (budget %d), answers of %d tokens, %d rounds, %d rules of its own, code search %s\n",
			e.Model(), think, budget, maxTokens, steps, len(ma.Rules), cmp.Or(search, "grep"))
	}
	check, from := f.checkOf(work)
	if from != "" {
		fmt.Fprintf(chatcli.Logw(), "check after every change: %s (found %s; --check COMMAND for another, --no-check for none)\n", check, from)
	}
	return coding.Config{
		Dir: work, Tools: tools, System: opening, Instructions: instructions,
		Rules: ma.Rules, Think: think, KeepThinking: f.Keep, ThinkBudget: budget, Sampling: f.SamplingFor(e),
		MaxTokens: maxTokens, Reserve: maxTokens, Steps: steps, Dump: f.Dump, Log: os.Stderr, ContextLimit: compactAt(f.CompactAt), CodeMap: f.CodeMap, CodeHints: hints,
		Frames: f.Frames,
		Search: searcher, SearchFirst: f.SearchFirst, AllowList: chatcli.Split(f.Allow), Check: check, CheckFound: from != "",
		CoreChars: f.CoreChars, Unconfined: f.Unconfined, Writable: chatcli.Split(f.Writable), Found: f.Found, FoldMatches: f.FoldMatches,
	}, nil
}

// runTask gives the agent one task, showing what it does: the answer and the calls on standard
// output, the thinking and the tools' results dim, the statistics in gray on standard error.
// spoken says the tasks' last answers (nil for none: chatcli.SpeakFlags).
var spoken *chatcli.Voice

func runTask(s *coding.Session, task string, media []text.Media) error {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	thought, answered := false, false
	ev := coding.Events{
		Delta: func(dr, dc string) {
			if dr != "" {
				fmt.Fprint(os.Stderr, chatcli.Dimmed(dr))
				thought = true
			}
			if dc != "" {
				if !answered && thought {
					fmt.Fprint(os.Stderr, "\n\n")
				}
				fmt.Print(dc)
				answered = true
			}
		},
		Call: func(c coding.Call) {
			if thought || answered {
				fmt.Println()
			}
			switch c.Name {
			case "bash":
				fmt.Printf("%s$ %s%s\n", bold, c.What, reset)
			case "check":
				fmt.Printf("%scheck $ %s%s\n", bold, c.What, reset)
			default:
				fmt.Printf("%s%s %s%s\n", bold, c.Name, c.What, reset)
			}
		},
		Result: func(_ coding.Call, o coding.Outcome) {
			fmt.Fprintln(os.Stderr, chatcli.Dimmed(preview(o.Text, 5)))
			thought, answered = false, false
		},
		Note: func(text string) {
			if thought || answered {
				fmt.Println()
			}
			console.Notef("[%s]\n", text)
			thought, answered = false, false
		},
		Done: func(a text.Answer) {
			c := a.Stats
			if thought || answered {
				fmt.Println() // the statistics on a line of their own
			}
			thought, answered = false, false
			looped := ""
			if c.Looped {
				looped = ", stopped repeating itself"
			}
			if c.Drafted > 0 {
				looped += fmt.Sprintf("; %d of %d drafts accepted", c.Accepted, c.Drafted)
			}
			if c.Cache > 0 {
				looped += fmt.Sprintf("; cache %d", c.Cache)
			}
			console.Notef("[prompt %d tokens, %d new in %.1fs; %d tokens at %.1f tokens/s%s]\n",
				c.Prompt, c.Prompt-c.Reused, c.Prefill.Seconds(), c.Generated, float64(c.Generated)/max(c.Decode.Seconds(), 1e-9), looped)
		},
	}
	last, err := s.RunMedia(ctx, task, media, ev)
	if thought || answered {
		fmt.Println()
	}
	if err == nil && spoken != nil && strings.TrimSpace(last) != "" {
		if err := spoken.Say(ctx, last); err != nil {
			return err
		}
	}
	switch {
	case errors.Is(err, context.Canceled):
		console.Notef("[stopped]\n")
		return nil
	case errors.Is(err, coding.ErrCut):
		return fmt.Errorf("%w; -n allows longer answers", err)
	case errors.Is(err, coding.ErrLoop):
		return fmt.Errorf("%w; what it answered so far is above", err)
	case errors.Is(err, coding.ErrCheck):
		return fmt.Errorf("%w; the answer above may say otherwise", err)
	}
	return err
}

// preview is the first lines of a tool result, with a count of the rest.
func preview(s string, n int) string {
	lines := strings.Split(strings.TrimRight(s, "\n"), "\n")
	if len(lines) <= n {
		return strings.Join(lines, "\n")
	}
	return strings.Join(lines[:n], "\n") + fmt.Sprintf("\n… %d more lines", len(lines)-n)
}

// bold and reset mark the agent's calls (the escape sequences go to a terminal only: the calls
// are on standard output, which may be a file).
var bold, reset = func() (string, string) {
	if console.Colors(os.Stdout) {
		return "\x1b[1m", "\x1b[0m"
	}
	return "", ""
}()

// compactAt is coding.Config.ContextLimit for --compact-at: 0 for the model's whole context.
func compactAt(n int) int {
	if n <= 0 {
		return -1
	}
	return n
}
