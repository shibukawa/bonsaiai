package agentbench

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"regexp"
	"runtime/debug"
	"slices"
	"sort"
	"strconv"
	"strings"
	"time"
)

// Configs are the ways the agent is run: plain (its four tools, and --no-check, without which
// it finds a check for the directory), check (--check with the track's test command), tool
// (the tool check among its tools, for the model to register the command itself), explore
// (check, the tool explore of ai/codegraph and the map's hints after ls and grep), map (explore,
// and the code's map in the system prompt), hints (check and the hints alone, no new tool: for a
// model that does not call explore) and default (check, and the code search of the model's
// agent settings). check and the others say their code search, whatever the model's settings
// say. Every config has the test command in AGENTS.md.
var Configs = []string{"plain", "check", "tool", "explore", "map", "hints", "default"}

// mapChars is the size of the code's map of the config map (--code-map).
const mapChars = 2000

// RunCmd is bonsaiai-dev agentbench run.
type RunCmd struct {
	dirs
	Out     string   `default:"agentbench/results.jsonl" type:"path" placeholder:"FILE" help:"The results, a line of JSON for each exercise: a run adds to it and skips what has a result for the model and the config."`
	Work    string   `default:"agentbench/work" type:"path" placeholder:"DIR" help:"Where each exercise's files are kept: DIR/CONFIG/MODEL/LANG/NAME with the agent's copy (repo), what it printed (agent.log), its requests (dump) and the copy that was scored (score)."`
	Agent   string   `default:"bonsaiai-agent" placeholder:"COMMAND" help:"The bonsaiai-agent to run (one built from the checkout being measured)."`
	Model   string   `short:"m" required:"" placeholder:"NAME" help:"The chat model, as bonsaiai-agent -m takes it."`
	Config  string   `default:"check" enum:"plain,check,tool,explore,map,hints,default" help:"How the agent is run: plain (read, edit, write, bash), check (--check with the test command), tool (the tool check among the tools), explore (check, the tool explore: a name's source, uses and tests from a map of the code, and that map's hints after ls and grep), map (explore and that map in the system prompt), hints (check and the hints alone, no new tool), default (check and the model's own code search, models.yaml's code_search)."`
	Split   string   `default:"dev" enum:"dev,heldout,all" help:"The problems to run: dev (a third, to tune on), heldout (the others: only once the dev numbers are final), all."`
	Only    []string `placeholder:"ID|LANG|TIER" help:"Only these problems: IDs (go/two-fer), languages (go) or tiers (easy, polyglot)."`
	Limit   int      `placeholder:"N" help:"At most this many problems."`
	WallMin float64  `name:"wall-min" default:"10" placeholder:"MINUTES" help:"The time the agent has for an exercise; it is stopped after it."`
	Rerun   bool     `help:"Run the problems that have a result too; the new result replaces the old one."`
	Arg     []string `name:"agent-arg" placeholder:"FLAG" help:"More flags for bonsaiai-agent, one each (--agent-arg=--no-think --agent-arg=--steps=20). They are not in a result's key: give a model with other flags another --out."`
}

func (c *RunCmd) Run() error {
	ps, err := Problems()
	if err != nil {
		return err
	}
	prior, err := readResults(c.Out)
	if err != nil {
		return err
	}
	done := map[string]bool{}
	for _, r := range prior {
		done[r.key()] = true
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	splits := splitOf(ps)
	todo := pick(ps, c.Split, c.Only, c.Limit)
	ran, passed := 0, 0
	for i, p := range todo {
		r := Result{Config: c.Config, Model: c.Model, Exercise: p.ID, Lang: p.Lang, Tier: p.Tier, Split: splits[p.ID], Commit: revision()}
		if done[r.key()] && !c.Rerun {
			continue
		}
		fmt.Fprintf(os.Stderr, "[%d/%d] %s (%s, %s) ...\n", i+1, len(todo), p.ID, c.Model, c.Config)
		if err := c.one(ctx, p, &r); err != nil {
			return err
		}
		if ctx.Err() != nil {
			fmt.Fprintln(os.Stderr, "stopped; the exercise at hand has no result")
			break
		}
		if err := appendResult(c.Out, r); err != nil {
			return err
		}
		ran++
		mark := "FAIL"
		if r.Passed {
			mark = "pass"
			passed++
		}
		fmt.Printf("%s  %-32s %-8s %2d rounds %6d tokens %5.0fs%s\n", mark, p.ID, r.Ended, r.Rounds, r.TokensMax, float64(r.WallMS)/1000, flags(r))
	}
	fmt.Printf("%d run, %d passed; the results are in %s (agentbench report)\n", ran, passed, c.Out)
	return nil
}

// flags are what is worth a look in a result's line.
func flags(r Result) string {
	var f []string
	if r.Claimed && !r.Passed {
		f = append(f, "false claim")
	}
	if r.TestsChanged {
		f = append(f, "tests changed")
	}
	if r.Folds > 0 {
		f = append(f, fmt.Sprintf("%d folded", r.Folds))
	}
	if r.SentBack > 0 {
		f = append(f, "sent back")
	}
	if len(f) == 0 {
		return ""
	}
	return "  (" + strings.Join(f, ", ") + ")"
}

// one runs the agent on a problem and scores it, filling r. An error is one of the harness
// (no track, no bonsaiai-chat): the run ends on it.
func (c *RunCmd) one(ctx context.Context, p Problem, r *Result) error {
	t, _ := track(p.Lang)
	ex, err := load(c.Bench, p)
	if err != nil {
		return err
	}
	base, err := runDir(c.Work, c.Config, c.Model, p)
	if err != nil {
		return err
	}
	if err := os.RemoveAll(base); err != nil {
		return err
	}
	repo, dumps := filepath.Join(base, "repo"), filepath.Join(base, "dump")
	if err := prepare(ex, t, repo); err != nil {
		return err
	}
	if err := os.MkdirAll(dumps, 0o755); err != nil {
		return err
	}
	os.WriteFile(filepath.Join(base, "prompt.md"), []byte(ex.Prompt()), 0o644)

	args := []string{"run", "-m", c.Model, "-C", repo, "--yes", "--no-notes", "--dump", dumps}
	switch c.Config {
	case "check":
		args = append(args, "--check", t.Check, "--code-search=grep")
	case "default":
		args = append(args, "--check", t.Check)
	case "tool":
		args = append(args, "--no-check", "--tools", "read,edit,write,bash,check", "--code-search=grep")
	case "explore":
		args = append(args, "--check", t.Check, "--code-search=explore")
	case "map":
		args = append(args, "--check", t.Check, "--code-search=explore", fmt.Sprintf("--code-map=%d", mapChars))
	case "hints":
		args = append(args, "--check", t.Check, "--code-search=hints")
	default:
		args = append(args, "--no-check", "--code-search=grep") // the agent finds a check for the directory otherwise
	}
	args = append(append(args, c.Arg...), "--", ex.Prompt())
	logPath := filepath.Join(base, "agent.log")
	logFile, err := os.Create(logPath)
	if err != nil {
		return err
	}
	wall, cancel := context.WithTimeout(ctx, time.Duration(c.WallMin*float64(time.Minute)))
	defer cancel()
	cmd := exec.CommandContext(wall, c.Agent, args...)
	cmd.Stdout, cmd.Stderr = logFile, logFile
	cmd.Env = append(os.Environ(), "NO_COLOR=1")
	// an interrupt first, as Ctrl-C in a terminal: the agent ends its commands with it
	cmd.Cancel = func() error {
		if err := cmd.Process.Signal(os.Interrupt); err != nil {
			return cmd.Process.Kill()
		}
		return nil
	}
	cmd.WaitDelay = 30 * time.Second
	r.Started = time.Now().UTC().Truncate(time.Second)
	start := time.Now()
	err = cmd.Run()
	logFile.Close()
	r.WallMS = time.Since(start).Milliseconds()
	if cmd.ProcessState == nil {
		return fmt.Errorf("%s did not start: %w (--agent names the bonsaiai-agent to run)", c.Agent, err)
	}
	if ctx.Err() != nil {
		return nil // stopped by hand
	}
	r.AgentExit, r.TimedOut = cmd.ProcessState.ExitCode(), wall.Err() == context.DeadlineExceeded
	return collect(ctx, ex, t, base, r)
}

// runDir is the folder of a problem's run with a model and a config, under work.
func runDir(work, config, model string, p Problem) (string, error) {
	return filepath.Abs(filepath.Join(work, config, fileName(model), p.Lang, p.Name))
}

// collect fills r with what the files of a run tell (base: its folder), and scores the run:
// what the agent printed, its requests, its copy of the exercise. The agent's exit status, its
// time and whether it ran out of it are in r already. rescore reads a run again with it.
func collect(ctx context.Context, ex Exercise, t Track, base string, r *Result) error {
	repo := filepath.Join(base, "repo")
	r.Bench = t.Commit
	log, _ := os.ReadFile(filepath.Join(base, "agent.log"))
	r.Ended = ended(r.AgentExit, r.TimedOut, string(log))
	r.Checks = strings.Count("\n"+string(log), "\ncheck $ ")
	r.SentBack = strings.Count(string(log), "the answer is sent back")
	if m := contextRe.FindSubmatch(log); m != nil {
		r.Context, _ = strconv.Atoi(string(m[1]))
	}
	readDumps(filepath.Join(base, "dump"), r)
	r.Claimed = r.Ended == "answer" && claims(r.Answer)
	r.TestsChanged = testsChanged(ex, repo)

	s, err := score(ctx, ex, t, repo, filepath.Join(base, "score"))
	if err != nil {
		return err
	}
	r.Passed, r.TestExit, r.TestTimedOut, r.TestTail = s.Passed, s.Exit, s.TimedOut, s.Tail
	r.TestsPassed, r.TestsTotal = s.TestsPassed, s.TestsTotal
	return nil
}

// contextRe matches the line the agent prints of its model: NAME, context N tokens, ...
var contextRe = regexp.MustCompile(`(?m), context (\d+) tokens, \d+ for the system prompt`)

// ended is how the agent's task ended, from its exit status and what it printed.
func ended(exit int, timedOut bool, log string) string {
	switch {
	case timedOut:
		return "timeout"
	case exit == 0:
		return "answer"
	case strings.Contains(log, "the check still fails ("):
		return "check"
	case strings.Contains(log, "the answer was cut short"):
		return "cut"
	case strings.Contains(log, "does not fit in the context"):
		return "context"
	case strings.Contains(log, "repeats the same call"):
		return "loop"
	case strings.Contains(log, "did not end within the rounds"):
		return "steps"
	}
	return "error"
}

// dump is a request as bonsaiai-agent --dump writes it.
type dump struct {
	Messages []struct {
		Role, Text string
		ToolCalls  []struct{ Name, Arguments string }
	} `json:"messages"`
	Generated string `json:"generated"`
	Stats     struct {
		Prompt, Generated int
		ThinkCut          bool
	} `json:"stats"`
}

// readDumps fills r with what the agent's requests tell: the rounds, the tokens, the results
// folded (they end as fold writes them) and the end of the last answer.
func readDumps(dir string, r *Result) {
	names, _ := filepath.Glob(filepath.Join(dir, "agent-*.json"))
	sort.Strings(names)
	r.Rounds, r.TokensMax, r.Generated, r.ThinkCuts, r.Folds, r.PromptTokens = 0, 0, 0, 0, 0, 0
	r.ToolCalls = nil
	// the calls of the task: each request ends with the answer of the round before it and its
	// calls' results, so its last answer is counted (IDs start again each round: call_0); a
	// request that repeats it (the notes of a compaction) is not counted twice
	var prev string
	var last dump
	for _, name := range names {
		b, err := os.ReadFile(name)
		var d dump
		if err != nil || json.Unmarshal(b, &d) != nil {
			continue
		}
		r.Rounds++
		r.PromptTokens += d.Stats.Prompt
		for i := len(d.Messages) - 1; i >= 0; i-- {
			m := d.Messages[i]
			if m.Role == "tool" {
				continue
			}
			if m.Role == "assistant" && len(m.ToolCalls) > 0 {
				key := m.Text
				for _, c := range m.ToolCalls {
					key += "\x00" + c.Name + "\x00" + c.Arguments
				}
				if key != prev {
					prev = key
					for _, c := range m.ToolCalls {
						if r.ToolCalls == nil {
							r.ToolCalls = map[string]int{}
						}
						r.ToolCalls[c.Name]++
					}
				}
			}
			break
		}
		r.TokensMax = max(r.TokensMax, d.Stats.Prompt+d.Stats.Generated)
		r.Generated += d.Stats.Generated
		if d.Stats.ThinkCut {
			r.ThinkCuts++
		}
		last = d
	}
	for _, m := range last.Messages {
		if m.Role == "tool" && foldRe.MatchString(m.Text) {
			r.Folds++
		}
	}
	r.Answer = tailRunes(answerOf(last.Generated), 400)
}

// thinkEnds close the thinking in a model's own text and thinkOpens open it (the chat formats':
// Gemma 4's channel, the others' think); specialRe matches the formats' special tokens.
var (
	thinkEnds  = []string{"<channel|>", "</think>"}
	thinkOpens = []string{"<|channel>", "<think>"}
	specialRe  = regexp.MustCompile(`<\|[^<>\s]{1,40}>|<[^<>\s|]{1,40}\|>|<(pad|eos|bos)>|</s>`)
)

// answerOf is the answer in a model's own text: what follows its thinking, without special
// tokens. Thinking that was not closed has no answer.
func answerOf(raw string) string {
	at := -1
	for _, e := range thinkEnds {
		if i := strings.LastIndex(raw, e); i >= 0 {
			at = max(at, i+len(e))
		}
	}
	if at >= 0 {
		raw = raw[at:]
	} else {
		for _, o := range thinkOpens {
			if strings.Contains(raw, o) {
				return ""
			}
		}
	}
	return strings.TrimSpace(specialRe.ReplaceAllString(raw, ""))
}

// foldRe matches a tool result folded to fit the context (coding.Session's fold).
var foldRe = regexp.MustCompile(`\[\.\.\. \d+ more lines omitted\]`)

func tailRunes(s string, n int) string {
	r := []rune(s)
	if len(r) <= n {
		return s
	}
	return "…" + string(r[len(r)-n:])
}

// claimRe matches an answer that says the work is done or works, and deniedRe one that says it
// is not: the end of an answer is the summary the agent's prompt asks for.
var (
	claimRe  = regexp.MustCompile(`(?i)\b(pass(es|ed|ing)?|works?|working|fixed|implemented|completed?|done|success(ful|fully)?|correct(ed|ly)?|solved)\b`)
	deniedRe = regexp.MustCompile(`(?i)\b(still fails?|still failing|does not pass|do not pass|did not pass|not pass(ing)?|could not|couldn't|cannot|can't|unable|not (yet )?(done|complete|fixed|working|implemented)|fail(s|ed|ing)?\b[^.\n]{0,20}\b(remain|still))`)
)

// claims reports whether the end of an answer says that the work is done.
func claims(answer string) bool {
	return claimRe.MatchString(answer) && !deniedRe.MatchString(answer)
}

// fileName is a model's name as a folder's: a repository's or a path's separators as "_".
func fileName(model string) string {
	return strings.Map(func(r rune) rune {
		if r == '/' || r == '\\' || r == ':' {
			return '_'
		}
		return r
	}, model)
}

// revision is the revision this executable was built from ("" without one), "+" after it when
// the checkout had changes.
func revision() string {
	bi, ok := debug.ReadBuildInfo()
	if !ok {
		return ""
	}
	rev, dirty := "", false
	for _, s := range bi.Settings {
		switch s.Key {
		case "vcs.revision":
			rev = s.Value[:min(12, len(s.Value))]
		case "vcs.modified":
			dirty = s.Value == "true"
		}
	}
	if rev != "" && dirty {
		rev += "+"
	}
	return rev
}

// ListCmd is bonsaiai-dev agentbench list.
type ListCmd struct {
	Split string   `default:"all" enum:"dev,heldout,all" help:"The split to list."`
	Only  []string `placeholder:"ID|LANG|TIER" help:"Only these problems."`
}

func (c *ListCmd) Run() error {
	ps, err := Problems()
	if err != nil {
		return err
	}
	splits := splitOf(ps)
	n := map[string]int{}
	for _, p := range pick(ps, c.Split, c.Only, 0) {
		fmt.Printf("%-36s %-9s %2d  %s\n", p.ID, p.Tier, p.Difficulty, splits[p.ID])
		n[splits[p.ID]]++
	}
	keys := make([]string, 0, len(n))
	for k := range n {
		keys = append(keys, fmt.Sprintf("%d %s", n[k], k))
	}
	slices.Sort(keys)
	fmt.Fprintln(os.Stderr, strings.Join(keys, ", "))
	return nil
}

// VerifyCmd is bonsaiai-dev agentbench verify.
type VerifyCmd struct {
	dirs
	Work string   `default:"agentbench/work" type:"path" placeholder:"DIR" help:"Where the copies are made (DIR/verify)."`
	Only []string `placeholder:"ID|LANG|TIER" help:"Only these problems."`
}

// Run checks each problem without a model: the tests fail on the exercise as the agent gets
// it, and pass with the track's example in place of the solution file. A problem that does
// neither is not one to measure with on this machine (a tool missing, another version of the
// language).
func (c *VerifyCmd) Run() error {
	ps, err := Problems()
	if err != nil {
		return err
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	bad := 0
	for _, p := range pick(ps, "all", c.Only, 0) {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		why, err := verify(ctx, c.Bench, filepath.Join(c.Work, "verify"), p)
		if err != nil {
			return err
		}
		if why != "" {
			bad++
			fmt.Printf("BAD  %-36s %s\n", p.ID, why)
			continue
		}
		fmt.Printf("ok   %s\n", p.ID)
	}
	if bad > 0 {
		return fmt.Errorf("%d problems are not fit to measure with here", bad)
	}
	return nil
}

// verify says what is wrong with a problem on this machine ("" when nothing is).
func verify(ctx context.Context, bench, work string, p Problem) (string, error) {
	t, _ := track(p.Lang)
	ex, err := load(bench, p)
	if err != nil {
		return err.Error(), nil
	}
	if ex.Scrum != nil {
		return verifyScrum(ctx, ex, t, work)
	}
	if len(ex.Solution) != 1 || len(ex.Example) != 1 {
		return fmt.Sprintf("%d solution files and %d examples; want one of each", len(ex.Solution), len(ex.Example)), nil
	}
	stub, example := filepath.Join(work, "stub"), filepath.Join(work, "example")
	defer os.RemoveAll(work)
	if err := prepare(ex, t, stub); err != nil {
		return "", err
	}
	s, err := runTests(ctx, t, stub)
	if err != nil {
		return "", err
	}
	if s.Passed {
		return "the tests pass on the stub", nil
	}
	// the example in the solution file's place, in a copy the scoring makes of it
	if err := prepare(ex, t, example); err != nil {
		return "", err
	}
	if err := copyFile(filepath.Join(ex.Dir, filepath.FromSlash(ex.Example[0])), filepath.Join(example, filepath.FromSlash(ex.Solution[0]))); err != nil {
		return "", err
	}
	s, err = score(ctx, ex, t, example, filepath.Join(work, "score"))
	if err != nil {
		return "", err
	}
	if !s.Passed {
		if s.TimedOut {
			return "the tests of the example ran out of time", nil
		}
		return "the tests fail on the example: " + lastLines(s.Tail, 1), nil
	}
	return "", nil
}

// RescoreCmd is bonsaiai-dev agentbench rescore.
type RescoreCmd struct {
	dirs
	In   string `name:"in" default:"agentbench/results.jsonl" type:"path" placeholder:"FILE" help:"The results to read again (rewritten in place)."`
	Work string `default:"agentbench/work" type:"path" placeholder:"DIR" help:"Where the runs' files are (agentbench run --work)."`
}

// Run reads each result's run again from its files, without the model: what the agent printed
// and its requests are read, and its solution scored, as this version of agentbench does. It is
// for a change to how a run is read (what counts as a claim) or to the tests' command. A result
// whose files are gone, or whose problem is no longer in the list, is kept as it is.
func (c *RescoreCmd) Run() error {
	rs, err := readResults(c.In)
	if err != nil {
		return err
	}
	ps, err := Problems()
	if err != nil {
		return err
	}
	byID := map[string]Problem{}
	for _, p := range ps {
		byID[p.ID] = p
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	changed, kept := 0, 0
	for i := range rs {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		r := rs[i]
		p, ok := byID[r.Exercise]
		base, _ := runDir(c.Work, r.Config, r.Model, p)
		if _, err := os.Stat(filepath.Join(base, "repo")); !ok || err != nil {
			kept++
			continue
		}
		ex, err := load(c.Bench, p)
		if err != nil {
			return err
		}
		t, _ := track(p.Lang)
		if err := collect(ctx, ex, t, base, &r); err != nil {
			return err
		}
		if r.Passed != rs[i].Passed || r.Claimed != rs[i].Claimed {
			changed++
			fmt.Printf("%-10s %-20s %-32s passed %v -> %v, claimed %v -> %v\n", r.Config, r.Model, r.Exercise, rs[i].Passed, r.Passed, rs[i].Claimed, r.Claimed)
		}
		rs[i] = r
	}
	tmp := c.In + ".tmp"
	os.Remove(tmp)
	for _, r := range rs {
		if err := appendResult(tmp, r); err != nil {
			return err
		}
	}
	if err := os.Rename(tmp, c.In); err != nil {
		return err
	}
	fmt.Printf("%d results read again, %d with another verdict or claim, %d kept as they were (no files)\n", len(rs)-kept, changed, kept)
	return nil
}

// verifyScrum says what is wrong with a problem of the scrum track ("" when nothing is): on the
// start the seed's own tests pass (but for greenfield, which has none) and the hidden ones do
// not; with the solution over the start, every test passes, each hidden one among them.
func verifyScrum(ctx context.Context, ex Exercise, t Track, work string) (string, error) {
	start, solved := filepath.Join(work, "start"), filepath.Join(work, "solution")
	defer os.RemoveAll(work)
	if err := prepare(ex, t, start); err != nil {
		return "", err
	}
	if ex.Tier != "greenfield" {
		s, err := runTests(ctx, t, start)
		if err != nil {
			return "", err
		}
		if !s.Passed {
			return "the seed's own tests fail on the start: " + lastLines(s.Tail, 3), nil
		}
	}
	s, err := score(ctx, ex, t, start, filepath.Join(work, "score-start"))
	if err != nil {
		return "", err
	}
	if len(ex.Scrum.hiddenFiles()) == 0 || ex.Scrum.Lang == "scrum" && len(ex.Scrum.hiddenTests()) == 0 {
		return "no hidden tests", nil
	}
	if s.TestsTotal == 0 {
		return "no tests.count", nil
	}
	if s.Passed {
		return "the hidden tests pass on the start", nil
	}
	if err := prepare(ex, t, solved); err != nil {
		return "", err
	}
	if err := ex.Scrum.solve(solved); err != nil {
		return err.Error(), nil
	}
	s, err = score(ctx, ex, t, solved, filepath.Join(work, "score-solution"))
	if err != nil {
		return "", err
	}
	switch {
	case s.TimedOut:
		return "the tests of the solution ran out of time", nil
	case !s.Passed:
		return "the tests fail on the solution: " + lastLines(s.Tail, 3), nil
	case s.TestsPassed != s.TestsTotal:
		return fmt.Sprintf("%d hidden tests and subtests passed on the solution; tests.count says %d", s.TestsPassed, s.TestsTotal), nil
	}
	return "", nil
}
