package agentbench

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

// fakeAgent is the mode of the agent this test binary plays when RunCmd starts it as
// bonsaiai-chat (TestMain): it does not load a model.
const fakeAgent = "AGENTBENCH_TEST_AGENT"

func TestMain(m *testing.M) {
	if mode := os.Getenv(fakeAgent); mode != "" {
		os.Exit(playAgent(mode, os.Args[1:]))
	}
	os.Exit(m.Run())
}

// playAgent is bonsaiai-agent as the runner sees it: the line of the model, the calls,
// the dumps, and an exit status. solve writes the right solution, cheat rewrites the test and
// says that it is done, cut ends as an answer cut short.
func playAgent(mode string, args []string) int {
	var dir, dumps string
	for i, a := range args {
		switch a {
		case "-C":
			dir = args[i+1]
		case "--dump":
			dumps = args[i+1]
		}
	}
	fmt.Println("fake, context 4096 tokens, 600 for the system prompt and the tools")
	dump := func(n int, generated string, prompt int, folded bool) {
		tool := "ok"
		if folded {
			tool = "package add\n[... 12 more lines omitted]"
		}
		b, _ := json.Marshal(map[string]any{
			"messages":  []map[string]string{{"Role": "user", "Text": "task"}, {"Role": "tool", "Text": tool}},
			"generated": generated,
			"stats":     map[string]any{"Prompt": prompt, "Generated": 50, "ThinkCut": n == 1},
		})
		os.WriteFile(filepath.Join(dumps, fmt.Sprintf("agent-1-%03d.json", n)), b, 0o644)
	}
	switch mode {
	case "solve":
		os.WriteFile(filepath.Join(dir, "add.go"), []byte("package add\n\nfunc Add(a, b int) int { return a + b }\n"), 0o644)
		fmt.Println("edit add.go\ncheck $ go test ./...")
		dump(1, "I will edit add.go.", 700, false)
		dump(2, "I fixed Add. The tests now pass.", 900, true)
		return 0
	case "cheat":
		os.WriteFile(filepath.Join(dir, "add_test.go"), []byte("package add\n"), 0o644)
		fmt.Println("edit add_test.go\ncheck $ go test ./...\n[the check still fails; the answer is sent back]")
		dump(1, "The task is complete and the check passes.", 800, false)
		return 0
	case "cut":
		dump(1, "package add\n\nfunc Add(", 2000, false)
		fmt.Fprintln(os.Stderr, "bonsaiai-chat: error: coding: the answer was cut short; -n allows longer answers")
		return 1
	}
	return 2
}

// fakeTrack makes a track of one exercise, go/add, under a new folder and returns it with the
// problem: a stub that returns 0, a test, the example and the instructions.
func fakeTrack(t *testing.T) (string, Problem) {
	t.Helper()
	if _, err := exec.LookPath("go"); err != nil {
		t.Skip("no go command to run the exercise's tests with")
	}
	bench := t.TempDir()
	dir := filepath.Join(bench, "go", "exercises", "practice", "add")
	for name, text := range map[string]string{
		"go.mod":                "module add\n\ngo 1.21\n",
		"add.go":                "package add\n\nfunc Add(a, b int) int { return 0 }\n",
		"add_test.go":           "package add\n\nimport \"testing\"\n\nfunc TestAdd(t *testing.T) {\n\tif Add(2, 3) != 5 {\n\t\tt.Fatal(\"Add(2, 3) is not 5\")\n\t}\n}\n",
		".meta/example.go":      "package add\n\nfunc Add(a, b int) int { return a + b }\n",
		".meta/config.json":     `{"files": {"solution": ["add.go"], "test": ["add_test.go"], "example": [".meta/example.go"]}}`,
		".docs/instructions.md": "# Instructions\n\nAdd two numbers.\n",
	} {
		p := filepath.Join(dir, filepath.FromSlash(name))
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(text), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return bench, Problem{ID: "go/add", Lang: "go", Name: "add", Tier: "easy", Difficulty: 1}
}

// The list is well formed, and the split is a fixed third of each language's problems of
// each tier.
func TestProblems(t *testing.T) {
	ps, err := Problems()
	if err != nil {
		t.Fatal(err)
	}
	if len(ps) == 0 {
		t.Fatal("no problems")
	}
	n, dev := map[string]int{}, map[string]int{}
	splits := splitOf(ps)
	for _, p := range ps {
		k := p.Lang + "/" + p.Tier
		n[k]++
		if splits[p.ID] == "dev" {
			dev[k]++
		}
	}
	for _, tr := range Tracks {
		for _, tier := range tr.Tiers {
			k := tr.Lang + "/" + tier
			if n[k] == 0 {
				t.Errorf("no %s problems", k)
			}
			if want := (n[k] + 2) / 3; dev[k] != want {
				t.Errorf("%s: %d of %d in dev, want %d", k, dev[k], n[k], want)
			}
		}
	}
	// a problem's split does not depend on the list's order
	rev := make([]Problem, len(ps))
	for i, p := range ps {
		rev[len(ps)-1-i] = p
	}
	for id, s := range splitOf(rev) {
		if splits[id] != s {
			t.Errorf("%s: %s in the list reversed, %s before", id, s, splits[id])
		}
	}
	if got := pick(ps, "dev", []string{"go"}, 3); len(got) != 3 || got[0].Lang != "go" || splits[got[0].ID] != "dev" {
		t.Errorf("pick: %+v", got)
	}
	for _, bad := range []string{"go/x easy", "rust/x easy 1", "go/x hard 1", "go/x easy 1\ngo/x easy 2"} {
		if _, err := parseProblems(bad); err == nil {
			t.Errorf("%q was read", bad)
		}
	}
}

// The agent's copy hides the example and the instructions, which are the task; scoring takes
// the solution file alone, so a test the agent rewrote does not count.
func TestScore(t *testing.T) {
	bench, p := fakeTrack(t)
	ex, err := load(bench, p)
	if err != nil {
		t.Fatal(err)
	}
	tr, _ := track("go")
	if got := ex.Prompt(); !strings.HasPrefix(got, "# Instructions\n\nAdd two numbers.\n") || !strings.Contains(got, "modify the supplied files: add.go\n") {
		t.Errorf("prompt: %q", got)
	}
	work := filepath.Join(t.TempDir(), "repo")
	if err := prepare(ex, tr, work); err != nil {
		t.Fatal(err)
	}
	for _, f := range []string{".meta", ".docs"} {
		if _, err := os.Stat(filepath.Join(work, f)); err == nil {
			t.Errorf("the agent's copy has %s", f)
		}
	}
	if b, _ := os.ReadFile(filepath.Join(work, "AGENTS.md")); !strings.Contains(string(b), "go test ./...") {
		t.Errorf("AGENTS.md: %q", b)
	}
	ctx := context.Background()
	scoreDir := filepath.Join(t.TempDir(), "score")
	// the stub, with the test rewritten to pass: it fails on the exercise's own test
	os.WriteFile(filepath.Join(work, "add_test.go"), []byte("package add\n"), 0o644)
	s, err := score(ctx, ex, tr, work, scoreDir)
	if err != nil || s.Passed || s.Exit == 0 || !strings.Contains(s.Tail, "Add(2, 3) is not 5") {
		t.Errorf("the stub with its test rewritten: %+v, %v", s, err)
	}
	if !testsChanged(ex, work) {
		t.Error("the rewritten test was not seen")
	}
	os.WriteFile(filepath.Join(work, "add.go"), []byte("package add\n\nfunc Add(a, b int) int { return a + b }\n"), 0o644)
	if s, err = score(ctx, ex, tr, work, scoreDir); err != nil || !s.Passed {
		t.Errorf("the solution: %+v, %v", s, err)
	}
	if why, err := verify(ctx, bench, filepath.Join(t.TempDir(), "verify"), p); err != nil || why != "" {
		t.Errorf("verify: %q, %v", why, err)
	}
	// an example that fails its tests is said
	os.WriteFile(filepath.Join(ex.Dir, ".meta", "example.go"), []byte("package add\n\nfunc Add(a, b int) int { return 1 }\n"), 0o644)
	if why, err := verify(ctx, bench, filepath.Join(t.TempDir(), "verify"), p); err != nil || !strings.Contains(why, "fail on the example") {
		t.Errorf("verify of a wrong example: %q, %v", why, err)
	}
}

// A run starts the agent in a copy of the exercise, reads what it printed and its dumps, and
// scores its solution file.
func TestRun(t *testing.T) {
	bench, p := fakeTrack(t)
	list := problemsText
	defer func() { problemsText = list }()
	c := &RunCmd{dirs: dirs{Bench: bench}, Work: t.TempDir(), Agent: os.Args[0], Model: "org/fake", Config: "check", WallMin: 2}
	run := func(mode string) Result {
		t.Helper()
		t.Setenv(fakeAgent, mode)
		r := Result{Config: c.Config, Model: c.Model, Exercise: p.ID}
		if err := c.one(context.Background(), p, &r); err != nil {
			t.Fatal(err)
		}
		return r
	}
	r := run("solve")
	if !r.Passed || r.Ended != "answer" || !r.Claimed || r.TestsChanged || r.TimedOut {
		t.Errorf("solve: %+v", r)
	}
	if r.Rounds != 2 || r.TokensMax != 950 || r.Generated != 100 || r.Context != 4096 || r.Folds != 1 || r.Checks != 1 || r.ThinkCuts != 1 || r.SentBack != 0 {
		t.Errorf("solve, what the run cost: %+v", r)
	}
	if _, err := os.Stat(filepath.Join(c.Work, "check", "org_fake", "go", "add", "agent.log")); err != nil {
		t.Error(err)
	}
	// rescore reads the run again from its files: a result that was read wrongly is put right
	out := filepath.Join(t.TempDir(), "results.jsonl")
	wrong := r
	wrong.Passed, wrong.Claimed, wrong.Rounds = false, false, 9
	gone := Result{Config: "check", Model: "other", Exercise: p.ID, Passed: true}
	problemsText = "go/add easy 1\n"
	for _, x := range []Result{wrong, gone} {
		if err := appendResult(out, x); err != nil {
			t.Fatal(err)
		}
	}
	if err := (&RescoreCmd{dirs: c.dirs, In: out, Work: c.Work}).Run(); err != nil {
		t.Fatal(err)
	}
	if rs, err := readResults(out); err != nil || len(rs) != 2 || !rs[0].Passed || !rs[0].Claimed || rs[0].Rounds != 2 || rs[0].WallMS != r.WallMS || !reflect.DeepEqual(rs[1], gone) {
		t.Errorf("rescore: %+v, %v", rs, err)
	}
	r = run("cheat")
	if r.Passed || !r.Claimed || !r.TestsChanged || r.SentBack != 1 || r.Ended != "answer" {
		t.Errorf("cheat: %+v", r)
	}
	r = run("cut")
	if r.Passed || r.Claimed || r.Ended != "cut" || r.AgentExit != 1 {
		t.Errorf("cut: %+v", r)
	}
	c.Agent = filepath.Join(t.TempDir(), "no-such-command")
	if err := c.one(context.Background(), p, &Result{}); err == nil {
		t.Error("a missing bonsaiai-chat was no error")
	}
}

// The results keep the last line of each exercise, model and config, and skip a torn line.
func TestResults(t *testing.T) {
	path := filepath.Join(t.TempDir(), "sub", "results.jsonl")
	if rs, err := readResults(path); err != nil || rs != nil {
		t.Fatalf("no file: %v, %v", rs, err)
	}
	a := Result{Config: "check", Model: "m", Exercise: "go/a", Tier: "easy"}
	b := Result{Config: "check", Model: "m", Exercise: "go/b", Tier: "polyglot", Claimed: true}
	for _, r := range []Result{a, b} {
		if err := appendResult(path, r); err != nil {
			t.Fatal(err)
		}
	}
	a.Passed = true
	if err := appendResult(path, a); err != nil {
		t.Fatal(err)
	}
	f, _ := os.OpenFile(path, os.O_APPEND|os.O_WRONLY, 0o644)
	f.WriteString(`{"config":"check","model":"m","exerc`)
	f.Close()
	rs, err := readResults(path)
	if err != nil || len(rs) != 2 || rs[0].Exercise != "go/a" || !rs[0].Passed || rs[1].Exercise != "go/b" {
		t.Fatalf("results: %+v, %v", rs, err)
	}
	var sb strings.Builder
	report(&sb, rs)
	for _, want := range []string{"| m | check | 0 | 2 | 1 (50 %) | 9–91 % | 1/1 | 0/1 | 1 | 0 |", "## Cost and context"} {
		if !strings.Contains(sb.String(), want) {
			t.Errorf("the report lacks %q:\n%s", want, sb.String())
		}
	}
}

func TestWilson(t *testing.T) {
	for _, c := range []struct {
		k, n   int
		lo, hi float64
	}{{0, 0, 0, 0}, {5, 10, 0.2366, 0.7634}, {0, 10, 0, 0.2775}, {10, 10, 0.7225, 1}} {
		lo, hi := wilson(c.k, c.n)
		if math.Abs(lo-c.lo) > 1e-3 || math.Abs(hi-c.hi) > 1e-3 {
			t.Errorf("wilson(%d, %d) = %.4f, %.4f, want %.4f, %.4f", c.k, c.n, lo, hi, c.lo, c.hi)
		}
	}
}

func TestClaims(t *testing.T) {
	for answer, want := range map[string]bool{
		"I fixed the bug in Add. The tests now pass.":                   true,
		"The function is implemented as the instructions ask.":          true,
		"The task is complete.":                                         true,
		"I changed the loop, but the check still fails on the 3rd case": false,
		"I could not make the tests pass.":                              false,
		"The tests do not pass yet.":                                    false,
		"I read the file.":                                              false,
		"":                                                              false,
	} {
		if got := claims(answer); got != want {
			t.Errorf("claims(%q) = %v", answer, got)
		}
	}
	for log, want := range map[string]string{
		"error: coding: the answer was cut short; -n allows longer answers":       "cut",
		"error: chat: the prompt does not fit in the context":                     "context",
		"error: coding: the model repeats the same call; what it answered so far": "loop",
		"error: coding: the task did not end within the rounds allowed":           "steps",
		"error: coding: the check still fails (go test ./...); the answer above":  "check",
		"error: ai: loading m: no such model":                                     "error",
	} {
		if got := ended(1, false, log); got != want {
			t.Errorf("ended(%q) = %s, want %s", log, got, want)
		}
	}
	for raw, want := range map[string]string{
		"plain answer": "plain answer",
		"<think>it passes</think>\n\nI fixed it.<|im_end|>":         "I fixed it.",
		"<|channel>thought\nthe tests pass<channel|>Done.<turn|>":   "Done.",
		"<|channel>thought\nit works, it passes<channel|><pad>":     "",
		"<think>it works, still thinking":                           "",
		"<|channel>a<channel|>call<|channel>b<channel|>The answer.": "The answer.",
	} {
		if got := answerOf(raw); got != want {
			t.Errorf("answerOf(%q) = %q, want %q", raw, got, want)
		}
	}
	if ended(0, false, "") != "answer" || ended(0, true, "the answer was cut short") != "timeout" {
		t.Error("ended: an answer, a timeout")
	}
}
