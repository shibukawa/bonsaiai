package agentbench

import (
	"crypto/sha256"
	_ "embed"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io/fs"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
)

// Track is a language's track of Exercism, its repository at a pinned commit, or the scrum
// track of agentbench's own (scrum.go; no repository), and how its exercises are tested.
type Track struct {
	Lang, Repo, Commit string
	// Check is the test command as the agent gets it (AGENTS.md, --check); Test is the same as
	// arguments, which scoring runs.
	Check string
	Test  []string
	// Tiers are the kinds of its problems.
	Tiers []string
}

// Tracks are the tracks the problems are from. A new commit may rename or change exercises:
// verify them again and write problems.txt anew.
var Tracks = []Track{
	{Lang: "go", Repo: "https://github.com/exercism/go", Commit: "514d499c3d7ea7e9d03fc52fbe6774cbc6a5e0b3",
		Check: "go test ./...", Test: []string{"go", "test", "./..."}, Tiers: exercismTiers},
	{Lang: "python", Repo: "https://github.com/exercism/python", Commit: "9cdb9ea4b19ab2124a3b78b473eb356173d2a3d9",
		Check: `python3 -m unittest discover -p "*_test.py"`, Test: []string{"python3", "-m", "unittest", "discover", "-p", "*_test.py"}, Tiers: exercismTiers},
	// -v: the tests that passed of those that ran are counted (Score.TestsPassed)
	{Lang: "scrum", Check: "go test ./...", Test: []string{"go", "test", "-v", "./..."}, Tiers: scrumTiers},
	// the scrum track's ports: the same service and problems in JavaScript (Node's built-in
	// modules) and Python (its standard library)
	{Lang: "scrum-js", Check: "node --test", Test: []string{"node", "--test"}, Tiers: scrumLangTiers},
	{Lang: "scrum-py", Check: "python3 -m unittest discover -s tests -t .", Test: []string{"python3", "-m", "unittest", "discover", "-s", "tests", "-t", "."}, Tiers: scrumLangTiers},
}

// exercismTiers are the kinds of Exercism's problems: the easiest of a track, and those of
// Aider's polyglot benchmark.
var exercismTiers = []string{"easy", "polyglot"}

func track(lang string) (Track, bool) {
	for _, t := range Tracks {
		if t.Lang == lang {
			return t, true
		}
	}
	return Track{}, false
}

// Tiers are the kinds of problems, of every track.
var Tiers = append(slices.Clone(exercismTiers), scrumTiers...)

// Problem is a line of problems.txt.
type Problem struct {
	// ID is LANG/NAME, the key of a result and what the split is drawn from.
	ID, Lang, Name string
	Tier           string
	// Difficulty is the track's own, 1 to 10 (the tracks do not share a scale).
	Difficulty int
}

//go:embed problems.txt
var problemsText string

// Problems are the problems of problems.txt, in its order.
func Problems() ([]Problem, error) { return parseProblems(problemsText) }

func parseProblems(text string) ([]Problem, error) {
	var out []Problem
	seen := map[string]bool{}
	for i, line := range strings.Split(text, "\n") {
		line, _, _ = strings.Cut(line, "#")
		f := strings.Fields(line)
		if len(f) == 0 {
			continue
		}
		bad := func(why string) error { return fmt.Errorf("problems.txt:%d: %s", i+1, why) }
		if len(f) != 3 {
			return nil, bad("want LANG/NAME TIER DIFFICULTY")
		}
		lang, name, ok := strings.Cut(f[0], "/")
		t, known := track(lang)
		if !ok || !known || name == "" {
			return nil, bad("no track for " + f[0])
		}
		if !slices.Contains(t.Tiers, f[1]) {
			return nil, bad("no tier " + f[1] + " in the track " + lang)
		}
		d, err := strconv.Atoi(f[2])
		if err != nil {
			return nil, bad("the difficulty is not a number")
		}
		if seen[f[0]] {
			return nil, bad(f[0] + " is there twice")
		}
		seen[f[0]] = true
		out = append(out, Problem{ID: f[0], Lang: lang, Name: name, Tier: f[1], Difficulty: d})
	}
	return out, nil
}

// splitSeed names the split: another seed is another split, and the results of before are of
// other problems.
const splitSeed = "bonsaiai-agentbench-v1"

// devIDs are the problems of the dev split: a third (rounded up) of each language's problems
// of each tier, those whose ID's hash with the seed is the least. The others are held out.
func devIDs(ps []Problem) map[string]bool {
	rank := func(id string) string {
		h := sha256.Sum256([]byte(splitSeed + ":" + id))
		return hex.EncodeToString(h[:])
	}
	groups := map[string][]string{}
	for _, p := range ps {
		k := p.Lang + "/" + p.Tier
		groups[k] = append(groups[k], p.ID)
	}
	dev := map[string]bool{}
	for _, ids := range groups {
		slices.SortFunc(ids, func(a, b string) int { return strings.Compare(rank(a), rank(b)) })
		for _, id := range ids[:(len(ids)+2)/3] {
			dev[id] = true
		}
	}
	return dev
}

// splitOf is the split of each problem: dev or heldout.
func splitOf(ps []Problem) map[string]string {
	dev := devIDs(ps)
	out := map[string]string{}
	for _, p := range ps {
		out[p.ID] = "heldout"
		if dev[p.ID] {
			out[p.ID] = "dev"
		}
	}
	return out
}

// pick is the problems of a split (dev, heldout, all) that only names (a language, an ID, a
// tier; all when empty), at most limit of them (0: all).
func pick(ps []Problem, split string, only []string, limit int) []Problem {
	splits := splitOf(ps)
	var out []Problem
	for _, p := range ps {
		if split != "all" && splits[p.ID] != split {
			continue
		}
		if len(only) > 0 && !slices.Contains(only, p.ID) && !slices.Contains(only, p.Lang) && !slices.Contains(only, p.Tier) {
			continue
		}
		if out = append(out, p); len(out) == limit {
			break
		}
	}
	return out
}

// Exercise is a problem's exercise in its track.
type Exercise struct {
	Problem
	// Dir is the exercise's folder in the track.
	Dir string
	// Solution are the files the agent is asked to change, Test the tests and Example the
	// track's own solution, as paths in Dir with forward slashes (.meta/config.json's files).
	Solution, Test, Example []string
	// Scrum is a problem of the scrum track (nil for Exercism's): Dir, Solution, Test and
	// Example are not set.
	Scrum *scrumTask
}

// load reads a problem's exercise from the track under bench, or the scrum track's from the
// files agentbench embeds.
func load(bench string, p Problem) (Exercise, error) {
	if isScrum(p.Lang) {
		return loadScrum(p)
	}
	ex := Exercise{Problem: p, Dir: filepath.Join(bench, p.Lang, "exercises", "practice", p.Name)}
	b, err := os.ReadFile(filepath.Join(ex.Dir, ".meta", "config.json"))
	if err != nil {
		return ex, fmt.Errorf("%s: %w (agentbench fetch clones the tracks)", p.ID, err)
	}
	var meta struct {
		Files struct{ Solution, Test, Example []string }
	}
	if err := json.Unmarshal(b, &meta); err != nil {
		return ex, fmt.Errorf("%s: .meta/config.json: %w", p.ID, err)
	}
	ex.Test, ex.Example = meta.Files.Test, meta.Files.Example
	for _, f := range meta.Files.Solution {
		// as Aider's harness: a test, an example, or a file that is not there is no solution file
		if slices.Contains(ex.Test, f) || slices.Contains(ex.Example, f) || strings.HasPrefix(f, ".meta/") || strings.HasPrefix(f, ".docs/") {
			continue
		}
		if _, err := os.Stat(filepath.Join(ex.Dir, filepath.FromSlash(f))); err == nil {
			ex.Solution = append(ex.Solution, f)
		}
	}
	if len(ex.Solution) == 0 {
		return ex, fmt.Errorf("%s: no solution file", p.ID)
	}
	return ex, nil
}

// addendum ends the task, after the exercise's instructions: the words of Aider's benchmark
// (%s: the solution files).
const addendum = `
####

Use the above instructions to modify the supplied files: %s
Don't change the names of existing functions or classes, as they may be referenced from other code like unit tests, etc.
Only use standard libraries, don't suggest installing any packages.
`

// Prompt is the task the agent gets: the exercise's introduction and instructions (.docs),
// then the addendum naming the solution files.
func (ex Exercise) Prompt() string {
	if ex.Scrum != nil {
		return ex.Scrum.prompt()
	}
	var sb strings.Builder
	for _, f := range []string{"introduction.md", "instructions.md", "instructions.append.md"} {
		b, _ := os.ReadFile(filepath.Join(ex.Dir, ".docs", f))
		sb.WriteString(strings.ReplaceAll(string(b), "\r\n", "\n"))
	}
	names := make([]string, len(ex.Solution))
	for i, f := range ex.Solution {
		names[i] = path.Base(f)
	}
	fmt.Fprintf(&sb, addendum, strings.Join(names, " "))
	return sb.String()
}

// hidden are the folders of an exercise the agent does not see: the example solution, the
// instructions (they are the task) and the write-ups of approaches.
var hidden = []string{".meta", ".docs", ".approaches"}

// prepare makes dir a fresh copy of the exercise as the agent sees it, with an AGENTS.md
// that names the test command.
func prepare(ex Exercise, t Track, dir string) error {
	if err := os.RemoveAll(dir); err != nil {
		return err
	}
	if ex.Scrum != nil {
		return ex.Scrum.start(t, dir)
	}
	err := filepath.WalkDir(ex.Dir, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		rel, _ := filepath.Rel(ex.Dir, p)
		if d.IsDir() {
			if slices.Contains(hidden, rel) {
				return filepath.SkipDir
			}
			return os.MkdirAll(filepath.Join(dir, rel), 0o755)
		}
		if !d.Type().IsRegular() {
			return nil
		}
		return copyFile(p, filepath.Join(dir, rel))
	})
	if err != nil {
		return err
	}
	return writeAgents(t, dir)
}

// writeAgents writes the AGENTS.md of a copy: the test command.
func writeAgents(t Track, dir string) error {
	agents := "# Exercise\n\nRun the tests with this command in the current directory:\n\n    " + t.Check + "\n"
	return os.WriteFile(filepath.Join(dir, "AGENTS.md"), []byte(agents), 0o644)
}

func copyFile(from, to string) error {
	b, err := os.ReadFile(from)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(to), 0o755); err != nil {
		return err
	}
	return os.WriteFile(to, b, 0o644)
}
