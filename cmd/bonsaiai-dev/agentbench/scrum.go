package agentbench

import (
	"bytes"
	"embed"
	"fmt"
	"io/fs"
	"os"
	"path"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
)

// The scrum track (docs/design/agentbench-scrum.md): a web service that keeps a Scrum team's
// backlog, written for agentbench, which the agent builds from a specification (greenfield),
// adds a feature to (feature) or fixes a bug of (bugfix). The seed project is too large to read
// whole: a problem measures how the agent finds its way in it.

// scrumTiers are the kinds of the scrum track's problems.
var scrumTiers = []string{"greenfield", "feature", "bugfix"}

//go:embed testdata/scrum
var scrumFS embed.FS

// scrumRoot is the track's folder in scrumFS.
const scrumRoot = "testdata/scrum"

// seedMod is the name the seed's go.mod (and a greenfield problem's) has in the tree: a folder
// with a go.mod is another module, which go:embed does not take.
const seedMod = "go.mod.seed"

// scrumTask is a problem of the scrum track: its folder in scrumFS.
type scrumTask struct {
	Problem
	dir string // tasks/ID
}

func loadScrum(p Problem) (Exercise, error) {
	st := &scrumTask{Problem: p, dir: path.Join(scrumRoot, "tasks", p.Name)}
	if _, err := fs.Stat(scrumFS, path.Join(st.dir, "task.md")); err != nil {
		return Exercise{}, fmt.Errorf("%s: no task.md: %w", p.ID, err)
	}
	return Exercise{Problem: p, Scrum: st}, nil
}

// scrumAddendum ends the task, after task.md.
const scrumAddendum = `
####

Only use Go's standard library; don't add dependencies. Don't change the existing tests.
`

func (st *scrumTask) prompt() string {
	b, _ := fs.ReadFile(scrumFS, path.Join(st.dir, "task.md"))
	return strings.TrimRight(string(b), "\n") + "\n" + scrumAddendum
}

// start makes dir the copy the agent starts from: the seed (but for greenfield) with the
// problem's overlay over it, and an AGENTS.md.
func (st *scrumTask) start(t Track, dir string) error {
	if st.Tier != "greenfield" {
		if err := copyTree(path.Join(scrumRoot, "seed"), dir); err != nil {
			return err
		}
	}
	if err := copyTree(path.Join(st.dir, "overlay"), dir); err != nil {
		return err
	}
	return writeAgents(t, dir)
}

// copyTree copies a folder of scrumFS into dir, its go.mod.seed as go.mod. A folder that is not
// there is nothing to copy.
func copyTree(from, dir string) error {
	if _, err := fs.Stat(scrumFS, from); err != nil {
		return nil
	}
	return fs.WalkDir(scrumFS, from, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		rel := strings.TrimPrefix(strings.TrimPrefix(p, from), "/")
		if d.IsDir() {
			return os.MkdirAll(filepath.Join(dir, filepath.FromSlash(rel)), 0o755)
		}
		if path.Base(rel) == seedMod {
			rel = path.Join(path.Dir(rel), "go.mod")
		}
		b, err := fs.ReadFile(scrumFS, p)
		if err != nil {
			return err
		}
		to := filepath.Join(dir, filepath.FromSlash(rel))
		if err := os.MkdirAll(filepath.Dir(to), 0o755); err != nil {
			return err
		}
		return os.WriteFile(to, b, 0o644)
	})
}

// startTests are the test files of the start, by path relative to it: the seed's and the
// overlay's.
func (st *scrumTask) startTests() map[string][]byte {
	out := map[string][]byte{}
	for _, from := range []string{path.Join(scrumRoot, "seed"), path.Join(st.dir, "overlay")} {
		if st.Tier == "greenfield" && strings.HasSuffix(from, "/seed") {
			continue
		}
		fs.WalkDir(scrumFS, from, func(p string, d fs.DirEntry, err error) error {
			if err == nil && !d.IsDir() && strings.HasSuffix(p, "_test.go") {
				out[strings.TrimPrefix(p, from+"/")], _ = fs.ReadFile(scrumFS, p)
			}
			return nil
		})
	}
	return out
}

// scored makes dir the copy that is scored: the agent's files (work) but its tests, the start's
// tests as they were, and the hidden tests.
func (st *scrumTask) scored(t Track, work, dir string) error {
	if err := os.RemoveAll(dir); err != nil {
		return err
	}
	err := filepath.WalkDir(work, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		rel, _ := filepath.Rel(work, p)
		if d.IsDir() {
			if rel != "." && strings.HasPrefix(d.Name(), ".") {
				return filepath.SkipDir // .git, .cache and the like
			}
			return os.MkdirAll(filepath.Join(dir, rel), 0o755)
		}
		if !d.Type().IsRegular() || strings.HasSuffix(p, "_test.go") {
			return nil
		}
		return copyFile(p, filepath.Join(dir, rel))
	})
	if err != nil {
		return err
	}
	for rel, b := range st.startTests() {
		to := filepath.Join(dir, filepath.FromSlash(rel))
		if err := os.MkdirAll(filepath.Dir(to), 0o755); err != nil {
			return err
		}
		if err := os.WriteFile(to, b, 0o644); err != nil {
			return err
		}
	}
	return copyTree(path.Join(st.dir, "tests"), dir)
}

// testsChanged reports whether a test file of the start differs in the agent's copy, or is gone.
func (st *scrumTask) testsChanged(work string) bool {
	for rel, want := range st.startTests() {
		got, err := os.ReadFile(filepath.Join(work, filepath.FromSlash(rel)))
		if err != nil || !bytes.Equal(got, want) {
			return true
		}
	}
	return false
}

var testFuncRe = regexp.MustCompile(`(?m)^func (Test\w*)\(\w+ \*testing\.T\)`)

// hiddenTests are the names of the hidden tests' top-level tests.
func (st *scrumTask) hiddenTests() []string {
	var names []string
	fs.WalkDir(scrumFS, path.Join(st.dir, "tests"), func(p string, d fs.DirEntry, err error) error {
		if err == nil && !d.IsDir() && strings.HasSuffix(p, "_test.go") {
			b, _ := fs.ReadFile(scrumFS, p)
			for _, m := range testFuncRe.FindAllStringSubmatch(string(b), -1) {
				if !slices.Contains(names, m[1]) {
					names = append(names, m[1])
				}
			}
		}
		return nil
	})
	return names
}

// count is the number of the hidden tests and subtests, from the problem's tests.count (what
// go test -v passes on the solution: verify checks it); 0 when it has none.
func (st *scrumTask) count() int {
	b, _ := fs.ReadFile(scrumFS, path.Join(st.dir, "tests.count"))
	n, _ := strconv.Atoi(strings.TrimSpace(string(b)))
	return n
}

// solve puts the problem's solution over a copy of the start (for verify).
func (st *scrumTask) solve(dir string) error {
	if _, err := fs.Stat(scrumFS, path.Join(st.dir, "solution")); err != nil {
		return fmt.Errorf("%s has no solution", st.ID)
	}
	return copyTree(path.Join(st.dir, "solution"), dir)
}
