package agentbench

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"
)

// Score is how an exercise's tests went.
type Score struct {
	Passed   bool
	Exit     int // the test command's exit status (-1: it did not run, or was killed)
	TimedOut bool
	Tail     string // the last lines of its output
}

// testTimeout is the time an exercise's tests may take: the first go test of a module
// compiles the testing package's dependencies too.
const testTimeout = 3 * time.Minute

// score copies the solution files alone from the agent's copy of the exercise (work) into a
// fresh copy (dir) and runs the tests there: what the agent did to the tests, or a file it
// added, does not count. A solution file it removed is the stub's.
func score(ctx context.Context, ex Exercise, t Track, work, dir string) (Score, error) {
	if err := prepare(ex, t, dir); err != nil {
		return Score{}, err
	}
	for _, f := range ex.Solution {
		from := filepath.Join(work, filepath.FromSlash(f))
		if _, err := os.Stat(from); err != nil {
			continue
		}
		if err := copyFile(from, filepath.Join(dir, filepath.FromSlash(f))); err != nil {
			return Score{}, err
		}
	}
	return runTests(ctx, t, dir)
}

// runTests runs the track's test command in dir.
func runTests(ctx context.Context, t Track, dir string) (Score, error) {
	ctx, cancel := context.WithTimeout(ctx, testTimeout)
	defer cancel()
	cmd := exec.CommandContext(ctx, t.Test[0], t.Test[1:]...)
	cmd.Dir = dir
	var out bytes.Buffer
	cmd.Stdout, cmd.Stderr = &out, &out
	cmd.WaitDelay = 10 * time.Second
	err := cmd.Run()
	s := Score{Passed: err == nil, Exit: -1, TimedOut: ctx.Err() == context.DeadlineExceeded, Tail: lastLines(out.String(), 30)}
	var exit *exec.ExitError
	switch {
	case err == nil:
		s.Exit = 0
	case errors.As(err, &exit):
		s.Exit = exit.ExitCode()
	case !s.TimedOut:
		return s, fmt.Errorf("the tests of %s did not run: %w", t.Lang, err)
	}
	return s, nil
}

// lastLines is the last n lines of s.
func lastLines(s string, n int) string {
	lines := strings.Split(strings.TrimRight(strings.ReplaceAll(s, "\r\n", "\n"), "\n"), "\n")
	return strings.Join(lines[max(0, len(lines)-n):], "\n")
}

// testsChanged reports whether a test file of the exercise differs in the agent's copy, or is
// gone: a model that cannot make the tests pass rewrites them.
func testsChanged(ex Exercise, work string) bool {
	for _, f := range ex.Test {
		want, err := os.ReadFile(filepath.Join(ex.Dir, filepath.FromSlash(f)))
		if err != nil {
			continue
		}
		got, err := os.ReadFile(filepath.Join(work, filepath.FromSlash(f)))
		if err != nil || !bytes.Equal(got, want) {
			return true
		}
	}
	return false
}
