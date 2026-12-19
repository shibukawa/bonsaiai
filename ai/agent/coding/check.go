package coding

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"strings"
	"time"
)

// The check's output is shorter than bash's: it comes after every round that changes a file,
// and 16K of context holds few of bash's 100 lines.
const checkLines, checkBytes = 40, 3072

// stillFails sends back an answer given while the check fails (%s: the command).
const stillFails = "The check (%s) still fails; its result is above. Fix the code and let the check run again, or, if the check itself is wrong, answer and say why."

// setCheck runs the tool check: the command becomes the task's check and runs now.
func (s *Session) setCheck(ctx context.Context, args map[string]any) Outcome {
	command := strings.TrimSpace(str(args, "command"))
	if command == "" {
		return failed("command is required.")
	}
	out, ran := s.cfg.command(ctx, command, s.cfg.Timeout, checkLines, checkBytes)
	if !ran || ctx.Err() != nil {
		return out
	}
	s.check = command
	if out.Failed {
		s.failed = out.Text
		return done("The check is registered. It fails now:\n" + out.Text)
	}
	s.failed = ""
	return done("The check is registered. It passes now.")
}

// runCheck runs the check after a round that changed a file, shown as a call of check, and
// says how it went, for the round's last result. A check found for the directory
// (Config.CheckFound) is asked for before its first run, and is not run again in the session
// when it is not allowed or does not finish in time.
func (s *Session) runCheck(ctx context.Context, ev Events) string {
	s.calls++
	found := s.cfg.CheckFound && s.check == s.cfg.Check
	ask := found && !s.asked
	c := Call{ID: fmt.Sprintf("call_%d", s.calls), Name: "check", What: s.check, Args: map[string]any{"command": s.check}, Writes: ask}
	if ev.Call != nil {
		ev.Call(c)
	}
	if ask {
		s.asked = true
		if s.cfg.Allow != nil && !Allowed(s.check, s.cfg.AllowList) && !s.cfg.Allow(ctx, c) {
			return s.drop(c, ev, failed("Not allowed by the user."),
				fmt.Sprintf("The check (%s) is not allowed by the user and does not run. Check your work in another way.", s.check))
		}
	}
	start := time.Now()
	out, _ := s.cfg.command(ctx, s.check, s.cfg.Timeout, checkLines, checkBytes)
	timedOut := out.Failed && ctx.Err() == nil && time.Since(start) >= s.cfg.Timeout
	if !timedOut {
		s.checkFinished = true
	}
	if found && timedOut && !s.checkFinished {
		// nobody chose this command: one too slow to run after every change (go test ./... of
		// a large repository) would fail every task
		return s.drop(c, ev, out,
			fmt.Sprintf("The check (%s) did not finish in %d seconds and does not run again. Check your work with a quicker command.", s.check, int(s.cfg.Timeout.Seconds())))
	}
	if !out.Failed && s.shortcutsAt != nil {
		// passed: not by leaving a file out of the build or replacing a module (shortcut.go)
		if made := newShortcuts(s.cfg.Dir, s.shortcutsAt); len(made) > 0 {
			out = failed(out.Text + "\n\nThe check passes only through shortcuts made in this task: " + strings.Join(made, "; ") +
				". A file out of the build (//go:build ignore) is not compiled, a module replaced by a local directory is not the real one. Undo them and fix the errors they hid.")
		}
	}
	if ev.Result != nil {
		ev.Result(c, out)
	}
	if out.Failed {
		s.failed = out.Text
		return fmt.Sprintf("The check (%s) fails:\n%s", s.check, out.Text) + s.broken(out.Text)
	}
	s.failed = ""
	return fmt.Sprintf("The check (%s) passes. If the task is done, stop calling tools and answer.", s.check)
}

// drop ends the found check for the session, with the result of its call and what the model
// is told.
func (s *Session) drop(c Call, ev Events, out Outcome, say string) string {
	if ev.Result != nil {
		ev.Result(c, out)
	}
	if ev.Note != nil {
		ev.Note(fmt.Sprintf("the check (%s) is not run again in this session", s.check))
	}
	s.dropped, s.check, s.failed = true, "", ""
	return say
}

// DetectCheck finds the command that checks work in dir, for a Config.Check nobody gave, and
// the file that names it: go test ./... for a go.mod, cargo test for a Cargo.toml, npm test for
// a package.json with a test script, Python's tests (unittest's, or pytest for tests that do
// not import unittest) for test_*.py or *_test.py in dir or its tests directory, make test for
// a Makefile with that target. The first of these that is there, when its program is on PATH;
// "" for none.
func DetectCheck(dir string) (command, from string) {
	has := func(name string) bool {
		st, err := os.Stat(filepath.Join(dir, name))
		return err == nil && !st.IsDir()
	}
	on := func(program string) bool {
		_, err := exec.LookPath(program)
		return err == nil
	}
	if has("go.mod") && on("go") {
		return "go test ./...", "go.mod"
	}
	if has("Cargo.toml") && on("cargo") {
		return "cargo test", "Cargo.toml"
	}
	if has("package.json") && on("npm") && npmTest(filepath.Join(dir, "package.json")) {
		return "npm test", "package.json"
	}
	if c, from := pythonCheck(dir); c != "" {
		return c, from
	}
	for _, name := range []string{"Makefile", "makefile", "GNUmakefile"} {
		if b, err := os.ReadFile(filepath.Join(dir, name)); err == nil && makeTestRe.Match(b) && on("make") {
			return "make test", name
		}
	}
	return "", ""
}

// makeTestRe matches the rule of a Makefile's target test.
var makeTestRe = regexp.MustCompile(`(?m)^test\s*:([^=]|$)`)

// npmTest says whether a package.json has a test script of its own: not the one npm init
// writes, which fails.
func npmTest(path string) bool {
	b, err := os.ReadFile(path)
	if err != nil {
		return false
	}
	var p struct {
		Scripts map[string]string `json:"scripts"`
	}
	if json.Unmarshal(b, &p) != nil {
		return false
	}
	t := strings.TrimSpace(p.Scripts["test"])
	return t != "" && !strings.Contains(t, "no test specified")
}

// pythonCheck is DetectCheck for Python: the tests in dir, else in its tests directory.
func pythonCheck(dir string) (command, from string) {
	python := "python3"
	if _, err := exec.LookPath(python); err != nil {
		if python = "python"; runtime.GOOS != "windows" {
			return "", ""
		}
		if _, err := exec.LookPath(python); err != nil {
			return "", ""
		}
	}
	for _, sub := range []string{"", "tests"} {
		for _, pattern := range []string{"test_*.py", "*_test.py"} {
			files, _ := filepath.Glob(filepath.Join(dir, sub, pattern))
			if len(files) == 0 {
				continue
			}
			from = filepath.ToSlash(filepath.Join(sub, filepath.Base(files[0])))
			for _, f := range files {
				// pytest's tests are functions, which unittest does not find
				if b, err := os.ReadFile(f); err != nil || !strings.Contains(string(b), "unittest") {
					return python + " -m pytest -q", from
				}
			}
			command = python + " -m unittest discover"
			if sub != "" {
				command += " -s " + sub
			}
			if pattern != "test_*.py" {
				command += fmt.Sprintf(" -p %q", pattern)
			}
			return command, from
		}
	}
	return "", ""
}
