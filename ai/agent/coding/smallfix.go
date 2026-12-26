package coding

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"time"
)

// Helps for a small model as a coding agent, from FrogNano-4B's run of the JavaScript tsumi
// mahjong (AMD, 2026-12-19): of its 184 bash calls 77 printed files (cat, sed -n, head), and
// write and edit refused 21 times a file "not read"; four tasks ended on an answer cut while it
// wrote a whole file in one call; it called a package that is not installed (esbuild-register);
// its tests that never ended ran each command to its timeout and dropped the check.

var (
	// a command that prints files: cat, head, tail, nl, less, more FILE..., sed -n 'RANGE' FILE
	showRe = regexp.MustCompile(`(?:^|[;&|]\s*|&&\s*)(cat|head|tail|nl|less|more)((?:\s+[^\s;&|<>]+)+)`)
	sedRe  = regexp.MustCompile(`(?:^|[;&|]\s*|&&\s*)sed\s+-n\s+(?:'[^']*'|"[^"]*"|\S+)((?:\s+[^\s;&|<>]+)+)`)
	// a module Node could not find: a package (not a path of the project)
	missingModRe = regexp.MustCompile(`Cannot find (?:module|package) '([^'./][^']*)'`)
)

// shownFiles are the files of the working directory a command printed (cat, head, tail, nl,
// less, more, sed -n): a model that reads with bash has read them, as with read.
func (c *Config) shownFiles(command string) []string {
	var words []string
	for _, m := range showRe.FindAllStringSubmatch(command, -1) {
		words = append(words, strings.Fields(m[2])...)
	}
	for _, m := range sedRe.FindAllStringSubmatch(command, -1) {
		words = append(words, strings.Fields(m[1])...)
	}
	var out []string
	for _, w := range words {
		w = strings.Trim(w, `'"`)
		if w == "" || strings.HasPrefix(w, "-") || strings.ContainsAny(w, "*?$`") {
			continue
		}
		abs := c.resolve(w, false)
		if st, err := os.Stat(abs); err == nil && !st.IsDir() && c.inside(abs) {
			out = append(out, abs)
		}
	}
	return out
}

// moduleHint is what follows a command's output that says a package is not found, in a project
// whose package.json has no dependencies: it is not installed, and none is to be.
func (c *Config) moduleHint(out string) string {
	m := missingModRe.FindStringSubmatch(out)
	if m == nil {
		return ""
	}
	b, err := os.ReadFile(filepath.Join(c.Dir, "package.json"))
	if err != nil || strings.Contains(string(b), `"dependencies"`) || strings.Contains(string(b), `"devDependencies"`) {
		return ""
	}
	return fmt.Sprintf("\n%s is not installed, and this project has no packages (package.json has no dependencies): use Node's own modules (node:test, node:assert/strict, node:fs ...) and the project's files instead.", m[1])
}

// timeoutHint follows the output of a command killed at its timeout.
const timeoutHint = "\nIf this was a test or a program that should end quickly, it may never end: look for a loop that never stops (a while or for whose condition stays true, a retry without a limit)."

// jsSyntax is what follows a write or edit of a JavaScript file at abs that Node does not parse
// (node --check), "" when it parses or Node is not here.
func jsSyntax(abs string) string {
	switch filepath.Ext(abs) {
	case ".js", ".mjs", ".cjs":
	default:
		return ""
	}
	node, err := exec.LookPath("node")
	if err != nil {
		return ""
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, node, "--check", abs).CombinedOutput()
	if err == nil || ctx.Err() != nil {
		return ""
	}
	lines := strings.Split(strings.TrimSpace(string(out)), "\n")
	return "\nThe file is not valid JavaScript now; fix it before anything else:\n" + strings.Join(lines[:min(len(lines), 6)], "\n")
}

// cutCall is the reply to an answer cut by the answer limit inside a tool call (a file written
// whole in one call): write it in parts.
func cutCall(limit int) string {
	return fmt.Sprintf("Your last call was cut at the answer limit (%d tokens), so it did not run: the file is too long for one call. Write it in parts: write the first part of the file, then add each next part with edit (old: the last lines you wrote, new: those lines and the next part). Keep each call well under the limit.", limit)
}

// callCut reports whether an answer cut by the limit was in the middle of a tool call.
func callCut(raw string) bool {
	for _, m := range []string{"<tool_call>", "<function=", "<|tool_call>", "to=functions.", `"arguments"`} {
		if strings.Contains(raw, m) {
			return true
		}
	}
	return false
}

// afterAnnounce sends back an answer that says its next step and calls nothing.
const afterAnnounce = "You said what you would do next but called no tool, so nothing was done. If the task is not done, make that call now. If it is done, answer with a short summary of what you did."

// announceRe matches a sentence that says what the model does next: Let me read it, I'll add
// the route, Open internal/api/items.go, We need to implement the filter.
// Not "Then, I ran it", the end of a summary (Gemma 4 E4B), nor "Run go test to see it".
var announceRe = regexp.MustCompile(`(?i)^(let'?s|let me|i'?ll|i will|i am going to|i'?m going to|i need to|we need to|we'?ll|we will|we must|now,? (i'?ll|i will|let'?s|let me|we'?ll)|open|read|create|write|implement|add|update|modify|edit)\b`)

// sentenceEndRe matches the end of a sentence within a line.
var sentenceEndRe = regexp.MustCompile(`[.!?]\s+`)

// announces reports whether an answer ends with a sentence that says what comes next (and not
// with a summary of what was done).
func announces(answer string) bool {
	t := strings.TrimSpace(answer)
	if t == "" {
		return false
	}
	// the last sentence, or the last line of a list
	lines := strings.Split(t, "\n")
	last := strings.TrimSpace(lines[len(lines)-1])
	if ss := sentenceEndRe.Split(last, -1); len(ss) > 1 { // not the dot of items.go
		last = strings.TrimSpace(ss[len(ss)-1])
	}
	last = strings.TrimLeft(last, "-*0123456789. ")
	if l := strings.ToLower(last); strings.HasPrefix(l, "let me know") || strings.HasPrefix(l, "run the tests with") {
		return false // the end of a summary
	}
	return announceRe.MatchString(last) || strings.HasSuffix(last, ":")
}
