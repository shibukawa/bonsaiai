package coding

import (
	"fmt"
	"os"
	"path"
	"path/filepath"
	"regexp"
	"strings"

	"github.com/shibukawa/bonsaiai/ai/codegraph"
)

// codeGraph is the map of the working directory's code, built at the first call (nil when it
// cannot be).
func (s *Session) codeGraph() *codegraph.Graph {
	if s.graph == nil {
		g, err := codegraph.Build(s.cfg.Dir)
		if err != nil {
			s.warn("the code's map: %v", err)
			return nil
		}
		s.graph = g
	}
	return s.graph
}

// explore answers a call of explore from the code's map (ai/codegraph), read again where the
// files changed. The files whose lines it shows count as read, for edit.
func (s *Session) explore(args map[string]any) Outcome {
	q, within := str(args, "query"), str(args, "path")
	if q == "" {
		q = str(args, "name")
	}
	if q == "" && within == "" {
		return failed("query is required: a name of the code, like main or Game.Update.")
	}
	if within != "" && rooted(within) {
		if rel, err := filepath.Rel(s.cfg.Dir, s.cfg.resolve(within, false)); err == nil && !strings.HasPrefix(rel, "..") {
			within = filepath.ToSlash(rel)
		}
	}
	g := s.codeGraph()
	if g == nil {
		return failed("explore cannot read the code here; use bash with grep.")
	}
	out, shown := g.Explore(q, codegraph.ExploreOptions{Chars: min(exploreChars, s.cfg.ReadBytes), Within: within})
	for _, f := range shown {
		s.seen[filepath.Join(s.cfg.Dir, filepath.FromSlash(f))] = true
	}
	return done(out)
}

// exploreChars is the most characters of an answer of explore: a little more than a grep's
// lines and a read of a function, which it takes the place of (agentbench's scrum track,
// 2026-12-25: gpt-oss-20b's bugfix runs read more with 4000 than with grep and read).
const exploreChars = 2500

// maxGrepHints is how many greps of a task are followed by a hint of explore: FrogNano-4B,
// offered explore, grepped 18 times a task and called it 0.4 times (agentbench, 2026-12-25).
const maxGrepHints = 2

// maxCodeHints is how many commands of a task are followed by what the code's map knows of
// them (Config.CodeHints), and codeHintChars the most characters of one.
const (
	maxCodeHints  = 6
	codeHintChars = 700
)

// grepWordRe matches a grep's pattern that is one name: Store.Save, AddComment, "liftToTop".
var grepWordRe = regexp.MustCompile(`^['"]?(?:func |type |\(\*?)?([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)?)\(?['"]?$`)

// codeHints is what follows a command's output from the code's map. With Config.CodeHints: after
// ls of a directory of code (Go, JavaScript, TypeScript, Python) its files with their declarations, after a grep of a name (or a
// word) where it is defined and who uses it, each once a task and maxCodeHints at most: what
// explore would tell, in the commands every model already runs (agentbench's scrum track,
// 2026-12-28: FrogNano-4B ran grep 272 times and explore 15, Gemma 4 E4B ls 41 times and
// asked explore for directories). Without it, when explore is offered, a grep of a name is
// followed by a hint to call explore (grepHint).
func (s *Session) codeHints(command, output string) string {
	if s.hinted == nil {
		s.hinted = map[string]bool{}
	}
	general := s.searchHints(command, output)
	if !s.cfg.CodeHints {
		return general + s.grepHint(command)
	}
	g := s.codeGraph()
	if g == nil {
		return general
	}
	var sb strings.Builder
	sb.WriteString(general)
	add := func(key, text string) {
		if text == "" || s.hinted[key] || s.codeHinted >= maxCodeHints {
			return
		}
		s.hinted[key] = true
		s.codeHinted++
		sb.WriteString("\n[" + text + "]")
	}
	for _, dir := range lsDirs(command) {
		if g.HasCode(dir) {
			add("ls "+dir, g.Outline(dir, codeHintChars))
		}
	}
	if name := grepName(command); name != "" {
		add("grep "+name, g.Brief(name, codeHintChars/2))
	}
	if sb.Len() > 0 && s.has("explore") && !s.hinted["explore"] {
		s.hinted["explore"] = true
		sb.WriteString("\n[explore NAME shows a name's source, what uses it and its tests in one call.]")
	}
	return sb.String()
}

// grepRepeats is the search of a task for the same pattern after which the agent says that it
// finds the same lines: FrogNano-4B grepped for the same pattern 5 times or more in 9 of 28 runs
// (agentbench's scrum track, 2026-12-28), once 25 times for func min.
const grepRepeats = 3

// searchHints are what follows a search whatever the code search: after a grep for the
// definition of a name Go predeclares (func min, type any), or one that found nothing, that it is
// the language's own, which no file defines (FrogNano-4B
// grepped for func min 25 times in a run), and at the grepRepeats'th search for one pattern in a
// task that it finds the same lines.
func (s *Session) searchHints(command, output string) string {
	pat := grepPattern(command)
	if pat == "" {
		return ""
	}
	if s.grepped == nil {
		s.grepped = map[string]int{}
	}
	var sb strings.Builder
	name := strings.TrimPrefix(strings.TrimPrefix(pat, "func "), "type ")
	// a search for its definition, or one that found nothing: not a grep of len's uses
	looking := name != pat || strings.TrimSpace(output) == "" || strings.HasPrefix(strings.TrimSpace(output), "(no output)")
	if doc, ok := goPredeclared[name]; ok && looking && !s.hinted["predeclared "+name] && s.goProject() {
		s.hinted["predeclared "+name] = true
		fmt.Fprintf(&sb, "\n[%s is predeclared in Go: %s. No file of the project defines it; do not look for its definition.]", name, doc)
	}
	if s.grepped[pat]++; s.grepped[pat] == grepRepeats {
		fmt.Fprintf(&sb, "\n[This is search %d for %q in this task: it finds the same lines as before. Read the file it points to (read with offset), or make the change.]", grepRepeats, pat)
	}
	return sb.String()
}

// goProject says that the working directory is a Go module's (its go.mod).
func (s *Session) goProject() bool {
	_, err := os.Stat(filepath.Join(s.cfg.Dir, "go.mod"))
	return err == nil
}

// goPredeclared are the names Go predeclares that a small model looks for in the project, with
// what they are.
var goPredeclared = map[string]string{
	"min":        "a builtin since Go 1.21, min(x, y...) is the smallest of its arguments",
	"max":        "a builtin since Go 1.21, max(x, y...) is the largest of its arguments",
	"clear":      "a builtin since Go 1.21, clear(m) deletes a map's entries and clear(s) zeroes a slice's",
	"len":        "the builtin len(v), the length of a string, slice, array, map or channel",
	"cap":        "the builtin cap(v), the capacity of a slice, array or channel",
	"append":     "the builtin append(s, x...), s with x added",
	"copy":       "the builtin copy(dst, src), copying elements and returning how many",
	"delete":     "the builtin delete(m, key), removing a map's entry",
	"make":       "the builtin make(T, ...), a new slice, map or channel",
	"new":        "the builtin new(T), a pointer to a new zero T",
	"panic":      "the builtin panic(v)",
	"recover":    "the builtin recover(), the value of a panic in a deferred function",
	"any":        "the predeclared type any, an alias of interface{}",
	"comparable": "the predeclared constraint comparable",
	"error":      "the predeclared interface error, with the method Error() string",
	"iota":       "the predeclared constant iota, the index of a constant in its const block",
}

// grepPattern is the pattern a command greps for (grep, rg, egrep, git grep; the first in it),
// quotes stripped, "" for a command that greps nothing.
func grepPattern(command string) string {
	f := strings.Fields(command)
	for i := 0; i < len(f); i++ {
		w := f[i]
		if w != "grep" && w != "rg" && w != "egrep" && !(w == "git" && i+1 < len(f) && f[i+1] == "grep") {
			continue
		}
		if w == "git" {
			i++
		}
		for j := i + 1; j < len(f); j++ {
			a := f[j]
			if a == "|" || a == "&&" || a == ";" {
				return ""
			}
			if strings.HasPrefix(a, "-") {
				if a == "--include" || a == "-A" || a == "-B" || a == "-C" || a == "-m" {
					j++
				}
				continue
			}
			if q := a[:1]; q == "'" || q == `"` {
				for j+1 < len(f) && (len(a) == 1 || !strings.HasSuffix(a, q)) {
					j++
					a += " " + f[j]
				}
				a = strings.Trim(a, q)
			}
			return strings.TrimSuffix(strings.TrimPrefix(a, "\\b"), "\\b")
		}
		return ""
	}
	return ""
}

// lsDirs are the directories an ls of the command lists (relative to the working directory,
// "." for it), nil for another command: ls -F internal/ web/ is internal and web.
func lsDirs(command string) []string {
	var out []string
	for _, part := range strings.FieldsFunc(command, func(r rune) bool { return r == ';' || r == '&' }) {
		f := strings.Fields(part)
		if len(f) == 0 || f[0] != "ls" || strings.Contains(part, "|") {
			continue
		}
		var dirs []string
		for _, a := range f[1:] {
			if !strings.HasPrefix(a, "-") {
				dirs = append(dirs, a)
			}
		}
		if len(dirs) == 0 {
			dirs = []string{"."}
		}
		for _, d := range dirs {
			d = path.Clean(strings.Trim(d, `'"`))
			if path.IsAbs(d) || d == ".." || strings.HasPrefix(d, "../") || strings.ContainsAny(d, "*?") {
				continue
			}
			out = append(out, d)
		}
	}
	return out
}

// grepHint is the line after a command that greps for a name of the code, when explore is
// offered and the code's map knows the name: that explore shows its source, uses and tests in
// one call. "" for others, and after maxGrepHints of a task.
func (s *Session) grepHint(command string) string {
	if s.grepHints >= maxGrepHints || !s.has("explore") {
		return ""
	}
	name := grepName(command)
	if name == "" {
		return ""
	}
	g := s.codeGraph()
	if g == nil || len(g.Lookup(name)) == 0 {
		return ""
	}
	s.grepHints++
	return fmt.Sprintf("\n[explore %s shows %s's source, what uses it, what it uses and its tests in one call.]", name, name)
}

// grepName is the name a command greps for (grep, rg, git grep; the first of a pipeline), ""
// when it greps for a pattern that is not one name.
func grepName(command string) string {
	f := strings.Fields(command)
	for i := 0; i < len(f); i++ {
		w := f[i]
		if w != "grep" && w != "rg" && w != "egrep" && !(w == "git" && i+1 < len(f) && f[i+1] == "grep") {
			continue
		}
		if w == "git" {
			i++
		}
		for j := i + 1; j < len(f); j++ {
			a := f[j]
			if a == "|" || a == "&&" || a == ";" {
				return ""
			}
			if strings.HasPrefix(a, "-") {
				if a == "-e" || a == "--regexp" {
					continue
				}
				if a == "--include" || a == "-A" || a == "-B" || a == "-C" || a == "-m" {
					j++ // its value
				}
				continue
			}
			if q := a[:1]; (q == "'" || q == `"`) && (len(a) == 1 || !strings.HasSuffix(a, q)) {
				for j+1 < len(f) && !strings.HasSuffix(a, q) { // a quoted pattern with spaces
					j++
					a += " " + f[j]
				}
			}
			if m := grepWordRe.FindStringSubmatch(a); m != nil {
				return m[1]
			}
			return ""
		}
		return ""
	}
	return ""
}

// occursMessage is edit's answer when old occurs n times in the file: the lines where it does,
// each with the declaration that holds it when the code's map knows the file, so that the next
// old takes in a line that tells them apart. gpt-oss-20b, shown one function by explore, wrote
// allow(actor, Action.READ) alone where three functions of the file have it, and was told only
// to include more lines; it never made the edit (agentbench's scrum track, 2026-12-30).
func (s *Session) occursMessage(abs, path, text, old string, n int) string {
	var at []string
	rel, _ := filepath.Rel(s.cfg.Dir, abs)
	var g *codegraph.Graph
	if codegraph.Supported(rel) {
		g = s.codeGraph()
	}
	for from := 0; len(at) < 5; {
		i := strings.Index(text[from:], old)
		if i < 0 {
			break
		}
		line := strings.Count(text[:from+i], "\n") + 1
		where := fmt.Sprintf("line %d", line)
		if g != nil {
			if sym := g.Enclosing(filepath.ToSlash(rel), line); sym != nil {
				where += " (in " + sym.Qual() + ")"
			}
		}
		at = append(at, where)
		from += i + max(len(old), 1)
	}
	more := ""
	if n > len(at) {
		more = fmt.Sprintf(" and %d more", n-len(at))
	}
	return fmt.Sprintf("old occurs %d times in %s: at %s%s. Say which with line (the line where it begins), or make old take in a line that differs between them, such as one just before it, so that it occurs once.",
		n, path, strings.Join(at, ", "), more)
}

// occurrenceAt is the index in text of the occurrence of old that begins at the line, or the
// nearest one within 3 lines of it; -1 for none (or no line).
func occurrenceAt(text, old string, line int) int {
	if line <= 0 {
		return -1
	}
	best, dist := -1, 4
	for from := 0; ; {
		i := strings.Index(text[from:], old)
		if i < 0 {
			break
		}
		at := from + i
		l := strings.Count(text[:at], "\n") + 1
		if d := max(l-line, line-l); d < dist {
			best, dist = at, d
		}
		from = at + max(len(old), 1)
	}
	return best
}

// closestLines is what follows "old was not found": the lines of the file most like old's, as
// they are with their numbers, for the next old to copy. gpt-oss-20b sent one old 8 times with the
// "} " of its first line left out, told only to read the file and copy it exactly (agentbench's
// scrum track, 2026-12-30).
func closestLines(text, old string) string {
	const tail = " Read the file and copy the text exactly, with its indentation."
	ol := strings.Split(strings.Trim(old, "\n"), "\n")
	fl := strings.Split(text, "\n")
	if len(ol) == 0 || len(ol) > len(fl) || len(ol) > 60 {
		return tail
	}
	norm := func(l string) string { return strings.Join(strings.Fields(l), " ") }
	want := make([]string, len(ol))
	for i, l := range ol {
		want[i] = norm(l)
	}
	best, score := -1, 0
	for start := 0; start+len(ol) <= len(fl); start++ {
		sc := 0
		for k, w := range want {
			got := norm(fl[start+k])
			switch {
			case w == "":
			case got == w:
				sc += 2
			case strings.Contains(got, w) || (len(got) > 3 && strings.Contains(w, got)):
				sc++
			}
		}
		if sc > score {
			best, score = start, sc
		}
	}
	if best < 0 || score < len(ol) { // most lines alike, at least
		return tail
	}
	var sb strings.Builder
	fmt.Fprintf(&sb, " The lines most like it are lines %d-%d, as the file has them:\n", best+1, best+len(ol))
	for k := 0; k < len(ol); k++ {
		sb.WriteString(fl[best+k] + "\n")
	}
	sb.WriteString("Copy old from them exactly.")
	return sb.String()
}
