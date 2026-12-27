package coding

import (
	"fmt"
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
	q := str(args, "query")
	if q == "" {
		q = str(args, "name")
	}
	if q == "" {
		return failed("query is required: a name of the code, like main or Game.Update.")
	}
	g := s.codeGraph()
	if g == nil {
		return failed("explore cannot read the code here; use bash with grep.")
	}
	out, shown := g.Explore(q, codegraph.ExploreOptions{Chars: min(exploreChars, s.cfg.ReadBytes)})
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
// ls of a directory of Go code its files with their declarations, after a grep of a name (or a
// word) where it is defined and who uses it, each once a task and maxCodeHints at most: what
// explore would tell, in the commands every model already runs (agentbench's scrum track,
// 2026-12-28: FrogNano-4B ran grep 272 times and explore 15, Gemma 4 E4B ls 41 times and
// asked explore for directories). Without it, when explore is offered, a grep of a name is
// followed by a hint to call explore (grepHint).
func (s *Session) codeHints(command string) string {
	if !s.cfg.CodeHints {
		return s.grepHint(command)
	}
	g := s.codeGraph()
	if g == nil {
		return ""
	}
	if s.hinted == nil {
		s.hinted = map[string]bool{}
	}
	var sb strings.Builder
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
