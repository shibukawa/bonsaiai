package codegraph

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"unicode"
)

// ExploreOptions bound what Explore writes.
type ExploreOptions struct {
	// Chars is the most characters of the answer. Default 2500 (about 700 tokens): a little
	// more than the grep and the read it takes the place of.
	Chars int
	// Lines is the most lines of a symbol's source shown. Default 24.
	Lines int
	// Shown is the most symbols shown with their source; past it the rest are listed. Default 1.
	Shown int
	// Uses is the most uses, calls and tests listed of one symbol. Default 6.
	Uses int
}

func (o *ExploreOptions) defaults() {
	def := func(p *int, v int) {
		if *p <= 0 {
			*p = v
		}
	}
	def(&o.Chars, 2500)
	def(&o.Lines, 24)
	def(&o.Shown, 1)
	def(&o.Uses, 6)
}

// Explore answers a query of the agent's explore tool: names of the code (a function, a type,
// Type.Method, pkg.Name, a file's path), separated by spaces or commas, or words. For each name
// found, the symbol's source and where it is, who uses it, what it uses and its tests; for
// words, the symbols whose names or comments have them. The files are read again first when
// they changed. It returns the answer and the files whose lines it shows (relative, with
// slashes).
func (g *Graph) Explore(query string, o ExploreOptions) (string, []string) {
	o.defaults()
	g.Refresh()
	var found []*Symbol
	var missing []string
	terms := strings.FieldsFunc(query, func(r rune) bool { return r == ',' || r == ' ' || r == '\n' || r == '\t' || r == ';' })
	for _, t := range terms {
		syms := g.Lookup(t)
		if len(syms) == 0 {
			missing = append(missing, t)
			continue
		}
		for _, s := range syms {
			if !slices.Contains(found, s) {
				found = append(found, s)
			}
		}
	}
	var sb strings.Builder
	if len(found) == 0 {
		hits := g.search(terms, 10)
		if len(hits) == 0 {
			return fmt.Sprintf("No code here is named %s, and no name or comment has those words. Try another name, or bash with grep.", strings.Join(terms, " or ")), nil
		}
		fmt.Fprintf(&sb, "No code is named %s. Names and comments with those words:\n", strings.Join(terms, " or "))
		for _, s := range hits {
			sb.WriteString(g.oneLiner(s) + "\n")
		}
		sb.WriteString("Call explore with one of these names to see its code.")
		return sb.String(), nil
	}
	if len(missing) > 0 {
		fmt.Fprintf(&sb, "Nothing is named %s.\n", strings.Join(missing, ", "))
	}
	// a file's path, or a name many things have: list them, the source of none
	if len(found) > o.Shown*2 {
		fmt.Fprintf(&sb, "%d definitions match; name one (Type.Method, pkg.Name) to see its code:\n", len(found))
		for i, s := range found {
			if sb.Len() > o.Chars-200 {
				fmt.Fprintf(&sb, "[%d more]\n", len(found)-i)
				break
			}
			sb.WriteString(g.oneLiner(s) + "\n")
		}
		return strings.TrimRight(sb.String(), "\n"), nil
	}
	var shown []string
	for i, s := range found {
		if i >= o.Shown {
			sb.WriteString("Also (explore " + s.Qual() + "): " + g.oneLiner(s) + "\n")
			continue
		}
		if i > 0 {
			sb.WriteString("\n")
		}
		g.describe(&sb, s, o, o.Chars-sb.Len())
		if !slices.Contains(shown, s.File) {
			shown = append(shown, s.File)
		}
	}
	out := strings.TrimRight(sb.String(), "\n")
	if r := []rune(out); len(r) > o.Chars {
		out = string(r[:o.Chars]) + "\n[...]"
	}
	return out, shown
}

// describe writes a symbol: where it is, its source, its uses, its calls and its tests.
func (g *Graph) describe(sb *strings.Builder, s *Symbol, o ExploreOptions, chars int) {
	fmt.Fprintf(sb, "%s lines %d-%d, %s %s:\n", s.File, s.Line, s.End, s.Kind, s.Qual())
	src := g.source(s, o.Lines)
	if len(src) > chars/2 {
		src = g.source(s, o.Lines/3)
	}
	sb.WriteString(src)
	list := func(label string, items []string) {
		if len(items) == 0 {
			return
		}
		more := ""
		if len(items) > o.Uses {
			more = fmt.Sprintf(" and %d more", len(items)-o.Uses)
			items = items[:o.Uses]
		}
		sb.WriteString(label + ": " + strings.Join(items, "; ") + more + "\n")
	}
	var used []string
	uses, counts := g.Uses(s)
	for i, e := range uses {
		u := fmt.Sprintf("%s (%s:%d", e.From.In(s.Pkg), e.File, e.Line)
		if counts[i] > 1 {
			u += fmt.Sprintf(", %d times", counts[i])
		}
		used = append(used, u+")")
	}
	label := "Used by"
	if len(used) == 0 && s.Exported {
		sb.WriteString("Used by: nothing in this project\n")
	} else if len(used) == 0 && !s.Test {
		sb.WriteString("Used by: nothing\n")
	}
	list(label, used)
	var calls []string
	for _, e := range g.Calls(s) {
		calls = append(calls, e.To.In(s.Pkg))
	}
	list("Uses", calls)
	if !s.Test {
		var tests []string
		for _, t := range g.Tests(s) {
			tests = append(tests, fmt.Sprintf("%s (%s:%d)", t.Name, t.File, t.Line))
		}
		if len(tests) == 0 {
			sb.WriteString("Tests: none found\n")
		}
		list("Tests", tests)
	}
}

// source is the symbol's lines from its file, at most max of them, as read shows them (no
// numbers: a small model copies them into edit's old).
func (g *Graph) source(s *Symbol, max int) string {
	data, err := os.ReadFile(filepath.Join(g.root, filepath.FromSlash(s.File)))
	if err != nil {
		return ""
	}
	lines := strings.Split(string(data), "\n")
	from, to := s.Line, s.End
	// the comment above it
	for from > 1 && from-1 <= len(lines) && strings.HasPrefix(strings.TrimSpace(lines[from-2]), "//") && s.Line-from < 6 {
		from--
	}
	if to > len(lines) {
		to = len(lines)
	}
	var sb strings.Builder
	n := 0
	for i := from; i <= to; i++ {
		if n == max {
			fmt.Fprintf(&sb, "[%d more lines: read %s with offset %d]\n", to-i+1, s.File, i)
			break
		}
		sb.WriteString(lines[i-1] + "\n")
		n++
	}
	return sb.String()
}

// oneLiner is a symbol in one line: where, and its declaration.
func (g *Graph) oneLiner(s *Symbol) string {
	l := fmt.Sprintf("%s:%d %s", s.File, s.Line, s.Sig)
	if s.Doc != "" {
		l += " // " + cut(s.Doc, 80)
	}
	return l
}

// search finds the symbols whose names (split at their capitals), files or comments have the
// words, those with the most first, the code before its tests.
func (g *Graph) search(terms []string, n int) []*Symbol {
	var words []string
	for _, t := range terms {
		for _, w := range splitName(t) {
			if len(w) > 1 {
				words = append(words, w)
			}
		}
	}
	if len(words) == 0 {
		return nil
	}
	type hit struct {
		s     *Symbol
		score int
	}
	var hits []hit
	for _, s := range g.Symbols() {
		name := splitName(s.Qual() + " " + s.File)
		doc := strings.ToLower(s.Doc)
		score := 0
		for _, w := range words {
			switch {
			case slices.Contains(name, w):
				score += 3
			case strings.Contains(strings.ToLower(s.Qual()), w):
				score += 2
			case strings.Contains(doc, w):
				score++
			}
		}
		if score > 0 {
			if s.Test {
				score-- // the code first, its tests after
			}
			hits = append(hits, hit{s, score})
		}
	}
	slices.SortStableFunc(hits, func(a, b hit) int { return b.score - a.score })
	var out []*Symbol
	for i := 0; i < len(hits) && i < n; i++ {
		out = append(out, hits[i].s)
	}
	return out
}

// splitName splits a name into its words in lower case: HTTPServer.ServeHTTP is http, server,
// serve, http; read_file is read, file.
func splitName(s string) []string {
	var words []string
	var cur []rune
	flush := func() {
		if len(cur) > 0 {
			words = append(words, strings.ToLower(string(cur)))
			cur = cur[:0]
		}
	}
	rs := []rune(s)
	for i, r := range rs {
		switch {
		case !unicode.IsLetter(r) && !unicode.IsDigit(r):
			flush()
		case unicode.IsUpper(r) && len(cur) > 0 && (unicode.IsLower(cur[len(cur)-1]) ||
			(i+1 < len(rs) && unicode.IsLower(rs[i+1]))):
			flush()
			cur = append(cur, r)
		default:
			cur = append(cur, r)
		}
	}
	flush()
	return words
}
