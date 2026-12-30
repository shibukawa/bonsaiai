package codegraph

import (
	"fmt"
	"os"
	"path"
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
	// Within narrows the answer to a directory or a file (relative; its path's end will do:
	// api/items for scrum/api/items.py): gpt-oss-20b passed explore such a path almost every
	// call. "" for the whole project.
	Within string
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

// Explore answers a query of the agent's explore tool, as small models ask it: names of the
// code (a function, a type, Type.Method, pkg.Name), a file's or a directory's path, or words
// ("close sprint": CloseSprint). The best match is shown with its source, where it is, who uses
// it, what it uses and its tests; the others that match are listed after it. A directory is
// its files with their declarations (Outline). The files are read again first when they
// changed. It returns the answer and the files whose lines it shows (relative, with slashes).
//
// agentbench's scrum track (2026-12-28): of Gemma 4 E4B's 64 calls, 25 found nothing (a
// directory, "close sprint" for CloseSprint) and 20 were a list to name one of, which cost a
// round each.
func (g *Graph) Explore(query string, o ExploreOptions) (string, []string) {
	o.defaults()
	g.Refresh()
	q := strings.TrimSpace(query)
	within := ""
	if w := strings.TrimSpace(o.Within); w != "" && w != "." {
		rel, _, ok := g.resolvePath(w)
		if !ok {
			return fmt.Sprintf("There is no code at %s. %s", w, g.packages(".", 600)), nil
		}
		within = rel
		if q == "" {
			q = rel // its outline
		}
	}
	if rel, dir, ok := g.resolvePath(q); ok {
		if dir {
			out := g.Outline(rel, o.Chars-120)
			return out + "\nexplore NAME shows one's source, what uses it and its tests.", nil
		}
		return g.fileOutline(rel, o.Chars), nil
	}
	in := func(s *Symbol) bool { return within == "" || s.File == within || strings.HasPrefix(s.File, within+"/") }
	// a keyword before a name (class Sprint, def move, function shift): the name, of that kind
	var kinds []Kind
	for kw, ks := range queryKeywords {
		if rest, ok := strings.CutPrefix(q, kw+" "); ok && strings.TrimSpace(rest) != "" {
			q, kinds = strings.TrimSpace(rest), ks
			break
		}
	}
	terms := strings.FieldsFunc(q, func(r rune) bool { return r == ',' || r == ' ' || r == '\n' || r == '\t' || r == ';' })
	var found []*Symbol
	exact := true // every term a name of the code
	for _, t := range terms {
		syms := g.Lookup(t)
		if len(syms) == 0 {
			exact = false
		}
		for _, s := range syms {
			if !slices.Contains(found, s) {
				found = append(found, s)
			}
		}
	}
	g.rank(found)
	if len(terms) > 1 {
		// a phrase of a name's words (board move: Board.Move, not Board): those first
		var whole []*Symbol
		for _, s := range g.search(terms, 5) {
			if nameHasAll(s, terms) {
				whole = append(whole, s)
			}
		}
		found = append(whole, slices.DeleteFunc(found, func(s *Symbol) bool { return slices.Contains(whole, s) })...)
	}
	if !exact || len(found) == 0 {
		// words, or names with words: the symbols the whole query's words name best first
		hits := g.search(terms, 10)
		for _, s := range found {
			if !slices.Contains(hits, s) {
				hits = append(hits, s)
			}
		}
		found = hits
	}
	found = slices.DeleteFunc(found, func(s *Symbol) bool { return !in(s) })
	if len(kinds) > 0 {
		// the kind the keyword says first
		slices.SortStableFunc(found, func(a, b *Symbol) int {
			ka, kb := slices.Contains(kinds, a.Kind), slices.Contains(kinds, b.Kind)
			switch {
			case ka && !kb:
				return -1
			case kb && !ka:
				return 1
			}
			return 0
		})
	}
	// a route, a message, a word of a string: the lines of the code that have it (POST
	// /api/items/{id}/comments: the route's line), first when the query looks like one
	var lines []lineHit
	if len(found) == 0 || routeLike(q) {
		lines = g.grepLines(q, within, 8)
	}
	if len(found) == 0 && len(lines) == 0 {
		return fmt.Sprintf("No code here matches %q. %s", q, g.packages(".", 600)), nil
	}
	var sb strings.Builder
	if len(lines) > 0 {
		sb.WriteString("Lines of the code with those words:\n")
		for _, h := range lines {
			sb.WriteString("  " + h.String() + "\n")
		}
		if len(found) == 0 {
			sb.WriteString("explore NAME shows a name's source, what uses it and its tests.")
			return sb.String(), nil
		}
		sb.WriteString("\n")
	}
	best := found[0]
	g.describe(&sb, best, o, o.Chars)
	shown := []string{best.File}
	if len(found) > 1 {
		sb.WriteString("Also matching (explore NAME for its code):\n")
		for _, s := range found[1:min(len(found), 9)] {
			if sb.Len() > o.Chars-150 {
				break
			}
			sb.WriteString("  " + s.Qual() + " " + g.oneLiner(s) + "\n")
		}
	}
	out := strings.TrimRight(sb.String(), "\n")
	if r := []rune(out); len(r) > o.Chars {
		out = string(r[:o.Chars]) + "\n[...]"
	}
	return out, shown
}

// nameHasAll says that the symbol's name (with its receiver) has every word of the terms.
func nameHasAll(s *Symbol, terms []string) bool {
	name := splitName(s.Qual())
	for _, t := range terms {
		for _, w := range splitName(t) {
			if !stopWords[w] && !slices.ContainsFunc(name, func(n string) bool { return wordMatch(n, w) }) {
				return false
			}
		}
	}
	return true
}

// wordMatch says that a name's word is a query's word, or begins with it, or the other way round,
// when the shorter has 4 letters or more: sprint is Sprints's.
func wordMatch(n, w string) bool {
	if n == w {
		return true
	}
	if len(w) < 4 || len(n) < 4 {
		return false
	}
	return strings.HasPrefix(n, w) || strings.HasPrefix(w, n)
}

// rank orders symbols of one name: the code before its tests, functions and types before
// variables, the most used first.
func (g *Graph) rank(syms []*Symbol) {
	g.mu.Lock()
	defer g.mu.Unlock()
	score := func(s *Symbol) int {
		n := len(g.in[s])
		if s.Test || TestFile(s.File) {
			n -= 1000
		}
		if s.Kind == Var || s.Kind == Const {
			n -= 100
		}
		if s.Abstract {
			n -= 10
		}
		return n
	}
	slices.SortStableFunc(syms, func(a, b *Symbol) int { return score(b) - score(a) })
}

// resolvePath is the file or the directory of the code a query names: its path, or the end of
// one (api/items for scrum/api/items.py, service for internal/service) when one alone has it.
func (g *Graph) resolvePath(q string) (rel string, dir, ok bool) {
	q = strings.TrimSuffix(strings.TrimPrefix(strings.TrimSpace(q), "./"), "/")
	if q == "" || strings.ContainsAny(q, " ,(){}") {
		return "", false, false
	}
	if d, ok := g.dirOf(q); ok {
		return d, true, true
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.files[q] != nil {
		return q, false, true
	}
	if !strings.Contains(q, "/") && !strings.Contains(q, ".") {
		// one word: a directory of that name alone (service), not a file's name
		var dirs []string
		for rel := range g.files {
			for d := path.Dir(rel); d != "." && d != "/"; d = path.Dir(d) {
				if path.Base(d) == q && !slices.Contains(dirs, d) {
					dirs = append(dirs, d)
				}
			}
		}
		if len(dirs) == 1 {
			return dirs[0], true, true
		}
		return "", false, false
	}
	var files, dirs []string
	for rel := range g.files {
		stem := strings.TrimSuffix(rel, path.Ext(rel))
		if strings.HasSuffix(rel, "/"+q) || strings.HasSuffix(stem, "/"+q) || stem == q {
			files = append(files, rel)
		}
		if d := path.Dir(rel); strings.HasSuffix(d, "/"+q) && !slices.Contains(dirs, d) {
			dirs = append(dirs, d)
		}
	}
	if len(files) == 1 {
		return files[0], false, true
	}
	if len(files) == 0 && len(dirs) == 1 {
		return dirs[0], true, true
	}
	return "", false, false
}

// queryKeywords are the words a query may put before a name, and the kinds they say.
var queryKeywords = map[string][]Kind{"class": {Type}, "type": {Type}, "interface": {Type}, "struct": {Type},
	"enum": {Type}, "func": {Func, Method}, "def": {Func, Method}, "function": {Func, Method}, "async def": {Func, Method},
	"method": {Method}, "const": {Const, Var}, "var": {Var, Const}}

// routeLike says that a query is text of the code rather than a name: a route, a path with a
// method, a quoted string.
func routeLike(q string) bool {
	return strings.ContainsAny(q, "/{}'\"") || strings.HasPrefix(q, "GET ") || strings.HasPrefix(q, "POST ") ||
		strings.HasPrefix(q, "PATCH ") || strings.HasPrefix(q, "DELETE ") || strings.HasPrefix(q, "PUT ")
}

// lineHit is a line of the code that grepLines found.
type lineHit struct {
	file  string
	line  int
	text  string
	in    string // the declaration that holds it
	score int
}

func (h lineHit) String() string {
	s := fmt.Sprintf("%s:%d", h.file, h.line)
	if h.in != "" {
		s += " (in " + h.in + ")"
	}
	return s + ": " + cut(strings.TrimSpace(h.text), 120)
}

// grepLines finds the lines of the code (within a directory or a file, "" for all) that have the
// query as it is, or every word of it (the words of a route: api, items, comments), at most n,
// the exact ones first, then by file and line; tests after the code.
func (g *Graph) grepLines(q, within string, n int) []lineHit {
	low := strings.ToLower(strings.Trim(q, `"'`))
	var words []string
	for _, w := range splitName(q) {
		if len(w) > 1 && !stopWords[w] && !slices.Contains([]string{"get", "post", "patch", "delete", "put", "id"}, w) {
			words = append(words, w)
		}
	}
	if len(words) == 0 && low == "" {
		return nil
	}
	g.mu.Lock()
	rels := make([]string, 0, len(g.files))
	for rel := range g.files {
		if within == "" || rel == within || strings.HasPrefix(rel, within+"/") {
			rels = append(rels, rel)
		}
	}
	g.mu.Unlock()
	slices.Sort(rels)
	var hits []lineHit
	for _, rel := range rels {
		data, err := os.ReadFile(filepath.Join(g.root, filepath.FromSlash(rel)))
		if err != nil {
			continue
		}
		for i, l := range strings.Split(string(data), "\n") {
			ll := strings.ToLower(l)
			score := 0
			switch {
			case low != "" && strings.Contains(ll, low):
				score = 100
			case len(words) > 0:
				all := true
				for _, w := range words {
					if !strings.Contains(ll, w) {
						all = false
						break
					}
				}
				if all {
					score = 10 * len(words)
				}
			}
			if score == 0 {
				continue
			}
			if TestFile(rel) {
				score -= 5
			}
			hits = append(hits, lineHit{file: rel, line: i + 1, text: l, score: score})
		}
	}
	slices.SortStableFunc(hits, func(a, b lineHit) int { return b.score - a.score })
	hits = hits[:min(len(hits), n)]
	for i := range hits {
		if s := g.enclosing(hits[i].file, hits[i].line); s != nil {
			hits[i].in = s.Qual()
		}
	}
	return hits
}

// dirOf is the directory of the code a query names ("internal/service", "./internal/api/"),
// when it is one with Go files or packages beneath it.
func (g *Graph) dirOf(q string) (string, bool) {
	d := strings.TrimSuffix(strings.TrimPrefix(strings.TrimSpace(q), "./"), "/")
	if d == "" || strings.ContainsAny(d, " ,") || strings.HasSuffix(d, ".go") {
		return "", false
	}
	if d == "." {
		return ".", true
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	for rel := range g.files {
		if strings.HasPrefix(rel, d+"/") {
			return d, true
		}
	}
	return "", false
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
	words = slices.DeleteFunc(words, func(w string) bool { return stopWords[w] })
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
		score, inName := 0, 0
		for _, w := range words {
			switch {
			case slices.Contains(name, w):
				score += 3
				inName++
			case strings.Contains(strings.ToLower(s.Qual()), w) || slices.ContainsFunc(name, func(n string) bool { return len(w) > 3 && strings.HasPrefix(n, w) }):
				score += 2
				inName++
			case strings.Contains(doc, w):
				score++
			}
		}
		if inName == len(words) && len(words) > 1 {
			score += 3 // every word in its name: close sprint is CloseSprint
		}
		if score > 0 {
			if s.Test || TestFile(s.File) {
				score -= 5 // the code first, its tests and their helpers after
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

// stopWords are words of a query that name nothing.
var stopWords = map[string]bool{"the": true, "a": true, "an": true, "of": true, "in": true, "to": true, "and": true,
	"or": true, "for": true, "is": true, "on": true, "by": true, "with": true, "func": true, "function": true,
	"method": true, "type": true, "code": true, "go": true}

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
