package codegraph

import (
	"os"
	"path"
	"path/filepath"
	"strings"
	"unicode"
	"unicode/utf8"
)

// pyLang parses Python with a lexer of its own (strings with their prefixes and triple quotes,
// comments, the indentation of logical lines): the top-level def and class, a class's methods,
// the top-level assignments, and the tests of test files (test_* functions, the test* methods of
// Test* classes). Imports (import a.b as c, from .x import f) name the project's modules.
type pyLang struct{}

func (pyLang) match(rel string) bool { return strings.HasSuffix(rel, ".py") }

// pyModule says that one of the modules is a file or a package of the project (on the disk: the
// files are read in no order).
func (g *Graph) pyModule(mods []string) bool {
	for _, m := range mods {
		for _, f := range []string{m + ".py", m + "/__init__.py"} {
			if st, err := os.Stat(filepath.Join(g.root, filepath.FromSlash(f))); err == nil && !st.IsDir() {
				return true
			}
		}
	}
	return false
}

// ptok is a token of Python with the indentation of its logical line.
type ptok struct {
	kind   byte // 'i' identifier, 's' string, 'n' number, 'p' punctuation
	text   string
	line   int
	indent int
	first  bool // the first token of its logical line
}

// pyLex splits Python into tokens.
func pyLex(src []byte) []ptok {
	var out []ptok
	line, depth, indent := 1, 0, 0
	bol := true // at the beginning of a line, outside brackets
	first := false
	n := len(src)
	i := 0
	emit := func(kind byte, text string) {
		out = append(out, ptok{kind: kind, text: text, line: line, indent: indent, first: first})
		first = false
	}
	for i < n {
		c := src[i]
		if bol {
			// the indentation of a line: blank and comment lines have none
			w, j := 0, i
			for j < n && (src[j] == ' ' || src[j] == '\t') {
				if src[j] == '\t' {
					w += 8 - w%8
				} else {
					w++
				}
				j++
			}
			if j < n && src[j] != '\n' && src[j] != '#' && src[j] != '\r' {
				indent, first = w, true
			}
			bol = false
			i = j
			continue
		}
		switch {
		case c == '\n':
			line++
			i++
			if depth == 0 && !(len(out) > 0 && out[len(out)-1].text == "\\") {
				bol = true
			}
		case c == ' ' || c == '\t' || c == '\r':
			i++
		case c == '\\' && i+1 < n && src[i+1] == '\n':
			line++
			i += 2
		case c == '#':
			for i < n && src[i] != '\n' {
				i++
			}
		case c == '"' || c == '\'' || ((c == 'r' || c == 'b' || c == 'f' || c == 'u' || c == 'R' || c == 'B' || c == 'F' || c == 'U') && pyStringAt(src, i)):
			for i < n && src[i] != '"' && src[i] != '\'' {
				i++ // the prefix
			}
			q := src[i]
			triple := i+2 < n && src[i+1] == q && src[i+2] == q
			startLine := line
			if triple {
				i += 3
				j := i
				for i+2 < n && !(src[i] == q && src[i+1] == q && src[i+2] == q) {
					if src[i] == '\\' {
						i++
					} else if src[i] == '\n' {
						line++
					}
					i++
				}
				text := string(src[j:min(i, n)])
				i += 3
				t := ptok{kind: 's', text: text, line: startLine, indent: indent, first: first}
				out = append(out, t)
				first = false
				continue
			}
			i++
			j := i
			for i < n && src[i] != q && src[i] != '\n' {
				if src[i] == '\\' {
					i++
				}
				i++
			}
			emit('s', string(src[j:min(i, n)]))
			i++
		case c >= '0' && c <= '9':
			j := i
			for i < n && (isIdentByte(src[i]) || src[i] == '.') {
				i++
			}
			emit('n', string(src[j:i]))
		case c == '_' || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c >= utf8.RuneSelf:
			j := i
			for i < n {
				r, size := utf8.DecodeRune(src[i:])
				if !(r == '_' || unicode.IsLetter(r) || unicode.IsDigit(r)) {
					break
				}
				i += size
			}
			if i == j {
				i++
				continue
			}
			emit('i', string(src[j:i]))
		default:
			i++
			switch c {
			case '(', '[', '{':
				depth++
			case ')', ']', '}':
				if depth > 0 {
					depth--
				}
			}
			emit('p', string(c))
		}
	}
	return out
}

// pyStringAt says that a string with a prefix (r"", b”, f"""...""", rb”) begins at i.
func pyStringAt(src []byte, i int) bool {
	if i > 0 && (isIdentByte(src[i-1]) || src[i-1] >= utf8.RuneSelf) {
		return false
	}
	for j := i; j < len(src) && j < i+3; j++ {
		switch src[j] {
		case '"', '\'':
			return j > i
		case 'r', 'b', 'f', 'u', 'R', 'B', 'F', 'U':
		default:
			return false
		}
	}
	return false
}

// pyKeywords are the words that are not names of the code.
var pyKeywords = map[string]bool{"def": true, "class": true, "return": true, "if": true, "elif": true, "else": true,
	"for": true, "while": true, "in": true, "not": true, "and": true, "or": true, "is": true, "import": true,
	"from": true, "as": true, "with": true, "try": true, "except": true, "finally": true, "raise": true,
	"pass": true, "break": true, "continue": true, "lambda": true, "yield": true, "await": true, "async": true,
	"global": true, "nonlocal": true, "assert": true, "del": true, "None": true, "True": true, "False": true,
	"self": true, "cls": true, "print": true, "len": true, "range": true, "super": true, "isinstance": true,
	"str": true, "int": true, "float": true, "list": true, "dict": true, "set": true, "tuple": true, "open": true,
	"enumerate": true, "zip": true, "sorted": true, "min": true, "max": true, "sum": true, "any": true, "all": true}

func (pyLang) parse(g *Graph, rel string, src []byte) (*file, error) {
	toks := pyLex(src)
	mod := moduleOf(rel, ".py")
	pkgDir := path.Dir(rel) // the package the file is in, for relative imports
	pkgName := path.Base(mod)
	test := TestFile(rel)
	f := &file{}
	is := func(i int, text string) bool { return i < len(toks) && toks[i].text == text && toks[i].kind != 's' }
	ident := func(i int) bool { return i < len(toks) && toks[i].kind == 'i' }
	// lineEnd is the index past the last token of the logical line that begins at i
	lineEnd := func(i int) int {
		j := i + 1
		for j < len(toks) && !toks[j].first {
			j++
		}
		return j
	}
	// blockEnd is the index past the block of the statement that begins at i (its lines that are
	// indented deeper than it)
	blockEnd := func(i int) int {
		in := toks[i].indent
		j := lineEnd(i)
		for j < len(toks) && !(toks[j].first && toks[j].indent <= in) {
			j++
		}
		return j
	}
	sig := func(from, to int) string {
		var sb strings.Builder
		for j := from; j < to && j < len(toks); j++ {
			t := toks[j]
			if t.text == ":" && (j+1 == to || toks[j+1].first) {
				break
			}
			if sb.Len() > 0 && (t.kind == 'i' || t.kind == 'n') && isIdentByte(sb.String()[sb.Len()-1]) {
				sb.WriteByte(' ')
			}
			if t.kind == 's' {
				sb.WriteString(`"` + cut(t.text, 30) + `"`)
			} else {
				sb.WriteString(t.text)
			}
			if t.text == "," || (t.text == ":" && j+1 < to) || t.text == ">" {
				sb.WriteByte(' ')
			}
		}
		return cut(strings.TrimSpace(sb.String()), 200)
	}
	docOf := func(bodyStart int) string { // the docstring: the first statement of a body, a string
		if bodyStart < len(toks) && toks[bodyStart].first && toks[bodyStart].kind == 's' {
			return firstSentenceOf(toks[bodyStart].text)
		}
		return ""
	}
	type span struct{ from, to, sym int }
	var spans []span
	add := func(s Symbol, from, to int) {
		s.Pkg, s.Package, s.File = mod, pkgName, rel
		s.Line = toks[from].line
		s.End = toks[min(to, len(toks))-1].line
		if !strings.HasPrefix(s.Name, "_") || strings.HasPrefix(s.Name, "__") && strings.HasSuffix(s.Name, "__") {
			s.Exported = true
		}
		f.syms = append(f.syms, s)
		spans = append(spans, span{from, to, len(f.syms) - 1})
	}
	imports := map[string]jsImport{}
	addImport := func(local, name string, cands []string) {
		imports[local] = jsImport{name: name, cands: cands}
		f.imps = append(f.imps, cands)
	}
	// modCands are the modules a dotted name may be (relative to the root, then under src/), or a
	// relative one's (dots, then the name) of the file's package
	modCands := func(dots int, name string) []string {
		p := strings.ReplaceAll(name, ".", "/")
		if dots > 0 {
			base := pkgDir
			for k := 1; k < dots; k++ {
				base = path.Dir(base)
			}
			return []string{path.Clean(path.Join(base, p))}
		}
		return []string{p, path.Join("src", p)}
	}
	for i := 0; i < len(toks); i++ {
		t := toks[i]
		if !t.first {
			continue
		}
		// decorators: their line belongs to the next definition
		start := i
		for is(i, "@") {
			i = lineEnd(i)
		}
		if i >= len(toks) {
			break
		}
		t = toks[i]
		switch {
		case t.indent == 0 && (is(i, "def") || is(i, "async") && is(i+1, "def")):
			j := i
			if is(j, "async") {
				j++
			}
			if !ident(j + 1) {
				continue
			}
			end := blockEnd(i)
			name := toks[j+1].text
			add(Symbol{Name: name, Kind: Func, Sig: sig(i, lineEnd(i)), Doc: docOf(lineEnd(i)), Test: test && strings.HasPrefix(name, "test")}, start, end)
			i = end - 1
		case t.indent == 0 && is(i, "class") && ident(i+1):
			end := blockEnd(i)
			name := toks[i+1].text
			add(Symbol{Name: name, Kind: Type, Sig: sig(i, lineEnd(i)), Doc: docOf(lineEnd(i))}, start, end)
			// the methods: the defs of the class's body at its first indentation
			body := lineEnd(i)
			if body < end {
				in := toks[body].indent
				for k := body; k < end; k++ {
					if !toks[k].first || toks[k].indent != in {
						continue
					}
					ms := k
					for is(k, "@") {
						k = lineEnd(k)
					}
					d := k
					if is(d, "async") {
						d++
					}
					if !is(d, "def") || !ident(d+1) || toks[k].indent != in {
						continue
					}
					mend := blockEnd(k)
					mname := toks[d+1].text
					add(Symbol{Name: mname, Recv: name, Kind: Method, Sig: name + "." + sig(d+1, lineEnd(k)), Doc: docOf(lineEnd(k)),
						Test: test && strings.HasPrefix(name, "Test") && strings.HasPrefix(mname, "test")}, ms, mend)
					k = mend - 1
				}
			}
			i = end - 1
		case t.indent == 0 && is(i, "import"):
			// import a.b.c [as d], e
			end := lineEnd(i)
			for k := i + 1; k < end; k++ {
				if !ident(k) {
					continue
				}
				name := toks[k].text
				for is(k+1, ".") && ident(k+2) {
					name += "." + toks[k+2].text
					k += 2
				}
				local := name
				if is(k+1, "as") && ident(k+2) {
					local = toks[k+2].text
					k += 2
				}
				addImport(local, "*", modCands(0, name))
			}
			i = end - 1
		case t.indent == 0 && is(i, "from"):
			// from [.]a.b import c [as d], e
			end := lineEnd(i)
			k := i + 1
			dots := 0
			for is(k, ".") {
				dots++
				k++
			}
			from := ""
			for ident(k) && !is(k, "import") {
				from += toks[k].text
				if is(k+1, ".") {
					from += "."
					k++
				}
				k++
			}
			if !is(k, "import") {
				i = end - 1
				continue
			}
			for k++; k < end; k++ {
				if !ident(k) {
					continue
				}
				name, local := toks[k].text, toks[k].text
				if is(k+1, "as") && ident(k+2) {
					local = toks[k+2].text
					k += 2
				}
				// a name of the module, or a module of the package (from . import utils)
				sub := from
				if sub != "" {
					sub += "."
				}
				if mods := modCands(dots, sub+name); g.pyModule(mods) {
					addImport(local, "*", mods)
					continue
				}
				if from == "" && dots > 0 {
					addImport(local, "*", modCands(dots, name))
					continue
				}
				addImport(local, name, modCands(dots, from))
			}
			i = end - 1
		case t.indent == 0 && ident(i) && is(i+1, "=") && !pyKeywords[t.text]:
			end := blockEnd(i)
			kind := Var
			if strings.ToUpper(t.text) == t.text {
				kind = Const
			}
			add(Symbol{Name: t.text, Kind: kind, Sig: cut(sig(i, i+3), 100)}, start, end)
			i = end - 1
		}
	}
	// the uses, in the innermost declaration (a method's in its own)
	top := map[string]bool{}
	for _, s := range f.syms {
		if s.Recv == "" && !s.Test {
			top[s.Name] = true
		}
	}
	owner := make([]int, len(toks))
	cls := make([]string, len(toks))
	for k := range owner {
		owner[k] = -1
	}
	for _, sp := range spans {
		s := f.syms[sp.sym]
		for k := sp.from; k < sp.to && k < len(toks); k++ {
			owner[k] = sp.sym
			switch {
			case s.Recv != "":
				cls[k] = s.Recv
			case s.Kind == Type:
				cls[k] = s.Name
			}
		}
	}
	vars := map[int]map[string]string{} // by symbol: the classes its names were made of (x = C())
	for k := 0; k < len(toks); k++ {
		o := owner[k]
		if o < 0 || toks[k].kind != 'i' {
			continue
		}
		t := toks[k]
		if k > 0 && is(k-1, ".") {
			if k >= 2 && is(k-2, ")") && is(k+1, "(") { // a method of a call's result: Board(3).move()
				f.refs = append(f.refs, ref{from: o, line: t.line, name: t.text, method: true, call: true})
			}
			continue
		}
		if k > 0 && (is(k-1, "def") || is(k-1, "class")) {
			continue // the name a definition makes
		}
		call := is(k+1, "(")
		switch {
		case (t.text == "self" || t.text == "cls") && is(k+1, ".") && ident(k+2):
			if is(k+3, "(") && cls[k] != "" {
				f.refs = append(f.refs, ref{from: o, line: t.line, name: toks[k+2].text, method: true, recv: cls[k], call: true})
			}
		case is(k+1, ".") && ident(k+2):
			// a module's name (pkg.mod.f), a variable's method (x.m()), else a method call
			name := t.text
			j := k
			for is(j+1, ".") && ident(j+2) {
				if im, ok := imports[name]; ok && im.name == "*" && is(j+3, "(") || ok && im.name == "*" && !is(j+3, ".") {
					f.refs = append(f.refs, ref{from: o, line: t.line, name: toks[j+2].text, imp: im.cands, call: is(j+3, "(")})
					break
				}
				name += "." + toks[j+2].text
				j += 2
			}
			if _, ok := imports[strings.Split(name, ".")[0]]; !ok && is(k+3, "(") {
				recv := ""
				if vars[o] != nil {
					recv = vars[o][t.text]
				}
				f.refs = append(f.refs, ref{from: o, line: t.line, name: toks[k+2].text, method: true, recv: recv, call: true})
			}
			if im, ok := imports[t.text]; ok && im.name != "*" {
				f.refs = append(f.refs, ref{from: o, line: t.line, name: im.name, imp: im.cands})
			} else if top[t.text] {
				f.refs = append(f.refs, ref{from: o, line: t.line, name: t.text, pkg: mod, local: true})
			}
		case pyKeywords[t.text]:
		default:
			if call && k >= 2 && is(k-1, "=") && ident(k-2) && toks[k-2].first {
				if vars[o] == nil {
					vars[o] = map[string]string{}
				}
				vars[o][toks[k-2].text] = t.text // x = C(): x is a C
			}
			if im, ok := imports[t.text]; ok && im.name != "*" {
				f.refs = append(f.refs, ref{from: o, line: t.line, name: im.name, imp: im.cands, call: call})
			} else if top[t.text] && !(is(k+1, "=") && t.first) {
				f.refs = append(f.refs, ref{from: o, line: t.line, name: t.text, pkg: mod, local: true, call: call})
			}
		}
	}
	f.refs = slicesDeleteSelf(f)
	return f, nil
}
