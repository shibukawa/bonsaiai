package codegraph

import (
	"path"
	"strings"
	"unicode"
	"unicode/utf8"
)

// jsLang parses JavaScript and TypeScript with a lexer of its own (strings, template literals,
// comments, regular expressions) and the declarations' shapes, without types: function f(),
// class C { m() }, const f = () => {}, export forms, and the tests of test() and it(). Imports
// (import ... from './x', require('./x')) name the project's modules, by their paths.
type jsLang struct{}

// jsExts are the extensions of JavaScript and TypeScript, longest first.
var jsExts = []string{".mjs", ".cjs", ".jsx", ".tsx", ".mts", ".cts", ".js", ".ts"}

// jsExt is a file name's JavaScript or TypeScript extension ("" for another file, a declaration
// file and a minified one).
func jsExt(base string) string {
	if strings.HasSuffix(base, ".d.ts") || strings.Contains(base, ".min.") {
		return ""
	}
	for _, e := range jsExts {
		if strings.HasSuffix(base, e) {
			return e
		}
	}
	return ""
}

func (jsLang) match(rel string) bool { return jsExt(path.Base(rel)) != "" }

// moduleOf is a JavaScript or Python file's module: its path without the extension, the
// directory for index.js and __init__.py.
func moduleOf(rel, ext string) string {
	m := strings.TrimSuffix(rel, ext)
	if b := path.Base(m); b == "index" || b == "__init__" {
		return path.Dir(m)
	}
	return m
}

// jtok is a token of JavaScript: an identifier (or keyword), a string's text, a number or a
// punctuation mark.
type jtok struct {
	kind byte // 'i' identifier, 's' string, 'n' number, 'p' punctuation
	text string
	line int
	// doc is the comment right above the token's line (for a declaration's doc)
	doc string
}

// jsLex splits JavaScript into tokens. A slash after a value (a name, a number, ")", "]", "}")
// divides, else it opens a regular expression; a template literal's ${...} is lexed as code.
func jsLex(src []byte) []jtok {
	var out []jtok
	line := 1
	doc, docLine := "", 0
	braces := []int{} // the brace depth at each open ${ of a template literal
	depth := 0
	i := 0
	n := len(src)
	value := func() bool { // the last token ends a value: a slash after it divides
		if len(out) == 0 {
			return false
		}
		t := out[len(out)-1]
		switch t.kind {
		case 'i':
			switch t.text {
			case "return", "typeof", "case", "do", "else", "in", "of", "new", "delete", "void", "throw", "yield", "await", "instanceof":
				return false
			}
			return true
		case 'n', 's':
			return true
		}
		return t.text == ")" || t.text == "]" || t.text == "}"
	}
	emit := func(kind byte, text string) {
		t := jtok{kind: kind, text: text, line: line}
		if docLine == line-1 || docLine == line {
			t.doc = doc
		}
		out = append(out, t)
	}
	var template func()
	template = func() { // after a backquote: to its end, the code of ${...} as tokens
		for i < n {
			c := src[i]
			switch {
			case c == '\\':
				i += 2
			case c == '`':
				i++
				emit('s', "`")
				return
			case c == '$' && i+1 < n && src[i+1] == '{':
				i += 2
				braces = append(braces, depth)
				depth++
				return // back to code; the closing } returns here
			default:
				if c == '\n' {
					line++
				}
				i++
			}
		}
	}
	for i < n {
		c := src[i]
		switch {
		case c == '\n':
			line++
			i++
		case c == ' ' || c == '\t' || c == '\r':
			i++
		case c == '/' && i+1 < n && src[i+1] == '/':
			j := i
			for i < n && src[i] != '\n' {
				i++
			}
			text := strings.TrimSpace(strings.TrimPrefix(string(src[j:i]), "//"))
			if docLine == line-1 && doc != "" {
				doc += " " + text
			} else {
				doc = text
			}
			docLine = line
		case c == '/' && i+1 < n && src[i+1] == '*':
			j := i
			i += 2
			for i+1 < n && !(src[i] == '*' && src[i+1] == '/') {
				if src[i] == '\n' {
					line++
				}
				i++
			}
			i += 2
			text := string(src[j:min(i, n)])
			text = strings.TrimSuffix(strings.TrimPrefix(strings.TrimPrefix(text, "/**"), "/*"), "*/")
			var lines []string
			for _, l := range strings.Split(text, "\n") {
				if l = strings.TrimSpace(strings.TrimPrefix(strings.TrimSpace(l), "*")); l != "" && !strings.HasPrefix(l, "@") {
					lines = append(lines, l)
				}
			}
			doc, docLine = strings.Join(lines, " "), line
		case c == '"' || c == '\'':
			j := i + 1
			i++
			for i < n && src[i] != c && src[i] != '\n' {
				if src[i] == '\\' {
					i++
				}
				i++
			}
			emit('s', string(src[j:min(i, n)]))
			i++
		case c == '`':
			i++
			template()
		case c == '/' && !value():
			i++
			class := false
			for i < n && src[i] != '\n' {
				if src[i] == '\\' {
					i += 2
					continue
				}
				if src[i] == '[' {
					class = true
				} else if src[i] == ']' {
					class = false
				} else if src[i] == '/' && !class {
					break
				}
				i++
			}
			i++
			for i < n && (src[i] >= 'a' && src[i] <= 'z') {
				i++
			}
			emit('s', "/regexp/")
		case c >= '0' && c <= '9':
			j := i
			for i < n && (isIdentByte(src[i]) || src[i] == '.') {
				i++
			}
			emit('n', string(src[j:i]))
		case isIdentByte(c) || c >= utf8.RuneSelf:
			j := i
			for i < n {
				r, size := utf8.DecodeRune(src[i:])
				if !(r == '$' || r == '_' || unicode.IsLetter(r) || unicode.IsDigit(r)) {
					break
				}
				i += size
			}
			if i == j { // a byte that is no letter
				i++
				continue
			}
			emit('i', string(src[j:i]))
		default:
			i++
			switch c {
			case '{':
				depth++
			case '}':
				depth--
				if len(braces) > 0 && braces[len(braces)-1] == depth {
					braces = braces[:len(braces)-1]
					template() // the rest of the template literal
					continue
				}
			case '=':
				if i < n && src[i] == '>' {
					i++
					emit('p', "=>")
					continue
				}
			case '?':
				if i < n && src[i] == '.' {
					i++
					emit('p', ".")
					continue
				}
			}
			emit('p', string(c))
		}
	}
	return out
}

func isIdentByte(c byte) bool {
	return c == '_' || c == '$' || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')
}

// jsKeywords are the words that are not names of the code.
var jsKeywords = map[string]bool{"if": true, "for": true, "while": true, "switch": true, "catch": true, "return": true,
	"function": true, "typeof": true, "new": true, "await": true, "yield": true, "async": true, "super": true,
	"import": true, "export": true, "const": true, "let": true, "var": true, "class": true, "this": true,
	"throw": true, "delete": true, "void": true, "in": true, "of": true, "instanceof": true, "else": true,
	"do": true, "case": true, "default": true, "break": true, "continue": true, "try": true, "finally": true,
	"true": true, "false": true, "null": true, "undefined": true, "static": true, "get": true, "set": true,
	"extends": true, "implements": true, "interface": true, "type": true, "enum": true, "from": true, "as": true,
	"public": true, "private": true, "protected": true, "readonly": true, "abstract": true, "declare": true,
	"constructor": false, "require": true, "module": true, "exports": true, "console": true, "Object": true,
	"Array": true, "JSON": true, "Math": true, "Promise": true, "String": true, "Number": true, "Error": true,
	"document": true, "window": true}

// jsDecl is a declaration's tokens: from, to (the index past its last), the symbol's index, and
// the class of a method's.
type jsDecl struct {
	from, to, sym int
	class         string
}

func (jsLang) parse(g *Graph, rel string, src []byte) (*file, error) {
	toks := jsLex(src)
	ext := jsExt(path.Base(rel))
	mod := moduleOf(rel, ext)
	pkgName := path.Base(mod)
	test := TestFile(rel)
	f := &file{}
	var decls []jsDecl
	// match is the index of the token that closes the one at i ({, ( or [), or len(toks)
	match := func(i int) int {
		open := toks[i].text
		close := map[string]string{"{": "}", "(": ")", "[": "]"}[open]
		d := 0
		for j := i; j < len(toks); j++ {
			if toks[j].kind != 'p' {
				continue
			}
			switch toks[j].text {
			case open:
				d++
			case close:
				if d--; d == 0 {
					return j
				}
			}
		}
		return len(toks) - 1
	}
	is := func(i int, text string) bool { return i < len(toks) && toks[i].text == text && toks[i].kind != 's' }
	ident := func(i int) bool { return i < len(toks) && toks[i].kind == 'i' }
	sig := func(from, to int) string { // the tokens' text as one line
		var sb strings.Builder
		for j := from; j < to && j < len(toks); j++ {
			t := toks[j]
			if t.kind == 's' {
				sb.WriteString(`"` + t.text + `"`)
			} else {
				if sb.Len() > 0 && (t.kind == 'i' || t.kind == 'n') {
					last := sb.String()[sb.Len()-1]
					if isIdentByte(last) {
						sb.WriteByte(' ')
					}
				}
				sb.WriteString(t.text)
			}
			if t.text == "=>" || t.text == "," || t.text == ":" {
				sb.WriteByte(' ')
			}
		}
		return cut(strings.TrimSpace(sb.String()), 200)
	}
	add := func(s Symbol, from, to int, class string) {
		s.Pkg, s.Package, s.File = mod, pkgName, rel
		s.Line = toks[from].line
		s.End = toks[min(to, len(toks)-1)].line
		if s.Doc == "" {
			s.Doc = firstSentenceOf(toks[from].doc)
		}
		f.syms = append(f.syms, s)
		decls = append(decls, jsDecl{from: from, to: to + 1, sym: len(f.syms) - 1, class: class})
	}
	// body is the end of a function whose parameters open at i: past ( ... ) and a type, its { ... }
	body := func(i int) int {
		if !is(i, "(") {
			return i
		}
		j := match(i) + 1
		for j < len(toks) && !is(j, "{") && !is(j, ";") && !(toks[j].line > toks[i].line+3) {
			j++
		}
		if is(j, "{") {
			return match(j)
		}
		return j
	}
	// valueEnd is the end of an initializer at i: an arrow function's or a function's body, a
	// literal's closing bracket, else the end of its statement
	valueEnd := func(i int) int {
		d := 0
		for j := i; j < len(toks); j++ {
			if toks[j].kind == 'p' {
				switch toks[j].text {
				case "{", "(", "[":
					d++
				case "}", ")", "]":
					if d--; d < 0 {
						return j - 1
					}
					if d == 0 && toks[j].text == "}" && j+1 < len(toks) && toks[j+1].line > toks[j].line {
						return j
					}
				case ";":
					if d == 0 {
						return j
					}
				}
			}
			if d == 0 && j > i && j+1 < len(toks) && toks[j+1].line > toks[j].line && !strings.Contains("=+-*/&|?:.,(", toks[j].text) {
				if t := toks[j+1]; !(t.kind == 'p' && strings.Contains(".?:+-*/&|)]}", t.text)) {
					return j
				}
			}
		}
		return len(toks) - 1
	}
	imports := map[string]jsImport{} // the names the file imports
	addImport := func(local, name, from string) {
		cands := jsModuleCands(rel, from)
		if cands == nil {
			return
		}
		imports[local] = jsImport{name: name, cands: cands}
		f.imps = append(f.imps, cands)
	}
	depth := 0
	for i := 0; i < len(toks); i++ {
		t := toks[i]
		if t.kind == 'p' {
			switch t.text {
			case "{":
				depth++
			case "}":
				depth--
			}
			continue
		}
		if t.kind != 'i' {
			continue
		}
		// tests: test("name", () => ...) and it(...) at any depth of a test file
		if test && (t.text == "test" || t.text == "it") && is(i+1, "(") && i+2 < len(toks) && toks[i+2].kind == 's' {
			end := match(i + 1)
			add(Symbol{Name: toks[i+2].text, Kind: Func, Test: true, Sig: t.text + `("` + cut(toks[i+2].text, 100) + `")`}, i, end, "")
			i = end
			continue
		}
		if depth != 0 {
			continue
		}
		start := i
		exported := false
		if t.text == "export" {
			exported = true
			i++
			if is(i, "default") {
				i++
				if ident(i) && !jsKeywords[toks[i].text] && (is(i+1, ";") || i+1 < len(toks) && toks[i+1].line > toks[i].line) {
					f.defaultExport = toks[i].text // export default save;
					continue
				}
				if j := i; (is(j, "async") && is(j+1, "function") && ident(j+2)) || (is(j, "function") && ident(j+1)) || (is(j, "class") && ident(j+1)) {
					k := j + 1
					if is(j, "async") {
						k = j + 2
					}
					if is(k, "*") {
						k++
					}
					f.defaultExport = toks[k].text
				}
			}
		}
		switch {
		case t.text == "import":
			i = jsImportStmt(toks, i, addImport)
			continue
		case is(i, "async") && is(i+1, "function") || is(i, "function"):
			j := i
			if is(j, "async") {
				j++
			}
			j++
			if is(j, "*") {
				j++
			}
			if !ident(j) {
				continue
			}
			end := body(j + 1)
			add(Symbol{Name: toks[j].text, Kind: Func, Exported: exported, Sig: sig(start, bodyOpen(toks, j+1))}, start, end, "")
			i = end
		case is(i, "abstract") && is(i+1, "class") || is(i, "class"):
			j := i
			if is(j, "abstract") {
				j++
			}
			if !ident(j + 1) {
				continue
			}
			name := toks[j+1].text
			k := j + 2
			for k < len(toks) && !is(k, "{") {
				k++
			}
			if k >= len(toks) {
				continue
			}
			end := match(k)
			add(Symbol{Name: name, Kind: Type, Exported: exported, Sig: sig(start, k)}, start, end, "")
			jsMethods(toks, k, end, name, match, func(s Symbol, from, to int) {
				s.Recv = name
				add(s, from, to, name)
			}, body, sig)
			i = end
		case is(i, "interface") && ident(i+1), is(i, "enum") && ident(i+1):
			k := i + 2
			for k < len(toks) && !is(k, "{") {
				k++
			}
			end := match(min(k, len(toks)-1))
			add(Symbol{Name: toks[i+1].text, Kind: Type, Exported: exported, Sig: sig(start, k)}, start, end, "")
			i = end
		case is(i, "type") && ident(i+1) && (is(i+2, "=") || is(i+2, "<")):
			end := valueEnd(i + 2)
			add(Symbol{Name: toks[i+1].text, Kind: Type, Exported: exported, Sig: cut(sig(start, end+1), 120)}, start, end, "")
			i = end
		case (is(i, "const") || is(i, "let") || is(i, "var")) && ident(i+1):
			j := i + 1
			k := j + 1
			if is(k, ":") { // a type
				for k < len(toks) && !is(k, "=") && toks[k].line == toks[j].line {
					k++
				}
			}
			if !is(k, "=") {
				continue
			}
			// const x = require('./y') and const {a, b: c} = require('./y') are imports
			if is(k+1, "require") && is(k+2, "(") && k+3 < len(toks) && toks[k+3].kind == 's' {
				addImport(toks[j].text, "*", toks[k+3].text)
				i = k + 4
				continue
			}
			end := valueEnd(k + 1)
			kind := Var
			if is(i, "const") {
				kind = Const
			}
			v := k + 1
			if is(v, "async") {
				v++
			}
			if is(v, "function") || is(v, "(") && jsArrow(toks, v, match) || ident(v) && is(v+1, "=>") {
				kind = Func
			}
			s := Symbol{Name: toks[j].text, Kind: kind, Exported: exported}
			if kind == Func {
				s.Sig = sig(start, arrowBody(toks, v, match))
			} else {
				s.Sig = sig(start, k)
			}
			add(s, start, end, "")
			i = end
		case is(i, "const") && is(i+1, "{"):
			// const { a, b: c } = require('./y')
			close := match(i + 1)
			if is(close+1, "=") && is(close+2, "require") && close+4 < len(toks) && toks[close+4].kind == 's' {
				from := toks[close+4].text
				for j := i + 2; j < close; j++ {
					if !ident(j) {
						continue
					}
					if is(j+1, ":") && ident(j+2) {
						addImport(toks[j+2].text, toks[j].text, from)
						j += 2
					} else {
						addImport(toks[j].text, toks[j].text, from)
					}
				}
				i = close + 5
			}
		case (is(i, "module") && is(i+1, ".") && is(i+2, "exports") && is(i+3, ".") && ident(i+4) && is(i+5, "=")) ||
			(is(i, "exports") && is(i+1, ".") && ident(i+2) && is(i+3, "=")):
			j := i + 4
			if is(i, "exports") {
				j = i + 2
			}
			end := valueEnd(j + 2)
			add(Symbol{Name: toks[j].text, Kind: Func, Exported: true, Sig: sig(start, arrowBody(toks, j+2, match))}, start, end, "")
			i = end
		}
	}
	// the uses: in each declaration (a method's in its own, not its class's)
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
	for _, d := range decls { // in order: a class, then its methods over it
		for k := d.from; k < d.to && k < len(toks); k++ {
			owner[k] = d.sym
			cls[k] = d.class
			if f.syms[d.sym].Kind == Type && f.syms[d.sym].Recv == "" {
				cls[k] = f.syms[d.sym].Name
			}
		}
	}
	vars := map[int]map[string]string{} // by symbol: the classes its names were made of (x = new C())
	for k := 0; k < len(toks); k++ {
		o := owner[k]
		if o < 0 || toks[k].kind != 'i' {
			continue
		}
		t := toks[k]
		prevDot := k > 0 && is(k-1, ".")
		call := is(k+1, "(")
		switch {
		case prevDot && call && k >= 2 && is(k-2, ")"):
			// a method of a call's result: newBoard(3).move()
			f.refs = append(f.refs, ref{from: o, line: t.line, name: t.text, method: true, call: true})
			continue
		case prevDot:
			continue // the second name of a.b: seen with a
		case t.text == "new" && ident(k+1):
			if vars[o] == nil {
				vars[o] = map[string]string{}
			}
			if k >= 2 && is(k-1, "=") && ident(k-2) {
				vars[o][toks[k-2].text] = toks[k+1].text
			}
			continue
		case t.text == "this" && is(k+1, ".") && ident(k+2):
			if is(k+3, "(") && cls[k] != "" {
				f.refs = append(f.refs, ref{from: o, line: t.line, name: toks[k+2].text, method: true, recv: cls[k], call: true})
			}
			continue
		case jsKeywords[t.text]:
			continue
		case is(k+1, ".") && ident(k+2):
			name := toks[k+2].text
			if im, ok := imports[t.text]; ok && im.name == "*" {
				f.refs = append(f.refs, ref{from: o, line: t.line, name: name, imp: im.cands, call: is(k+3, "(")})
			} else if is(k+3, "(") {
				recv := ""
				if vars[o] != nil {
					recv = vars[o][t.text]
				}
				f.refs = append(f.refs, ref{from: o, line: t.line, name: name, method: true, recv: recv, call: true})
			}
			if im, ok := imports[t.text]; ok && im.name != "*" {
				f.refs = append(f.refs, ref{from: o, line: t.line, name: im.name, imp: im.cands})
			} else if top[t.text] {
				f.refs = append(f.refs, ref{from: o, line: t.line, name: t.text, pkg: mod, local: true})
			}
		default:
			if im, ok := imports[t.text]; ok && im.name != "*" {
				f.refs = append(f.refs, ref{from: o, line: t.line, name: im.name, imp: im.cands, call: call})
			} else if top[t.text] && !(k > 0 && is(k-1, "function")) && !(is(k+1, ":") && k > 0 && (is(k-1, "{") || is(k-1, ","))) {
				f.refs = append(f.refs, ref{from: o, line: t.line, name: t.text, pkg: mod, local: true, call: call})
			}
		}
	}
	// a symbol's use of itself (its name at its declaration) is no use
	f.refs = slicesDeleteSelf(f)
	return f, nil
}

// jsImport is a name a file imports: the exported name ("*" for the module itself, "default"
// for its default export) and the modules it may be of.
type jsImport struct {
	name  string
	cands []string
}

// jsModuleCands are the modules an import's path may name (relative to the root, without an
// extension): nil for a package's (react, @scope/x).
func jsModuleCands(rel, from string) []string {
	if !strings.HasPrefix(from, "./") && !strings.HasPrefix(from, "../") && !strings.HasPrefix(from, "/") {
		return nil
	}
	p := path.Clean(path.Join(path.Dir(rel), from))
	cands := []string{p}
	if e := jsExt(path.Base(p)); e != "" {
		cands = []string{strings.TrimSuffix(p, e)}
	} else if e := path.Ext(p); e == ".json" || e == ".css" {
		return nil
	}
	return cands
}

// jsImportStmt reads an import statement at i and returns the index of its last token.
func jsImportStmt(toks []jtok, i int, add func(local, name, from string)) int {
	j := i + 1
	if j < len(toks) && toks[j].text == "type" && toks[j].kind == 'i' {
		j++
	}
	type bind struct{ local, name string }
	var binds []bind
	for j < len(toks) && !(toks[j].kind == 'i' && toks[j].text == "from") && toks[j].kind != 's' {
		t := toks[j]
		switch {
		case t.kind == 'p' && t.text == "*":
			if j+2 < len(toks) && toks[j+1].text == "as" {
				binds = append(binds, bind{toks[j+2].text, "*"})
				j += 2
			}
		case t.kind == 'p' && t.text == "{":
			for j++; j < len(toks) && toks[j].text != "}"; j++ {
				if toks[j].kind != 'i' || toks[j].text == "type" {
					continue
				}
				name := toks[j].text
				local := name
				if j+2 < len(toks) && toks[j+1].text == "as" {
					local = toks[j+2].text
					j += 2
				}
				binds = append(binds, bind{local, name})
			}
		case t.kind == 'i':
			binds = append(binds, bind{t.text, "default"})
		}
		j++
	}
	if j < len(toks) && toks[j].kind == 'i' && toks[j].text == "from" {
		j++
	}
	if j < len(toks) && toks[j].kind == 's' {
		for _, b := range binds {
			add(b.local, b.name, toks[j].text)
		}
	}
	return j
}

// jsMethods finds the methods of a class whose body is the braces at open..close: name(...)
// { ... }, with its modifiers, and name = (...) => ..., at the body's top.
func jsMethods(toks []jtok, open, close int, class string, match func(int) int, add func(Symbol, int, int), body func(int) int, sig func(int, int) string) {
	mods := map[string]bool{"static": true, "async": true, "get": true, "set": true, "public": true, "private": true,
		"protected": true, "readonly": true, "override": true, "abstract": true, "declare": true}
	for i := open + 1; i < close; i++ {
		t := toks[i]
		if t.kind == 'p' && (t.text == "{" || t.text == "(" || t.text == "[") {
			i = match(i)
			continue
		}
		if t.kind != 'i' && !(t.kind == 'p' && t.text == "#") {
			continue
		}
		start := i
		for i < close && toks[i].kind == 'i' && mods[toks[i].text] && i+1 < close && (toks[i+1].kind == 'i' || toks[i+1].text == "#" || toks[i+1].text == "*") {
			i++
		}
		if toks[i].text == "*" || toks[i].text == "#" {
			i++
		}
		if i >= close || toks[i].kind != 'i' {
			continue
		}
		name := toks[i].text
		switch {
		case i+1 < close && toks[i+1].text == "(":
			end := body(i + 1)
			add(Symbol{Name: name, Kind: Method, Sig: class + "." + sig(start, bodyOpen(toks, i+1))}, start, end)
			i = end
		case i+1 < close && toks[i+1].text == "=" && (i+2 < close && (toks[i+2].text == "(" || toks[i+2].text == "async")):
			j := i + 2
			if toks[j].text == "async" {
				j++
			}
			if jsArrow(toks, j, match) {
				end := arrowEnd(toks, j, match)
				add(Symbol{Name: name, Kind: Method, Sig: class + "." + sig(start, arrowBody(toks, j, match))}, start, end)
				i = end
			}
		default:
			// a field: to the end of its line
			for i+1 < close && toks[i+1].line == toks[i].line {
				i++
			}
		}
	}
}

// jsArrow says that the parentheses at i are an arrow function's parameters.
func jsArrow(toks []jtok, i int, match func(int) int) bool {
	if i >= len(toks) || toks[i].text != "(" {
		return false
	}
	j := match(i) + 1
	if j < len(toks) && toks[j].text == ":" { // a return type
		for j < len(toks) && toks[j].text != "=>" && toks[j].text != "{" && toks[j].text != ";" {
			j++
		}
	}
	return j < len(toks) && toks[j].text == "=>"
}

// arrowBody is the index where a function's body begins (its { or the expression after =>), at
// most a line after it.
func arrowBody(toks []jtok, i int, match func(int) int) int {
	for j := i; j < len(toks) && j < i+60; j++ {
		if toks[j].text == "(" && toks[j].kind == 'p' {
			j = match(j)
			continue
		}
		if toks[j].text == "=>" || (toks[j].text == "{" && toks[j].kind == 'p') {
			return j
		}
	}
	return min(i+1, len(toks))
}

// arrowEnd is the last token of an arrow function whose parameters open at i.
func arrowEnd(toks []jtok, i int, match func(int) int) int {
	j := arrowBody(toks, i, match)
	if j < len(toks) && toks[j].text == "=>" {
		j++
	}
	if j < len(toks) && toks[j].text == "{" {
		return match(j)
	}
	for j < len(toks)-1 && toks[j+1].line == toks[j].line {
		j++
	}
	return j
}

// bodyOpen is the index of the { that opens the body of a function whose parameters open at i.
func bodyOpen(toks []jtok, i int) int {
	for j := i; j < len(toks) && j < i+80; j++ {
		if toks[j].text == "{" && toks[j].kind == 'p' {
			// past the parameters' own braces (a destructuring): the one after the )
			if j > 0 && (toks[j-1].text == ")" || toks[j-1].kind == 'i') {
				return j
			}
		}
	}
	return min(i+1, len(toks))
}

// firstSentenceOf is the first sentence of a comment's text, at most 160 characters.
func firstSentenceOf(t string) string {
	t = oneLine(t)
	if i := strings.Index(t, ". "); i >= 0 {
		t = t[:i+1]
	}
	return cut(t, 160)
}

// slicesDeleteSelf drops the uses of a symbol by itself at its own line (its declaration's name).
func slicesDeleteSelf(f *file) []ref {
	out := f.refs[:0]
	for _, r := range f.refs {
		s := f.syms[r.from]
		if r.local && r.name == s.Name && r.line == s.Line && s.Recv == "" {
			continue
		}
		out = append(out, r)
	}
	return out
}
