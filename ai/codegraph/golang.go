package codegraph

import (
	"bufio"
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path"
	"path/filepath"
	"regexp"
	"strings"
	"unicode"
)

// goLang parses Go with go/parser: no types, the names as the file writes them.
type goLang struct{}

func (goLang) match(rel string) bool { return strings.HasSuffix(rel, ".go") }

// goModule is the path of the module of root's go.mod ("" for none).
func goModule(root string) string {
	f, err := os.Open(filepath.Join(root, "go.mod"))
	if err != nil {
		return ""
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		if rest, ok := strings.CutPrefix(strings.TrimSpace(sc.Text()), "module "); ok {
			return strings.Trim(strings.TrimSpace(rest), `"`)
		}
	}
	return ""
}

var goVersionRe = regexp.MustCompile(`^v[0-9]+$`)

// importName is the name an import path is used by without a name of its own: its last
// element, but for a major version (/v2) the one before, and for gopkg.in/yaml.v3 yaml.
func importName(p string) string {
	base := path.Base(p)
	if goVersionRe.MatchString(base) {
		base = path.Base(path.Dir(p))
	}
	if i := strings.Index(base, ".v"); i > 0 {
		base = base[:i]
	}
	base = strings.TrimPrefix(base, "go-")
	return strings.Map(func(r rune) rune {
		if r == '-' || r == '.' {
			return '_'
		}
		return r
	}, base)
}

func (goLang) parse(g *Graph, rel string, src []byte) (*file, error) {
	fset := token.NewFileSet()
	af, err := parser.ParseFile(fset, rel, src, parser.ParseComments)
	if af == nil {
		return nil, err
	}
	if err != nil && len(af.Decls) == 0 {
		return nil, err
	}
	dir := path.Dir(rel)
	test := strings.HasSuffix(rel, "_test.go")
	// imports: the name a file uses a package by, and its directory here ("" outside the
	// project)
	imports := map[string]string{}
	f := &file{}
	for _, is := range af.Imports {
		p := strings.Trim(is.Path.Value, "`\"")
		name := importName(p)
		if is.Name != nil {
			name = is.Name.Name
		}
		if name == "_" || name == "." {
			continue
		}
		d := ""
		if g.module != "" && (p == g.module || strings.HasPrefix(p, g.module+"/")) {
			d = strings.TrimPrefix(strings.TrimPrefix(p, g.module), "/")
			if d == "" {
				d = "."
			}
		}
		imports[name] = d
		if d != "" {
			if f.imports == nil {
				f.imports = map[string]bool{}
			}
			f.imports[d] = true
		}
	}
	top := map[*ast.Object]bool{}
	if af.Scope != nil {
		for _, o := range af.Scope.Objects {
			top[o] = true
		}
	}
	line := func(p token.Pos) int { return fset.Position(p).Line }
	text := func(from, to token.Pos) string {
		a, b := fset.Position(from).Offset, fset.Position(to).Offset
		if a < 0 || b > len(src) || a > b {
			return ""
		}
		return oneLine(string(src[a:b]))
	}
	add := func(s Symbol, decl ast.Node) int {
		s.Pkg, s.Package, s.File = dir, strings.TrimSuffix(af.Name.Name, "_test"), rel
		s.Line, s.End = line(decl.Pos()), line(decl.End())
		s.Exported = token.IsExported(s.Name)
		f.syms = append(f.syms, s)
		return len(f.syms) - 1
	}
	w := &goWalker{f: f, imports: imports, top: top, dir: dir, line: line}
	for _, d := range af.Decls {
		switch d := d.(type) {
		case *ast.FuncDecl:
			s := Symbol{Name: d.Name.Name, Kind: Func, Doc: firstSentence(d.Doc)}
			end := d.End()
			if d.Body != nil {
				end = d.Body.Lbrace
			}
			s.Sig = cut(text(d.Pos(), end), 200)
			vars := map[string]string{}
			if d.Recv != nil && len(d.Recv.List) > 0 {
				s.Kind = Method
				r := d.Recv.List[0]
				s.Recv = typeName(r.Type)
				for _, n := range r.Names {
					vars[n.Name] = s.Recv
				}
			}
			s.Test = test && s.Recv == "" && isTestName(s.Name)
			if r := d.Type.Results; r != nil && len(r.List) > 0 {
				s.Result = typeName(r.List[0].Type)
			}
			i := add(s, d)
			w.fields(d.Type.Params, vars)
			w.from, w.vars = i, vars
			ast.Inspect(d.Type, w.visit)
			if d.Body != nil {
				ast.Inspect(d.Body, w.visit)
			}
		case *ast.GenDecl:
			for _, sp := range d.Specs {
				doc := d.Doc
				switch sp := sp.(type) {
				case *ast.TypeSpec:
					if sp.Doc != nil {
						doc = sp.Doc
					}
					sig := "type " + sp.Name.Name
					switch t := sp.Type.(type) {
					case *ast.StructType:
						sig += " struct"
						for _, fl := range t.Fields.List {
							ft := typeName(fl.Type)
							for _, n := range fl.Names {
								w.field(sp.Name.Name, n.Name, ft)
							}
							if len(fl.Names) == 0 && ft != "" { // embedded
								w.field(sp.Name.Name, ft, ft)
							}
						}
					case *ast.InterfaceType:
						sig += " interface"
						for _, m := range t.Methods.List {
							ft, ok := m.Type.(*ast.FuncType)
							if !ok || len(m.Names) == 0 {
								continue
							}
							ms := Symbol{Name: m.Names[0].Name, Recv: sp.Name.Name, Kind: Method, Doc: firstSentence(m.Doc),
								Sig: cut(sp.Name.Name+"."+text(m.Pos(), m.End()), 200), Abstract: true}
							if ft.Results != nil && len(ft.Results.List) > 0 {
								ms.Result = typeName(ft.Results.List[0].Type)
							}
							i := add(ms, m)
							w.from, w.vars = i, nil
							ast.Inspect(m.Type, w.visit)
						}
					default:
						if sp.Assign.IsValid() {
							sig += " ="
						}
						sig += " " + cut(text(sp.Type.Pos(), sp.Type.End()), 120)
					}
					var node ast.Node = sp
					if len(d.Specs) == 1 {
						node = d
					}
					i := add(Symbol{Name: sp.Name.Name, Kind: Type, Sig: sig, Doc: firstSentence(doc)}, node)
					w.from, w.vars = i, nil
					ast.Inspect(sp.Type, w.visit)
				case *ast.ValueSpec:
					if sp.Doc != nil {
						doc = sp.Doc
					}
					kind := Var
					if d.Tok == token.CONST {
						kind = Const
					}
					var node ast.Node = sp
					if len(d.Specs) == 1 {
						node = d
					}
					for _, n := range sp.Names {
						if n.Name == "_" {
							continue
						}
						sig := string(kind) + " " + n.Name
						if sp.Type != nil {
							sig += " " + text(sp.Type.Pos(), sp.Type.End())
						}
						i := add(Symbol{Name: n.Name, Kind: kind, Sig: cut(sig, 120), Doc: firstSentence(doc)}, node)
						w.from, w.vars = i, nil
						if sp.Type != nil {
							ast.Inspect(sp.Type, w.visit)
						}
						for _, v := range sp.Values {
							ast.Inspect(v, w.visit)
						}
					}
				}
			}
		}
	}
	return f, nil
}

func isTestName(name string) bool {
	for _, p := range []string{"Test", "Benchmark", "Example", "Fuzz"} {
		if rest, ok := strings.CutPrefix(name, p); ok && (rest == "" || rest[0] == '_' || !unicode.IsLower(rune(rest[0]))) {
			return true
		}
	}
	return false
}

// goWalker collects the uses of names in one declaration.
type goWalker struct {
	f       *file
	imports map[string]string
	top     map[*ast.Object]bool
	dir     string
	line    func(token.Pos) int
	from    int
	// vars are the types of the function's names that the code says (receiver, parameters,
	// var x T, x := T{}, x := &T{}, x := NewT())
	vars  map[string]string
	calls map[ast.Expr]bool
}

// field records that the struct type typ has a field name of type ft (for x.field.M()).
func (w *goWalker) field(typ, name, ft string) {
	if ft == "" {
		return
	}
	w.f.fields = append(w.f.fields, field{typ: typ, name: name, ft: ft, pkg: w.dir})
}

// fields records the parameters' types.
func (w *goWalker) fields(fl *ast.FieldList, vars map[string]string) {
	if fl == nil {
		return
	}
	for _, p := range fl.List {
		t := typeName(p.Type)
		for _, n := range p.Names {
			if t != "" {
				vars[n.Name] = t
			}
		}
	}
}

func (w *goWalker) use(r ref) {
	r.from = w.from
	w.f.refs = append(w.f.refs, r)
}

func (w *goWalker) visit(n ast.Node) bool {
	switch n := n.(type) {
	case *ast.Field: // a parameter's or a field's name declares it: only its type is a use
		if n.Type != nil {
			ast.Inspect(n.Type, w.visit)
		}
		return false
	case *ast.CallExpr:
		if w.calls == nil {
			w.calls = map[ast.Expr]bool{}
		}
		w.calls[ast.Unparen(n.Fun)] = true
	case *ast.KeyValueExpr:
		if _, ok := n.Key.(*ast.Ident); ok { // a field of a struct literal (or a map's key)
			ast.Inspect(n.Value, w.visit)
			return false
		}
	case *ast.AssignStmt:
		if w.vars != nil && len(n.Lhs) == len(n.Rhs) {
			for i, l := range n.Lhs {
				if id, ok := l.(*ast.Ident); ok {
					if t := exprType(n.Rhs[i]); t != "" {
						w.vars[id.Name] = t
					}
				}
			}
		}
	case *ast.ValueSpec:
		if w.vars != nil {
			t := ""
			if n.Type != nil {
				t = typeName(n.Type)
			}
			for i, id := range n.Names {
				if t == "" && i < len(n.Values) {
					t = exprType(n.Values[i])
				}
				if t != "" {
					w.vars[id.Name] = t
				}
			}
		}
	case *ast.SelectorExpr:
		call := w.calls[n]
		if id, ok := n.X.(*ast.Ident); ok && (id.Obj == nil || !w.top[id.Obj]) {
			if d, ok := w.imports[id.Name]; ok && w.vars[id.Name] == "" {
				if d != "" {
					w.use(ref{line: w.line(n.Sel.Pos()), name: n.Sel.Name, pkg: d, call: call})
				}
				return false
			}
		}
		recv, path := w.chain(n.X)
		if call || recv != "" {
			w.use(ref{line: w.line(n.Sel.Pos()), name: n.Sel.Name, method: true, recv: recv, path: path, call: call})
		}
		ast.Inspect(n.X, w.visit)
		return false
	case *ast.Ident:
		if n.Obj != nil && !w.top[n.Obj] {
			return false // a local name
		}
		if n.Name == "_" || n.Name == "nil" || n.Name == "true" || n.Name == "false" || n.Name == "iota" {
			return false
		}
		w.use(ref{line: w.line(n.Pos()), name: n.Name, pkg: w.dir, local: true, call: w.calls[n]})
	}
	return true
}

// chain is the type of x when the function says it: a variable (recv), and the fields after it
// (path), whose types link finds: s.cfg is ("Session", ["cfg"]).
func (w *goWalker) chain(x ast.Expr) (string, []string) {
	switch x := ast.Unparen(x).(type) {
	case *ast.Ident:
		return w.vars[x.Name], nil
	case *ast.SelectorExpr:
		recv, path := w.chain(x.X)
		if recv == "" {
			return "", nil
		}
		return recv, append(path, x.Sel.Name)
	case *ast.StarExpr:
		return w.chain(x.X)
	case *ast.CompositeLit:
		return typeName(x.Type), nil
	case *ast.UnaryExpr:
		if x.Op == token.AND {
			return w.chain(x.X)
		}
	case *ast.CallExpr: // what a call returns: s.files().ReadFile is Session's files' result's
		switch f := ast.Unparen(x.Fun).(type) {
		case *ast.SelectorExpr:
			if recv, path := w.chain(f.X); recv != "" {
				return recv, append(path, f.Sel.Name+"()")
			}
		case *ast.Ident:
			if f.Obj == nil || w.top[f.Obj] {
				return "()" + f.Name, nil
			}
		}
	case *ast.IndexExpr:
		if id, ok := ast.Unparen(x.X).(*ast.Ident); ok && w.vars[id.Name] != "" {
			return "", nil // an element of a slice or a map: its type is not said here
		}
	}
	return "", nil
}

// exprType is the type an expression of an assignment says: T{}, &T{}, NewT(), new(T).
func exprType(e ast.Expr) string {
	switch e := ast.Unparen(e).(type) {
	case *ast.CompositeLit:
		return typeName(e.Type)
	case *ast.UnaryExpr:
		if e.Op == token.AND {
			return exprType(e.X)
		}
	case *ast.CallExpr:
		name := ""
		switch f := ast.Unparen(e.Fun).(type) {
		case *ast.Ident:
			name = f.Name
			if name == "new" && len(e.Args) == 1 {
				return typeName(e.Args[0])
			}
		case *ast.SelectorExpr:
			name = f.Sel.Name
		}
		if t, ok := strings.CutPrefix(name, "New"); ok && t != "" && unicode.IsUpper(rune(t[0])) {
			return t
		}
	}
	return ""
}

// typeName is the name of a type expression's named type: T for T, *T, pkg.T, T[int].
func typeName(e ast.Expr) string {
	switch e := e.(type) {
	case *ast.Ident:
		return e.Name
	case *ast.StarExpr:
		return typeName(e.X)
	case *ast.SelectorExpr:
		return e.Sel.Name
	case *ast.IndexExpr:
		return typeName(e.X)
	case *ast.IndexListExpr:
		return typeName(e.X)
	case *ast.ParenExpr:
		return typeName(e.X)
	}
	return ""
}

// firstSentence is the first sentence of a comment, at most 160 characters.
func firstSentence(cg *ast.CommentGroup) string {
	if cg == nil {
		return ""
	}
	t := oneLine(cg.Text())
	if i := strings.Index(t, ". "); i >= 0 {
		t = t[:i+1]
	}
	return cut(t, 160)
}

// oneLine joins the lines of s with single spaces.
func oneLine(s string) string { return strings.Join(strings.Fields(s), " ") }

// cut shortens s to at most n runes, with an ellipsis.
func cut(s string, n int) string {
	if r := []rune(s); len(r) > n {
		return string(r[:n-1]) + "…"
	}
	return s
}
