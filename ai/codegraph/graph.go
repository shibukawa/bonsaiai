// Package codegraph is a map of a project's code for a coding agent: the names its files define
// (functions, methods, types), where they are, who calls them, what they call and which tests
// reach them. One call of the agent's explore tool answers from it what would take a small
// model a chain of grep and read calls, each of which costs context.
//
// After SpannerCG (github.com/cloudspannerecosystem/spannercg), whose agents ask one tool,
// explore, for a symbol's source, its call paths and its dependencies. This one is built in
// memory for the working directory alone, and kept up to date with the files: a file whose
// modification time or size changed is parsed again before a query (the agent's edit, write,
// and a command's go fmt or sed -i alike).
//
// Names are resolved by name and package, without type checking, as SpannerCG does without a
// SCIP index: a call pkg.F is the F of the package imported as pkg, a call F() the F of the
// caller's package, a call x.M() the method M of x's type when the receiver, a parameter, a
// variable assigned a composite literal or a field of one of those says it, else every method
// M of the project (a few at most; a name more common than that is dropped).
//
// Go with go/parser; JavaScript and TypeScript (jslang.go) and Python (pylang.go) with lexers
// of their own, their modules (a file's path without its extension) in place of Go's packages
// and their imports resolved to the project's modules when the graph is linked: import
// {f as g} from './x', import * as x, a default export, require('./x'); from .x import f,
// import a.b as c. A method call is resolved through this. and self. to the class's method.
// Their tests: test() and it() of *.test.js, test_* functions and Test* classes' test* methods
// of test_*.py. A language is a parser of one file (lang).
package codegraph

import (
	"io/fs"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"
)

// Kind is what a symbol is.
type Kind string

const (
	Func   Kind = "func"
	Method Kind = "method"
	Type   Kind = "type"
	Var    Kind = "var"
	Const  Kind = "const"
)

// Symbol is a name a file defines at its top level.
type Symbol struct {
	// Name is the name; Recv the type of a method's receiver, without a star ("" for others).
	Name, Recv string
	Kind       Kind
	// Pkg is the package: its directory relative to the root, with slashes ("." at the root);
	// Package its name (foo for the tests of foo_test).
	Pkg, Package string
	// File is the file, relative to the root, with slashes; Line and End the lines of the
	// declaration, counted from 1 (End with its body).
	File      string
	Line, End int
	// Sig is the declaration without its body: func (g *Game) Move(dx, dy int) bool,
	// type Game struct.
	Sig string
	// Doc is the first sentence of its comment.
	Doc string
	// Test says that it is a test, benchmark, example or fuzz function of a test file.
	Test bool
	// Exported says that other packages can use it.
	Exported bool
	// Result is the type of a function's first result ("" for none or another kind).
	Result string
	// Abstract says that the method is an interface's: a call of it may be any type's.
	Abstract bool
}

// In is the symbol's name as code of the package dir writes it: Qual, after the package's
// name when it is another's (memory.Note).
func (s *Symbol) In(dir string) string {
	if s.Pkg == dir {
		return s.Qual()
	}
	return s.Package + "." + s.Qual()
}

// Qual is the symbol's name as a query writes it: Name, or Recv.Name for a method.
func (s *Symbol) Qual() string {
	if s.Recv != "" {
		return s.Recv + "." + s.Name
	}
	return s.Name
}

// ref is a use of a name in a symbol's declaration, not yet resolved.
type ref struct {
	from int // the symbol of its file that uses it (index in file.syms)
	line int
	name string
	// pkg is the directory of the package that defines the name when the use says it (a call
	// of an imported package's function; "" when not known), or that of the user for a name of
	// its own package (local)
	pkg   string
	local bool
	// recv is the type of the receiver of a method call when it is known; method says that the
	// name is a method's or a field's (x.name)
	recv   string
	method bool
	call   bool
	// imp are the modules a JavaScript or Python import may name (relative to the root, without
	// an extension), the first known one taken for pkg when the graph is linked; none known: a
	// package outside the project, and the use is dropped. A name "default" is the module's
	// default export (export default function save: save)
	imp []string
	// path are the fields after the receiver whose type recv is: s.cfg.M() is recv Session,
	// path [cfg], and the type of the field cfg of Session is the method's receiver. A step
	// m() is the result of the method m; a recv ()f the result of the function f of the
	// user's package
	path []string
}

// field is a field of a struct type: the type's name, the field's, and the field's type's.
type field struct{ pkg, typ, name, ft string }

// file is what a language's parser found in one file.
type file struct {
	syms   []Symbol
	refs   []ref
	fields []field
	// imports are the directories of the project's packages the file imports (Go), the modules
	// it imports (JavaScript, Python: imps, resolved by link)
	imports map[string]bool
	imps    [][]string
	// defaultExport is the name a JavaScript module exports as its default ("" for none)
	defaultExport string
	mod           time.Time
	size          int64
}

// lang parses the files of one language.
type lang interface {
	// match says that the file (a path relative to the root) is of the language.
	match(rel string) bool
	// parse parses a file; g is the graph, for what the language needs of the project (Go's
	// module path).
	parse(g *Graph, rel string, src []byte) (*file, error)
}

// Supported says that the graph reads a file of the kind (relative or a base name): Go,
// JavaScript, TypeScript, Python.
func Supported(rel string) bool {
	base := path.Base(filepath.ToSlash(rel))
	return strings.HasSuffix(base, ".go") || strings.HasSuffix(base, ".py") || jsExt(base) != ""
}

// TestFile says that a file (relative, with slashes) is one of tests: Go's *_test.go, Python's
// test_*.py, *_test.py and those under tests/, JavaScript's and TypeScript's *.test.js,
// *.spec.ts and those under __tests__/, test/ and tests/ (their helpers too).
func TestFile(rel string) bool {
	base := path.Base(rel)
	switch {
	case strings.HasSuffix(base, "_test.go"):
		return true
	case strings.HasSuffix(base, ".py"):
		return strings.HasPrefix(base, "test_") || strings.HasSuffix(base, "_test.py") || base == "conftest.py" ||
			strings.HasPrefix(rel, "tests/") || strings.Contains(rel, "/tests/")
	case jsExt(base) != "":
		stem := strings.TrimSuffix(base, jsExt(base))
		for _, d := range []string{"__tests__/", "test/", "tests/"} {
			if strings.HasPrefix(rel, d) || strings.Contains(rel, "/"+d) {
				return true // tests and their helpers
			}
		}
		return strings.HasSuffix(stem, ".test") || strings.HasSuffix(stem, ".spec")
	}
	return false
}

// Edge is a use of a symbol by another, resolved.
type Edge struct {
	From, To *Symbol
	// File and Line are where the use is.
	File string
	Line int
	// Call says that it is a call; else another use (a type in a declaration, a function
	// passed as a value).
	Call bool
}

// Skip are the directories not read.
var Skip = map[string]bool{"node_modules": true, "vendor": true, "testdata": true, "dist": true, "build": true,
	"target": true, "out": true, "coverage": true, "__pycache__": true}

// MaxFiles bounds the files read, and MaxEntries the entries of directories looked at: a large
// repository is read in part, and a directory of other things (a home directory) is not walked
// to its end.
const (
	MaxFiles   = 5000
	MaxEntries = 200000
)

// Graph is the map of the code under a root directory. It is safe for concurrent use.
type Graph struct {
	root  string
	langs []lang
	// module is the path of the root's Go module ("" for none), for import paths
	module string

	mu    sync.Mutex
	files map[string]*file // by relative path
	// built from files by link: the symbols, and the uses of each by index of syms
	syms  []*Symbol
	in    map[*Symbol][]Edge
	out   map[*Symbol][]Edge
	dirty bool
}

// Build reads the code under root.
func Build(root string) (*Graph, error) {
	abs, err := filepath.Abs(root)
	if err != nil {
		return nil, err
	}
	g := &Graph{root: abs, files: map[string]*file{}, dirty: true}
	g.module = goModule(abs)
	g.langs = []lang{goLang{}, jsLang{}, pyLang{}}
	g.mu.Lock()
	defer g.mu.Unlock()
	g.refresh()
	return g, nil
}

// Root is the directory the graph maps.
func (g *Graph) Root() string { return g.root }

// Refresh parses again the files that changed since they were read, reads new ones and
// forgets those removed.
func (g *Graph) Refresh() {
	g.mu.Lock()
	defer g.mu.Unlock()
	g.refresh()
}

func (g *Graph) refresh() {
	seen := map[string]bool{}
	n, entries := 0, 0
	_ = filepath.WalkDir(g.root, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return nil
		}
		if entries++; entries > MaxEntries {
			return filepath.SkipAll
		}
		name := d.Name()
		if d.IsDir() {
			if p != g.root && (strings.HasPrefix(name, ".") || strings.HasPrefix(name, "_") || Skip[name]) {
				return filepath.SkipDir
			}
			return nil
		}
		rel, err := filepath.Rel(g.root, p)
		if err != nil {
			return nil
		}
		rel = filepath.ToSlash(rel)
		var l lang
		for _, c := range g.langs {
			if c.match(rel) {
				l = c
				break
			}
		}
		if l == nil {
			return nil
		}
		if n++; n > MaxFiles {
			return filepath.SkipAll
		}
		seen[rel] = true
		info, err := d.Info()
		if err != nil {
			return nil
		}
		if f := g.files[rel]; f != nil && f.mod.Equal(info.ModTime()) && f.size == info.Size() {
			return nil
		}
		src, err := os.ReadFile(p)
		if err != nil {
			return nil
		}
		f, err := l.parse(g, rel, src)
		if f == nil { // a file that does not parse keeps what it had, when it had something
			if err != nil && g.files[rel] != nil {
				return nil
			}
			f = &file{}
		}
		f.mod, f.size = info.ModTime(), info.Size()
		g.files[rel] = f
		g.dirty = true
		return nil
	})
	for rel := range g.files {
		if !seen[rel] {
			delete(g.files, rel)
			g.dirty = true
		}
	}
	if g.dirty {
		g.link()
		g.dirty = false
	}
}

// common are methods that many types have for an interface of the standard library: a call
// of one on a value of a type not known is not taken for any of the project's.
var common = map[string]bool{"Error": true, "String": true, "Close": true, "Read": true, "Write": true,
	"Len": true, "Less": true, "Swap": true, "Unwrap": true, "Is": true, "As": true, "Lock": true, "Unlock": true,
	"Done": true, "Err": true, "Value": true, "Deadline": true, "ServeHTTP": true, "MarshalJSON": true, "UnmarshalJSON": true}

// maxCandidates is the most methods of a name a method call of an unknown receiver is taken
// for: a name more common (String, Run) says nothing of which is called.
const maxCandidates = 3

// link resolves the uses of the files' names.
func (g *Graph) link() {
	g.syms = g.syms[:0]
	g.in, g.out = map[*Symbol][]Edge{}, map[*Symbol][]Edge{}
	byName := map[string][]*Symbol{}
	// the types of the fields, by type and field: the package's own first
	fields := map[[2]string][]field{}
	rels := make([]string, 0, len(g.files))
	for rel := range g.files {
		rels = append(rels, rel)
	}
	slices.Sort(rels)
	for _, rel := range rels {
		f := g.files[rel]
		for i := range f.syms {
			s := &f.syms[i]
			g.syms = append(g.syms, s)
			byName[s.Name] = append(byName[s.Name], s)
		}
		for _, fl := range f.fields {
			k := [2]string{fl.typ, fl.name}
			fields[k] = append(fields[k], fl)
		}
	}
	// the modules of JavaScript and Python (their files' Pkg) and their default exports, for
	// the imports' resolution
	modules := map[string]string{}
	for _, rel := range rels {
		f := g.files[rel]
		if len(f.syms) > 0 && (jsExt(path.Base(rel)) != "" || strings.HasSuffix(rel, ".py")) {
			modules[f.syms[0].Pkg] = f.defaultExport
		}
	}
	resolve := func(cands []string) (string, bool) {
		for _, c := range cands {
			if _, ok := modules[c]; ok {
				return c, true
			}
		}
		return "", false
	}
	for _, rel := range rels {
		f := g.files[rel]
		if len(f.imps) == 0 {
			continue
		}
		f.imports = map[string]bool{}
		for _, cands := range f.imps {
			if m, ok := resolve(cands); ok {
				f.imports[m] = true
			}
		}
	}
	result := func(pkg, recv, name string) string {
		var t []*Symbol
		for _, s := range byName[name] {
			if s.Recv == recv && (recv != "" || s.Pkg == pkg) && s.Result != "" {
				t = append(t, s)
			}
		}
		for _, s := range t {
			if s.Pkg == pkg {
				return s.Result
			}
		}
		if len(t) == 1 {
			return t[0].Result
		}
		return ""
	}
	fieldType := func(pkg, typ, name string) string {
		if m, ok := strings.CutSuffix(name, "()"); ok {
			return result(pkg, typ, m)
		}
		fs := fields[[2]string{typ, name}]
		for _, fl := range fs {
			if fl.pkg == pkg {
				return fl.ft
			}
		}
		if len(fs) == 1 {
			return fs[0].ft
		}
		return ""
	}
	for _, rel := range rels {
		f := g.files[rel]
		for _, r := range f.refs {
			from := &f.syms[r.from]
			if len(r.imp) > 0 {
				m, ok := resolve(r.imp)
				if !ok {
					continue // a package outside the project
				}
				r.pkg = m
				if r.name == "default" {
					if r.name = modules[m]; r.name == "" {
						continue
					}
				}
			}
			if fn, ok := strings.CutPrefix(r.recv, "()"); ok {
				r.recv = result(from.Pkg, "", fn)
			}
			for _, p := range r.path {
				if r.recv = fieldType(from.Pkg, r.recv, p); r.recv == "" {
					break
				}
			}
			var to []*Symbol
			for _, s := range byName[r.name] {
				switch {
				case r.method:
					if s.Kind == Method && (r.recv == "" || s.Recv == r.recv) {
						to = append(to, s)
					}
				case s.Kind == Method:
				case r.pkg != "":
					if s.Pkg == r.pkg {
						to = append(to, s)
					}
				}
			}
			if r.method && r.recv != "" && len(to) == 0 && r.call && fieldType(from.Pkg, r.recv, r.name) == "" {
				// a method of an embedded type: a method of the name of the package
				r.recv = ""
				for _, s := range byName[r.name] {
					if s.Kind == Method && s.Pkg == from.Pkg {
						to = append(to, s)
					}
				}
			}
			if r.method && r.recv == "" && common[r.name] {
				to = nil
			}
			if r.method && r.recv == "" {
				// a method of a type of another package is called on a value of a package the
				// file imports (most often)
				to = slices.DeleteFunc(to, func(s *Symbol) bool { return s.Pkg != from.Pkg && !f.imports[s.Pkg] })
			}
			if r.method && r.recv == "" && len(to) > 1 && !TestFile(from.File) {
				// code does not call the methods of its tests' types
				if c := slices.DeleteFunc(slices.Clone(to), func(s *Symbol) bool { return TestFile(s.File) }); len(c) > 0 {
					to = c
				}
			}
			if r.method && r.recv == "" && len(to) > 1 {
				// the receiver's package first: a method of the caller's own types
				same := slices.DeleteFunc(slices.Clone(to), func(s *Symbol) bool { return s.Pkg != from.Pkg })
				if len(same) > 0 {
					to = same
				}
				if len(to) > maxCandidates {
					continue
				}
			}
			for _, s := range to {
				if s == from {
					continue
				}
				e := Edge{From: from, To: s, File: from.File, Line: r.line, Call: r.call}
				g.out[from] = append(g.out[from], e)
				g.in[s] = append(g.in[s], e)
			}
		}
	}
}

// Symbols are the symbols, by file and line.
func (g *Graph) Symbols() []*Symbol {
	g.mu.Lock()
	defer g.mu.Unlock()
	return slices.Clone(g.syms)
}

// Uses are the uses of s by other symbols, its callers first: one edge per user (its first
// use), with the number of its uses.
func (g *Graph) Uses(s *Symbol) ([]Edge, []int) {
	g.mu.Lock()
	defer g.mu.Unlock()
	es := dedupe(g.in[s], func(e Edge) *Symbol { return e.From })
	var out []Edge
	var n []int
	at := map[*Symbol]int{}
	for _, e := range es {
		if i, ok := at[e.From]; ok {
			n[i]++
			continue
		}
		at[e.From] = len(out)
		out = append(out, e)
		n = append(n, 1)
	}
	return out, n
}

// Calls are the symbols s uses, one edge per symbol (its first use).
func (g *Graph) Calls(s *Symbol) []Edge {
	g.mu.Lock()
	defer g.mu.Unlock()
	var out []Edge
	seen := map[*Symbol]bool{}
	for _, e := range g.out[s] {
		if !seen[e.To] {
			seen[e.To] = true
			out = append(out, e)
		}
	}
	return out
}

func dedupe(es []Edge, key func(Edge) *Symbol) []Edge {
	type k struct {
		s    *Symbol
		line int
	}
	seen := map[k]bool{}
	var out []Edge
	for _, e := range es {
		if kk := (k{key(e), e.Line}); !seen[kk] {
			seen[kk] = true
			out = append(out, e)
		}
	}
	// the calls first, and the code before its tests
	rank := func(e Edge) int {
		r := 0
		if !e.Call {
			r += 2
		}
		if e.From.Test || TestFile(e.From.File) {
			r++
		}
		return r
	}
	slices.SortStableFunc(out, func(a, b Edge) int { return rank(a) - rank(b) })
	return out
}

// TestHops is how far back from a symbol Tests looks: a test that calls a function that calls
// it is one of its tests.
const TestHops = 3

// Tests are the tests that reach s through at most TestHops calls, the nearest first.
func (g *Graph) Tests(s *Symbol) []*Symbol {
	g.mu.Lock()
	defer g.mu.Unlock()
	var out []*Symbol
	seen := map[*Symbol]bool{s: true}
	level := []*Symbol{s}
	for hop := 0; hop < TestHops && len(level) > 0; hop++ {
		var next []*Symbol
		for _, t := range level {
			for _, e := range g.in[t] {
				if seen[e.From] {
					continue
				}
				seen[e.From] = true
				if e.From.Test {
					out = append(out, e.From)
				} else {
					next = append(next, e.From)
				}
			}
		}
		level = next
	}
	// and the tests of its package (or of a file that imports its module: JavaScript's, Python's)
	// named after it (TestEdit for edit), which reach it in more calls (through a table of tools)
	// or through an interface
	if len([]rune(s.Name)) >= 3 {
		low := strings.ToLower(s.Name)
		for _, t := range g.syms {
			if t.Test && !seen[t] && (t.Pkg == s.Pkg || g.files[t.File] != nil && g.files[t.File].imports[s.Pkg]) &&
				strings.Contains(strings.ToLower(t.Name), low) {
				seen[t] = true
				out = append(out, t)
			}
		}
	}
	return out
}

// Impact are the symbols that use s, directly or through others, up to hops away, the nearest
// first: what may break when s changes.
func (g *Graph) Impact(s *Symbol, hops int) []*Symbol {
	g.mu.Lock()
	defer g.mu.Unlock()
	var out []*Symbol
	seen := map[*Symbol]bool{s: true}
	level := []*Symbol{s}
	for hop := 0; hop < hops && len(level) > 0; hop++ {
		var next []*Symbol
		for _, t := range level {
			for _, e := range g.in[t] {
				if !seen[e.From] {
					seen[e.From] = true
					out = append(out, e.From)
					next = append(next, e.From)
				}
			}
		}
		level = next
	}
	return out
}

// Lookup finds the symbols a name says: Name, Recv.Name, pkg.Name (the last element of the
// package's directory, or its whole directory: ai/text.Tool), or a file's path (its symbols).
// Exact names first; when none, names that match it without regard to case.
func (g *Graph) Lookup(name string) []*Symbol {
	g.mu.Lock()
	defer g.mu.Unlock()
	name = strings.TrimSpace(strings.TrimSuffix(strings.TrimSpace(name), "()"))
	for _, kw := range []string{"func ", "type ", "class ", "async def ", "def ", "function ", "interface ", "struct ", "const ", "enum "} {
		name = strings.TrimSpace(strings.TrimPrefix(name, kw))
	}
	name = strings.NewReplacer("(*", "", "*", "", "(", "", ")", "").Replace(name)
	if name == "" {
		return nil
	}
	if f := g.files[strings.TrimPrefix(name, "./")]; f != nil {
		out := make([]*Symbol, len(f.syms))
		for i := range f.syms {
			out[i] = &f.syms[i]
		}
		return out
	}
	match := func(eq func(a, b string) bool) []*Symbol {
		var out []*Symbol
		for _, s := range g.syms {
			if eq(s.Name, name) || eq(s.Qual(), name) {
				out = append(out, s)
				continue
			}
			if i := strings.LastIndex(name, "."); i > 0 && eq(s.Name, name[i+1:]) {
				q := name[:i]
				if s.Recv == "" && (eq(q, pkgBase(s.Pkg)) || eq(q, s.Pkg)) {
					out = append(out, s)
				} else if j := strings.LastIndex(q, "."); j > 0 && s.Recv != "" && eq(q[j+1:], s.Recv) &&
					(eq(q[:j], pkgBase(s.Pkg)) || eq(q[:j], s.Pkg)) { // pkg.Recv.Name
					out = append(out, s)
				}
			}
		}
		return out
	}
	if out := match(func(a, b string) bool { return a == b }); len(out) > 0 {
		return out
	}
	return match(strings.EqualFold)
}

func pkgBase(dir string) string {
	if i := strings.LastIndex(dir, "/"); i >= 0 {
		return dir[i+1:]
	}
	return dir
}
