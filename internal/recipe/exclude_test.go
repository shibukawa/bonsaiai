package recipe

import (
	"fmt"
	"go/ast"
	"go/build"
	"go/importer"
	"go/parser"
	"go/token"
	"go/types"
	"path"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// A file a recipe leaves out of a package (apple.code's !FILE: one only a run reads) holds
// nothing the package's other files use: else a change of it would change the exports and not
// their CodeHash. Each package of such an exclusion is type-checked without the files left out,
// for this machine's GOOS (a name its other files use and only those define is undefined then).
func TestExcludedFilesUnused(t *testing.T) {
	if testing.Short() {
		t.Skip("type-checks packages from source")
	}
	f, err := Builtin()
	if err != nil {
		t.Fatal(err)
	}
	const module = "github.com/shibukawa/bonsaiai"
	root, err := filepath.Abs("../..")
	if err != nil {
		t.Fatal(err)
	}
	// each directory listed whole with the files some model leaves out of it, and those models
	type dir struct {
		skip   map[string]bool
		models []string
	}
	dirs := map[string]*dir{}
	for name := range f.Models {
		if f.AppleVersion(name) == 0 {
			continue
		}
		code := f.AppleCode(name)
		for _, c := range code {
			file, ok := strings.CutPrefix(c, "!")
			if !ok {
				continue
			}
			d := path.Dir(file)
			if !slices.Contains(code, d) {
				t.Errorf("%s: %s leaves a file out of %s, which its apple.code does not list", name, c, d)
				continue
			}
			if dirs[d] == nil {
				dirs[d] = &dir{skip: map[string]bool{}}
			}
			dirs[d].skip[path.Base(file)] = true
			if !slices.Contains(dirs[d].models, name) {
				dirs[d].models = append(dirs[d].models, name)
			}
		}
	}
	fset := token.NewFileSet()
	imp := importer.ForCompiler(fset, "source", nil)
	for _, d := range slices.Sorted(func(yield func(string) bool) {
		for d := range dirs {
			if !yield(d) {
				return
			}
		}
	}) {
		pkg, err := build.Default.ImportDir(filepath.Join(root, filepath.FromSlash(d)), 0)
		if err != nil {
			t.Errorf("%s: %v", d, err)
			continue
		}
		var files []*ast.File
		for _, name := range append(pkg.GoFiles, pkg.CgoFiles...) {
			if dirs[d].skip[name] {
				continue
			}
			file, err := parser.ParseFile(fset, filepath.Join(pkg.Dir, name), nil, parser.SkipObjectResolution)
			if err != nil {
				t.Fatal(err)
			}
			files = append(files, file)
		}
		var undefined []string
		conf := types.Config{Importer: imp, FakeImportC: true, Error: func(err error) {
			if te, ok := err.(types.Error); ok && strings.HasPrefix(te.Msg, "undefined: ") {
				undefined = append(undefined, fset.Position(te.Pos).String()+": "+te.Msg)
			}
		}}
		conf.Check(module+"/"+d, fset, files, nil)
		models := strings.Join(dirs[d].models, ", ")
		if len(dirs[d].models) > 3 {
			models = fmt.Sprintf("%d models", len(dirs[d].models))
		}
		for _, u := range undefined {
			rel, _ := filepath.Rel(root, u)
			t.Errorf("%s (%s) uses what a file left out defines: %s", d, models, rel)
		}
	}
}
