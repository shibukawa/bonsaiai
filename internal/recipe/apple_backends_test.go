package recipe

import (
	"go/ast"
	"go/parser"
	"go/token"
	"slices"
	"strconv"
	"strings"
	"testing"
)

// The files the Core AI versions hash (apple.code) do not name another NPU's backend: what one
// needs goes in internal/llm/backends.go, internal/chat/backends.go or files of its own, which
// the versions do not hash, so that a change for that NPU asks for no new version of the Core AI
// exports (the Qualcomm backend's first changes did, for 24 chat models: 2026-12-02). Intel's
// older branches are still in some of them (llm.BackendIntel); the Qualcomm backend's are not.
func TestAppleCodeNamesNoOtherNPU(t *testing.T) {
	f, err := Builtin()
	if err != nil {
		t.Fatal(err)
	}
	named := []string{"BackendQNN", "QNNTarget"}
	seen := map[string]bool{}
	for _, name := range f.sortedModels() {
		if f.AppleVersion(name) == 0 {
			continue
		}
		files, err := CodeFiles("../..", f.AppleCode(name))
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		for _, cf := range files {
			if seen[cf.Path] {
				continue
			}
			seen[cf.Path] = true
			file, err := parser.ParseFile(token.NewFileSet(), cf.Path, nil, parser.SkipObjectResolution)
			if err != nil {
				t.Fatal(err)
			}
			for _, imp := range file.Imports {
				p, _ := strconv.Unquote(imp.Path.Value)
				if strings.HasSuffix(p, "/qnn") || strings.Contains(p, "/qnn/") {
					t.Errorf("%s imports %s: the Hexagon NPU's code goes outside the files the Core AI versions hash", cf.Name, p)
				}
			}
			ast.Inspect(file, func(n ast.Node) bool {
				if id, ok := n.(*ast.Ident); ok && slices.Contains(named, id.Name) {
					t.Errorf("%s names %s: another NPU's differences go in internal/llm/backends.go (GraphNPU), internal/chat/backends.go or a file of their own, which the Core AI versions do not hash", cf.Name, id.Name)
				}
				return true
			})
		}
	}
}
