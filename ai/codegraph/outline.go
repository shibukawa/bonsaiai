package codegraph

import (
	"fmt"
	"path"
	"slices"
	"strings"
)

// Outline is a directory's code in a few lines: each file with the names it declares (types
// with "type", methods as Recv.Name), at most chars characters; the tests counted, not listed.
// For a directory with no Go files of its own, the packages beneath it (packages).
func (g *Graph) Outline(dir string, chars int) string {
	g.mu.Lock()
	byFile := map[string][]*Symbol{}
	tests := 0
	for _, s := range g.syms {
		if path.Dir(s.File) != dir {
			continue
		}
		if TestFile(s.File) {
			continue
		}
		byFile[s.File] = append(byFile[s.File], s)
	}
	for rel := range g.files {
		if path.Dir(rel) == dir && TestFile(rel) {
			tests++
		}
	}
	g.mu.Unlock()
	if len(byFile) == 0 {
		return g.packages(dir, chars)
	}
	files := make([]string, 0, len(byFile))
	for f := range byFile {
		files = append(files, f)
	}
	slices.Sort(files)
	var sb strings.Builder
	if strings.HasSuffix(files[0], ".go") {
		fmt.Fprintf(&sb, "Code in %s (package %s):\n", dir, byFile[files[0]][0].Package)
	} else {
		fmt.Fprintf(&sb, "Code in %s:\n", dir)
	}
	for i, f := range files {
		var names []string
		for _, s := range byFile[f] {
			n := s.Qual()
			if s.Kind == Type {
				n = "type " + n
			}
			if s.Kind == Var || s.Kind == Const || s.Abstract {
				continue
			}
			names = append(names, n)
		}
		line := path.Base(f) + ": " + strings.Join(names, ", ")
		if sb.Len()+len(line) > chars {
			fmt.Fprintf(&sb, "[%d more files]\n", len(files)-i)
			break
		}
		sb.WriteString(line + "\n")
	}
	if tests > 0 {
		fmt.Fprintf(&sb, "and %d test files\n", tests)
	}
	return strings.TrimRight(sb.String(), "\n")
}

// packages lists the directories with code beneath dir ("." for all) and their files'
// count, in at most chars characters.
func (g *Graph) packages(dir string, chars int) string {
	g.mu.Lock()
	n := map[string]int{}
	for rel := range g.files {
		if !TestFile(rel) && (dir == "." || strings.HasPrefix(rel, dir+"/")) {
			n[path.Dir(rel)]++
		}
	}
	g.mu.Unlock()
	dirs := make([]string, 0, len(n))
	for d := range n {
		dirs = append(dirs, d)
	}
	slices.Sort(dirs)
	var sb strings.Builder
	if dir == "." {
		sb.WriteString("The directories with code:")
	} else {
		sb.WriteString("The directories with code in " + dir + ":")
	}
	for _, d := range dirs {
		item := fmt.Sprintf(" %s (%d files),", d, n[d])
		if sb.Len()+len(item) > chars {
			sb.WriteString(" ...")
			break
		}
		sb.WriteString(item)
	}
	return strings.TrimSuffix(sb.String(), ",")
}

// Brief is what a name of the code is, in a line or three, for a hint after a grep of it: where
// it is defined, its declaration, and who uses it. A word that names nothing gives the code
// whose names have it (move: MoveItem). "" when nothing matches.
func (g *Graph) Brief(name string, chars int) string {
	g.Refresh()
	syms := g.Lookup(name)
	// the code, not its tests' helpers (backlog: testServer.backlog of a test file)
	syms = slices.DeleteFunc(syms, func(s *Symbol) bool { return s.Test || TestFile(s.File) })
	g.rank(syms)
	if len(syms) == 0 {
		syms = slices.DeleteFunc(g.search([]string{name}, 6), func(s *Symbol) bool { return TestFile(s.File) })
		if len(syms) == 0 {
			return ""
		}
		syms = syms[:min(len(syms), 3)]
		var parts []string
		for _, s := range syms {
			parts = append(parts, fmt.Sprintf("%s (%s:%d)", s.Qual(), s.File, s.Line))
		}
		return cut("code named like "+name+": "+strings.Join(parts, ", "), chars)
	}
	var sb strings.Builder
	for i, s := range syms {
		if i == 2 {
			fmt.Fprintf(&sb, "; and %d more", len(syms)-2)
			break
		}
		if i > 0 {
			sb.WriteString("; ")
		}
		fmt.Fprintf(&sb, "%s is defined at %s:%d: %s", s.Qual(), s.File, s.Line, s.Sig)
		uses, _ := g.Uses(s)
		if len(uses) > 0 {
			var us []string
			for _, e := range uses[:min(len(uses), 3)] {
				us = append(us, fmt.Sprintf("%s (%s:%d)", e.From.In(s.Pkg), e.File, e.Line))
			}
			more := ""
			if len(uses) > 3 {
				more = fmt.Sprintf(" and %d more", len(uses)-3)
			}
			sb.WriteString(". Used by " + strings.Join(us, ", ") + more)
		}
	}
	return cut(sb.String(), chars)
}

// fileOutline is a Go file's declarations with their lines, for a query that is its path ("" for
// another query).
func (g *Graph) fileOutline(q string, chars int) string {
	rel := strings.TrimPrefix(strings.TrimSpace(q), "./")
	g.mu.Lock()
	f := g.files[rel]
	g.mu.Unlock()
	if f == nil {
		return ""
	}
	var sb strings.Builder
	fmt.Fprintf(&sb, "%s declares:\n", rel)
	for i := range f.syms {
		s := &f.syms[i]
		if s.Abstract {
			continue
		}
		line := fmt.Sprintf("  line %d: %s\n", s.Line, cut(s.Sig, 140))
		if sb.Len()+len(line) > chars-100 {
			fmt.Fprintf(&sb, "  [%d more]\n", len(f.syms)-i)
			break
		}
		sb.WriteString(line)
	}
	sb.WriteString("explore NAME shows one's source, what uses it and its tests; read the file for all of it.")
	return sb.String()
}

// HasCode says that the directory ("." for the root) has code (Go, JavaScript, TypeScript,
// Python) or directories of code beneath it.
func (g *Graph) HasCode(dir string) bool {
	_, ok := g.dirOf(dir)
	return ok
}

// Enclosing is the innermost declaration of a file (relative, with slashes) that holds the line,
// a method rather than its class (nil for none). The file is read again first when it changed.
func (g *Graph) Enclosing(rel string, line int) *Symbol {
	g.Refresh()
	return g.enclosing(rel, line)
}

func (g *Graph) enclosing(rel string, line int) *Symbol {
	g.mu.Lock()
	defer g.mu.Unlock()
	f := g.files[rel]
	if f == nil {
		return nil
	}
	var best *Symbol
	for i := range f.syms {
		s := &f.syms[i]
		if s.Line <= line && line <= s.End && (best == nil || s.End-s.Line < best.End-best.Line) {
			best = s
		}
	}
	return best
}
