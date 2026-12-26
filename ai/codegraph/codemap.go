package codegraph

import (
	"fmt"
	"slices"
	"strings"
)

// Map is the project's code in a few lines for the system prompt, at most chars characters:
// each file with the declarations of its symbols, those that most others use (in other files,
// tests aside) chosen first (after Aider's repository map), then shown in the order of the
// files. Tests, and variables and constants nothing else uses, are left out. "" when the project has no code it reads.
func (g *Graph) Map(chars int) string {
	g.mu.Lock()
	defer g.mu.Unlock()
	type pick struct {
		s     *Symbol
		score int
	}
	var all []pick
	files := map[string]int{} // the symbols of each file
	for _, s := range g.syms {
		if s.Test || strings.HasSuffix(s.File, "_test.go") {
			continue
		}
		users := map[string]bool{}
		for _, e := range g.in[s] {
			if e.From.File != s.File && !strings.HasSuffix(e.From.File, "_test.go") {
				users[e.From.File+"\x00"+e.From.Name] = true
			}
		}
		score := 2 * len(users)
		if s.Exported {
			score++
		}
		if s.Kind == Type || s.Kind == Func || s.Kind == Method {
			score++
		} else if len(users) == 0 {
			continue
		}
		all = append(all, pick{s, score})
		files[s.File]++
	}
	if len(all) == 0 {
		return ""
	}
	slices.SortStableFunc(all, func(a, b pick) int { return b.score - a.score })
	chosen := map[*Symbol]bool{}
	used := 0
	inFile := map[string]bool{}
	for _, p := range all {
		n := len(mapSig(p.s)) + 2
		if !inFile[p.s.File] {
			n += len(p.s.File) + 3
		}
		if used+n > chars {
			continue
		}
		used += n
		chosen[p.s] = true
		inFile[p.s.File] = true
	}
	var sb strings.Builder
	cur := ""
	left := 0
	for _, s := range g.syms { // by file and line
		if !chosen[s] {
			continue
		}
		if s.File != cur {
			if cur != "" {
				sb.WriteString("\n")
			}
			cur = s.File
			sb.WriteString(s.File + ": ")
		} else {
			sb.WriteString("; ")
		}
		sb.WriteString(mapSig(s))
	}
	for f := range files {
		if !inFile[f] {
			left++
		}
	}
	if left > 0 {
		fmt.Fprintf(&sb, "\n(%d more files)", left)
	}
	return sb.String()
}

// mapSig is a symbol's declaration as the map shows it: without the keyword func.
func mapSig(s *Symbol) string {
	sig := strings.TrimPrefix(s.Sig, "func ")
	return cut(sig, 120)
}
