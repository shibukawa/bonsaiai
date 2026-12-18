package coding

import (
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
)

// Shortcuts that make a Go check pass without the work: a file left out of the build, a module
// replaced by a stand-in. gpt-oss-20b, asked for an Ebitengine game whose build failed
// (tsumimahjong T5, 2026-12-18), wrote stub/ebiten/v2 with a few of ebiten's names, put
// "replace github.com/hajimehoshi/ebiten/v2 => ./stub/ebiten/v2" in go.mod, and at last
// "//go:build ignore" at the top of main.go: go build and go vet passed, and the game was never
// compiled. write and edit refuse such a change (shortcut); a check that passes with one made
// another way (a command) fails all the same (newShortcuts).

var (
	// a build constraint that leaves the file out of every build
	ignoreRe = regexp.MustCompile(`(?m)^//\s*(go:build|\+build)\s+ignore\s*$`)
	// a replace directive's line (the keyword left out) to a directory of the module's tree
	replaceRe = regexp.MustCompile(`(?m)^(\S+)(?:\s+\S+)?\s+=>\s+(\.{1,2}/\S*)`)
)

// shortcut is why writing next in place of prev at path is refused ("" when it is not): a
// build constraint that leaves a Go file out of the build, or go.mod's replace of a module by
// a directory of this tree, that prev does not have.
func shortcut(path, prev, next string) string {
	switch {
	case strings.HasSuffix(path, ".go") && ignoreRe.MatchString(next) && !ignoreRe.MatchString(prev):
		return "Refused: //go:build ignore leaves " + path + " out of the build, so the check would pass without compiling it. Keep the file in the build and fix the errors the build reports."
	case filepath.Base(path) == "go.mod":
		if added := newReplaces(prev, next); len(added) > 0 {
			return "Refused: go.mod's replace of " + strings.Join(added, ", ") + " by a directory of this project swaps the real module for a stand-in, so the check would pass without the real code. Use the real module; if the build fails, fix the code that uses it."
		}
	}
	return ""
}

// newReplaces are the modules next's go.mod replaces by a local directory and prev's does not.
func newReplaces(prev, next string) []string {
	had := map[string]bool{}
	for _, m := range replaceRe.FindAllStringSubmatch(goModReplaces(prev), -1) {
		had[m[1]] = true
	}
	var out []string
	for _, m := range replaceRe.FindAllStringSubmatch(goModReplaces(next), -1) {
		if !had[m[1]] && !slices.Contains(out, m[1]) {
			out = append(out, m[1])
		}
	}
	return out
}

// goModReplaces is the replace directives of a go.mod without their keyword, one a line (a
// replace ( ... ) block's lines, or a single replace's).
func goModReplaces(mod string) string {
	var sb strings.Builder
	block := false
	for _, l := range strings.Split(mod, "\n") {
		t := strings.TrimSpace(l)
		switch {
		case block && t == ")":
			block = false
		case block:
			sb.WriteString(t + "\n")
		case strings.HasPrefix(t, "replace") && strings.HasSuffix(t, "("):
			block = true
		case strings.HasPrefix(t, "replace "):
			sb.WriteString(strings.TrimSpace(strings.TrimPrefix(t, "replace")) + "\n")
		}
	}
	return sb.String()
}

// shortcuts lists the shortcuts in the tree at dir: "F replaces M" for each module go.mod F
// replaces by a local directory, "F ignored" for each Go file out of every build. Skips .git,
// vendor, node_modules and testdata; looks at maxScan files at most.
func shortcuts(dir string) map[string]bool {
	const maxScan = 5000
	out := map[string]bool{}
	n := 0
	_ = filepath.WalkDir(dir, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return nil
		}
		if d.IsDir() {
			switch d.Name() {
			case ".git", "vendor", "node_modules", "testdata":
				return filepath.SkipDir
			}
			return nil
		}
		if n++; n > maxScan {
			return filepath.SkipAll
		}
		rel, _ := filepath.Rel(dir, p)
		switch {
		case d.Name() == "go.mod":
			if b, err := os.ReadFile(p); err == nil {
				for _, m := range newReplaces("", string(b)) {
					out[rel+" replaces "+m] = true
				}
			}
		case strings.HasSuffix(d.Name(), ".go"):
			if b, err := os.ReadFile(p); err == nil && ignoreRe.Match(b[:min(len(b), 4096)]) {
				out[rel+" ignored"] = true
			}
		}
		return nil
	})
	return out
}

// newShortcuts are the shortcuts of dir now that before did not have, sorted.
func newShortcuts(dir string, before map[string]bool) []string {
	var out []string
	for k := range shortcuts(dir) {
		if !before[k] {
			out = append(out, k)
		}
	}
	slices.Sort(out)
	return out
}
