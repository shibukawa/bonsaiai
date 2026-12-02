package amdtools

import (
	"crypto/sha256"
	"encoding/hex"
	"io/fs"
	"path"
	"regexp"
	"slices"
	"strings"
)

// An export of a chat model (iron_export_lm.py MODEL ...) is keyed by the files of tools/amd it
// reads, not all of them (LMHash): a change to Gemma 4's per-layer table, or to an image model's
// exporter, makes the exports that read it again and leaves the others found. The files are
// lmCommon, the module of the model's entry in iron_export_lm.py's MODELS (lmRoot: read from the
// script, so that a new architecture needs no change here), and those of the flags in lmFlags,
// each with the modules it imports, followed in tools/amd, and the kernels they name (lmClosure).

// lmCommon is what every export of iron_export_lm.py reads: iron_hostple.py too, which export()
// imports for every model (the host's tables).
var lmCommon = []string{"iron_export_lm.py", "iron_export.py", "iron_stream.py", "iron_window.py", "iron_hostple.py"}

// modelsRe is an entry of iron_export_lm.py's MODELS: "MODEL": ("MODULE", "CLASS").
var modelsRe = regexp.MustCompile(`(?m)^\s+"(\w+)": \("([\w.]+)", "\w+"\),`)

// lmRoot is the module of tools/amd of model's entry in iron_export_lm.py's MODELS (none for one
// of IRON's own applications: iron.applications...), and whether MODELS has the model. What the
// model's branch of main installs is the same module (iron_bailing.install, ...) or one it
// imports (TestLMRootsAsBefore).
func lmRoot(model string) (string, bool) {
	b, err := files.ReadFile("iron_export_lm.py")
	if err != nil {
		return "", false
	}
	for _, m := range modelsRe.FindAllStringSubmatch(string(b), -1) {
		if m[1] == model {
			if _, err := files.ReadFile(m[2] + ".py"); err == nil {
				return m[2] + ".py", true
			}
			return "", true
		}
	}
	return "", false
}

// lmFlags is the modules iron_export_lm.py imports for a flag.
var lmFlags = map[string][]string{
	"--verify":   {"iron_verify.py"},
	"--q4-codes": {"iron_q4.py"},
}

var importRe = regexp.MustCompile(`(?m)^\s*(?:from\s+(\w+)\s+import|import\s+(\w+))`)

// LMFiles is the files of tools/amd an export of iron_export_lm.py with args reads, sorted; nil
// for a model iron_export_lm.py's MODELS does not have (then all of them are its key: Hash).
func LMFiles(args []string) []string {
	if len(args) == 0 {
		return nil
	}
	root, ok := lmRoot(args[0])
	if !ok {
		return nil
	}
	roots := slices.Clone(lmCommon)
	if root != "" {
		roots = append(roots, root)
	}
	for _, a := range args[1:] {
		flag, _, _ := strings.Cut(a, "=")
		roots = append(roots, lmFlags[flag]...)
	}
	return lmClosure(files, roots)
}

// lmClosure is roots and the modules of fsys they import (at any depth, whatever the branch),
// and the kernels they name (kernelsOf), sorted. iron_export_lm.py's own imports are not followed
// (the modules of all its models: the roots name the ones a model reads), nor are those of a
// module back to it.
func lmClosure(fsys fs.FS, roots []string) []string {
	seen := map[string]bool{}
	var sources []string
	stack := slices.Clone(roots)
	for len(stack) > 0 {
		p := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		if seen[p] {
			continue
		}
		b, err := fs.ReadFile(fsys, p)
		if err != nil {
			continue
		}
		seen[p] = true
		if !strings.HasSuffix(p, ".py") {
			continue
		}
		sources = append(sources, string(b))
		if p == "iron_export_lm.py" {
			continue
		}
		for _, m := range importRe.FindAllStringSubmatch(string(b), -1) {
			stack = append(stack, m[1]+m[2]+".py")
		}
	}
	for _, k := range kernelsOf(fsys, sources) {
		seen[k] = true
	}
	out := make([]string, 0, len(seen))
	for p := range seen {
		out = append(out, p)
	}
	slices.Sort(out)
	return out
}

// kernelTemplateRe is a kernel's file name a module builds from its parts: f"{fmt}_mv.cc".
var kernelTemplateRe = regexp.MustCompile(`[A-Za-z0-9_]*(?:\{[^{}"'\n]*\}[A-Za-z0-9_]*)+\.(?:cc|h)\b`)

// includeRe is a kernel's #include "FILE".
var includeRe = regexp.MustCompile(`(?m)^\s*#\s*include\s+"([^"]+)"`)

// kernelsOf are the files of kernels/ in fsys that sources (the modules' texts) name: by their
// name (row_affine.cc), or by a name built from parts that matches it (f"{fmt}_mv.cc": q4_mv.cc,
// q6_mv.cc, q8_mv.cc), and the headers of kernels/ those include, sorted. A change to a kernel
// then changes the keys of the exports whose modules name it alone (TestKernelsNamed: every
// kernel is named by some module).
func kernelsOf(fsys fs.FS, sources []string) []string {
	var all []string
	fs.WalkDir(fsys, "kernels", func(p string, d fs.DirEntry, err error) error {
		if err == nil && !d.IsDir() {
			all = append(all, p)
		}
		return nil
	})
	var templates []*regexp.Regexp
	for _, src := range sources {
		for _, t := range kernelTemplateRe.FindAllString(src, -1) {
			parts := regexp.MustCompile(`\{[^{}]*\}`).Split(t, -1)
			for i := range parts {
				parts[i] = regexp.QuoteMeta(parts[i])
			}
			templates = append(templates, regexp.MustCompile("^"+strings.Join(parts, "[A-Za-z0-9_]+")+"$"))
		}
	}
	seen := map[string]bool{}
	var stack []string
	for _, k := range all {
		name := path.Base(k)
		named := slices.ContainsFunc(sources, func(src string) bool { return strings.Contains(src, name) }) ||
			slices.ContainsFunc(templates, func(re *regexp.Regexp) bool { return re.MatchString(name) })
		if named {
			stack = append(stack, k)
		}
	}
	for len(stack) > 0 {
		k := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		if seen[k] {
			continue
		}
		seen[k] = true
		b, err := fs.ReadFile(fsys, k)
		if err != nil {
			continue
		}
		for _, m := range includeRe.FindAllStringSubmatch(string(b), -1) {
			if inc := path.Join(path.Dir(k), m[1]); slices.Contains(all, inc) {
				stack = append(stack, inc)
			}
		}
	}
	out := make([]string, 0, len(seen))
	for k := range seen {
		out = append(out, k)
	}
	slices.Sort(out)
	return out
}

// LMHash is the SHA-256 (hex) of the files an export of iron_export_lm.py with args reads
// (LMFiles: their paths and contents), or Hash for a model iron_export_lm.py does not have.
func LMHash(args []string) (string, error) {
	names := LMFiles(args)
	if names == nil {
		return Hash()
	}
	h := sha256.New()
	for _, p := range names {
		b, err := files.ReadFile(path.Clean(p))
		if err != nil {
			return "", err
		}
		h.Write([]byte(p + "\x00"))
		h.Write(hashed(b))
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// ScriptHash is the SHA-256 (hex) of the files of tools/amd an export of script with args (a
// recipe's, model-recipes.yaml) reads: for iron_export_lm.py, LMHash of its model and options;
// for another, the script, the modules it imports (at any depth) and the kernels they name.
func ScriptHash(script string, args []string) (string, error) {
	if script == "iron_export_lm.py" {
		return LMHash(args)
	}
	if !Has(script) {
		return "", fs.ErrNotExist
	}
	h := sha256.New()
	for _, p := range lmClosure(files, []string{script}) {
		b, err := files.ReadFile(path.Clean(p))
		if err != nil {
			return "", err
		}
		h.Write([]byte(p + "\x00"))
		h.Write(hashed(b))
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}
