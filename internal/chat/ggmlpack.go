package chat

import (
	"context"
	"fmt"
	"io"
	"maps"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/llamacpp"
	"github.com/shibukawa/bonsaiai/internal/recipe"
	shared "github.com/shibukawa/bonsaiai/internal/store"
	ggmltools "github.com/shibukawa/bonsaiai/tools/ggml"
)

// GGMLPackKind is the kind of the entry of a model's package for ggml's graphs on the HTP (target
// ggml-hexagon): model.gguf and the checkpoint's tokenizer (ggmlTokenizers), made by llama.cpp's
// converter and llama-quantize
// as its recipe says (qualcomm.ggml), the same for every generation of HTP.
const GGMLPackKind = "ggml-hexagon-package"

// GGMLRecipeOf is model m's qualcomm.ggml: nil when it runs on QNN alone.
func GGMLRecipeOf(m Model) *recipe.QualcommGGML {
	rf, err := recipe.Get()
	if err != nil {
		return nil
	}
	return rf.QualcommGGMLOf(recipeName(m))
}

func recipeName(m Model) string {
	if m.Recipe != "" {
		return m.Recipe
	}
	return m.Name
}

// ggmlPlace is the place of m's ggml-hexagon package and its folder here.
func ggmlPlace(m Model) (place, string, *recipe.QualcommGGML, error) {
	rf, err := recipe.Get()
	if err != nil {
		return place{}, "", nil, err
	}
	g := rf.QualcommGGMLOf(recipeName(m))
	if g == nil {
		return place{}, "", nil, fmt.Errorf("chat: %s has no qualcomm.ggml in model-recipes.yaml", m.Name)
	}
	target := cache.GGMLHexagonTarget
	// the model's files as models.yaml names them, and how the package is made from them
	r := map[string]string{"source": m.Repo}
	addModelFiles(r, m)
	r["kind"], r["target"], r["export"] = GGMLPackKind, target, "chat"
	r["recipe"], r["tools"] = rf.GGMLFingerprint(recipeName(m)), ggmltools.Hash()
	m.Targets = maps.Clone(m.Targets)
	if m.Targets == nil {
		m.Targets = map[string]int{}
	}
	m.Targets[target] = g.Version
	return placeOf(GGMLPackKind, m, target, "chat", r), filepath.Join(cache.Entries(target), m.Name, "chat"), g, nil
}

// GGMLPackageOf is the folder of m's ggml-hexagon package: here already, else from the first
// source that has it (its entry's key the recipe's). It reports whether there is one.
func GGMLPackageOf(ctx context.Context, m Model, log io.Writer) (string, bool) {
	p, dir, _, err := ggmlPlace(m)
	if err != nil {
		return "", false
	}
	here := func() bool {
		e, err := shared.ReadEntry(dir)
		return err == nil && p.takes(e) && exists(filepath.Join(dir, GGMLFile))
	}
	if here() {
		cache.Touch(dir)
		return dir, true
	}
	label := m.Name + " (for ggml's graphs on the HTP)"
	unlock, err := cache.Lock(ctx, dir, label, log)
	if err != nil {
		return "", false
	}
	defer unlock()
	if here() {
		return dir, true
	}
	os.RemoveAll(dir)
	if !fetchFrom(ctx, p, dir, newLabelLog(log, filepath.Base(dir), label)) {
		return "", false
	}
	return dir, here()
}

// MakeGGMLPackage makes m's ggml-hexagon package here and puts it in the sources written back to:
// the checkpoint converted to a BF16 GGUF by llama.cpp's convert_hf_to_gguf.py at the recipe's
// commit (Qwen3.5's merges off, tools/ggml), quantized by the release's llama-quantize, with the
// checkpoint's tokenizer beside it (ggmlTokenizers).
func MakeGGMLPackage(ctx context.Context, m Model, log io.Writer) (string, error) {
	p, dir, g, err := ggmlPlace(m)
	if err != nil {
		return "", err
	}
	if _, err := llamacpp.Of(g.Release, g.Commit); err != nil {
		return "", err
	}
	tools := cache.Sub("tools", "llama.cpp")
	src, err := llamacpp.Source(ctx, g.Commit, tools, log)
	if err != nil {
		return "", err
	}
	quantize, err := llamacpp.Quantize(ctx, g.Release, tools, log)
	if err != nil {
		return "", err
	}
	py, err := llamacpp.Python(ctx)
	if err != nil {
		return "", err
	}
	scripts, err := ggmltools.Extract(cache.Sub("tools", "ggml"))
	if err != nil {
		return "", err
	}
	ck := RepoDir(m.Source())
	if _, err := fetch(ctx, m.Source(), "config.json", log); err != nil {
		return "", err
	}
	if _, err := FetchWeights(ctx, m.Source(), log); err != nil {
		return "", err
	}
	for _, f := range append([]string{"vocab.json", "merges.txt"}, checkpointFiles...) {
		if _, err := fetch(ctx, m.Source(), f, io.Discard); err != nil && !NotFound(err) {
			return "", err
		}
	}
	tmp := dir + ".part"
	os.RemoveAll(tmp)
	if err := os.MkdirAll(tmp, 0o755); err != nil {
		return "", err
	}
	// the tools' logs beside the package, not in it
	run := func(what, logName string, name string, args ...string) error {
		logName = dir + "." + logName
		f, err := os.Create(logName)
		if err != nil {
			return err
		}
		defer f.Close()
		fmt.Fprintf(log, "%s: %s\n", m.Name, what)
		c := exec.CommandContext(ctx, name, args...)
		c.Stdout, c.Stderr = f, f
		if err := c.Run(); err != nil {
			return fmt.Errorf("chat: %s: %s: %w (%s)", m.Name, what, err, logName)
		}
		return nil
	}
	bf16 := filepath.Join(tmp, "model-bf16.gguf")
	if err := run("converting the checkpoint to a GGUF (llama.cpp "+g.Release+")", "convert.log",
		py, "-s", "-E", filepath.Join(scripts, "convert_nofuse.py"), src, ck, "--outtype", "bf16", "--outfile", bf16); err != nil {
		return "", err
	}
	var qargs []string
	if g.Embedding != "" {
		qargs = append(qargs, "--token-embedding-type", g.Embedding)
	}
	for _, k := range sortedKeys(g.Tensors) {
		qargs = append(qargs, "--tensor-type", k+"="+g.Tensors[k])
	}
	qargs = append(qargs, bf16, filepath.Join(tmp, GGMLFile), strings.ToUpper(g.Quant))
	if err := run("quantizing it to "+g.Quant, "quantize.log", quantize, qargs...); err != nil {
		return "", err
	}
	os.Remove(bf16)
	files := ggmlTokenizerFiles(ck)
	if m.Kind == KindDecision {
		// what internal/systemone reads beside the model: the checkpoint's config and the d1
		// temperature
		files = append(files, "config.json", "calibration.json")
	}
	for _, f := range files {
		if err := copyFile(filepath.Join(ck, f), filepath.Join(tmp, f)); err != nil {
			return "", err
		}
	}
	if err := replaceDir(tmp, dir); err != nil {
		return "", err
	}
	e := p.entry
	e.MadeBy = map[string]string{"host": hostName()}
	if _, err := shared.Describe(dir, e); err != nil {
		return "", err
	}
	if len(shared.Writebacks()) == 0 {
		fmt.Fprintf(log, "%s: no source is written back to (%s ?writeback=true): the package stays here (%s)\n", m.Name, shared.SourceEnv, dir)
		return dir, nil
	}
	putConverted(p, dir, labelLog{log, filepath.Base(dir), m.Name + " (for ggml's graphs on the HTP)"})
	return dir, nil
}

func sortedKeys(m map[string]string) []string {
	ks := make([]string, 0, len(m))
	for k := range m {
		ks = append(ks, k)
	}
	slices.Sort(ks)
	return ks
}

// ggmlTokenizers are the tokenizer files a package holds, the first of them in the checkpoint:
// a tokenizer.json, or PLaMo's tokenizer.jsonl with the tokenizer_config.json it is read with.
var ggmlTokenizers = [][]string{{"tokenizer.json"}, {"tokenizer.jsonl", "tokenizer_config.json"}}

// ggmlTokenizerFiles are the tokenizer files of the checkpoint at dir (ggmlTokenizers).
func ggmlTokenizerFiles(dir string) []string {
	for _, fs := range ggmlTokenizers {
		if exists(filepath.Join(dir, fs[0])) {
			return fs
		}
	}
	return ggmlTokenizers[0]
}
