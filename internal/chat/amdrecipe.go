package chat

import (
	"context"
	"fmt"
	"io"
	"maps"
	"slices"

	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/recipe"
)

// LMTool is the script of tools/amd that exports the language models (and d1's decision
// models) for AMD's NPU: a recipe of it gives the model its AMDExport.
const LMTool = "iron_export_lm.py"

// FLMTool is the script of tools/amd that begins a dense Qwen3.5's export for AMD FastFlowLM's
// overlays (its args as LMTool's: MODEL {in} {out} OPTIONS; no IRON run), whose finish step flm
// qwen35 writes the device images (internal/llm/flmdec.WriteQ35Export).
const FLMTool = "flm_prepare.py"

// FLMGemma4Tool is FLMTool's of a Gemma 4 E4B for AMD FastFlowLM's Gemma 4 overlays (its finish
// step flm gemma4: internal/llm/flmdec.WriteG4Export).
const FLMGemma4Tool = "flm_gemma4_prepare.py"

// FLMNemotronHTool is FLMTool's of a Nemotron-H for AMD FastFlowLM's Qwen4 overlays (its finish
// step flm nemotronh: internal/llm/flmdec.WriteNHExport, from the GGUF its arguments name).
const FLMNemotronHTool = "flm_nemotronh_prepare.py"

// IsFLMTool reports whether script is one that begins an export for FastFlowLM's overlays alone.
func IsFLMTool(script string) bool {
	return script == FLMTool || script == FLMGemma4Tool || script == FLMNemotronHTool
}

// AMDScript is the script of tools/amd model m's export for AMD's NPU is made with (LMTool unless
// its recipe names an FLM tool).
func AMDScript(m Model) string {
	if m.AMDScript != "" {
		return m.AMDScript
	}
	return LMTool
}

// recipeOf is the model whose recipe model name is made by: name when the recipes f have one
// for it, else that of the model it extends (and so on); "" for none.
func (t *table) recipeOf(f *recipe.File, name string) string {
	for seen := []string{}; name != "" && !slices.Contains(seen, name); {
		if _, ok := f.Models[name]; ok {
			return name
		}
		seen = append(seen, name)
		e, ok := t.models[name]
		if !ok {
			return ""
		}
		name = e.Extends
	}
	return ""
}

// applyRecipe gives model m what its recipe (of the model named by, recipeOf, in the recipes f)
// says a run needs: the arguments of tools/amd/iron_export_lm.py (AMDExport), the model's and
// each variant's.
func applyRecipe(f *recipe.File, m *Model, by string) error {
	m.Recipe = by
	if by == "" {
		return nil
	}
	var err error
	// the version of what it makes for Core AI: the recipe's apple.version, as amd's below (of
	// its Core ML packages instead, for a model whose Macs run those: apple.target coreml)
	coreml := f.AppleTarget(by) == recipe.TargetCoreML
	if v := f.AppleVersion(by); v > 0 && !coreml {
		if _, ok := m.Targets[cache.CoreAITarget]; !ok {
			if m.Targets == nil {
				m.Targets = map[string]int{}
			}
			m.Targets[cache.CoreAITarget] = v
		}
	}
	// and of its Core ML packages, which a machine that runs it on the CPU takes in place of its
	// ONNX file (models.yaml's device: cpu for some vendor, or a kind converted from ONNX files
	// whose CPU runs them: CoreMLKinds): the same code writes both, so the same version
	if v := f.AppleVersion(by); v > 0 && (coreml || slices.Contains(slices.Collect(maps.Values(m.Device)), "cpu") || slices.Contains(CoreMLKinds, m.Kind)) {
		if _, ok := m.Targets[cache.CoreMLTarget]; !ok {
			if m.Targets == nil {
				m.Targets = map[string]int{}
			}
			m.Targets[cache.CoreMLTarget] = v
		}
	}
	// and of its packages for the Hexagon NPU, whatever HTP they are compiled for (qnnPlace)
	if v := f.QualcommVersion(by); v > 0 {
		if _, ok := m.Targets[cache.QNNTarget]; !ok {
			if m.Targets == nil {
				m.Targets = map[string]int{}
			}
			m.Targets[cache.QNNTarget] = v
		}
	}
	// and of its package for ggml's graphs on the HTP (qualcomm.ggml, ggmlPlace)
	if g := f.QualcommGGMLOf(by); g != nil {
		if _, ok := m.Targets[cache.GGMLHexagonTarget]; !ok {
			if m.Targets == nil {
				m.Targets = map[string]int{}
			}
			m.Targets[cache.GGMLHexagonTarget] = g.Version
		}
	}
	r, ok := f.AMDOf(by)
	if !ok {
		return nil
	}
	// the version of what it makes for AMD's NPU: the recipe's (the built-in models.yaml gives
	// none; a file of one's own may, over it), for this machine's generation and each its recipe
	// makes (a builder making another's: cache.SetAMDTarget)
	targets := []string{cache.AMDTarget}
	gens, _ := f.AMDGenerations(by)
	for _, g := range gens {
		if t := recipe.AMDTarget(g); !slices.Contains(targets, t) {
			targets = append(targets, t)
		}
	}
	for _, t := range targets {
		if _, ok := m.Targets[t]; r.Version > 0 && !ok {
			if m.Targets == nil {
				m.Targets = map[string]int{}
			}
			m.Targets[t] = r.Version
		}
	}
	if r.Script != LMTool && !IsFLMTool(r.Script) {
		return nil
	}
	if IsFLMTool(r.Script) {
		m.AMDScript = r.Script
	}
	if m.AMDExport, err = lmArgs(r.Args); err != nil {
		return fmt.Errorf("model %s: model-recipes.yaml models.%s.amd: %w", m.Name, by, err)
	}
	for gb, args := range r.Variants {
		v, ok := m.Variants[gb]
		if !ok {
			return fmt.Errorf("model %s: model-recipes.yaml models.%s.amd.variants: %d GB is not a variant of the model (models.yaml variants)", m.Name, by, gb)
		}
		if v.AMDExport, err = lmArgs(args); err != nil {
			return fmt.Errorf("model %s: model-recipes.yaml models.%s.amd.variants.%d: %w", m.Name, by, gb, err)
		}
		m.Variants[gb] = v
	}
	// a variant the recipe has none of runs the recipe's variant of the most memory below it, as
	// the recipe makes it (recipe.AMDModel.argsOn): gpt-oss-20b's of 32 GB, for the Snapdragon's
	// cache, has the export of 24's
	for gb, v := range m.Variants {
		if _, ok := r.Variants[gb]; ok || v.AMDExport != nil {
			continue
		}
		best := 0
		for rg := range r.Variants {
			if rg < gb && rg > best {
				best = rg
			}
		}
		if best > 0 {
			v.AMDExport = m.Variants[best].AMDExport
			m.Variants[gb] = v
		}
	}
	return nil
}

// lmArgs are a recipe's args of iron_export_lm.py as AMDExport holds them: the exporter's model
// and options, without the checkpoint ({in}, after the model) and the export ({out}).
func lmArgs(args []string) ([]string, error) {
	if len(args) < 3 || args[1] != recipe.In || args[2] != recipe.Out {
		return nil, fmt.Errorf("the args of %s are MODEL %s %s OPTIONS", LMTool, recipe.In, recipe.Out)
	}
	out := []string{args[0]}
	for _, a := range args[3:] {
		if a == recipe.In || a == recipe.Out || len(a) > 1 && a[0] == '{' {
			return nil, fmt.Errorf("the options of %s take no placeholder (%s)", LMTool, a)
		}
		out = append(out, a)
	}
	return out, nil
}

// AMDGeneration is the generation of AMD's NPU the exports bonsaiai runs and makes are of
// (cache.AMDTarget: this machine's, or the one a builder makes).
func AMDGeneration() string { return recipe.GenerationOf(cache.AMDTarget) }

// AMDCommand is how model m's export for AMD's NPU (cache.AMDTarget) is made, as its recipe says
// (model-recipes.yaml amd, Model.Recipe; a variant's args on the machine m runs as): the script
// of tools/amd and its arguments with vars put in (recipe.In: what the caller prepared; the
// values of its kind: recipe.Sizes, ...), ExportOut for the export's folder. want are the
// scripts the caller reads the exports of: another is refused.
func AMDCommand(m Model, vars map[string][]string, want ...string) (recipe.Command, error) {
	if m.Recipe == "" {
		return recipe.Command{}, fmt.Errorf("%s has no recipe for AMD's NPU (model-recipes.yaml models.%s.amd)", m.Name, m.Name)
	}
	f, err := recipe.Get()
	if err != nil {
		return recipe.Command{}, err
	}
	c, err := f.AMDCommand(m.Recipe, m.Machine, AMDGeneration(), vars)
	if err != nil {
		return c, err
	}
	if len(want) > 0 && !slices.Contains(want, c.Script) {
		return c, fmt.Errorf("model-recipes.yaml models.%s.amd.script: %s, but bonsaiai reads the exports of %v for %s", m.Recipe, c.Script, want, m.Name)
	}
	return c, nil
}

// RunAMDRecipe makes model m's export for AMD's NPU in out as its recipe says (AMDCommand: vars,
// want), with RunIRON.
func RunAMDRecipe(ctx context.Context, python []string, m Model, vars map[string][]string, out string, log io.Writer, want ...string) error {
	c, err := AMDCommand(m, vars, want...)
	if err != nil {
		return err
	}
	f, err := recipe.Get()
	if err != nil {
		return err
	}
	return RunIRON(ctx, python, m.Name, c.Script, c.Args, out, log, f.AMDFinish(m.Recipe))
}

// AMDOptions are the arguments of model m's recipe for AMD's NPU but those of recipe.In and
// recipe.Out, with vars put in (AMDCommand): what keys an export of a kind keyed by its
// arguments. nil when the recipe does not give them.
func AMDOptions(m Model, vars map[string][]string, want ...string) []string {
	c, err := AMDCommand(m, vars, want...)
	if err != nil {
		return nil
	}
	return c.Options
}

// InVar is the vars of a recipe of only recipe.In: in.
func InVar(in string) map[string][]string { return map[string][]string{recipe.In: {in}} }
