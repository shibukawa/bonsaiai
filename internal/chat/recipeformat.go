package chat

import (
	"cmp"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/recipe"
)

// recipeConvert is the convert of the recipe of the model named name (else the one of repository
// repo) for a conversion into backend's programs: apple.convert for the Neural Engine's (coreai,
// coreml, ""), intel.convert for Intel's NPU, qualcomm.convert for the Hexagon NPU's; empty for
// another backend and for a model of no recipe.
func recipeConvert(name, repo, backend string) (recipe.Convert, string) {
	f, err := recipe.Get()
	if err != nil {
		return recipe.Convert{}, ""
	}
	m, ok := Lookup(name)
	if !ok && repo != "" {
		m, ok = Lookup(repo)
	}
	if !ok {
		return recipe.Convert{}, ""
	}
	by := cmp.Or(m.Recipe, m.Name)
	switch {
	case backend == llm.BackendIntel:
		return f.IntelConvertOf(by), by
	case backend == llm.BackendQNN:
		return f.QualcommConvertOf(by), by
	case llm.NeuralEngine(backend):
		return f.ConvertOf(by), by
	}
	return recipe.Convert{}, ""
}

// RecipeValue is the string key of the recipe of a model's conversion into backend's programs
// (recipeConvert: apple.convert or intel.convert): format, mtp_format, quant. "" when the recipe
// gives none: the architecture's default then (llm.Arch.DefaultFormatFor), as for a model of no
// recipe or one converted by hand.
func RecipeValue(name, repo, backend, key string) string {
	c, by := recipeConvert(name, repo, backend)
	if _, ok := c[key]; !ok {
		return ""
	}
	v, err := c.String(by, key)
	if err != nil {
		return ""
	}
	return v
}

// RecipeInt is the whole number key of the recipe of a model's conversion into backend's
// programs (recipeConvert): dit_group. 0 when the recipe gives none.
func RecipeInt(name, repo, backend, key string) int {
	c, by := recipeConvert(name, repo, backend)
	if _, ok := c[key]; !ok {
		return 0
	}
	v, err := c.Int(by, key)
	if err != nil {
		return 0
	}
	return v
}

// RecipeInts is the list of whole numbers key of the recipe of a model's conversion into
// backend's programs (recipeConvert): seqs. nil when the recipe gives none.
func RecipeInts(name, repo, backend, key string) []int {
	c, by := recipeConvert(name, repo, backend)
	if _, ok := c[key]; !ok {
		return nil
	}
	v, err := c.Ints(by, key)
	if err != nil {
		return nil
	}
	return v
}

// RecipeList is the list of strings key of the recipe of a model's conversion into backend's
// programs (format_for: the rules the conversion takes before those it is asked for), nil when it
// gives none.
func RecipeList(name, repo, backend, key string) []string {
	c, by := recipeConvert(name, repo, backend)
	if _, ok := c[key]; !ok {
		return nil
	}
	v, err := c.Strings(by, key)
	if err != nil {
		return nil
	}
	return v
}
