package chat

import (
	"cmp"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/airole"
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

// RecipeInt is the whole number key of the recipe of a model's conversion into backend's
// programs (recipeConvert): the draft of qualcomm.convert. def when the recipe gives none, or one
// that is not a whole number.
func RecipeInt(name, repo, backend, key string, def int) int {
	c, by := recipeConvert(name, repo, backend)
	if _, ok := c[key]; !ok {
		return def
	}
	n, err := c.Int(by, key)
	if err != nil {
		return def
	}
	return n
}

// RecipeFingerprint is what the recipe of the model named name says of its programs for backend
// (a program format: qnn, intel, coreai or coreml), as a hash: qualcomm.convert with the
// calibration, intel.convert, or apple.convert with what else Apple's takes
// (recipe.File.QualcommFingerprint, AppleFingerprint). "" for no backend (AMD's exports, keyed
// by their versions) and a model of no recipe. A store's record keeps it (the value recipe), and
// CurrentRecipe refuses a record whose model's recipe has changed since. For the Neural Engine's
// programs of a model models.yaml pins them for, the hash of those pins instead (applePins): a
// run of pinned exports reads no recipe, and what it takes changes with them.
func RecipeFingerprint(name, backend string) string { return recipeFingerprint(name, backend, true) }

// ProgramsFingerprint is RecipeFingerprint of the programs a record holds: on the Hexagon NPU
// QNN's packages' recipe even where the model's recipe runs it on ggml's graphs here, a record
// made of QNN's packages for want of its ggml-hexagon package, which CurrentRecipe then refuses so
// that the package is looked for again.
func ProgramsFingerprint(name, backend string) string { return recipeFingerprint(name, backend, false) }

func recipeFingerprint(name, backend string, ggmlHere bool) string {
	if backend == "" {
		return ""
	}
	if pins, ok := applePins(name, "", backend); ok {
		b, _ := json.Marshal(pins) // a map's keys in order
		h := sha256.Sum256(b)
		return "pins:" + hex.EncodeToString(h[:])
	}
	f, err := recipe.Get()
	if err != nil {
		return ""
	}
	m, ok := Lookup(name)
	if !ok {
		return ""
	}
	by := cmp.Or(m.Recipe, m.Name)
	switch {
	case backend == llm.BackendQNN:
		if ggmlHere && f.QualcommGGMLOf(by) != nil && GGMLHere() {
			// ggml's graphs from the ggml-hexagon package: a record prepared for QNN's packages
			// is prepared again (and one for ggml's where they cannot run)
			return "ggml:" + f.GGMLFingerprint(by)
		}
		return f.QualcommFingerprint(by)
	case backend == llm.BackendIntel:
		b, _ := json.Marshal(f.IntelConvertOf(by)) // a map's keys in order
		h := sha256.Sum256(b)
		return hex.EncodeToString(h[:])
	case llm.NeuralEngine(backend):
		return f.AppleFingerprint(by)
	}
	return ""
}

// ApplePinned reports whether backend is the Neural Engine's and models.yaml pins exports for it
// of the model named name (else of repository repo): its run reads no recipe
// (docs/design/self-contained-exports.md).
func ApplePinned(name, repo, backend string) bool {
	_, ok := applePins(name, repo, backend)
	return ok
}

// applePins are the Core AI and Core ML pins by slot of the model named name (else the one of
// repository repo) when backend is the Neural Engine's and models.yaml pins any for it.
func applePins(name, repo, backend string) (map[string]map[string]Pin, bool) {
	if !llm.NeuralEngine(backend) {
		return nil, false
	}
	m, ok := Lookup(name)
	if !ok && repo != "" {
		m, ok = Lookup(repo)
	}
	if !ok || len(m.Slots[CoreAITarget])+len(m.Slots[CoreMLTarget]) == 0 {
		return nil, false
	}
	return map[string]map[string]Pin{CoreAITarget: m.Slots[CoreAITarget], CoreMLTarget: m.Slots[CoreMLTarget]}, true
}

// ValueGiven is the store's value that says a language model's programs are the definitions'
// (models.yaml programs: packages, converted by hand), not made by the recipe: CurrentRecipe
// leaves them.
const ValueGiven = "programs_given"

// CurrentRecipe is a language model role's Usable (airole.Role.Usable): a store's record made
// under another recipe than the model's now (its weight format, its drafts: Gemma 4 E2B's for the
// Hexagon NPU, fp16 to int8, 2026-12-04) counts as not prepared, so that Prepare makes the
// programs the recipe says (or takes them from the sources) instead of the machine running what
// it prepared before. The store's records do not hold the recipe themselves (ai.Store.find), and
// a record of before the value counts as made under another, so prepared once again.
func CurrentRecipe(f airole.Files) error {
	if f.Values[ValueGiven] != "" {
		return nil
	}
	want := RecipeFingerprint(f.Values["name"], f.Values["backend"])
	got := f.Values["recipe"]
	if strings.HasPrefix(got, "ggml:") && f.Path("ggml") == "" {
		// QNN's packages recorded under ggml's recipe (before ProgramsFingerprint)
		return fmt.Errorf("%s was prepared for QNN, and its recipe runs it on ggml's graphs here", f.Values["name"])
	}
	if got != want {
		return fmt.Errorf("the recipe of %s for %s is not the one it was prepared by", f.Values["name"], f.Values["backend"])
	}
	return nil
}
