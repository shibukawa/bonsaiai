package chat

import (
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"sync/atomic"

	"github.com/goccy/go-yaml"
	"github.com/goccy/go-yaml/ast"

	"github.com/shibukawa/bonsaiai/internal/recipe"
)

// The recipes (model-recipes.yaml, docs/model-recipes.md) are read in layers as the definitions
// are: the built-in file, the machine's and the user's model-recipes.yaml beside their
// models.yaml, the files of RecipesEnv, then each model's recipe: in the definition files. A
// model's recipe is merged over that of the model it extends.

// RecipesEnv lists more recipes files, separated as PATH is (':', ';' on Windows).
const RecipesEnv = "BONSAIAI_RECIPES"

// RecipesName is the name of a recipes file beside a definition file.
const RecipesName = "model-recipes.yaml"

// RecipesFiles are the recipes files read over the built-in one, in order: the machine's and the
// user's (beside SystemModelsFile and UserModelsFile) that are there, then those of RecipesEnv.
func RecipesFiles() []string {
	var out []string
	for _, defs := range []string{SystemModelsFile(), UserModelsFile()} {
		if defs == "" {
			continue
		}
		if p := filepath.Join(filepath.Dir(defs), RecipesName); exists(p) {
			out = append(out, p)
		}
	}
	for _, p := range filepath.SplitList(os.Getenv(RecipesEnv)) {
		if p = strings.TrimSpace(p); p != "" {
			out = append(out, p)
		}
	}
	return out
}

// addRecipes reads a recipes file of the machine's or the user's (recipe.DecodeLayer).
func (t *table) addRecipes(name string, raw []byte) error {
	f, err := recipe.DecodeLayer(name, raw)
	if err != nil {
		return err
	}
	t.recipeLayers = append(t.recipeLayers, f)
	t.files = append(t.files, name)
	return nil
}

// recipes are the recipes merged: the built-in file, the layers over it, the models' recipe:
// over them, and each model's over the one of the model it extends (when it has one of its own;
// one without makes its conversions by the recipe of the model it extends, recipeOf), checked.
// The built-in file is left as it is.
func (t *table) recipes() (*recipe.File, error) {
	builtin, err := recipe.Builtin()
	if err != nil {
		return nil, err
	}
	f := builtin.Over(&recipe.File{})
	f.Apple.Chips = t.chips // the definitions' (models.yaml chips, the user's over the built-in)
	for _, l := range t.recipeLayers {
		f = f.Over(l)
	}
	own := &recipe.File{Models: map[string]recipe.Model{}}
	for _, name := range t.modelOrder {
		if e := t.models[name]; e.Recipe != nil {
			own.Models[name] = *e.Recipe
		}
	}
	f = f.Over(own)

	// a model's own over the one of the model it extends
	merged := map[string]recipe.Model{}
	var resolve func(name string, seen []string) (recipe.Model, bool)
	resolve = func(name string, seen []string) (recipe.Model, bool) {
		if m, ok := merged[name]; ok {
			return m, true
		}
		if slices.Contains(seen, name) {
			return recipe.Model{}, false // the cycle is resolve's error
		}
		mine, has := f.Models[name]
		var base recipe.Model
		hasBase := false
		if e, ok := t.models[name]; ok && e.Extends != "" {
			base, hasBase = resolve(e.Extends, append(seen, name))
		}
		switch {
		case !has:
			return base, hasBase
		case hasBase:
			mine = recipe.MergeModel(base, mine)
		}
		merged[name] = mine
		return mine, true
	}
	for _, name := range t.modelOrder {
		resolve(name, nil)
	}
	for name, m := range merged {
		f.Models[name] = m
	}

	name := "model-recipes.yaml"
	if len(t.recipeLayers) > 0 || len(own.Models) > 0 {
		name = "the recipes merged (model-recipes.yaml, its layers and the models' recipe:)"
	}
	if err := f.Check(name); err != nil {
		return nil, err
	}
	// the conversions pinned for a built-in model (models.yaml exports, hub) are of its built-in
	// recipe
	for _, n := range slices.Sorted(func(yield func(string) bool) {
		for n := range builtin.Models {
			if !yield(n) {
				return
			}
		}
	}) {
		if !reflect.DeepEqual(f.Models[n], builtin.Models[n]) {
			t.warn("recipes", "model %s's recipe is not the built-in one: the conversions pinned for it are of the built-in recipe", n)
		}
	}
	return f, nil
}

// recipeYAML is model name's recipe as the merged recipes give it (Model.Recipe's), for a
// listing: "" for a model with none.
func recipeYAML(f *recipe.File, by string) (string, error) {
	m, ok := f.Models[by]
	if !ok {
		return "", nil
	}
	raw, err := marshalOmitEmpty(m)
	if err != nil {
		return "", fmt.Errorf("recipe of %s: %w", by, err)
	}
	return string(raw), nil
}

// resolved is the table of the definitions read last (LoadModels), for Explain.
var resolved atomic.Pointer[table]

// Explanation is how the definitions make a model (Explain): bonsaiai-dev models check shows it.
type Explanation struct {
	Name string
	// Files are the definition files that wrote the model, in order.
	Files []string
	// Extends are the models it extends, the nearest first.
	Extends []string
	// Definition is the model's definition as its files and those it extends make it (YAML).
	Definition string
	// RecipeOf is the model whose recipe makes its conversions ("" for none: Name's own when it
	// has one), and Recipe that recipe merged (YAML).
	RecipeOf string
	Recipe   string
}

// Explain is how the definitions read last make model name (a model's name, not a family's or a
// use's).
func Explain(name string) (Explanation, error) {
	t := resolved.Load()
	if t == nil {
		return Explanation{}, fmt.Errorf("chat: no definitions read")
	}
	if _, ok := t.models[name]; !ok {
		return Explanation{}, fmt.Errorf("chat: no model %s in the definitions", name)
	}
	x := Explanation{Name: name, Files: slices.Clone(t.origin[name])}
	for n, seen := t.models[name].Extends, []string{name}; n != "" && !slices.Contains(seen, n); {
		x.Extends, seen = append(x.Extends, n), append(seen, n)
		e, ok := t.models[n]
		if !ok {
			break
		}
		n = e.Extends
	}
	e, err := t.resolve(name, nil)
	if err != nil {
		return x, err
	}
	shown := *e
	shown.Recipe, shown.Extends = nil, ""
	raw, err := marshalOmitEmpty(&shown)
	if err != nil {
		return x, fmt.Errorf("chat: %s: %w", name, err)
	}
	x.Definition = string(raw)
	x.RecipeOf = t.recipeOf(t.recipeFile, name)
	if x.Recipe, err = recipeYAML(t.recipeFile, x.RecipeOf); err != nil {
		return x, err
	}
	return x, nil
}

// marshalOmitEmpty writes v as YAML without its empty fields, a list of values on one line
// ([a, b]) as the definition files write them.
func marshalOmitEmpty(v any) ([]byte, error) {
	n, err := yaml.ValueToNode(v, yaml.OmitEmpty())
	if err != nil {
		return nil, err
	}
	ast.Walk(flowLists{}, n)
	return []byte(n.String() + "\n"), nil
}

// flowLists makes the lists of values (not of tables) flow (ast.Walk).
type flowLists struct{}

func (flowLists) Visit(n ast.Node) ast.Visitor {
	if s, ok := n.(*ast.SequenceNode); ok {
		if !slices.ContainsFunc(s.Values, func(v ast.Node) bool { _, ok := v.(*ast.MappingNode); return ok }) {
			s.SetIsFlowStyle(true)
		}
	}
	return flowLists{}
}
