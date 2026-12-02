package chat

import (
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/recipe"
)

// The built-in definitions merge the built-in recipes into themselves: a model that extends
// another (RTMDet-s, EfficientSAM-S) over its own recipe gives the same recipe.
func TestBuiltinRecipesMerged(t *testing.T) {
	var log strings.Builder
	if err := LoadModels(nil, false, &log); err != nil {
		t.Fatal(err)
	}
	if log.Len() > 0 {
		t.Errorf("warnings: %s", log.String())
	}
	b, err := recipe.Builtin()
	if err != nil {
		t.Fatal(err)
	}
	f, err := recipe.Get()
	if err != nil {
		t.Fatal(err)
	}
	if f == b {
		t.Fatal("the recipes read are the built-in file itself")
	}
	if !reflect.DeepEqual(f.Models, b.Models) {
		for n := range b.Models {
			if !reflect.DeepEqual(f.Models[n], b.Models[n]) {
				t.Errorf("%s's recipe merged is not the built-in one", n)
			}
		}
	}
}

// like is extends' old name: read in a file of the user's, warned; not with extends.
func TestLikeIsExtends(t *testing.T) {
	log, err := userFiles(t, "version: 1\nmodels:\n  mine:\n    like: whisper-large-v3-turbo\n    tag: mine\n")
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(log, "like is extends now") {
		t.Errorf("no warning: %q", log)
	}
	if m, ok := Lookup("mine"); !ok || m.Kind != KindTranscribe {
		t.Errorf("mine: %+v %v", m, ok)
	}
	if _, err := userFiles(t, "version: 1\nmodels:\n  mine:\n    like: whisper-large-v3-turbo\n    extends: whisper-large-v3-turbo\n"); err == nil {
		t.Error("both extends and like read")
	}
}

// A model's recipe: in a definition file is merged over the recipe of the model it extends: a
// derived model writes the arguments it changes, and takes the version, the finish and the
// variants it does not write.
func TestRecipeInDefinitions(t *testing.T) {
	_, err := userFiles(t, `version: 1
models:
  my-gptoss:
    extends: gpt-oss-20b
    tag: mine
    recipe:
      amd:
        args: [gptoss, "{in}", "{out}", --max-seq-len, "4096", --prefill-chunk, "256", --expert-places, "16", --host-route]
`)
	if err != nil {
		t.Fatal(err)
	}
	base, _ := Lookup("gpt-oss-20b")
	m, ok := Lookup("my-gptoss")
	if !ok || m.Recipe != "my-gptoss" {
		t.Fatalf("my-gptoss: %v, recipe %q", ok, m.Recipe)
	}
	if !slices.Contains(m.AMDExport, "4096") || slices.Equal(m.AMDExport, base.AMDExport) {
		t.Errorf("its args: %v (the base's %v)", m.AMDExport, base.AMDExport)
	}
	if !slices.Equal(m.On(24).AMDExport, base.On(24).AMDExport) {
		t.Errorf("the variant of 24 GB: %v, not the base's %v", m.On(24).AMDExport, base.On(24).AMDExport)
	}
	f, _ := recipe.Get()
	// the base's version and finish, not numbers here (raised as the base's recipe changes)
	baseRecipe, _ := f.AMDOf("gpt-oss-20b")
	if a, _ := f.AMDOf("my-gptoss"); a.Version != baseRecipe.Version || len(a.Finish) != len(baseRecipe.Finish) {
		t.Errorf("its recipe: %+v", a)
	}
	if a, _ := f.AMDOf("gpt-oss-20b"); slices.Contains(a.Args, "4096") {
		t.Errorf("the base's recipe changed: %v", a.Args)
	}
	x, err := Explain("my-gptoss")
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(x.Extends, []string{"gpt-oss-20b"}) || x.RecipeOf != "my-gptoss" || !strings.Contains(x.Recipe, "4096") ||
		!strings.Contains(x.Definition, "kind: chat") || strings.Contains(x.Definition, "tag: 20b") {
		t.Errorf("explained: %+v", x)
	}
}

// The user's model-recipes.yaml, beside the user's models.yaml, and those of BONSAIAI_RECIPES are
// read over the built-in one; a change of a built-in model's recipe is warned.
func TestRecipesFiles(t *testing.T) {
	dir := t.TempDir()
	env := filepath.Join(dir, "more.yaml")
	if err := os.WriteFile(env, []byte("version: 1\nmodels:\n  gpt-oss-20b:\n    amd:\n      args: [gptoss, \"{in}\", \"{out}\", --max-seq-len, \"2048\"]\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	// userFiles sets XDG_CONFIG_HOME; the user's file goes there once it has
	cfg := t.TempDir()
	if err := os.MkdirAll(filepath.Join(cfg, "bonsaiai"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(cfg, "bonsaiai", RecipesName), []byte("version: 1\nmodels:\n  gpt-oss-20b:\n    amd:\n      args: [gptoss, \"{in}\", \"{out}\", --max-seq-len, \"1024\"]\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	userFiles(t) // the environment of the tests, then over it:
	t.Setenv("XDG_CONFIG_HOME", cfg)
	t.Setenv("LOCALAPPDATA", os.Getenv("XDG_CONFIG_HOME")) // the folder of settings on Windows
	t.Setenv(RecipesEnv, env)
	var log strings.Builder
	if err := LoadModels(nil, true, &log); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(log.String(), "gpt-oss-20b's recipe is not the built-in one") {
		t.Errorf("no warning: %q", log.String())
	}
	m, _ := Lookup("gpt-oss-20b")
	if !slices.Contains(m.AMDExport, "2048") {
		t.Errorf("BONSAIAI_RECIPES is not over the user's file: %v", m.AMDExport)
	}
	if !slices.Contains(ModelFiles, env) || !slices.Contains(ModelFiles, filepath.Join(cfg, "bonsaiai", RecipesName)) {
		t.Errorf("files read: %v", ModelFiles)
	}

	if err := os.WriteFile(env, []byte("version: 1\ntools:\n  coreai-build: 1.0\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := LoadModels(nil, true, nil); err == nil {
		t.Error("a layer's tools read")
	}
}
