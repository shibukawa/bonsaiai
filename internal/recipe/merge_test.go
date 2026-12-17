package recipe

import (
	"reflect"
	"slices"
	"testing"
)

// A table is merged key by key, a list replaced whole, a value replaced when written; neither
// recipe is changed.
func TestMergeModel(t *testing.T) {
	base := Model{
		Apple: &Apple{Version: 2, Archs: Strings{"h13g"}, Convert: Convert{"text_group": 4, "head_chunk": 2}},
		AMD: &AMDModel{Version: 3, Script: "iron_export_lm.py", Args: Strings{"m", In, Out, "--q4"},
			Variants: map[int]Strings{16: {"a"}, 24: {"b"}}, Finish: []Step{{Tokenizer: []string{"tokenizer.json"}}}},
	}
	over := Model{
		Apple: &Apple{Convert: Convert{"text_group": 8}},
		AMD:   &AMDModel{Args: Strings{"m", In, Out, "--q6"}, Variants: map[int]Strings{24: {"c"}}},
	}
	keep := clone(reflect.ValueOf(base)).Interface().(Model)
	got := MergeModel(base, over)
	if got.Apple.Version != 2 || !slices.Equal(got.Apple.Archs, Strings{"h13g"}) ||
		got.Apple.Convert["text_group"] != 8 || got.Apple.Convert["head_chunk"] != 2 {
		t.Errorf("apple: %+v", got.Apple)
	}
	if got.AMD.Version != 3 || got.AMD.Script != "iron_export_lm.py" || !slices.Equal(got.AMD.Args, Strings{"m", In, Out, "--q6"}) ||
		!slices.Equal(got.AMD.Variants[16], Strings{"a"}) || !slices.Equal(got.AMD.Variants[24], Strings{"c"}) || len(got.AMD.Finish) != 1 {
		t.Errorf("amd: %+v", got.AMD)
	}
	if !reflect.DeepEqual(base, keep) {
		t.Errorf("the base changed: %+v", base.AMD)
	}
	got.AMD.Finish[0].Tokenizer[0] = "x"
	if base.AMD.Finish[0].Tokenizer[0] != "tokenizer.json" {
		t.Error("the merge shares the base's lists")
	}
	if m := MergeModel(Model{}, over); m.AMD == nil || m.AMD.Version != 0 || m.AMD.Args[3] != "--q6" {
		t.Errorf("over nothing: %+v", m.AMD)
	}
}

// A layer writes models alone; its models are checked once merged.
func TestDecodeLayer(t *testing.T) {
	if _, err := DecodeLayer("mine", []byte("version: 1\napple:\n  jobs: 4\n")); err == nil {
		t.Error("a layer's apple read")
	}
	l, err := DecodeLayer("mine", []byte("version: 1\nmodels:\n  gpt-oss-20b:\n    amd:\n      args: [gptoss, \"{in}\", \"{out}\", --max-seq-len, \"4096\"]\n"))
	if err != nil {
		t.Fatal(err)
	}
	b, err := Builtin()
	if err != nil {
		t.Fatal(err)
	}
	f := b.Over(l)
	if err := f.Check("merged"); err != nil {
		t.Fatal(err)
	}
	// the layer's args over the built-in recipe's, its version and variants kept (the built-in
	// version, not a number here: it is raised as the recipe changes)
	builtin, _ := b.AMDOf("gpt-oss-20b")
	if a, _ := f.AMDOf("gpt-oss-20b"); a.Version != builtin.Version || a.Args[4] != "4096" || len(a.Variants) != len(builtin.Variants) {
		t.Errorf("merged: %+v", a)
	}
	if a, _ := b.AMDOf("gpt-oss-20b"); a.Args[4] != "32768" {
		t.Errorf("the built-in recipes changed: %v", a.Args)
	}
	bad, _ := DecodeLayer("mine", []byte("version: 1\nmodels:\n  new-model:\n    apple:\n      convert: {x: 1}\n"))
	if err := b.Over(bad).Check("merged"); err == nil {
		t.Error("a new model's recipe of no apple.version passed")
	}
}
