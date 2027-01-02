package modelscmd

import (
	"path/filepath"
	"slices"
	"testing"

	"github.com/alecthomas/kong"

	"github.com/shibukawa/bonsaiai/cmd/bonsaiai-dev/devopt"
	"github.com/shibukawa/bonsaiai/internal/airole"
	"github.com/shibukawa/bonsaiai/internal/backend/coreai"
	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/prep"
	"github.com/shibukawa/bonsaiai/internal/recipe"
)

func TestParseJobs(t *testing.T) {
	jobs, err := parseJobs([]string{"LFM3-1.7B/coreai", "whisper-large-v3-turbo/amd-xdna2", "LFM3-1.7B/coreai-h14g", "LFM3-1.7B/coreai-h13g"}, false)
	if err != nil {
		t.Fatal(err)
	}
	if len(jobs) != 2 || jobs[0].model.Name != "LFM3-1.7B" || jobs[0].target != cache.CoreAITarget || !slices.Equal(jobs[0].archs, []string{"h14g", "h13g"}) || jobs[1].target != cache.AMDTarget {
		t.Errorf("jobs = %+v", jobs)
	}
	if jobs, err := parseJobs([]string{"LFM3-1.7B/coreai-all"}, false); err != nil || len(jobs) != 1 || len(jobs[0].archs) != len(coreai.Archs) {
		t.Errorf("coreai-all = %+v, %v", jobs, err)
	}
	// No target named: the Core AI exports alone (prebuilt programs are opt-in, the user
	// 2026-11-29); with --prebuilt also compiled for the recipe's architectures for a model its
	// recipe prebuilds, on a Mac; the architectures are of the Core AI job, not of the AMD one
	// beside it
	recipes, err := recipe.Builtin()
	if err != nil {
		t.Fatal(err)
	}
	// which models are prebuilt is the recipe's (apple.prebuilt: the image generators stopped on
	// 2026-11-29), not written here; some of these are, so that --prebuilt is tried
	models := []string{"FLUX.2-klein-4B", "flux-3-image-klein", "Anima-Turbo", "Anima-Aesthetic",
		"LFM3-1.7B", "plamo-3-translate-0.8b", "whisper-large-v3-turbo", "MOSS-SoundEffect-v2.0", "DA3-SMALL"}
	if !slices.ContainsFunc(models, func(m string) bool { return recipes.AppleOf(m).Prebuilt }) {
		t.Fatal("none of the models is prebuilt by its recipe: --prebuilt is not tried")
	}
	for _, opt := range []bool{false, true} {
		for _, model := range models {
			prebuilt := recipes.AppleOf(model).Prebuilt
			jobs, err := parseJobs([]string{model}, opt)
			if err != nil {
				t.Errorf("%s: %v", model, err)
				continue
			}
			var want []string
			if opt && prebuilt && canCompile() == nil {
				want = recipes.AppleOf(model).Archs
				if len(want) == 0 {
					t.Errorf("%s: the recipe names no architectures", model)
				}
			}
			core := 0
			for _, j := range jobs {
				switch {
				case j.target == cache.CoreAITarget:
					core++
					if !slices.Equal(j.archs, want) {
						t.Errorf("%s (--prebuilt %v): compiled for %v, want %v", model, opt, j.archs, want)
					}
				case len(j.archs) > 0:
					t.Errorf("%s: %s has architectures %v", model, j.target, j.archs)
				}
			}
			if core != 1 {
				t.Errorf("%s: %d Core AI jobs in %+v", model, core, jobs)
			}
		}
	}
	for _, bad := range []string{"no-such-model", "LFM3-1.7B/coreai-h99", "LFM3-1.7B/intel"} {
		if _, err := parseJobs([]string{bad}, false); err == nil {
			t.Errorf("%s: no error", bad)
		}
	}
}

// TestParseSel: a Core AI export folder is compiled alone, for the architecture after it, or
// with --prebuilt for its recipe's; a folder alone without --prebuilt is an error.
func TestParseSel(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "x.coreai")
	if _, _, err := parseSel([]string{dir}, false); err == nil {
		t.Error("a folder alone without --prebuilt: no error")
	}
	jobs, folders, err := parseSel([]string{dir + "/coreai-h14g", dir, "LFM3-1.7B/coreai"}, true)
	if err != nil {
		t.Fatal(err)
	}
	if len(jobs) != 1 || len(folders) != 2 || folders[0].paths[0] != dir || !slices.Equal(folders[0].archs, []string{"h14g"}) || folders[1].archs != nil {
		t.Errorf("jobs %+v, folders %+v", jobs, folders)
	}
}

// TestForms: LFM3-1.7B has no whole program on 8 GB (tier: none) and has one from 16 GB, two
// exports; asked for 16 GB alone, one.
func TestForms(t *testing.T) {
	m, ok := chat.Lookup("LFM3-1.7B")
	if !ok {
		t.Fatal("no LFM3-1.7B")
	}
	fs := forms(m, nil, "")
	if len(fs) != 2 || fs[0].Run.Tier != "none" || fs[1].Run.Tier != "auto" {
		t.Errorf("forms = %+v", fs)
	}
	if fs := forms(m, []int{16, 32}, ""); len(fs) != 1 || fs[0].Run.Tier != "auto" {
		t.Errorf("forms of 16 and 32 GB = %+v", fs)
	}
}

// TestFormsOfChip: the forms made as on a chip are its own (models.yaml's chips), whatever the
// machine package runs on: FrogNano-4B's M1 form in lut6 with its format rules, the M2's in the
// recipe's lut8, and another target's (of no chip: Qualcomm's) none, its recipe's.
func TestFormsOfChip(t *testing.T) {
	m, ok := chat.Lookup("FrogNano-4B")
	if !ok {
		t.Fatal("no FrogNano-4B")
	}
	for _, c := range []struct{ chip, format string }{{"M1", "lut6"}, {"M2", "lut8"}, {"", ""}} {
		for _, actAs := range []string{"M1", "M2"} {
			undo := chat.ActAsChip(actAs)
			fs := forms(m, nil, c.chip)
			undo()
			if len(fs) != 1 || fs[0].Run.Format != c.format || (c.chip == "M1") != (fs[0].Run.FormatFor != "") {
				t.Errorf("forms as on the %q, on an %s: %+v", c.chip, actAs, fs)
			}
		}
	}
}

// TestRoles: every model of the definitions has what package makes it with for Core AI (prep,
// else a role of the library), and the targets are NPUs that convert without a device.
func TestRoles(t *testing.T) {
	for _, m := range chat.Catalog {
		if prep.For(m, cache.CoreAITarget) == nil && airole.For(m) == nil {
			t.Errorf("%s (%s): nothing makes it for coreai", m.Name, m.Kind)
		}
	}
	n, err := airole.ForTarget(cache.CoreAITarget)
	if err != nil || n.Format != "coreai" || n.AMD() {
		t.Errorf("coreai = %+v, %v", n, err)
	}
	if n, err := airole.ForTarget(cache.AMDTarget); err != nil || !n.AMD() {
		t.Errorf("amd-xdna2 = %+v, %v", n, err)
	}
}

func TestActAsChip(t *testing.T) {
	was := chat.Chip()
	undo := chat.ActAsChip("M1")
	if chat.Chip() != "M1" {
		t.Errorf("chip = %q", chat.Chip())
	}
	undo()
	if chat.Chip() != was {
		t.Errorf("chip after = %q, want %q", chat.Chip(), was)
	}
}

func TestCoreAIPaths(t *testing.T) {
	e := filepath.Join("m", "a.coreai")
	got := coreAIPaths(map[string][]string{
		"packages": {e, filepath.Join(e, "model.aimodel")},
		"encoder":  {filepath.Join("m", "enc.aimodel")},
		"config":   {filepath.Join("r", "config.json")},
	})
	slices.Sort(got)
	if want := []string{e, filepath.Join("m", "enc.aimodel")}; !slices.Equal(got, want) {
		t.Errorf("paths = %v, want %v", got, want)
	}
}

// TestParse: the commands parse under models with the definitions' flag bound.
func TestParse(t *testing.T) {
	var c struct {
		Models Cmd `cmd:""`
	}
	p, err := kong.New(&c, kong.Vars(devopt.Vars))
	if err != nil {
		t.Fatal(err)
	}
	k, err := p.Parse([]string{"models", "--models", "x.yaml", "package", "LFM3-1.7B/coreai", "--memory", "16", "--chip", "M1"})
	if err != nil {
		t.Fatal(err)
	}
	if k.Command() != "models package <MODEL[/TARGET]>" || c.Models.Models != "x.yaml" || !slices.Equal(c.Models.Package.Memory, []int{16}) {
		t.Errorf("parsed %q %+v", k.Command(), c.Models)
	}
	for _, args := range [][]string{{"models", "push", "LFM3-1.7B"}, {"models", "hf", "plan"}, {"models", "fetch", "LFM3-1.7B/coreai", "--no-checkpoint", "--chip", "M1"}, {"models", "package", "x.coreai/coreai-all", "-j", "2", "--no-push"}, {"models", "fetch", "LFM3-1.7B/coreai-h14g"}} {
		if _, err := p.Parse(args); err != nil {
			t.Errorf("%v: %v", args, err)
		}
	}
}

// Every model that has Core AI exports (a preparer or a role makes them) has a version of them in
// model-recipes.yaml (apple.version), so that a change of what makes them is seen
// (testdata/apple-versions.txt); its Targets carry it to the sources (vN): as coreai, or as coreml
// alone for a model whose Macs run Core ML packages (apple.target coreml). A static embedding
// model has none: it runs its checkpoint on the CPU; nor Nemotron-Labs-Cascade-3-30B-A3B, which runs
// on ggml's graphs on Snapdragon alone (its recipe's qualcomm.ggml).
func TestAppleVersionsOfEveryModel(t *testing.T) {
	recipes, err := recipe.Builtin()
	if err != nil {
		t.Fatal(err)
	}
	n := 0
	for _, m := range chat.Catalog {
		if prep.For(m, cache.CoreAITarget) == nil && airole.For(m) == nil || m.Static() || m.Name == "Nemotron-Labs-Cascade-3-30B-A3B" {
			continue
		}
		n++
		v := recipes.AppleVersion(m.Recipe)
		target := cache.CoreAITarget
		if recipes.AppleTarget(m.Recipe) == recipe.TargetCoreML {
			target = cache.CoreMLTarget
			if _, ok := m.Targets[cache.CoreAITarget]; ok {
				t.Errorf("%s: a target coreai beside apple.target coreml", m.Name)
			}
		}
		if v == 0 {
			t.Errorf("%s: no apple.version in model-recipes.yaml (models.%s.apple)", m.Name, m.Name)
		} else if m.Targets[target] != v {
			t.Errorf("%s: Targets[%s] %d, its recipe's version %d", m.Name, target, m.Targets[target], v)
		}
	}
	if n < 40 {
		t.Errorf("%d models with Core AI exports", n)
	}
}
