package modelscmd

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"os"
	"os/signal"
	"path/filepath"
	"runtime"
	"slices"
	"sort"
	"strings"
	"time"

	"github.com/shibukawa/bonsaiai/cmd/bonsaiai-dev/devopt"
	"github.com/shibukawa/bonsaiai/cmd/bonsaiai-dev/sourcescmd"
	"github.com/shibukawa/bonsaiai/internal/airole"
	"github.com/shibukawa/bonsaiai/internal/backend/coreai"
	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/console"
	devenv "github.com/shibukawa/bonsaiai/internal/dev"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/prep"
	"github.com/shibukawa/bonsaiai/internal/recipe"
	shared "github.com/shibukawa/bonsaiai/internal/store"
)

// PackageCmd is bonsaiai-dev models package: each model made ready for a target as the apps make it
// on their first run there (airole.Role.Prepare), on this machine whatever its NPU: the programs
// are converted (or taken from the sources), not loaded. For coreai-ARCH the Core AI exports are
// then compiled for that architecture of the Neural Engine with coreai-build (compile, macOS).
// What is made goes in the sources written back to, as the first run's does.
type PackageCmd struct {
	Sel    []string `arg:"" name:"MODEL[/TARGET]" help:"Models of the definitions, each for a target (amd-xdna2; coreai, the generic exports; coreai-ARCH, those compiled for an architecture of the Neural Engine, h14g..., coreai-all for every one; coreml, the Core ML packages bonsaiai's own executor runs on the CPU in place of the ONNX file, of the models the definitions put on the CPU; qnn-ARCH, a chat model compiled offline for an architecture of Qualcomm's HTP, v73 or v81, as one package that runs it alone, qnn for every one model-recipes.yaml compiles for: on any Windows, QAIRT's compiler taken from Qualcomm) or for the targets its definition gives versions for (targets), else what its recipe makes (model-recipes.yaml: the Core AI exports prebuilt for its architectures, a chat model's packages for every HTP of qualcomm.prebuild when it gives them a version). A Core AI export folder or program (DIR[/coreai-ARCH]) is compiled alone, for the architectures of its model's recipe when none is named."`
	Memory []int    `help:"Only the forms of machines of these GB (bonsaiai-chat --memory); every form the definitions give when left out." placeholder:"GB"`
	Chip   []string `help:"For coreai, only the exports of Macs of these chips (M1, M2, ...); one of each kind of chip whose exports differ when left out (chat.ExportChips: M1, M2 for the later ones)." placeholder:"CHIP"`
	// Prebuilt is opt-in (the user, 2026-11-29): the devices' compiles are preferred while
	// coreai-build's programs of a chip keep failing there in ways an offline build does not see
	// (garbled answers, bands in pictures), in the hope a later toolchain mends them
	Prebuilt bool `help:"Also compile the Core AI exports of the models whose recipe prebuilds them (model-recipes.yaml apple.prebuilt) for the recipe's architectures, and put them in the sources. Without it a model's build makes its exports (.aimodel) alone, which the Macs compile; MODEL/coreai-ARCH compiles for that architecture all the same."`
	compileFlags
}

// targets are the targets package makes conversions for; coreai-ARCH is coreai's compiled.
var targets = []string{cache.AMDTarget, cache.CoreAITarget, cache.CoreMLTarget}

// job is a model to make ready for a target; for coreai, archs are the architectures its exports
// are compiled for (none: the generic exports alone).
type job struct {
	model  chat.Model
	target string
	archs  []string
}

// prepared is what a job's preparation of a form gave (airole.Files), as a Mac of chip converts
// ("" for another target's, of no chip).
type prepared struct {
	job   job
	files airole.Files
	chip  string
}

// folder is Core AI export folders and programs to compile for archs (none: the recipe's) as
// model's recipe says ("": each export's model's).
type folder struct {
	paths []string
	archs []string
	model string
}

func (x PackageCmd) Run(d *devopt.Defs) error {
	if err := d.Load(); err != nil {
		return err
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	jobs, folders, err := parseSel(x.Sel, x.Prebuilt)
	if err != nil {
		return err
	}
	if len(folders) > 0 || slices.ContainsFunc(jobs, func(j job) bool { return len(j.archs) > 0 }) {
		if err := canCompile(); err != nil {
			return err
		}
	}
	if len(shared.Writebacks()) == 0 {
		fmt.Fprintf(os.Stderr, "no source is written back to (%s ?writeback=true): what is made stays here\n", shared.SourceEnv)
	}
	done, err := prepare(ctx, jobs, x.Memory, x.Chip, nil)
	if err != nil {
		return err
	}
	for _, p := range done {
		if len(p.job.archs) > 0 {
			if paths := coreAIPaths(p.files.Paths); len(paths) > 0 {
				// the exports made as a chip converts, for the architectures that take them: a
				// chip's own export is not compiled for the others, nor theirs for it (FLUX.2
				// klein's for an M1, whose programs of the others' draw noise)
				archs := slices.DeleteFunc(slices.Clone(p.job.archs), func(arch string) bool { return p.chip != "" && !chat.TakesExportsOf(arch, p.chip) })
				if len(archs) > 0 {
					folders = append(folders, folder{paths, archs, p.job.model.Name})
				} else {
					fmt.Fprintf(os.Stderr, "%s: its exports as on the %s are compiled for none of %s (another chip's)\n", p.job.model.Name, p.chip, strings.Join(p.job.archs, " "))
				}
			}
		}
	}
	for _, j := range jobs {
		if len(j.archs) > 0 && !slices.ContainsFunc(done, func(p prepared) bool { return p.job.model.Name == j.model.Name && len(coreAIPaths(p.files.Paths)) > 0 }) {
			return fmt.Errorf("%s has no Core AI exports to compile", j.model.Name)
		}
	}
	for _, f := range folders {
		if err := compile(ctx, f.paths, f.archs, f.model, x.compileFlags); err != nil {
			return err
		}
	}
	return nil
}

// parseSel reads MODEL[/TARGET]s and Core AI export folders (DIR[/coreai-ARCH]).
func parseSel(sel []string, prebuilt bool) ([]job, []folder, error) {
	var models []string
	var folders []folder
	for _, s := range sel {
		dir, target := s, ""
		if i := strings.LastIndexByte(s, '/'); i >= 0 && strings.HasPrefix(s[i+1:], cache.CoreAITarget+"-") {
			dir, target = s[:i], s[i+1:]
		}
		if name, _, _ := strings.Cut(s, "/"); !isPath(dir) || isModel(name) && !exists(dir) {
			models = append(models, s)
			continue
		}
		var archs []string
		if target != "" {
			var err error
			if archs, err = archsOf(target); err != nil {
				return nil, nil, fmt.Errorf("%s: %w", s, err)
			}
		}
		if target == "" {
			// a folder alone: for the recipe's architectures, not only this Mac's, when asked
			if !prebuilt {
				return nil, nil, fmt.Errorf("%s: a folder alone is compiled with --prebuilt (for its recipe's architectures) or for an architecture named (%s/%s-ARCH)", s, s, cache.CoreAITarget)
			}
			archs = nil
		}
		folders = append(folders, folder{[]string{dir}, archs, ""})
	}
	jobs, err := parseJobs(models, prebuilt)
	return jobs, folders, err
}

// archsOf are the architectures target coreai-ARCH names (coreai-all: every one, coreai.Archs).
func archsOf(target string) ([]string, error) {
	arch, ok := strings.CutPrefix(target, cache.CoreAITarget+"-")
	switch {
	case !ok:
		return nil, fmt.Errorf("no target %q", target)
	case arch == "all":
		return coreai.Archs, nil
	case slices.Contains(coreai.Archs, arch):
		return []string{arch}, nil
	}
	return nil, fmt.Errorf("no architecture %q of the Neural Engine (%s, all)", arch, strings.Join(coreai.Archs, ", "))
}

// parseJobs reads MODEL[/TARGET]s: a model's coreai-ARCHs are one job of coreai. With prebuilt, a
// model named alone whose recipe prebuilds it has its exports compiled for the recipe's
// architectures too.
func parseJobs(sel []string, prebuilt bool) ([]job, error) {
	var jobs []job
	for _, s := range sel {
		name, target, _ := strings.Cut(s, "/")
		m, ok := chat.Lookup(name)
		if !ok {
			return nil, fmt.Errorf("%s is not a model of the definitions (bonsaiai-chat models, bonsaiai-audio models, bonsaiai-image models)", name)
		}
		var ts []string
		var archs []string
		switch {
		case strings.HasPrefix(target, cache.CoreAITarget+"-"):
			var err error
			if archs, err = archsOf(target); err != nil {
				return nil, fmt.Errorf("%s: %w", s, err)
			}
			ts = []string{cache.CoreAITarget}
		case target == cache.QNNTarget || strings.HasPrefix(target, cache.QNNTarget+"-"):
			// a model compiled offline for an architecture of the Hexagon NPU's HTP, or for
			// every one the recipes compile for (qnnPackaged)
			var err error
			if ts, err = qnnTargets(m, target); err != nil {
				return nil, fmt.Errorf("%s: %w", s, err)
			}
		case target == cache.GGMLHexagonTarget:
			// a package for ggml's graphs on the HTP, one for every generation (qualcomm.ggml)
			if chat.GGMLRecipeOf(m) == nil {
				return nil, fmt.Errorf("%s: no qualcomm.ggml in its recipe (model-recipes.yaml)", s)
			}
			ts = []string{target}
		case recipe.GenerationOf(target) != "":
			// an export for AMD's NPU of a generation: one its recipe makes, and bonsaiai runs
			if err := amdGeneration(m, recipe.GenerationOf(target)); err != nil {
				return nil, fmt.Errorf("%s: %w", s, err)
			}
			ts = []string{target}
		case target != "":
			if !slices.Contains(targets, target) {
				return nil, fmt.Errorf("%s: no target %q (%s, %s-ARCH, %s-ARCH)", s, target, strings.Join(targets, ", "), cache.CoreAITarget, cache.QNNTarget)
			}
			ts = []string{target}
		default:
			for _, t := range targets {
				// (AMD's from its recipe, below, which gives its version too)
				// (the Core ML packages only of a model the definitions put on the CPU, or whose Macs
				// run them in place of Core AI's exports (apple.target coreml: no coreai target): the
				// others' CPU runs them only when asked, MODEL/coreml makes them)
				_, coreai := m.Targets[cache.CoreAITarget]
				if t == cache.CoreMLTarget && coreai && !slices.Contains(slices.Collect(maps.Values(m.Device)), "cpu") {
					continue
				}
				if _, ok := m.Targets[t]; ok && recipe.GenerationOf(t) == "" {
					ts = append(ts, t)
				}
			}
			recipes, err := recipe.Get()
			if err != nil {
				return nil, err
			}
			// a model's packages for every HTP, when its recipe gives them a version (on
			// Windows, which runs QAIRT's compiler)
			if m.Targets[cache.QNNTarget] > 0 && qnnPackaged(m) {
				if err := canCompileQNN(); err != nil {
					fmt.Fprintf(os.Stderr, "%s: its packages for the Hexagon NPU (%s/%s): %v: skipped here\n", m.Name, m.Name, cache.QNNTarget, err)
				} else if qts, err := qnnTargets(m, cache.QNNTarget); err == nil {
					ts = append(ts, qts...)
				}
			}
			// its package for ggml's graphs on the HTP, when its recipe runs it there (qualcomm.ggml)
			if chat.GGMLRecipeOf(m) != nil {
				ts = append(ts, cache.GGMLHexagonTarget)
			}
			// and what its recipe makes: the exports for AMD's NPU of its generations (but
			// on a Mac, which has no IRON)
			if _, ok := recipes.AMDOf(m.Recipe); ok {
				gens, skips := recipes.AMDGenerations(m.Recipe)
				for _, sk := range skips {
					fmt.Fprintf(os.Stderr, "%s: not made for %s (model-recipes.yaml skip: %s, %s)\n", m.Name, sk.Generation, sk.Why, sk.Checked)
				}
				for _, gen := range gens {
					t := recipe.AMDTarget(gen)
					switch err := amdGeneration(m, gen); {
					case err != nil:
						fmt.Fprintf(os.Stderr, "%s: %v: skipped\n", m.Name, err)
					case slices.Contains(ts, t):
					case canExportAMD() != nil:
						fmt.Fprintf(os.Stderr, "%s: its recipe's exports for AMD's NPU (%s/%s) are made on Linux or Windows with IRON: skipped here\n", m.Name, m.Name, t)
					default:
						ts = append(ts, t)
					}
				}
			}
			// The Core AI exports are among ts already (the recipe's apple.version is the model's
			// target's version); with --prebuilt, a model its recipe prebuilds (apple.prebuilt)
			// has them compiled for the recipe's architectures too
			if a := recipes.AppleOf(m.Recipe); prebuilt && a.Prebuilt && len(a.Archs) > 0 {
				if err := canCompile(); err != nil {
					fmt.Fprintf(os.Stderr, "%s: its recipe's prebuilt programs (%s/%s-ARCH) are compiled on a Mac: skipped here\n", m.Name, m.Name, cache.CoreAITarget)
				} else {
					if !slices.Contains(ts, cache.CoreAITarget) {
						ts = append(ts, cache.CoreAITarget)
					}
					archs = a.Archs
				}
			}
			if len(ts) == 0 {
				return nil, fmt.Errorf("%s: neither its definition nor its recipe (model-recipes.yaml) gives versions of targets this machine makes: name one (%s/%s)", m.Name, m.Name, strings.Join(targets, ", "+m.Name+"/"))
			}
		}
		for _, t := range ts {
			archs := archs
			if t != cache.CoreAITarget { // the architectures are the Core AI exports'
				archs = nil
			}
			i := slices.IndexFunc(jobs, func(j job) bool { return j.model.Name == m.Name && j.target == t })
			if i < 0 {
				jobs = append(jobs, job{m, t, archs})
				continue
			}
			for _, a := range archs {
				if !slices.Contains(jobs[i].archs, a) {
					jobs[i].archs = append(jobs[i].archs, a)
				}
			}
		}
	}
	return jobs, nil
}

// prepare makes the jobs' models ready, each form of each (forms), and waits for what goes in
// the sources. It returns the files each form's preparation gave (airole.Files), in order. Given
// missing, nothing is converted (llm.WithFetchOnly): what is neither here nor in the sources is
// added to it, and the rest goes on.
func prepare(ctx context.Context, jobs []job, memory []int, chips []string, missing *[]string) ([]prepared, error) {
	if missing != nil {
		ctx = llm.WithFetchOnly(ctx)
	}
	// skip is whether err is of what is not in the sources, then noted, when nothing is converted
	skip := func(what string, err error) bool {
		var nf *llm.NotFetchedError
		if missing == nil || !errors.As(err, &nf) {
			return false
		}
		fmt.Fprintf(os.Stderr, "%s: %v\n", what, err)
		*missing = append(*missing, what+": "+filepath.Base(nf.What))
		return true
	}
	for _, c := range chips {
		if !slices.Contains(chat.Chips, c) {
			return nil, fmt.Errorf("no chip %q (%s)", c, strings.Join(chat.Chips, ", "))
		}
	}
	log := console.Log(os.Stderr)
	var out []prepared
	for _, j := range jobs {
		if j.target == cache.GGMLHexagonTarget {
			// a GGUF converted and quantized by llama.cpp's tools (chat.MakeGGMLPackage), and the
			// packages made from it with tensors quantized again for machines of less memory
			// (qualcomm.ggml.requant), or with nothing converted, taken from the sources
			for _, name := range append([]string{""}, chat.GGMLRequants(j.model)...) {
				what := j.model.Name + " (" + j.target + ")"
				if name != "" {
					what = j.model.Name + " (" + j.target + ", requant " + name + ")"
				}
				start := time.Now()
				var f airole.Files
				if missing != nil {
					dir, ok := chat.GGMLPackageFor(ctx, j.model, name, log)
					if !ok {
						fmt.Fprintf(os.Stderr, "%s: not in the sources\n", what)
						*missing = append(*missing, what)
						continue
					}
					f.Set("ggml", dir)
				} else if dir, ok := chat.GGMLPackageFor(ctx, j.model, name, log); ok && devenv.Value("ggml.retokenize") == "" {
					// made before, its key the recipe's: here or in the sources already
					fmt.Fprintf(os.Stderr, "%s: here or in the sources already\n", what)
					f.Set("ggml", dir)
				} else {
					fmt.Fprintf(os.Stderr, "%s: making its package\n", what)
					dir, err := chat.MakeGGMLPackageFor(ctx, j.model, name, log)
					if err != nil {
						return out, fmt.Errorf("%s: %w", what, err)
					}
					f.Set("ggml", dir)
					fmt.Fprintf(os.Stderr, "%s: ready in %s\n", what, time.Since(start).Round(time.Second))
				}
				out = append(out, prepared{j, f, ""})
			}
			continue
		}
		if recipe.GenerationOf(j.target) != "" && j.model.Kind == chat.KindChat {
			// IRON's exports of chat models, every form of their recipe (sourcescmd.AMDForms), for
			// the generation of the target (another than this machine's: cross-built, as IRON
			// compiles without the NPU)
			if len(j.model.AMDExport) == 0 {
				return out, fmt.Errorf("%s has no recipe of iron_export_lm.py (model-recipes.yaml)", j.model.Name)
			}
			if err := func() error {
				defer cache.SetAMDTarget(j.target)()
				if missing == nil {
					return (sourcescmd.AMDExport{Model: []string{j.model.Name}}).Make(ctx, memory)
				}
				for _, m := range sourcescmd.AMDFormsOn(j.model, memory) {
					if _, err := chat.PrepareAMD(chat.WithModel(ctx, m), m, log); err != nil && !skip(m.Name+" ("+j.target+")", err) {
						return fmt.Errorf("%s: %w", m.Name, err)
					}
				}
				return nil
			}(); err != nil {
				return out, err
			}
			continue
		}
		// what package makes every form with (prep), else the library's role (airole)
		name, makeReady := "", (func(airole.PrepareEnv) (airole.Files, error))(nil)
		if p := prep.For(j.model, j.target); p != nil {
			name, makeReady = p.Name, p.Prepare
		} else if r := airole.For(j.model); r != nil {
			name, makeReady = r.Name, r.Make
		} else {
			return out, fmt.Errorf("%s: bonsaiai-dev models package does not make %s models yet (run its command once on %s)", j.model.Name, j.model.Kind, j.target)
		}
		npu, err := airole.ForTarget(j.target)
		if err != nil {
			return out, err
		}
		// a Mac's exports differ by its chip: each kind's (chat.ExportChips), as a Mac of it
		// converts; another target's are of no chip
		on := []string{""}
		if j.target == cache.CoreAITarget {
			if on = chips; len(on) == 0 {
				on = chat.ExportChips
			}
		}
		for _, chip := range on {
			if chip != "" && slices.Contains(j.model.NotOn, chip) {
				fmt.Fprintf(os.Stderr, "%s: not run on the %s (not_on)\n", j.model.Name, chip)
				continue
			}
			for _, m := range forms(j.model, memory, chip) {
				what := j.target
				if chip != "" {
					what += " as on the " + chip
				}
				start := time.Now()
				fmt.Fprintf(os.Stderr, "%s: %s for %s%s\n", m.Name, name, what, formNote(m, j.model))
				undo := chat.ActAsChip(chip)
				mctx := chat.WithModel(ctx, m)
				if arch, ok := strings.CutPrefix(j.target, cache.QNNTarget+"-"); ok {
					mctx = chat.WithQNNPackage(mctx, arch) // converted, compiled offline and put as one package
				}
				f, err := makeReady(airole.PrepareEnv{Ctx: mctx, Model: m, Base: m, Dir: chat.ModelDir(m), NPU: npu, Log: log})
				undo()
				if err != nil {
					if skip(m.Name+" ("+what+")", err) {
						continue
					}
					return out, fmt.Errorf("%s (%s): %w", m.Name, what, err)
				}
				fmt.Fprintf(os.Stderr, "%s: ready for %s in %s\n", m.Name, what, time.Since(start).Round(time.Second))
				if missing == nil {
					putHere(f)
				}
				out = append(out, prepared{j, f, chip})
			}
		}
	}
	shared.Flush(ctx)
	return out, ctx.Err()
}

// qnnTargets are the targets of model m's packages for the Hexagon NPU target asks for: qnn-ARCH,
// or qnn for every architecture model-recipes.yaml compiles for (qualcomm.prebuild).
func qnnTargets(m chat.Model, target string) ([]string, error) {
	if !qnnPackaged(m) {
		return nil, fmt.Errorf("%s has no package for the Hexagon NPU (%s): its recipe gives them no version (model-recipes.yaml models.%s.qualcomm.version)", m.Name, target, m.Name)
	}
	if err := canCompileQNN(); err != nil {
		return nil, err
	}
	recipes, err := recipe.Get()
	if err != nil {
		return nil, err
	}
	archs := recipes.QualcommArchs()
	if target == cache.QNNTarget {
		var ts []string
		for _, a := range archs {
			ts = append(ts, cache.QNNTarget+"-"+a)
		}
		return ts, nil
	}
	if a := strings.TrimPrefix(target, cache.QNNTarget+"-"); !slices.Contains(archs, a) {
		return nil, fmt.Errorf("model-recipes.yaml compiles for no HTP %s (qualcomm.prebuild: %s)", a, strings.Join(archs, ", "))
	}
	return []string{target}, nil
}

// qnnPackaged reports whether model m goes in the sources as packages compiled for an HTP: a
// chat model (internal/chat qnnprebuilt.go), and any other whose recipe gives its packages a
// version (the music models': internal/music qnn.go; the others', what their role's prepare
// made: internal/chat qnnfiles.go).
func qnnPackaged(m chat.Model) bool { return m.Kind == chat.KindChat || m.Targets[cache.QNNTarget] > 0 }

// canCompileQNN is why QAIRT's compiler does not run here: it is Windows' (x86-64, or on Arm
// under its emulation, internal/qnn/qnnprep).
func canCompileQNN() error {
	if runtime.GOOS != "windows" {
		return fmt.Errorf("QAIRT's compiler runs on Windows, not %s", runtime.GOOS)
	}
	return nil
}

// amdGeneration is why model m's export for generation gen of AMD's NPU is not made: its recipe
// skips gen (model-recipes.yaml skip), or bonsaiai does not run that generation's exports yet
// (recipe.Built); nil when it is made.
func amdGeneration(m chat.Model, gen string) error {
	recipes, err := recipe.Get()
	if err != nil {
		return err
	}
	_, skips := recipes.AMDGenerations(m.Recipe)
	for _, sk := range skips {
		if sk.Generation == gen {
			return fmt.Errorf("its recipe makes no export for %s (model-recipes.yaml skip: %s, %s)", gen, sk.Why, sk.Checked)
		}
	}
	if !slices.Contains(recipe.Built, gen) {
		return fmt.Errorf("bonsaiai does not run the exports of %s (%s) yet: none is made", gen, recipe.AMDTarget(gen))
	}
	return nil
}

// forms are model m as Macs of chip ("" for no chip of Apple's: another target's) with each
// memory run it (Model.OnChip), once for each way to run it: the model itself and each variant
// whose Run differs, with the chip's (Model.Chips). Given memory, those of its GB alone.
func forms(m chat.Model, memory []int, chip string) []chat.Model {
	gbs := memory
	if len(gbs) == 0 {
		gbs = append([]int{0}, slices.Sorted(maps.Keys(m.Variants))...)
	}
	sort.Ints(gbs)
	var out []chat.Model
	for _, gb := range gbs {
		v := m.OnChip(gb, chip)
		if slices.ContainsFunc(out, func(o chat.Model) bool { return o.Run == v.Run }) {
			continue
		}
		out = append(out, v)
	}
	return out
}

// formNote says how form f of m runs when it is not as m's definition gives: a variant of more
// memory's, or a chip's (Model.Chips).
func formNote(f, m chat.Model) string {
	if f.Run == m.Run {
		return ""
	}
	return fmt.Sprintf(" (as its definition runs it there: %+v)", f.Run)
}

// putHere puts the entries the files of a preparation are in (a folder with entry.json: the
// path, or one above it up to two levels) in the sources written back to, in the background:
// one that was here already (made or fetched before) is not put by the preparation, and a source
// that has its key is left (store.PutEntry).
func putHere(f airole.Files) {
	seen := map[string]bool{}
	for _, ps := range f.Paths {
		for _, p := range ps {
			for d, i := p, 0; i < 3 && d != "." && d != string(filepath.Separator); d, i = filepath.Dir(d), i+1 {
				if _, err := os.Stat(filepath.Join(d, shared.EntryFile)); err != nil {
					continue
				}
				if !seen[d] {
					seen[d] = true
					for _, s := range shared.Writebacks() {
						shared.PutLater(s, d)
					}
				}
				break
			}
		}
	}
}
