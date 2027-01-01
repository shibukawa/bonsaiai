package chat

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/console"
	"github.com/shibukawa/bonsaiai/internal/finish"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/flmdec"
	"github.com/shibukawa/bonsaiai/internal/recipe"
	shared "github.com/shibukawa/bonsaiai/internal/store"
	amdtools "github.com/shibukawa/bonsaiai/tools/amd"
)

// IRONEnv names IRON's environment, in which PrepareAMD runs the exporter: a virtual
// environment's directory, its python, or a script that sets it up (sourced by bash, as
// INSTALL_AMD.md's). Without it, python3 on PATH is tried.
const IRONEnv = "BONSAIAI_IRON_ENV"

// AMDRoot is where the exports for AMD's NPU bonsaiai makes go: entries/amd-xdna2 under cache.Root
// (NAME.amd-npu2, NAME.amd-npu2-q4). They are looked for there and then in ~/models, where
// exports were kept before and the exporters run by hand write (cache.ExportRoots).
func AMDRoot() string { return cache.Entries(cache.AMDTarget) }

// amdSuffix is the suffix of the export's directory iron_export_lm.py's options make: -q4 for
// --q4, -q6 when the MLP is in 6 bits (--mlp q6), none in bf16; then -pN for a mixture of
// experts with N places a layer (--expert-places N: gpt-oss-20b on 16 GB, a variant of its own);
// then -cN for an export of one cache (--joined-kv) of a context of N (--max-seq-len): the LFM3
// models' variants of 8 and 16 GB differ by it alone. The exports before --joined-kv keep their
// names.
func amdSuffix(args []string) string {
	suffix := ""
	if slices.Contains(args, "--q4") {
		suffix = "-q4"
		if i := slices.Index(args, "--mlp"); i >= 0 && i+1 < len(args) {
			suffix = "-" + args[i+1]
		}
	}
	if i := slices.Index(args, "--expert-places"); i >= 0 && i+1 < len(args) {
		suffix += "-p" + args[i+1]
	}
	if i := slices.Index(args, "--max-seq-len"); slices.Contains(args, "--joined-kv") && i >= 0 && i+1 < len(args) {
		suffix += "-c" + args[i+1]
	}
	return suffix
}

// AMDExportDir is the directory of model m's export for AMD's NPU that models.yaml's
// recipe (model-recipes.yaml) makes, "" for a model without one.
func AMDExportDir(m Model) string {
	if len(m.AMDExport) == 0 {
		return ""
	}
	return filepath.Join(AMDRoot(), m.Name+cache.AMDExportStem(cache.AMDTarget)+amdSuffix(m.AMDExport[1:]))
}

// isExport reports whether dir is a whole export of iron_export_lm.py: it has its manifest
// (PrepareAMD writes the export beside it and renames it into place when it is done).
func isExport(dir string) bool {
	if _, err := os.Stat(filepath.Join(dir, "manifest.json")); err == nil {
		return true
	}
	// a dense Qwen3.5's, a Gemma 4 E4B's or a Nemotron-H's export for AMD FastFlowLM's overlays,
	// its images written (flmdec)
	if e, ok, err := flmdec.ReadF35Export(dir); err == nil && ok {
		return e.Version == flmdec.F35ExportVersion
	}
	if e, ok, err := flmdec.ReadNHExport(dir); err == nil && ok {
		return e.Version == flmdec.NHExportVersion
	}
	e, ok, err := flmdec.ReadG4Export(dir)
	return err == nil && ok && e.Version == flmdec.G4ExportVersion
}

// FindAMDExport is the export of model m here: the one models.yaml pins for it (AMDRunName),
// else the one its recipe makes, else NAME.amd-npu2-q4, else NAME.amd-npu2 (exports made by
// hand); "" when there is none.
func FindAMDExport(m Model) string {
	var names []string
	if n := AMDRunName(m); n != "" {
		names = append(names, n)
	}
	if d := AMDExportDir(m); d != "" {
		names = append(names, filepath.Base(d))
	}
	names = append(names, handMadeNames(m)...)
	for _, n := range names {
		if d := cache.FindExport(n, isExport); d != "" {
			return d
		}
	}
	return ""
}

// handMadeNames are the names of exports of model m made by hand that bonsaiai-chat runs:
// NAME.amd-npu2-q4, else NAME.amd-npu2 (.amd-npu1 on XDNA 1).
func handMadeNames(m Model) []string {
	stem := cache.AMDExportStem(cache.AMDTarget)
	return []string{m.Name + stem + "-q4", m.Name + stem}
}

// OnlyAMD reports whether the NPU models run on is AMD's: no backend named (backend or
// BONSAIAI_BACKEND), no Apple or Intel NPU, and an AMD one.
func OnlyAMD(ctx context.Context, backend string) bool {
	if backend != "" || strings.TrimSpace(os.Getenv(llm.BackendEnv)) != "" {
		return false
	}
	if _, _, err := llm.FindDevice(ctx, ""); err == nil {
		return false
	}
	infos, _ := bonsaiai.Enumerate(ctx)
	for _, info := range infos {
		if info.Vendor == bonsaiai.VendorAMD {
			return true
		}
	}
	return false
}

// AMDExport is the export of the model use names (a name, a use or a family picked for the
// machine's memory, logged to log, or a repository OWNER/NAME) that bonsaiai-chat runs when the
// only NPU is AMD's, which runs no programs of bonsaiai-dev convert. It is "" when that is not so
// (OnlyAMD). As the other NPUs' models are prepared on their first run, a model of the
// definitions with a recipe of iron_export_lm.py and no export here is made ready by PrepareAMD: its checkpoint
// downloaded into dir and exported with IRON.
func AMDExport(ctx context.Context, use, backend string, log io.Writer) (string, error) {
	if !OnlyAMD(ctx, backend) {
		return "", nil
	}
	name := strings.TrimSpace(use)
	if strings.Contains(name, ",") {
		return "", fmt.Errorf("--model %s: on AMD's NPU, one chat model runs at a time", use)
	}
	m, ok, err := lookupFor(name, log)
	if err != nil {
		return "", err
	}
	if !ok {
		if m, ok = repoModel(name); !ok {
			return "", errNoModel(name)
		}
	}
	return AMDExportOf(ctx, m, log)
}

// AMDExportOf is AMDExport for a model already resolved (for the memory it runs as, Model.On:
// the ai package's uses pick it their own way): its export here, else in the sources, else made
// by PrepareAMD; with the host's tables beside it (Qwen4's n-gram table, NGramKind), whichever
// way the export came: the pinned one a reader takes too.
func AMDExportOf(ctx context.Context, m Model, log io.Writer) (string, error) {
	d, err := amdExportOf(ctx, m, log)
	if err != nil || d == "" {
		return d, err
	}
	if err := PrepareContextTables(ctx, m, log); err != nil {
		return "", err
	}
	return d, nil
}

func amdExportOf(ctx context.Context, m Model, log io.Writer) (string, error) {
	// the export models.yaml pins for the memory m runs as, by its name and pin: no recipe read
	// (docs/design/self-contained-exports.md); the recipe's below only when no source has it
	if name := AMDRunName(m); name != "" {
		if d, err := AMDPinned(ctx, m, name, isExport, log); d != "" || err != nil {
			return d, err
		}
	}
	if own := AMDExportDir(m); own != "" {
		// the recipe's own export (for the memory m runs as) here; else from the sources before
		// one made by hand under another name (the whole export where the recipe's is gpt-oss's
		// 16 places, or one made before the recipe changed), which runs only when the sources do
		// not have it, in place of making it
		if d := cache.FindExport(filepath.Base(own), isExport); d != "" {
			noteHandOverPin(m, d, log)
			ShareMadeByHand(m, d, log) // one made by hand here goes in the sources written back to
			return d, nil
		}
		if d := FindAMDExport(m); d != "" {
			return prepareAMD(ctx, m, log, d)
		}
		return PrepareAMD(ctx, m, log)
	}
	if d := FindAMDExport(m); d != "" {
		ShareMadeByHand(m, d, log) // one made by hand here goes in the sources written back to
		return d, nil
	}
	if len(m.AMDExport) == 0 {
		// one made by hand elsewhere and put in the sources
		if d := AMDNamed(ctx, m, handMadeNames(m), isExport, log); d != "" {
			return d, nil
		}
		msg := fmt.Sprintf("%s has no form for AMD's NPU: bonsaiai has no recipe of tools/amd/iron_export_lm.py for it (model-recipes.yaml), and neither %s nor the sources have %s.amd-npu2-q4 or %s.amd-npu2; --model takes an export's directory too",
			m.Name, strings.Join(cache.ExportRoots(), " or "), m.Name, m.Name)
		if names := amdExports(); len(names) > 0 {
			msg += ". The exports here: " + strings.Join(names, ", ")
		}
		return "", errors.New(msg)
	}
	return PrepareAMD(ctx, m, log)
}

// amdExports are the names of the exports in cache.ExportRoots.
func amdExports() []string {
	var names []string
	for _, r := range cache.ExportRoots() {
		found, _ := filepath.Glob(filepath.Join(r, "*.amd-npu2*"))
		for _, d := range found {
			if isExport(d) && !slices.Contains(names, filepath.Base(d)) {
				names = append(names, filepath.Base(d))
			}
		}
	}
	return names
}

// checkpointFiles are the files of a checkpoint iron_export_lm.py reads and copies into the
// export, besides the weights (FetchWeights); config.json is the only one every repository has.
var checkpointFiles = []string{"tokenizer.json", "tokenizer.jsonl", "tokenizer_config.json", "special_tokens_map.json",
	"chat_template.jinja", "generation_config.json", "processor_config.json", "preprocessor_config.json",
	"calibration.json", // a d1 model's temperature (internal/systemone)
	// Qwen4's tokenizer.json (its own is tiktoken's; tools/amd/iron_qwen4.py puts this one in the export)
	"tokenizer-compat/tokenizer.json", "tokenizer-compat/chat_template.jinja"}

// noteHandOverPin says on log that the export at dir, made by hand in ~/models (no entry.json:
// its bytes are not known), runs in place of the one models.yaml pins under its name: ~/models
// comes first (cache.ExportRoots), and moving it away takes the pin.
func noteHandOverPin(m Model, dir string, log io.Writer) {
	if log == nil || filepath.Dir(dir) != cache.LegacyExports() {
		return
	}
	if _, err := os.Stat(filepath.Join(dir, shared.EntryFile)); err == nil {
		return
	}
	if p, ok := PinOf(m, cache.AMDTarget, filepath.Base(dir)); ok {
		fmt.Fprintf(log, "%s: running %s, made by hand, not the %s models.yaml pins (move it away to take the pin)\n",
			m.Name, dir, p.At)
	}
}

// PrepareAMD makes model m's export for AMD's NPU (AMDExportDir) as its recipe
// says: from the shared layers when one has it (SharedExport; else one made by hand under its
// name that bonsaiai-dev sources import put there), else it checks that IRON's
// environment is there (IRONEnv), downloads the checkpoint (RepoDir: only the files the
// exporter reads), and runs tools/amd/iron_export_lm.py (the copy
// built into bonsaiai) in that environment into DIR.part, renamed to the export when it is done.
// Its output goes to DIR.log. A cut-off export is made again.
func PrepareAMD(ctx context.Context, m Model, log io.Writer) (string, error) {
	return prepareAMD(ctx, m, log, "")
}

// prepareAMD is PrepareAMD; with byHand (an export made by hand here under another name), the
// recipe's export is only fetched, and byHand runs when no source has it (or none answers)
// instead of making it.
func prepareAMD(ctx context.Context, m Model, log io.Writer, byHand string) (string, error) {
	logf := func(format string, args ...any) {
		if log != nil {
			fmt.Fprintf(log, format+"\n", args...)
		}
	}
	out := AMDExportDir(m)
	// the sources first: a machine without IRON runs an export made elsewhere (no sources: the
	// hub is not asked for the commit)
	var recipe map[string]string
	if len(shared.Sources()) > 0 {
		recipe = ExportRecipe(ctx, m, AMDScript(m), m.AMDExport)
	}
	// else one made by hand under its name and put in the sources (bonsaiai-dev sources import)
	imported := []SharedRecipe{{Kind: ImportKind, Recipe: ImportedRecipe(m, cache.AMDTarget, filepath.Base(out))}}
	if byHand != "" {
		ok, err := FetchShared(ctx, "iron-lm", recipe, imported, out, log)
		if ok && err == nil {
			return out, nil
		}
		why := "the sources do not have it"
		if err != nil {
			why = err.Error()
		}
		logf("%s: %s not had (%s); running %s, made by hand", m.Name, filepath.Base(out), why, byHand)
		return byHand, nil
	}
	err := SharedExportOr(ctx, "iron-lm", recipe, imported, out, log, func() error {
		python, err := ironPython(ctx)
		if err != nil {
			return fmt.Errorf("%s has no export for AMD's NPU here (%s) or in the sources, and making one needs IRON (amd/IRON with mlir-aie and Peano, Python 3.12): %w. Install it as INSTALL_AMD.md says and set %s to its virtual environment or to a script that sets it up, or copy an export made elsewhere to %s",
				m.Name, out, err, IRONEnv, out)
		}
		return exportAMD(ctx, python, m, out, logf, log)
	})
	if err != nil {
		return "", err
	}
	// the host's tables beside the export (Qwen4's n-gram table: not in it, NGramKind)
	if err := PrepareContextTables(ctx, m, log); err != nil {
		return "", err
	}
	return out, nil
}

// exportAMD downloads model m's checkpoint (RepoDir) and exports it with IRON into out.
func exportAMD(ctx context.Context, python []string, m Model, out string, logf func(string, ...any), log io.Writer) error {
	logf("%s: no export for AMD's NPU here; downloading the checkpoint and exporting it with IRON (%s)", m.Name, strings.Join(m.AMDExport, " "))
	ck := RepoDir(m.Source())
	if _, err := fetch(ctx, m.Source(), "config.json", log); err != nil {
		return err
	}
	// a Nemotron-H's export is written from a GGUF its recipe names (read by ranges in its finish
	// step), the release's weights not read
	if AMDScript(m) != FLMNemotronHTool {
		if _, err := FetchWeights(ctx, m.Source(), log); err != nil {
			return err
		}
	}
	for _, f := range checkpointFiles {
		if _, err := fetch(ctx, m.Source(), f, io.Discard); err != nil && !NotFound(err) {
			return err
		}
	}
	// a checkpoint held otherwise than the release's (gpt-oss with its experts unpacked) is
	// written again in the release's form, and exported from that (llm.Repacked)
	ck, err := repacked(m, ck, logf, log)
	if err != nil {
		return err
	}
	// the recipe's (model-recipes.yaml) for the machine m runs as (Model.On), and the extra
	// arguments of this generation
	args := append([]string{m.AMDExport[0], ck, ExportOut}, m.AMDExport[1:]...)
	placeExpertsStats(m, ck, args, logf)
	var steps []recipe.Step
	var drafter []string
	if f, err := recipe.Get(); err == nil {
		args = append(args, f.AMDExtra(m.Recipe, AMDGeneration())...)
		steps = f.AMDFinish(m.Recipe)
		if repo := f.AMDDrafter(m.Recipe); repo != "" {
			// the drafter the export holds (its release, fetched as the model's)
			for _, name := range []string{"config.json", "model.safetensors"} {
				if _, err := fetch(ctx, repo, name, log); err != nil {
					return fmt.Errorf("%s's drafter (%s): %w", m.Name, repo, err)
				}
			}
			base, _, _ := strings.Cut(repo, "@")
			drafter = []string{RepoDir(base), repo}
		}
	}
	return RunIRON(ctx, python, m.Name, AMDScript(m), args, out, log, steps, drafter...)
}

// repacked is the checkpoint to convert model m from: ck, its release as downloaded, or when its
// structure says that one holds tensors in a form the conversions do not read (llm.Repacked:
// gpt-oss's experts unpacked to bf16), the one written again from it in the cache's derived/
// (DerivedDir), made here when it is not there whole.
func repacked(m Model, ck string, logf func(string, ...any), log io.Writer) (string, error) {
	raw, err := os.ReadFile(filepath.Join(ck, "config.json"))
	if err != nil {
		return ck, nil
	}
	arch, err := llm.Detect(raw)
	if err != nil {
		return ck, nil
	}
	model, err := arch.LoadConfig(raw)
	if err != nil {
		return ck, nil
	}
	rp, ok := model.(llm.Repacked)
	if !ok {
		return ck, nil
	}
	out := DerivedDir(strings.TrimPrefix(m.Source(), "hf:"))
	logf("%s: %s", m.Name, rp.Unpacked())
	if err := rp.Repack(ck, out, log); err != nil {
		return "", fmt.Errorf("%s: writing its checkpoint again: %w", m.Name, err)
	}
	return out, nil
}

// placeExpertsStats puts the importance of the experts' columns (internal/llm/experts' Stats file,
// as the Mac's 2- and 3-bit experts measure it or tools/ref/ref_qwen4_stats.py writes it: the
// cache's experts-stats/OWNER/NAME/stats.safetensors) into checkpoint ck under the name args give
// after --experts-stats (tools/amd/iron_qwen4.py rounds the experts' 2- and 3-bit rows with it;
// without it, alike).
func placeExpertsStats(m Model, ck string, args []string, logf func(string, ...any)) {
	i := slices.Index(args, "--experts-stats")
	if i < 0 || i+1 >= len(args) || filepath.IsAbs(args[i+1]) {
		return
	}
	dst := filepath.Join(ck, args[i+1])
	if _, err := os.Stat(dst); err == nil {
		return
	}
	base, _, _ := strings.Cut(m.Source(), "@")
	base = strings.TrimPrefix(base, "hf:")
	src := cache.Sub("experts-stats", filepath.FromSlash(base), "stats.safetensors")
	if _, err := os.Stat(src); err != nil {
		logf("%s: no statistics of the experts (%s): its 2- and 3-bit experts are rounded alike", m.Name, src)
		return
	}
	if err := os.Symlink(src, dst); err != nil {
		logf("%s: the experts' statistics: %v", m.Name, err)
	}
}

// ExportOut stands in RunIRON's args for the directory the exporter writes.
const ExportOut = "{out}"

// RunIRON runs one of bonsaiai's IRON exporters (tools/amd, built into bonsaiai) in IRON's
// environment (python, of IRONPython): script with args, ExportOut the export's directory,
// made beside out (out.part, its log out.log), finished as the recipe says (finish.Run: its
// tokenizer files made binary) and renamed to out when whole, out.done written last. The
// exporter's latest line follows a bar on log.
//
// drafter, where given, is the recipe's drafter's directory and its name (finish.Run's sources).
func RunIRON(ctx context.Context, python []string, name, script string, args []string, out string, log io.Writer, steps []recipe.Step, drafter ...string) error {
	tools, err := amdtools.Extract(cache.Sub("tools"))
	if err != nil {
		return err
	}
	// an out.done here before the lock is of an export the caller does not take (made with other
	// tools or another recipe, whose entry it did not match): made again. One written while
	// waiting for the lock is of another process that made it meanwhile.
	var before time.Time
	if fi, err := os.Stat(out + ".done"); err == nil {
		before = fi.ModTime()
	}
	unlock, err := cache.Lock(ctx, out, "the export "+filepath.Base(out), log)
	if err != nil {
		return err
	}
	defer unlock()
	if fi, err := os.Stat(out + ".done"); err == nil && !fi.ModTime().Equal(before) {
		return nil // another process made it meanwhile
	}
	os.Remove(out + ".done")
	part, logPath := out+".part", out+".log"
	os.RemoveAll(part) // cut off before: made again
	if err := os.MkdirAll(filepath.Dir(out), 0o755); err != nil {
		return err
	}
	lf, err := os.Create(logPath)
	if err != nil {
		return err
	}
	defer lf.Close()
	all := append(slices.Clone(python[1:]), filepath.Join(tools, script))
	for _, a := range args {
		if a == ExportOut {
			a = part
		}
		all = append(all, a)
	}
	cmd := exec.CommandContext(ctx, python[0], all...)
	cmd.Dir = tools
	cmd.Env = append(os.Environ(), "PYTHONUNBUFFERED=1")
	if os.Getenv(ironCacheEnv) == "" {
		moveIRONCache()
		cmd.Env = append(cmd.Env, ironCacheEnv+"="+IRONCache())
	}
	bar := console.NewBar(log, fmt.Sprintf("exporting %s for AMD's NPU with IRON", name))
	last := &lastLine{w: lf}
	cmd.Stdout, cmd.Stderr = last, last
	stop := make(chan struct{})
	go func() { // the exporter's latest line after the bar
		t := time.NewTicker(500 * time.Millisecond)
		defer t.Stop()
		for {
			select {
			case <-stop:
				return
			case <-t.C:
				bar.Set(-1, last.get())
			}
		}
	}()
	err = cmd.Run()
	close(stop)
	if err != nil {
		bar.Done("failed")
		os.RemoveAll(part)
		return fmt.Errorf("exporting %s for AMD's NPU failed (%v); the end of %s:\n%s", name, err, logPath, tail(logPath, 15))
	}
	src := "" // iron_export_lm.py's MODULE:NAME CHECKPOINT OUT: the checkpoint (a finish step's flm reads it)
	if len(args) > 1 {
		src = args[1]
	}
	if err := finish.Run(part, steps, append([]string{src}, drafter...)...); err != nil {
		bar.Done("failed")
		return fmt.Errorf("exporting %s for AMD's NPU: %w (the export is left in %s)", name, err, part)
	}
	os.RemoveAll(out) // one without its manifest: cut off by hand
	if err := os.Rename(part, out); err != nil {
		bar.Done("failed")
		return err
	}
	if err := os.WriteFile(out+".done", nil, 0o644); err != nil {
		return err
	}
	bar.Done(fmt.Sprintf("in %s to %s", console.Duration(bar.Elapsed()), shortPath(out)))
	return nil
}

// ironCacheEnv is where IRON (mlir-aie's python/utils/compile) keeps the kernels it compiled.
const ironCacheEnv = "NPU_CACHE_HOME"

// IRONCache is IRON's cache of compiled kernels the exporters run with: iron under cache.Root,
// unless NPU_CACHE_HOME says. IRON's own default, ~/.npu/cache, is moved there before the first
// export (moveIRONCache: a rename on the same file system; tens of GB on a machine that has
// exported much) and left a link to it, so that IRON run by hand shares it.
func IRONCache() string {
	if d := os.Getenv(ironCacheEnv); d != "" {
		return d
	}
	return cache.Sub("iron")
}

// moveIRONCache moves IRON's own cache to IRONCache once (IRONCache), before an exporter runs.
func moveIRONCache() {
	if os.Getenv(ironCacheEnv) != "" {
		return
	}
	dir := IRONCache()
	ironCacheOnce.Do(func() {
		if _, err := os.Lstat(dir); err == nil {
			return
		}
		home, err := os.UserHomeDir()
		if err != nil {
			return
		}
		old := filepath.Join(home, ".npu", "cache")
		if fi, err := os.Lstat(old); err != nil || !fi.IsDir() {
			return
		}
		if err := os.MkdirAll(filepath.Dir(dir), 0o755); err != nil {
			return
		}
		if os.Rename(old, dir) == nil {
			os.Symlink(dir, old)
		}
	})
}

var ironCacheOnce sync.Once

// IRONPython is the command that runs Python in IRON's environment (IRONEnv, else python3 on
// PATH), checked by importing IRON and mlir-aie.
func IRONPython(ctx context.Context) ([]string, error) { return ironPython(ctx) }

// ironPython is the command that runs Python in IRON's environment (IRONEnv, else python3 on
// PATH), checked by importing IRON and mlir-aie.
func ironPython(ctx context.Context) ([]string, error) {
	var cmd []string
	switch v := os.Getenv(IRONEnv); {
	case v == "":
		p, err := exec.LookPath("python3")
		if err != nil {
			return nil, fmt.Errorf("%s is not set and there is no python3 on PATH", IRONEnv)
		}
		cmd = []string{p}
	default:
		v = expandTilde(v)
		fi, err := os.Stat(v)
		switch {
		case err != nil:
			return nil, fmt.Errorf("%s=%s: %w", IRONEnv, v, err)
		case fi.IsDir():
			cmd = []string{filepath.Join(v, "bin", "python3")}
		case fi.Mode()&0o111 != 0 && !strings.HasSuffix(v, ".sh"):
			cmd = []string{v}
		default: // a script to source
			cmd = []string{"bash", "-c", `source "$0" >/dev/null 2>&1 && exec python3 "$@"`, v}
		}
	}
	probe, cancel := context.WithTimeout(ctx, 2*time.Minute)
	defer cancel()
	c := exec.CommandContext(probe, cmd[0], append(slices.Clone(cmd[1:]), "-c", "import iron, aie.iron")...)
	if b, err := c.CombinedOutput(); err != nil {
		how := "python3 on PATH"
		if v := os.Getenv(IRONEnv); v != "" {
			how = IRONEnv + "=" + v
		}
		msg := strings.TrimSpace(string(b))
		if i := strings.LastIndex(msg, "\n"); i >= 0 {
			msg = msg[i+1:]
		}
		return nil, fmt.Errorf("%s cannot import IRON (%s)", how, cmpOr(msg, err.Error()))
	}
	return cmd, nil
}

func cmpOr(a, b string) string {
	if a != "" {
		return a
	}
	return b
}

func expandTilde(p string) string {
	if p == "~" || strings.HasPrefix(p, "~/") {
		home, _ := os.UserHomeDir()
		return filepath.Join(home, p[1:])
	}
	return p
}

// lastLine writes through to w and keeps the last line written, for the bar.
type lastLine struct {
	w    io.Writer
	mu   sync.Mutex
	line string
	buf  []byte
}

func (l *lastLine) Write(p []byte) (int, error) {
	l.mu.Lock()
	l.buf = append(l.buf, p...)
	if i := strings.LastIndexAny(string(l.buf), "\r\n"); i >= 0 {
		lines := strings.FieldsFunc(string(l.buf[:i]), func(r rune) bool { return r == '\n' || r == '\r' })
		for j := len(lines) - 1; j >= 0; j-- {
			if s := strings.TrimSpace(lines[j]); s != "" {
				l.line = s
				break
			}
		}
		l.buf = slices.Clone(l.buf[i+1:])
	}
	l.mu.Unlock()
	return l.w.Write(p)
}

func (l *lastLine) get() string {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.line
}

// tail is the last n lines of the file at path.
func tail(path string, n int) string {
	f, err := os.Open(path)
	if err != nil {
		return ""
	}
	defer f.Close()
	var lines []string
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 1<<20)
	for sc.Scan() {
		lines = append(lines, sc.Text())
		if len(lines) > n {
			lines = lines[1:]
		}
	}
	return strings.Join(lines, "\n")
}
