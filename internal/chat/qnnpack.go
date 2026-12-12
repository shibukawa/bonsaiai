package chat

import (
	"cmp"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"io/fs"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/airole"
	qnnbackend "github.com/shibukawa/bonsaiai/internal/backend/qnn"
	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/console"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/qnn/qairt"
	"github.com/shibukawa/bonsaiai/internal/qnn/qnnlower"
	"github.com/shibukawa/bonsaiai/internal/qnn/qnnprep"
	"github.com/shibukawa/bonsaiai/internal/recipe"
	shared "github.com/shibukawa/bonsaiai/internal/store"
)

// A model that is no chat model goes in the sources for Qualcomm's Hexagon NPU as a chat model
// does (qnnprebuilt.go): one package per architecture of the HTP (cache.QNNTarget-ARCH) that runs
// it alone, its programs' contexts compiled offline by QAIRT's compiler (NAME.qnn with
// NAME.qnn.json), each with a manifest of its one part (NAME.parts.json, what a run opens in
// place of the program), and the files its host reads, which the model's own package adds with
// what describes them (internal/music qnn.go: Magenta RealTime 2, the first). A machine that
// finds it downloads no checkpoint, converts nothing and compiles nothing (2026-12-10: a
// Snapdragon with no source of its own converted Magenta RealTime 2 from the 2.1 GB of its
// repository and compiled it at its first load). Its folder in a source is
// converted/MODEL/qnn-ARCH/EXPORT/vN, the version the model's of model-recipes.yaml
// (models.NAME.qualcomm.version), as a chat model's: bonsaiai-dev models hf puts it on Hugging
// Face with those.

// QNNPack names the package of a model's programs compiled for an HTP: the model of the
// definitions, the package's name in the sources (music) and the settings that make its programs
// (in its key: a package of other settings is another).
type QNNPack struct {
	Model  Model
	Export string
	Run    map[string]string
}

// QNNPackInfo is how a package's contexts were compiled, for what describes it.
type QNNPackInfo struct {
	Arch  string `json:"arch"`
	QAIRT string `json:"qairt,omitempty"`
	Host  string `json:"host,omitempty"`
}

// PackingQNN is the architecture of the HTP a prepare under ctx makes a package for
// (WithQNNPackage: bonsaiai-dev models package MODEL/qnn-ARCH), false for a run's prepare.
func PackingQNN(ctx context.Context) (string, bool) { return packingQNN(ctx) }

// Dir is where the package compiled for arch is kept here, under the model's directory dir, by
// the model's name: models of one repository share their directory (Anima-Turbo and
// Anima-Aesthetic: models/Anima), and each one's package would take the other's place.
func (k QNNPack) Dir(dir, arch string) string {
	return filepath.Join(dir, cache.QNNTarget+"-"+arch, k.Model.Name, k.Export)
}

// place is the package's place for arch. Its key is the model's files as models.yaml names them
// and the settings of its programs, the lowering's version, the compiler's optimization level and
// how model-recipes.yaml compiles for arch, as a chat model's package's (qnnPlace). None for a
// model the definitions do not have or an architecture the recipes do not compile for.
func (k QNNPack) place(arch string) (place, recipe.QualcommPrebuild, bool) {
	m := k.Model
	if m.Name == "" || k.Export == "" {
		return place{}, recipe.QualcommPrebuild{}, false
	}
	rf, err := recipe.Get()
	if err != nil {
		return place{}, recipe.QualcommPrebuild{}, false
	}
	pb, ok := rf.QualcommPrebuildOf(arch)
	if !ok {
		return place{}, recipe.QualcommPrebuild{}, false
	}
	r := map[string]string{"source": m.Repo}
	addModelFiles(r, m)
	for _, role := range slices.Sorted(maps.Keys(m.RepoFiles)) {
		r["files:"+role] = strings.Join(m.RepoFiles[role], " ")
	}
	for key, v := range k.Run {
		r["run:"+key] = v
	}
	target := cache.QNNTarget + "-" + arch
	r["kind"], r["target"], r["export"] = QNNPrebuiltKind, target, k.Export
	r["package"], r["lowering"], r["opt"] = fmt.Sprint(qnnPrebuiltVersion), fmt.Sprint(qnnlower.FormatVersion), fmt.Sprint(qnnbackend.OptLevel())
	r["qairt"], r["vtcm"], r["soc"] = pb.QAIRT, fmt.Sprint(pb.VTCM), fmt.Sprint(pb.SoC)
	r["recipe"] = rf.QualcommFingerprint(cmp.Or(m.Recipe, m.Name))
	// the version of every HTP's package is the model's (targets.qnn, from its recipe)
	if v, ok := m.Targets[cache.QNNTarget]; ok {
		m.Targets = maps.Clone(m.Targets)
		m.Targets[target] = v
	}
	return placeOf(QNNPrebuiltKind, m, target, k.Export, r), pb, true
}

// TakeQNNPack is the folder of the package k compiled for this machine's HTP, under the model's
// directory dir: here already, else from the first source that has it. It reports whether there
// is one whose contexts this machine's driver takes (the smallest is checked: they are of one
// compiler); false too while a package is being made (PackingQNN), with QNNPrebuiltEnv off and
// on a machine without a Hexagon NPU. holds says whether a folder is a whole package of the
// model's (its own description read).
func TakeQNNPack(ctx context.Context, k QNNPack, dir string, holds func(pkg string) error, log io.Writer) (string, bool) {
	if _, packing := packingQNN(ctx); packing || qnnPrebuiltOff() {
		return "", false
	}
	arch := qnnArch()
	if arch == "" {
		return "", false
	}
	p, _, ok := k.place(arch)
	if !ok {
		return "", false
	}
	pkg := k.Dir(dir, arch)
	log = console.LogOf(ctx, cmp.Or[io.Writer](log, sharedLog))
	label := k.Model.Name + " (compiled for " + arch + ")"
	here := func() bool {
		e, err := shared.ReadEntry(pkg)
		return err == nil && p.takes(e) && holds(pkg) == nil
	}
	if !here() {
		// one fetch at a time (qnnPrebuilt)
		unlock, err := cache.Lock(ctx, pkg, label, log)
		if err != nil {
			return "", false
		}
		ok := here()
		if !ok {
			os.RemoveAll(pkg)
			ok = fetchFrom(ctx, p, pkg, newLabelLog(log, filepath.Base(pkg), label))
		}
		unlock()
		if !ok {
			return "", false
		}
		if err := holds(pkg); err != nil {
			fmt.Fprintf(log, "%s: %v; converted and compiled here\n", label, err)
			return "", false
		}
	}
	smallest, err := smallestContext(pkg)
	if err == nil {
		err = qnnbackend.ValidateContext(smallest)
	}
	if err != nil {
		fmt.Fprintf(log, "%s: this machine's driver does not take its contexts: %v; converted and compiled here\n", label, err)
		return "", false
	}
	cache.Touch(pkg)
	return pkg, true
}

// smallestContext is the smallest context of the package at pkg (in any of its folders).
func smallestContext(pkg string) (string, error) {
	var smallest string
	var least int64 = -1
	err := filepath.WalkDir(pkg, func(p string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() || filepath.Ext(p) != qnnbackend.ContextExt {
			return err
		}
		if fi, err := d.Info(); err == nil && (least < 0 || fi.Size() < least) {
			smallest, least = p, fi.Size()
		}
		return nil
	})
	if err != nil || smallest == "" {
		return "", fmt.Errorf("%s holds no context (%v)", filepath.Base(pkg), err)
	}
	return smallest, nil
}

// QNNPackManifest is the name in a package of the manifest of the program at program (a Core ML
// package, NAME.mlpackage): NAME.parts.json, whose one part is the program's context.
func QNNPackManifest(program string) string {
	return strings.TrimSuffix(filepath.Base(program), filepath.Ext(program)) + ".parts.json"
}

// QNNPackParts are the parts of the package k for this machine's HTP, for a plan: here, or in a
// source (downloaded whole, nothing compiled). nil when neither has it, on a machine without a
// Hexagon NPU, and with QNNPrebuiltEnv off.
func QNNPackParts(ctx context.Context, k QNNPack, dir string) []airole.Part {
	if qnnPrebuiltOff() {
		return nil
	}
	arch := qnnArch()
	if arch == "" {
		return nil
	}
	p, _, ok := k.place(arch)
	if !ok {
		return nil
	}
	pkg := k.Dir(dir, arch)
	name := k.Model.Name + " (compiled for " + arch + ")"
	if e, err := shared.ReadEntry(pkg); err == nil && p.takes(e) {
		return []airole.Part{{Name: name, Of: name, Bytes: llm.PartBytes(pkg), Here: true}}
	}
	plan := planAt(ctx, p)
	if !plan.Found {
		return nil
	}
	return []airole.Part{{Name: name, Of: name, Bytes: downloadBytes(plan.Entry)}}
}

// MakeQNNPack makes the package k for the HTP's architecture arch under the model's directory
// dir and puts it in the sources written back to: each of programs (Core ML packages) compiled
// offline as model-recipes.yaml says (qualcomm.prebuild: QAIRT's compiler, internal/qnn/qnnprep)
// into a context beside a manifest of its one part (QNNPackManifest, the program's metadata in
// it), then fill, which writes what else the package holds into its folder (the files the host
// reads, what describes it). It returns the package's folder. Without a source written back to
// the package stays here, described, so that this machine takes it (TakeQNNPack).
func MakeQNNPack(ctx context.Context, k QNNPack, dir, arch string, programs []string, fill func(pkg string, info QNNPackInfo) error, log io.Writer) (string, error) {
	return makeQNNPack(ctx, k, dir, arch, func(pkg string, add func(program, manifest string) error) error {
		for _, prog := range programs {
			if err := add(prog, QNNPackManifest(prog)); err != nil {
				return err
			}
		}
		return nil
	}, fill, log)
}

// makeQNNPack is MakeQNNPack whose programs lay tells: it is given the package's folder being
// made and add, which takes a program (a Core ML package) and where in the package its manifest
// goes (a path inside it, NAME.parts.json: the context NAME.qnn beside it), and may write there
// itself (a manifest of several parts retargeted to their contexts: addContext).
func makeQNNPack(ctx context.Context, k QNNPack, dir, arch string, lay func(pkg string, add func(program, manifest string) error) error, fill func(pkg string, info QNNPackInfo) error, log io.Writer) (string, error) {
	p, pb, ok := k.place(arch)
	if !ok {
		rf, err := recipe.Get()
		if err != nil {
			return "", err
		}
		return "", fmt.Errorf("chat: %s has no package for the HTP %s (model-recipes.yaml compiles for %s; a model of the definitions with its files known)", k.Model.Name, arch, strings.Join(rf.QualcommArchs(), ", "))
	}
	htp, err := strconv.Atoi(strings.TrimPrefix(arch, "v"))
	if err != nil {
		return "", fmt.Errorf("chat: %q is not an architecture of the HTP", arch)
	}
	log = cmp.Or[io.Writer](log, sharedLog)
	lib, err := qairt.Fetch(ctx, cache.Root(), pb.QAIRT, log)
	if err != nil {
		return "", err
	}
	pkg := k.Dir(dir, arch)
	// the folder it is made in, kept when a run stops (a restart, a compiler out of memory) so
	// that the next goes on: the contexts compiled are taken again when the folder is of the same
	// package (its key in qnnResumeFile), else it is made anew. MoGe-2 vitl's 18 programs take
	// about 3 hours, and a machine's restart had them compiled again from the first
	tmp := pkg + ".new"
	marker := filepath.Join(tmp, qnnResumeFile)
	if b, err := os.ReadFile(marker); err != nil || string(b) != p.entry.Key {
		os.RemoveAll(tmp)
	}
	if err := os.MkdirAll(tmp, 0o755); err != nil {
		return "", err
	}
	if err := os.WriteFile(marker, []byte(p.entry.Key), 0o644); err != nil {
		return "", err
	}
	req := qnnprep.Request{Lib: lib, Arch: htp, SoC: pb.SoC, VTCM: pb.VTCM, Opt: qnnbackend.OptLevel()}
	seen := map[string]string{} // a manifest's place, and the program it is of
	add := func(prog, man string) error {
		if !filepath.IsLocal(filepath.FromSlash(man)) || !strings.HasSuffix(man, ".parts.json") {
			return fmt.Errorf("chat: %s: %q is no manifest's place in the package", k.Model.Name, man)
		}
		if was, ok := seen[man]; ok {
			if was == prog {
				return nil
			}
			return fmt.Errorf("chat: %s: two programs at %s (%s, %s)", k.Model.Name, man, was, prog)
		}
		seen[man] = prog
		meta, err := llm.ReadMeta(&llm.Manifest{Parts: []llm.PartRecord{{Path: prog}}})
		if err != nil {
			return fmt.Errorf("chat: %s: %w", filepath.Base(prog), err)
		}
		at := filepath.Join(tmp, filepath.FromSlash(man))
		if err := os.MkdirAll(filepath.Dir(at), 0o755); err != nil {
			return err
		}
		out := strings.TrimSuffix(at, ".parts.json") + qnnbackend.ContextExt
		req.Jobs = append(req.Jobs, qnnprep.Job{Program: prog, Out: out})
		return llm.WriteManifest(at, &llm.Manifest{Model: k.Model.Name, Parts: []llm.PartRecord{{Path: out}}, Meta: meta})
	}
	if err := lay(tmp, add); err != nil {
		return "", err
	}
	if len(req.Jobs) == 0 {
		return "", fmt.Errorf("chat: %s: no program to compile for the HTP %s", k.Model.Name, arch)
	}
	// the contexts a run before compiled (a context and its description are each written whole,
	// through a file of their own: qnnprep's writeFile)
	all := len(req.Jobs)
	req.Jobs = slices.DeleteFunc(req.Jobs, func(j qnnprep.Job) bool { return exists(j.Out) && exists(j.Out+".json") })
	if n := all - len(req.Jobs); n > 0 {
		fmt.Fprintf(log, "%d of the %d programs of %s are compiled here from a run before\n", n, all, k.Model.Name)
	}
	fmt.Fprintf(log, "compiling %d programs of %s for the HTP %s (QAIRT %s, VTCM %d MB)\n", len(req.Jobs), k.Model.Name, arch, pb.QAIRT, pb.VTCM)
	if err := qnnprep.Run(ctx, req, filepath.Join(cache.Root(), "tools"), log); err != nil {
		return "", fmt.Errorf("chat: %s for the HTP %s: %w", k.Model.Name, arch, err)
	}
	if err := fill(tmp, QNNPackInfo{Arch: arch, QAIRT: pb.QAIRT, Host: hostName()}); err != nil {
		return "", err
	}
	os.Remove(marker) // not the package's
	if err := replaceDir(tmp, pkg); err != nil {
		return "", fmt.Errorf("chat: %s for the HTP %s: %w", k.Model.Name, arch, err)
	}
	e := p.entry
	e.MadeBy = map[string]string{"host": hostName()}
	if _, err := shared.Describe(pkg, e); err != nil {
		return "", err
	}
	if len(shared.Writebacks()) == 0 {
		fmt.Fprintf(log, "%s: no source is written back to (%s ?writeback=true): the package stays here (%s)\n", k.Model.Name, shared.SourceEnv, pkg)
		return pkg, nil
	}
	putConverted(p, pkg, labelLog{log, filepath.Base(pkg), k.Model.Name + " (compiled for " + arch + ")"})
	return pkg, nil
}

// qnnResumeFile is the file in the folder a package is made in (PKG.new) that says which package
// it is (its key), so that a run that stopped goes on there.
const qnnResumeFile = ".bonsaiai-pack-key"

// WriteQNNPackFile writes v as the JSON file name of the package at pkg (what describes it).
func WriteQNNPackFile(pkg, name string, v any) error {
	raw, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(filepath.Join(pkg, name), append(raw, '\n'), 0o644)
}
