package chat

import (
	"cmp"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	qnnbackend "github.com/shibukawa/bonsaiai/internal/backend/qnn"
	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/console"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/qnn/qairt"
	"github.com/shibukawa/bonsaiai/internal/qnn/qnnlower"
	"github.com/shibukawa/bonsaiai/internal/qnn/qnnprep"
	"github.com/shibukawa/bonsaiai/internal/recipe"
	shared "github.com/shibukawa/bonsaiai/internal/store"
	"github.com/shibukawa/bonsaiai/internal/tokenizer"
)

// A chat model for Qualcomm's Hexagon NPU goes in the sources as one package per architecture
// of the HTP (cache.QNNTarget-ARCH: qnn-v73, qnn-v81) that runs it alone: the contexts compiled
// from the programs offline by QAIRT's compiler, for each architecture model-recipes.yaml names
// (qualcomm.prebuild, internal/qnn/qnnprep), on any Windows machine (NAME.qnn with NAME.qnn.json, the weights inside: QNN lays them out for the
// HTP, so they cannot be left out and taken from the programs as Core AI's prebuilt programs'
// are), the manifests naming them, the tables, config.json and the tokenizer. A machine that
// finds it downloads neither the checkpoint nor the programs and compiles nothing; one whose
// driver does not take the contexts (QnnContext_validateBinary) converts and compiles as before.
// Its key is what Prepare is asked for (the model's files and the settings of the run), since
// the programs' names need config.json, which the package holds; its folder in a source is
// converted/MODEL/qnn-ARCH/chat[-SETTING-VALUE...]/vN (qnnPlace).

// QNNPrebuiltKind is the kind of entry of a package of a chat model compiled for an HTP.
const QNNPrebuiltKind = "qnn-prebuilt"

// qnnPrebuiltVersion counts the changes to what a package holds and how, part of its key (2: the
// contexts compiled offline by QAIRT's compiler, not a Snapdragon's driver).
const qnnPrebuiltVersion = 2

// QNNPrebuiltEnv set to off (or 0, false, no) makes a chat model on the Hexagon NPU converted and
// compiled here even when a source has its package.
const QNNPrebuiltEnv = "BONSAIAI_QNN_PREBUILT"

// qnnPackageFile describes a package: what Prepare returns, relative to it.
const qnnPackageFile = "package.json"

// qnnPackage is what qnnPackageFile holds.
type qnnPackage struct {
	Config    string     `json:"config"`
	Weights   string     `json:"weights"`
	Tokenizer string     `json:"tokenizer"`
	Tiers     [][]string `json:"tiers"`
	// Vision and Audio are the manifests of the image and audio encoders' contexts (one part
	// each, the program's metadata in it: runner.Open reads them as it reads a program)
	Vision  []string `json:"vision,omitempty"`
	Audio   []string `json:"audio,omitempty"`
	// MTP is the manifest of the multi-token prediction layer's contexts (Config.MTP), the
	// index of the output layer's rows that scores its hidden state beside it (draftScanFile,
	// mtpDrafter), when the layer's programs leave the output layer out (mtpHostHead)
	MTP []string `json:"mtp,omitempty"`
	Name    string   `json:"name,omitempty"`
	Rotated bool     `json:"rotated,omitempty"`
	// Arch is the HTP's architecture the contexts were compiled for (v81), QAIRT the version of
	// the compiler, Host the machine they were compiled on.
	Arch  string `json:"arch"`
	QAIRT string `json:"qairt,omitempty"`
	Host  string `json:"host,omitempty"`
}

func init() {
	backendHooks[llm.BackendQNN] = backendHook{ready: qnnPrebuilt, made: qnnMade, converted: qnnConverted}
}

// qnnMade packs what Prepare made when it was asked to (WithQNNPackage).
func qnnMade(ctx context.Context, s Setup, c Config) error {
	arch, ok := packingQNN(ctx)
	if !ok {
		return nil
	}
	return packQNN(ctx, s, c, arch)
}

// qnnArch is this machine's HTP's architecture (qnnbackend.HTPArch), "" with none.
var qnnArch = qnnbackend.HTPArch

type qnnPackKey struct{}

// WithQNNPackage makes Prepare under ctx convert a chat model for the Hexagon NPU, compile its
// programs offline for the HTP's architecture arch (v81) as model-recipes.yaml says
// (qualcomm.prebuild) and put the package in the sources written back to (bonsaiai-dev models
// package MODEL/qnn-ARCH), instead of taking a package from them. No Hexagon NPU needs to be here.
func WithQNNPackage(ctx context.Context, arch string) context.Context {
	return context.WithValue(ctx, qnnPackKey{}, arch)
}

// packingQNN is the architecture WithQNNPackage gave ctx.
func packingQNN(ctx context.Context) (string, bool) {
	v, ok := ctx.Value(qnnPackKey{}).(string)
	return v, ok && v != ""
}

// qnnPrebuiltOff reports whether QNNPrebuiltEnv turns the packages off.
func qnnPrebuiltOff() bool {
	switch strings.ToLower(strings.TrimSpace(os.Getenv(QNNPrebuiltEnv))) {
	case "off", "0", "false", "no":
		return true
	}
	return false
}

// qnnPlace is the place of the package of the chat model s asks for compiled for arch, and its
// folder here (MODELDIR/qnn-ARCH/NAME). Its key is the model's files as models.yaml names them and the
// settings that make the programs, the lowering's version (qnnlower.FormatVersion), the
// compiler's optimization level and how model-recipes.yaml compiles for arch (qualcomm.prebuild:
// QAIRT's version, which decides the drivers that read its contexts, the VTCM, the SoC); not the
// driver, which checks the binaries as they are read. No place for a model the definitions do not
// have, codes given as a folder, or an architecture the recipes do not compile for.
func qnnPlace(ctx context.Context, s Setup, arch string) (place, string, bool) {
	if s.Codes != "" {
		return place{}, "", false
	}
	rf, err := recipe.Get()
	if err != nil {
		return place{}, "", false
	}
	pb, ok := rf.QualcommPrebuildOf(arch)
	if !ok {
		return place{}, "", false
	}
	m, ok := ctx.Value(modelKey{}).(Model)
	if !ok {
		if m, ok = Lookup(s.Name); !ok {
			return place{}, "", false
		}
	}
	// the model's files as models.yaml names them (its repository with a revision it pins, the
	// SHA-256 it pins, the repositories read with it), not the commit of its files: that would
	// ask the sources' locks or Hugging Face, and the package is to run without either. A change
	// of the files a package was made from raises the version (models.NAME.qualcomm.version)
	r := map[string]string{"source": m.Repo}
	addModelFiles(r, m)
	tiers := make([]string, len(s.Tiers))
	for i, t := range s.Tiers {
		tiers[i] = fmt.Sprint(t)
		if t == TierAuto {
			tiers[i] = DefaultTiers
		}
	}
	// the settings that make the programs, in the order of the name, with what a run is given
	// when models.yaml and the command say nothing (the package's name leaves those out)
	run := []struct{ key, value, def string }{
		{"arch", s.Arch, ""},
		{"format", s.Format, ""},
		{"context", fmt.Sprint(s.Context), "0"},
		{"paged", fmt.Sprint(s.Paged), "0"},
		{"shortest", fmt.Sprint(shortestChunk(llm.BackendQNN, s.Shortest)), fmt.Sprint(shortestChunk(llm.BackendQNN, 0))},
		{"draft", fmt.Sprint(max(s.Draft, 1)), "8"},
		{"mtp", cmp.Or(s.MTP, MTPAuto), MTPAuto},
		{"prefill", cmp.Or(s.Prefill, PrefillAuto), PrefillAuto},
		{"tier", strings.Join(tiers, "+"), DefaultTiers},
		{"codes", s.CodesHash, ""},
		{"format-for", strings.Join(s.FormatFor, "+"), ""},
	}
	// The name is the settings that differ from those (LFM3-1.7B as models.yaml runs it: chat),
	// the folder its version (vN: models.NAME.qualcomm.version of model-recipes.yaml, else
	// v0-HASH); the key holds every setting, so that a package of other settings is not taken
	name := "chat"
	for _, x := range run {
		r["run:"+x.key] = x.value
		if x.value != x.def {
			name += "-" + x.key + "-" + strings.NewReplacer("=", "_", "/", "_", "\\", "_", " ", "_").Replace(x.value)
		}
	}
	// a model with encoders (its features vision, audio) has their contexts in its package: in
	// the key, so that a bonsaiai that reads no encoders from a package does not take one and run
	// the model without them; the keys of the others stay
	var encs []string
	for _, f := range []string{"vision", "audio"} {
		if slices.Contains(m.Features, f) {
			encs = append(encs, f)
		}
	}
	if len(encs) > 0 {
		r["encoders"] = strings.Join(encs, "+")
	}
	target := cache.QNNTarget + "-" + arch
	r["kind"], r["target"], r["export"] = QNNPrebuiltKind, target, name
	r["package"], r["lowering"], r["opt"] = fmt.Sprint(qnnPrebuiltVersion), fmt.Sprint(qnnlower.FormatVersion), fmt.Sprint(qnnbackend.OptLevel())
	r["qairt"], r["vtcm"], r["soc"] = pb.QAIRT, fmt.Sprint(pb.VTCM), fmt.Sprint(pb.SoC)
	// the recipe's values (qualcomm.convert, the calibration), with a layer's over the built-in
	// file's: another format is another package
	r["recipe"] = rf.QualcommFingerprint(cmp.Or(m.Recipe, m.Name))
	// the version of every HTP's package is the model's (targets.qnn, from its recipe)
	if v, ok := m.Targets[cache.QNNTarget]; ok {
		m.Targets = maps.Clone(m.Targets)
		m.Targets[target] = v
	}
	return placeOf(QNNPrebuiltKind, m, target, name, r), filepath.Join(s.Dir, target, name), true
}

// qnnPrebuilt is the Config of the package of the chat model s asks for, compiled for this
// machine's HTP: here already, else from the first source that has it. device is the device
// backend the Config names. It reports whether there is one this machine's driver takes.
func qnnPrebuilt(ctx context.Context, s Setup, device string) (Config, bool) {
	if _, packing := packingQNN(ctx); packing || qnnPrebuiltOff() {
		return Config{}, false
	}
	arch := qnnArch()
	if arch == "" {
		return Config{}, false
	}
	p, dir, ok := qnnPlace(ctx, s, arch)
	if !ok {
		return Config{}, false
	}
	log := console.LogOf(ctx, cmp.Or[io.Writer](s.Log, sharedLog))
	label := cmp.Or(s.Name, repoName(s.Repo)) + " (compiled for " + arch + ")"
	here := func() bool {
		e, err := shared.ReadEntry(dir)
		return err == nil && p.takes(e) && exists(filepath.Join(dir, qnnPackageFile))
	}
	if !here() {
		// one fetch at a time: a model prepared for two roles at once (translate and chat)
		// fetched its package twice into one dir.part, and the first rename was refused on
		// Windows (Access is denied) while the second wrote, each falling back to compiling
		unlock, err := cache.Lock(ctx, dir, label, log)
		if err != nil {
			return Config{}, false
		}
		ok := here()
		if !ok {
			os.RemoveAll(dir)
			ok = fetchFrom(ctx, p, dir, newLabelLog(log, filepath.Base(dir), label))
		}
		unlock()
		if !ok {
			return Config{}, false
		}
	}
	c, err := readQNNPackage(dir, s.Arch)
	if err != nil {
		fmt.Fprintf(log, "%s: %v; converted and compiled here\n", label, err)
		return Config{}, false
	}
	if err := qnnMoE(ctx, s, &c); err != nil {
		fmt.Fprintf(log, "%s: %v; converted and compiled here\n", label, err)
		return Config{}, false
	}
	c.Name, c.Backend = cmp.Or(s.Name, c.Name, repoName(s.Repo)), device
	cache.Touch(dir)
	return c, true
}

// qnnMoE readies what a package of a mixture of experts does not hold (packQNN): the pack of its
// experts for the memory it runs as (Setup.Experts: models.yaml's experts, in 2 or 3 bits), from
// the sources, and the tables of the inputs from the tokens before (Qwen4's n-gram table),
// named in c. Nothing for a model without experts. An error where the pack is not in a source
// (its making reads the release): the model is then converted here.
func qnnMoE(ctx context.Context, s Setup, c *Config) error {
	_, model, err := llm.LoadConfig(c.ModelConfig, s.Arch)
	if err != nil {
		return err
	}
	if _, routed := model.(llm.Routed); !routed {
		return nil
	}
	m, ok := ctx.Value(modelKey{}).(Model)
	if !ok {
		m = modelNamed(cmp.Or(s.Name, c.Name)) // as Prepare names it
	}
	lb, err := takeLowbit(ctx, s, m)
	if err != nil {
		return err
	}
	if lb == nil || !lb.here {
		return fmt.Errorf("its experts (%s) are in no source", cmp.Or(s.Experts, "mxfp4"))
	}
	c.ExpertsPack = lb.pack
	if _, ok := model.(llm.ContextInputs); ok {
		if err := PrepareContextTables(ctx, m, s.Log); err != nil {
			return err
		}
		c.ContextDir = ContextTablesDir(m.Source())
	}
	return nil
}

// readQNNPackage is the Config of the package at dir, whose contexts this machine's driver takes
// (the smallest one is checked: they are of one SoC and one compiler) and whose programs are of
// the architecture's revision now (arch: Setup.Arch).
func readQNNPackage(dir, arch string) (Config, error) {
	raw, err := os.ReadFile(filepath.Join(dir, qnnPackageFile))
	if err != nil {
		return Config{}, err
	}
	var pk qnnPackage
	if err := json.Unmarshal(raw, &pk); err != nil {
		return Config{}, fmt.Errorf("%s: %w", qnnPackageFile, err)
	}
	if len(pk.Tiers) == 0 || pk.Config == "" || pk.Weights == "" || pk.Tokenizer == "" {
		return Config{}, fmt.Errorf("%s names no programs", qnnPackageFile)
	}
	at := func(rel string) (string, error) {
		if !filepath.IsLocal(filepath.FromSlash(rel)) {
			return "", fmt.Errorf("%s: %q is not a path inside the package", qnnPackageFile, rel)
		}
		return filepath.Join(dir, filepath.FromSlash(rel)), nil
	}
	c := Config{Name: pk.Name, Rotated: pk.Rotated}
	for _, x := range []struct {
		rel string
		to  *string
	}{{pk.Config, &c.ModelConfig}, {pk.Weights, &c.Weights}, {pk.Tokenizer, &c.Tokenizer}} {
		if *x.to, err = at(x.rel); err != nil {
			return Config{}, err
		}
	}
	a, _, err := llm.LoadConfig(c.ModelConfig, arch)
	if err != nil {
		return Config{}, err
	}
	kind := a.Name + a.Rev() + "-"
	var smallest string
	var least int64 = -1
	for _, t := range pk.Tiers {
		var tier []string
		for _, rel := range t {
			p, err := at(rel)
			if err != nil {
				return Config{}, err
			}
			if !strings.HasPrefix(filepath.Base(p), kind) {
				return Config{}, fmt.Errorf("its programs are not of %s (%s): of another revision of the architecture", strings.TrimSuffix(kind, "-"), filepath.Base(p))
			}
			m, err := llm.ReadManifest(p)
			if err != nil {
				return Config{}, err
			}
			for _, part := range m.Tiered()[0].Parts {
				if fi, err := os.Stat(part.Path); err != nil {
					return Config{}, err
				} else if least < 0 || fi.Size() < least {
					smallest, least = part.Path, fi.Size()
				}
			}
			tier = append(tier, p)
		}
		c.Tiers = append(c.Tiers, tier)
	}
	c.Packages = c.Tiers[len(c.Tiers)-1]
	for _, x := range []struct {
		rels []string
		to   *[]string
	}{{pk.Vision, &c.Vision}, {pk.Audio, &c.Audio}, {pk.MTP, &c.MTP}} {
		for _, rel := range x.rels {
			p, err := at(rel)
			if err != nil {
				return Config{}, err
			}
			if !exists(p) {
				return Config{}, fmt.Errorf("%s names %s, which it does not hold", qnnPackageFile, rel)
			}
			*x.to = append(*x.to, p)
		}
	}
	if err := qnnbackend.ValidateContext(smallest); err != nil {
		return Config{}, fmt.Errorf("this machine's driver does not take its contexts (%s %s): %w", pk.Arch, pk.Host, err)
	}
	return c, nil
}

// packQNN makes the package of the chat model s asked for, which Prepare made ready as c (its
// programs Core ML's .mlpackage), compiling its programs offline for the HTP's architecture arch
// as model-recipes.yaml says (qualcomm.prebuild: QAIRT's compiler, internal/qnn/qnnprep), and puts
// it in the sources written back to (WithQNNPackage).
func packQNN(ctx context.Context, s Setup, c Config, arch string) error {
	rf, err := recipe.Get()
	if err != nil {
		return err
	}
	pb, ok := rf.QualcommPrebuildOf(arch)
	if !ok {
		return fmt.Errorf("chat: model-recipes.yaml compiles for no HTP %s (qualcomm.prebuild: %s)", arch, strings.Join(rf.QualcommArchs(), ", "))
	}
	htp, err := strconv.Atoi(strings.TrimPrefix(arch, "v"))
	if err != nil {
		return fmt.Errorf("chat: %q is not an architecture of the HTP", arch)
	}
	// dense models with their image and audio encoders, and a mixture of experts whose experts
	// run on the CPU from a pack of their own (internal/lowbit's formats: Qwen4-35B-A3B), which
	// the package does not hold (qnnMoE); the multi-token prediction layer comes later
	a, model, err := llm.LoadConfig(c.ModelConfig, s.Arch)
	if err != nil {
		return err
	}
	if _, routed := model.(llm.Routed); routed && !lowbitHere(ctx, s, c.Name) {
		return fmt.Errorf("chat: %s is a mixture of experts whose experts are its checkpoint's (MXFP4): only those in a pack of their own (--memory of 16 or 24 to 47 GB: the experts in 2 or 3 bits) are packaged for the Hexagon NPU", c.Name)
	}
	if len(c.MTP) > 1 {
		return fmt.Errorf("chat: %s has %d programs of its multi-token prediction layer: a package holds one", c.Name, len(c.MTP))
	}
	p, dir, ok := qnnPlace(ctx, s, arch)
	if !ok {
		return fmt.Errorf("chat: %s is not a model of the definitions, or its files are not known (sha256 or commit): it has no package", c.Name)
	}
	log := cmp.Or[io.Writer](s.Log, sharedLog)
	lib, err := qairt.Fetch(ctx, cache.Root(), pb.QAIRT, log)
	if err != nil {
		return err
	}
	tmp := dir + ".new"
	os.RemoveAll(tmp)
	if err := os.MkdirAll(tmp, 0o755); err != nil {
		return err
	}
	ok = false
	defer func() {
		if !ok {
			os.RemoveAll(tmp)
		}
	}()
	pk := qnnPackage{Config: "config.json", Weights: filepath.Base(c.Weights), Tokenizer: filepath.Base(c.Tokenizer), Name: c.Name, Rotated: c.Rotated, Arch: arch, QAIRT: pb.QAIRT, Host: hostName()}
	files := map[string]string{c.ModelConfig: pk.Config, c.Weights: pk.Weights, tokenizer.BinaryPath(c.Tokenizer): filepath.Base(tokenizer.BinaryPath(c.Tokenizer))}
	// the files read beside the tokenizer (Qwen3.6's chat template)
	for _, f := range TokenizerFiles(a.Name)[1:] {
		if src := filepath.Join(filepath.Dir(c.ModelConfig), filepath.FromSlash(f)); exists(src) {
			files[src] = filepath.Base(f)
		}
	}
	// the files an encoder reads beside config.json (the vision encoder's processor_config.json)
	if len(c.Vision)+len(c.Audio) > 0 {
		for _, enc := range encoders {
			for _, f := range enc.files {
				if src := filepath.Join(filepath.Dir(c.ModelConfig), f); exists(src) {
					files[src] = f
				}
			}
		}
	}
	for src, rel := range files {
		if err := linkOrCopy(src, filepath.Join(tmp, rel), filepath.Base(src), nil); err != nil {
			return err
		}
	}
	// every program to compile (each once), the manifests retargeted to their contexts
	req := qnnprep.Request{Lib: lib, Arch: htp, SoC: pb.SoC, VTCM: pb.VTCM, Opt: qnnbackend.OptLevel()}
	built := map[string]bool{}
	compile := func(prog, out string) {
		if !built[prog] {
			built[prog] = true
			req.Jobs = append(req.Jobs, qnnprep.Job{Program: prog, Out: out})
		}
	}
	ctxOf := func(prog string) string {
		return filepath.Join(tmp, strings.TrimSuffix(filepath.Base(prog), filepath.Ext(prog))+qnnbackend.ContextExt)
	}
	for _, t := range c.Tiers {
		var tier []string
		for _, man := range t {
			progs, err := llm.RetargetManifest(man, filepath.Join(tmp, filepath.Base(man)), ctxOf)
			if err != nil {
				return err
			}
			for _, prog := range progs {
				compile(prog, ctxOf(prog))
			}
			tier = append(tier, filepath.Base(man))
		}
		pk.Tiers = append(pk.Tiers, tier)
	}
	// each encoder program, with a manifest of its one part that carries the program's metadata
	// (its architecture and image size or frames, which the encoders check)
	for _, x := range []struct {
		progs []string
		to    *[]string
	}{{c.Vision, &pk.Vision}, {c.Audio, &pk.Audio}} {
		for _, prog := range x.progs {
			meta, err := llm.ReadMeta(&llm.Manifest{Parts: []llm.PartRecord{{Path: prog}}})
			if err != nil {
				return fmt.Errorf("chat: %s: %w", filepath.Base(prog), err)
			}
			compile(prog, ctxOf(prog))
			man := strings.TrimSuffix(filepath.Base(prog), filepath.Ext(prog)) + ".parts.json"
			if err := llm.WriteManifest(filepath.Join(tmp, man), &llm.Manifest{Model: c.Name, Parts: []llm.PartRecord{{Path: ctxOf(prog)}}, Meta: meta}); err != nil {
				return err
			}
			*x.to = append(*x.to, man)
		}
	}
	// the multi-token prediction layer's manifest (FrogNano-4B's), and the index that scores its
	// hidden state (draftScanFile beside it, where mtpDrafter looks)
	for _, man := range c.MTP {
		progs, err := llm.RetargetManifest(man, filepath.Join(tmp, filepath.Base(man)), ctxOf)
		if err != nil {
			return err
		}
		for _, prog := range progs {
			compile(prog, ctxOf(prog))
		}
		pk.MTP = append(pk.MTP, filepath.Base(man))
		if err := packDraftScan(c, a, model, man, filepath.Join(tmp, draftScanFile), filepath.Join(tmp, pk.Weights)); err != nil {
			return fmt.Errorf("chat: %s: %w", c.Name, err)
		}
	}
	fmt.Fprintf(log, "compiling %d programs of %s for the HTP %s (QAIRT %s, VTCM %d MB)\n", len(req.Jobs), c.Name, arch, pb.QAIRT, pb.VTCM)
	if err := qnnprep.Run(ctx, req, filepath.Join(cache.Root(), "tools"), log); err != nil {
		return fmt.Errorf("chat: %s for the HTP %s: %w", c.Name, arch, err)
	}
	raw, err := json.MarshalIndent(pk, "", "  ")
	if err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(tmp, qnnPackageFile), append(raw, '\n'), 0o644); err != nil {
		return err
	}
	if err := replaceDir(tmp, dir); err != nil {
		return fmt.Errorf("chat: %s for the HTP %s: %w", c.Name, arch, err)
	}
	ok = true
	// described here too, so that this machine takes it (qnnPrebuilt) with no source to put it in
	e := p.entry
	e.MadeBy = map[string]string{"host": hostName()}
	if _, err := shared.Describe(dir, e); err != nil {
		return err
	}
	if len(shared.Writebacks()) == 0 {
		fmt.Fprintf(log, "%s: no source is written back to (%s ?writeback=true): the package stays here (%s)\n", c.Name, shared.SourceEnv, dir)
		return nil
	}
	putConverted(p, dir, labelLog{log, filepath.Base(dir), c.Name + " (compiled for " + arch + ")"})
	return nil
}

// packDraftScan writes to out the index of the output layer's rows (DraftScan) that scores the
// hidden state of the multi-token prediction layer of the manifest man, when its last part outputs
// that state and not logits (mtpHostHead): the one made beside the layer's programs, else made
// from the tables, recorded with the size of the package's tables (tables) and no time
// (LoadDraftScan). Nothing for a layer whose programs output their logits.
func packDraftScan(c Config, a *llm.Arch, model llm.Model, man, out, tables string) error {
	m, err := llm.ReadManifest(man)
	if err != nil {
		return err
	}
	parts := m.Tiered()[0].Parts
	if len(parts) == 0 {
		return fmt.Errorf("%s has no parts", filepath.Base(man))
	}
	shape := parts[len(parts)-1].Output.Shape
	vocab, logits := model.Output()
	d := model.Hidden()
	if !logits || len(shape) == 0 || shape[len(shape)-1] != d || d >= vocab {
		return nil
	}
	head := model.Embedding()
	if hm, ok := model.(interface{ Head() string }); ok && hm.Head() != "" {
		head = hm.Head()
	}
	w, err := llm.OpenWeights(c.Weights, a)
	if err != nil {
		return err
	}
	defer w.Close()
	ds, err := LoadOrBuildDraftScan(filepath.Join(filepath.Dir(man), draftScanFile), "", w, head, vocab, d)
	if err != nil {
		return err
	}
	fi, err := os.Stat(tables)
	if err != nil {
		return err
	}
	return ds.Save(out, fi.Size(), 0)
}

// replaceDir puts the folder tmp in place of dir. The package before it may not go: on Windows a
// file another process holds open (an engine running the model, a writeback still putting the
// package in a source) is neither removed nor moved, and RemoveAll leaves the rest behind. It is
// moved aside (dir.old-N, removed by a later replace) when only its removal fails; else the error
// says what holds it, not the rename's "Access is denied".
func replaceDir(tmp, dir string) error {
	olds, _ := filepath.Glob(dir + ".old-*")
	for _, old := range olds {
		os.RemoveAll(old)
	}
	if err := os.RemoveAll(dir); err != nil {
		old := fmt.Sprintf("%s.old-%d", dir, os.Getpid())
		if rerr := os.Rename(dir, old); rerr != nil {
			return fmt.Errorf("the package before it (%s) cannot be removed, a process holds it (an engine running the model: stop bonsaiaid; a writeback putting it in a source: let it end), then package again: %w", dir, err)
		}
		os.RemoveAll(old)
	}
	return os.Rename(tmp, dir)
}

// lowbitHere reports whether the experts of the mixture of experts s asks for run from a pack of
// their own here (Setup.Experts' plan, internal/lowbit's formats), not from its checkpoint: what a
// package of it relies on (qnnMoE). (Prepare names the pack in its Config after the backend's
// made hook, packQNN's caller.)
func lowbitHere(ctx context.Context, s Setup, name string) bool {
	m, ok := ctx.Value(modelKey{}).(Model)
	if !ok {
		m = modelNamed(name) // as Prepare names it
	}
	lb, err := takeLowbit(ctx, s, m)
	return err == nil && lb != nil && lb.here
}

// QNNEncoders is the Config of the package of the chat model s asks for compiled for this
// machine's HTP (here, or from a source; nothing converted), for its encoders (Vision, Audio)
// and the config.json beside them, of a model whose text model runs on ggml's graphs. It
// reports whether there is such a package with an encoder.
func QNNEncoders(ctx context.Context, s Setup) (Config, bool) {
	c, ok := qnnPrebuilt(ctx, s, llm.BackendQNN)
	return c, ok && len(c.Vision)+len(c.Audio) > 0
}
