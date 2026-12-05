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
	"strings"

	qnnbackend "github.com/shibukawa/bonsaiai/internal/backend/qnn"
	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/console"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/qnn/qnnlower"
	"github.com/shibukawa/bonsaiai/internal/recipe"
	shared "github.com/shibukawa/bonsaiai/internal/store"
	"github.com/shibukawa/bonsaiai/internal/tokenizer"
)

// A chat model for Qualcomm's Hexagon NPU goes in the sources as one package per architecture
// of the HTP (cache.QNNTarget-ARCH, qnn-v81) that runs it alone: the contexts its driver compiled
// from the programs (NAME.qnn with NAME.qnn.json, the weights inside: QNN lays them out for the
// HTP, so they cannot be left out and taken from the programs as Core AI's prebuilt programs'
// are), the manifests naming them, the tables, config.json and the tokenizer. A machine that
// finds it downloads neither the checkpoint nor the programs and compiles nothing; one whose
// driver does not take the contexts (QnnContext_validateBinary) converts and compiles as before.
// Its key is what Prepare is asked for (the model's files and the settings of the run), since
// the programs' names need config.json, which the package holds; its folder in a source is
// converted/MODEL/qnn-ARCH/chat[-SETTING-VALUE...]/vN (qnnPlace).

// QNNPrebuiltKind is the kind of entry of a package of a chat model compiled for an HTP.
const QNNPrebuiltKind = "qnn-prebuilt"

// qnnPrebuiltVersion counts the changes to what a package holds and how, part of its key.
const qnnPrebuiltVersion = 1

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
	Name    string   `json:"name,omitempty"`
	Rotated bool     `json:"rotated,omitempty"`
	// Arch is the HTP's architecture the contexts were compiled on (v81), Host the machine.
	Arch string `json:"arch"`
	Host string `json:"host,omitempty"`
}

func init() {
	backendHooks[llm.BackendQNN] = backendHook{ready: qnnPrebuilt, made: qnnMade, converted: qnnConverted}
}

// qnnMade packs what Prepare made when it was asked to (WithQNNPackage).
func qnnMade(ctx context.Context, s Setup, c Config) error {
	if !packingQNN(ctx) {
		return nil
	}
	return packQNN(ctx, s, c)
}

// qnnArch is this machine's HTP's architecture (qnnbackend.HTPArch), "" with none.
var qnnArch = qnnbackend.HTPArch

type qnnPackKey struct{}

// WithQNNPackage makes Prepare under ctx convert a chat model for the Hexagon NPU, compile its
// programs for this machine's HTP and put the package in the sources written back to (bonsaiai-dev
// models package MODEL/qnn-ARCH), instead of taking a package from them.
func WithQNNPackage(ctx context.Context) context.Context {
	return context.WithValue(ctx, qnnPackKey{}, true)
}

func packingQNN(ctx context.Context) bool { v, _ := ctx.Value(qnnPackKey{}).(bool); return v }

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
// settings that make the programs, the lowering's version (qnnlower.FormatVersion) and the
// compiler's optimization level; not the driver, whose binaries are checked as they are read.
// No place for a model the definitions do not have, or codes given as a folder.
func qnnPlace(ctx context.Context, s Setup, arch string) (place, string, bool) {
	if s.Codes != "" {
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
	if m.File != "" {
		r["file"] = m.File
	}
	for f, d := range m.SHA256 {
		r["sha256:"+f] = strings.ToLower(d)
	}
	for role, repo := range m.With {
		r["with:"+role] = repo
	}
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
	// the recipe's values (qualcomm.convert, the calibration), with a layer's over the built-in
	// file's: another format is another package
	if f, err := recipe.Get(); err == nil {
		r["recipe"] = f.QualcommFingerprint(cmp.Or(m.Recipe, m.Name))
	}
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
	if packingQNN(ctx) || qnnPrebuiltOff() {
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
	if e, err := shared.ReadEntry(dir); err != nil || !p.takes(e) || !exists(filepath.Join(dir, qnnPackageFile)) {
		os.RemoveAll(dir)
		if !fetchFrom(ctx, p, dir, newLabelLog(log, filepath.Base(dir), label)) {
			return Config{}, false
		}
	}
	c, err := readQNNPackage(dir, s.Arch)
	if err != nil {
		fmt.Fprintf(log, "%s: %v; converted and compiled here\n", label, err)
		return Config{}, false
	}
	c.Name, c.Backend = cmp.Or(s.Name, c.Name, repoName(s.Repo)), device
	cache.Touch(dir)
	return c, true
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
	}{{pk.Vision, &c.Vision}, {pk.Audio, &c.Audio}} {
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
// programs Core ML's .mlpackage), compiling its programs for this machine's HTP, and puts it in
// the sources written back to (WithQNNPackage).
func packQNN(ctx context.Context, s Setup, c Config) error {
	arch := qnnArch()
	if arch == "" {
		return fmt.Errorf("chat: no Hexagon NPU here to compile %s's programs on (a Snapdragon with Windows and its NPU driver)", c.Name)
	}
	// dense models, with their image and audio encoders: a mixture of experts (its experts'
	// programs and weights apart) and the multi-token prediction layer come later
	a, model, err := llm.LoadConfig(c.ModelConfig, s.Arch)
	if err != nil {
		return err
	}
	if _, routed := model.(llm.Routed); routed {
		return fmt.Errorf("chat: %s is a mixture of experts: only dense models are packaged for the Hexagon NPU yet", c.Name)
	}
	if len(c.MTP) > 0 {
		return fmt.Errorf("chat: %s has a multi-token prediction layer, which a package does not hold yet", c.Name)
	}
	p, dir, ok := qnnPlace(ctx, s, arch)
	if !ok {
		return fmt.Errorf("chat: %s is not a model of the definitions, or its files are not known (sha256 or commit): it has no package", c.Name)
	}
	log := cmp.Or[io.Writer](s.Log, sharedLog)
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
	pk := qnnPackage{Config: "config.json", Weights: filepath.Base(c.Weights), Tokenizer: filepath.Base(c.Tokenizer), Name: c.Name, Rotated: c.Rotated, Arch: arch, Host: hostName()}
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
	built := map[string]bool{}
	for _, t := range c.Tiers {
		var tier []string
		for _, man := range t {
			to := func(prog string) string {
				return filepath.Join(tmp, strings.TrimSuffix(filepath.Base(prog), filepath.Ext(prog))+qnnbackend.ContextExt)
			}
			progs, err := llm.RetargetManifest(man, filepath.Join(tmp, filepath.Base(man)), to)
			if err != nil {
				return err
			}
			for _, prog := range progs {
				if built[prog] {
					continue
				}
				fmt.Fprintf(log, "compiling %s for the HTP %s\n", filepath.Base(prog), arch)
				if err := qnnbackend.Prebuild(ctx, cache.Root(), prog, to(prog)); err != nil {
					return fmt.Errorf("chat: %s: %w", filepath.Base(prog), err)
				}
				built[prog] = true
			}
			tier = append(tier, filepath.Base(man))
		}
		pk.Tiers = append(pk.Tiers, tier)
	}
	// each encoder program compiled, with a manifest of its one part that carries the program's
	// metadata (its architecture and image size or frames, which the encoders check)
	for _, x := range []struct {
		progs []string
		to    *[]string
	}{{c.Vision, &pk.Vision}, {c.Audio, &pk.Audio}} {
		for _, prog := range x.progs {
			meta, err := llm.ReadMeta(&llm.Manifest{Parts: []llm.PartRecord{{Path: prog}}})
			if err != nil {
				return fmt.Errorf("chat: %s: %w", filepath.Base(prog), err)
			}
			base := strings.TrimSuffix(filepath.Base(prog), filepath.Ext(prog))
			ctxPath := filepath.Join(tmp, base+qnnbackend.ContextExt)
			fmt.Fprintf(log, "compiling %s for the HTP %s\n", filepath.Base(prog), arch)
			if err := qnnbackend.Prebuild(ctx, cache.Root(), prog, ctxPath); err != nil {
				return fmt.Errorf("chat: %s: %w", filepath.Base(prog), err)
			}
			man := base + ".parts.json"
			if err := llm.WriteManifest(filepath.Join(tmp, man), &llm.Manifest{Model: c.Name, Parts: []llm.PartRecord{{Path: ctxPath}}, Meta: meta}); err != nil {
				return err
			}
			*x.to = append(*x.to, man)
		}
	}
	raw, err := json.MarshalIndent(pk, "", "  ")
	if err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(tmp, qnnPackageFile), append(raw, '\n'), 0o644); err != nil {
		return err
	}
	os.RemoveAll(dir)
	if err := os.Rename(tmp, dir); err != nil {
		return err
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
