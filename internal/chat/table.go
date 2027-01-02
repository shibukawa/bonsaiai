package chat

import (
	"cmp"
	"errors"
	"fmt"
	devenv "github.com/shibukawa/bonsaiai/internal/dev"
	imgaspect "github.com/shibukawa/bonsaiai/internal/imagegen/aspect"
	"io"
	"maps"
	"os"

	"github.com/shibukawa/configdir"

	"path/filepath"
	"reflect"
	"runtime"
	"slices"
	"strings"
	"testing"

	"github.com/goccy/go-yaml"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/catalog"
	"github.com/shibukawa/bonsaiai/internal/recipe"
	shared "github.com/shibukawa/bonsaiai/internal/store"
)

// The definitions of the models (docs/model-table.md): bonsaiai's models.yaml, embedded, and files
// of the user's that add to it and override it, written as differences (UserModelsFile,
// ModelsEnv, -models). Catalog, Categories and the aliases are made from them.

// ModelsEnv lists more definition files, separated as PATH is (':', ';' on Windows).
const ModelsEnv = "BONSAIAI_MODELS"

// ModelsUsage is the usage of the -models flag of the commands that pick models
// (catalog.ModelsUsage).
const ModelsUsage = catalog.ModelsUsage

// LoadUserModels is LoadModels of the user's files and those of -models (comma separated), with
// warnings to log.
func LoadUserModels(flagValue string, log io.Writer) error {
	return LoadModels(strings.Split(flagValue, ","), true, log)
}

// TableVersion is the version of the definition files this bonsaiai reads.
const TableVersion = catalog.TableVersion

// Builtin is what ModelFiles calls the embedded models.yaml.
const Builtin = "built-in models.yaml"

// The definitions read (Catalog, Categories, aliases), set by LoadModels; the built-in ones
// until it is called.
var (
	// ModelFiles are the definition files read, the built-in first.
	ModelFiles []string
	// Aliases run the model of the value wherever the key is picked.
	Aliases map[string]string
)

func init() {
	if err := LoadModels(nil, false, nil); err != nil {
		panic(err)
	}
}

// UserModelsFile is the user's own definition file: models.yaml in bonsaiai's directory of
// settings, ~/.config/bonsaiai ($XDG_CONFIG_HOME) and %LOCALAPPDATA%\bonsaiai on Windows, which is
// read when it is there.
func UserModelsFile() string {
	if runtime.GOOS == "windows" {
		if d := os.Getenv("LOCALAPPDATA"); d != "" {
			return filepath.Join(d, "bonsaiai", "models.yaml")
		}
	}
	if d := os.Getenv("XDG_CONFIG_HOME"); d != "" {
		return filepath.Join(d, "bonsaiai", "models.yaml")
	}
	home, err := os.UserHomeDir()
	if err != nil {
		return ""
	}
	return filepath.Join(home, ".config", "bonsaiai", "models.yaml")
}

// LoadModels reads the definitions: the built-in models.yaml, then with user set the user's
// file (UserModelsFile, when it is there), the files of ModelsEnv and files (-models), each over
// the ones before. Warnings (an override of a model none defines, a newer version's keys) go to
// log.
func LoadModels(files []string, user bool, log io.Writer) error {
	return LoadModelsWith(files, nil, user, log)
}

// AlwaysRecipes makes the definitions read the recipes (model-recipes.yaml) on any machine: the
// tools that build (bonsaiai-dev) set it.
var AlwaysRecipes bool

// runsRecipes reports whether the definitions read with the sources read the recipes: a machine
// that writes back to a source (a builder, store.Builder: it converts what the sources lack), or
// one whose NPU's exports are not pinned yet (Intel's, Qualcomm's: found by the recipe's keys), or
// AlwaysRecipes. A reader of AMD's or Apple's NPU converts nothing and takes the exports
// models.yaml pins, reading what they are from them: model-recipes.yaml is not read at all
// (docs/design/self-contained-exports.md). BONSAIAI_DEV=recipes reads them all the same.
func runsRecipes(sources []shared.Source) bool {
	if AlwaysRecipes || recipesInTests || devenv.On("recipes") {
		return true
	}
	for _, s := range sources {
		if s.Writeback {
			return true
		}
	}
	switch HereVendor() {
	case "amd", "apple":
		return false
	}
	return true
}

// recipesInTests makes a test binary's definitions read the recipes whatever the machine's NPU,
// so that the tests are the same on every machine (a test of runsRecipes turns it off).
var recipesInTests = testing.Testing()

// LoadModelsWith is LoadModels with the definitions of texts read over all the files, in order
// (an app's models made from flags: ai.Definition).
func LoadModelsWith(files []string, texts []Definitions, user bool, log io.Writer) error {
	t := newTable(log)
	if err := t.add(Builtin, bonsaiai.ModelsYAML, true); err != nil {
		return err
	}
	var sources []shared.Source
	hf := true
	if user {
		var err error
		if sources, hf, err = shared.FromEnv(); err != nil {
			return err
		}
	}
	// a reader's definitions read no recipes, the built-in ones read at the start (init) too
	t.noRecipes = !runsRecipes(sources)
	if user && !t.noRecipes {
		for _, p := range RecipesFiles() {
			raw, err := os.ReadFile(p)
			if err != nil {
				return fmt.Errorf("chat: recipes: %w", err)
			}
			if err := t.addRecipes(p, raw); err != nil {
				return err
			}
		}
		var paths []string
		if p := SystemModelsFile(); p != "" && exists(p) {
			paths = append(paths, p)
		}
		if p := UserModelsFile(); p != "" && exists(p) {
			paths = append(paths, p)
		}
		for _, p := range filepath.SplitList(os.Getenv(ModelsEnv)) {
			if p = strings.TrimSpace(p); p != "" {
				paths = append(paths, p)
			}
		}
		for _, p := range files {
			if p = strings.TrimSpace(p); p != "" {
				paths = append(paths, p)
			}
		}
		for _, p := range paths {
			raw, err := os.ReadFile(p)
			if err != nil {
				return fmt.Errorf("chat: definitions: %w", err)
			}
			if err := t.add(p, raw, false); err != nil {
				return err
			}
		}
	}
	for _, d := range texts {
		if err := t.add(d.Name, d.YAML, false); err != nil {
			return err
		}
	}
	catalog, categories, aliases, err := t.build()
	if err != nil {
		return err
	}
	rules := t.policy
	if user {
		env, err := policyFromEnv()
		if err != nil {
			return err
		}
		rules = append(rules, env...)
	}
	Catalog, Categories, Aliases, ModelFiles, Policy = catalog, categories, aliases, t.files, rules
	ChipLimits = t.chips
	recipe.Set(t.recipeFile)
	resolved.Store(t)
	HubPush, HubPushFile = t.hubPush, t.hubFile
	setHub(catalog)
	shared.SetSources(sources, hf)
	if user {
		shared.SetBundles(BundleDirs(configdir.New("", "bonsaiai"), ""))
	}
	digests, pinned = map[string]map[string]string{}, map[string][]pinnedFile{}
	for _, m := range catalog {
		for f, d := range m.SHA256 {
			repo, f := pinnedIn(m, f)
			if digests[repo] == nil {
				digests[repo] = map[string]string{}
			}
			digests[repo][f] = d
			base, _, _ := strings.Cut(repo, "@")
			if p := (pinnedFile{base, f}); !slices.Contains(pinned[strings.ToLower(d)], p) {
				pinned[strings.ToLower(d)] = append(pinned[strings.ToLower(d)], p)
			}
		}
	}
	return nil
}

// modelEntry is a model in a definition file: the fields it gives, nil for those it leaves.
type modelEntry struct {
	Family  *string    `yaml:"family"`
	Tag     *string    `yaml:"tag"`
	Kind    *string    `yaml:"kind"`
	From    *string    `yaml:"from"`
	Arch    *string    `yaml:"arch"`
	Machine *PerVendor `yaml:"machine"`
	Memory  *PerVendor `yaml:"memory"`
	// Bytes is the size of the download and of what the model keeps in the cache to run: its
	// conversion unpacked (as Hugging Face holds it) and its tables, not the checkpoint.
	Bytes    *PerVendor `yaml:"bytes"`
	Features *[]string  `yaml:"features"`
	// SHA256 pins the repository's files by name (config.json, model.safetensors, ...): a file
	// fetched from any source must have it (docs/model-table.md 5.3).
	SHA256  *map[string]string `yaml:"sha256"`
	NoThink *bool              `yaml:"no_think"`
	// Sampling is the model's own sampling for the requests that do not say (catalog.Sampling).
	Sampling *catalog.Sampling `yaml:"sampling"`
	// Agent is how bonsaiai-agent runs the model when its flags do not say (catalog.Agent); a
	// file over another changes the fields it gives.
	Agent *catalog.Agent `yaml:"agent"`
	// Device is where the model runs by the vendor of the machine's NPU (amd: cpu); a file
	// over another changes the vendors it names and keeps the others.
	Device *map[string]string `yaml:"device"`
	// ExpertsCore are a mixture of experts' experts that every kind of text runs, by layer: the
	// host wires them from the first run when not every expert fits (experts.Placement.Core;
	// tools/moeusage finds them).
	ExpertsCore *[][]int `yaml:"experts_core"`
	// ExpertsPrefetch is how many of the next layer's experts the host's guess brings in ahead
	// (experts.Placement.Prefetch): fewer than a token picks where the guess is often wrong, as
	// the pages it reads for nothing push out those in use (Qwen4-35B-A3B's 2). 0: as many as a
	// token picks.
	ExpertsPrefetch *int `yaml:"experts_prefetch"`
	// ExpertsSwap is how a row's choice of experts goes for ones in memory (experts.Placement.Swap:
	// {experts, look, margin, rows}).
	ExpertsSwap *catalog.ExpertsSwap `yaml:"experts_swap"`
	// ExpertsPlans are the plans of the experts in 2 and 3 bits by name (Model.ExpertsPlans).
	ExpertsPlans *map[string]string `yaml:"experts_plans"`
	// File is the model's checkpoint file in a repository that holds several models (Anima's
	// split_files/diffusion_models/anima-turbo-v1.2.safetensors: the file's name).
	File *string `yaml:"file"`
	// Files are the files of the model's repository the code reads by name, by what reads them:
	// the target a conversion is for (coreai, amd: FLUX.2 klein's and FLUX.3 klein's DiT differ),
	// or a role the code names (checkpoint: magenta's; model: YuNet's, SwiftF0's ONNX file). What
	// a new release or size changes, not the code; no key of a conversion takes them (file does).
	// A file over another changes the targets and roles it names.
	Files *map[string][]string `yaml:"files"`
	// With are the other repositories the model reads, by role (detector:
	// hf:PaddlePaddle/PP-OCRv6_small_det_onnx@REV): each an hf:OWNER/NAME, pinned or not. Their
	// files' sha256 are under ROLE/FILE.
	With *map[string]string `yaml:"with"`
	// License is the weights' license; with accept, the user accepts it once before the model
	// is first downloaded or run (AcceptLicense).
	License *License `yaml:"license"`
	// Content is what the model may make that the policy refuses unless allowed: [nsfw].
	Content *[]string `yaml:"content"`
	// RunEntry is how bonsaiai-chat runs a chat model when its flags do not say (prefill, format,
	// context, paged, tier), on a machine of machine GB.
	RunEntry `yaml:",inline"`
	// Variants change memory and how the model runs on machines of more memory, by the least
	// memory in GB: {16: {memory: 2.3, prefill: auto}}. A file over another changes the
	// variants it names and keeps the others.
	Variants *map[int]*variantEntry `yaml:"variants"`
	// Chips change how the model runs on the Macs that take a chip's exports, over its variants:
	// {M1: {format: lut6, format_for: [mlp.gate_proj=lut4], prefill: off}} (ExportChips: M1, and M2
	// for it and the later chips). A file over another changes the chips it names and keeps the
	// others.
	Chips *map[string]*RunEntry `yaml:"chips"`
	// NotOn are the chips (M1) a family or a category does not pick the model on.
	NotOn *[]string `yaml:"not_on"`
	// NPU is the model's export for each NPU vendor (apple, amd, intel).
	NPU *map[string]*npuEntry `yaml:"npu"`
	// Targets are the versions of the model's conversions by target (amd-xdna2, coreai),
	// bumped by hand when what is made changes: the folder vN of a source (docs/cache-sharing-design.md
	// 3). A file over another changes the targets it names and keeps the others.
	Targets *map[string]*targetEntry `yaml:"targets"`
	// Develop marks a model in development: its conversions go in the sources as vN-HASH of
	// what they are made from, not vN.
	Develop *bool `yaml:"develop"`
	// Hub are the model's conversions on Hugging Face: by repository (OWNER/NAME), the commit
	// each target reads (amd-xdna2, apple, coreai-ARCH), which bonsaiai-dev models hf push writes
	// (docs/prebuilt.md 5.1). A file over another changes the repositories and targets it
	// names and keeps the others.
	Hub *map[string]map[string]string `yaml:"hub"`
	// Exports pin the model's conversions: by target (amd-xdna2, coreai...) and export
	// (LFM3-1.7B.amd-npu2-q4), "FOLDER sha256:DIGEST": the folder of the entry in a source
	// (converted/MODEL/TARGET/EXPORT/FOLDER, also its path in the model's repository on Hugging
	// Face) and the digest of what it holds (store.Entry.Digest). An export pinned is taken from
	// there whatever tools made it, and only with that digest; bonsaiai-dev models pin writes them.
	// A file over another changes the targets and exports it names and keeps the others.
	Exports *map[string]map[string]string `yaml:"exports"`
	// Export is the export of those pinned that the model runs, by target (amd-xdna2:
	// LFM2-8B-A1B.amd-npu2-q8-p16), where the target pins several of a chat model (a variant
	// names its own): a run takes it by this name and the pin, reading no recipe
	// (docs/design/self-contained-exports.md). A file over another changes the targets it names.
	Export *map[string]string `yaml:"export"`
	About  *string            `yaml:"about"`
	// Settings are how the model's role prepares and runs it, by name, beyond the fields above
	// (a speech model's format, a chat model's draft): what a command's flags give, written as a
	// model of its own (ai.Definition). Each role reads the names it knows. A value may be a
	// table by vendor (catalog.Setting: format: {qualcomm: int8}), read for this machine's NPU.
	Settings *map[string]catalog.Setting `yaml:"settings"`
	// Programs are files converted beforehand (by hand, bonsaiai-dev convert, or an export of
	// IRON), by the name the model's role reads them as: the role uses them as they are and
	// converts nothing of them.
	Programs *map[string][]string `yaml:"programs"`
	// Recipe is how the model's conversions are made (model-recipes.yaml's models.NAME), written
	// with the model: merged over the recipes files' (recipes).
	Recipe *recipe.Model `yaml:"recipe"`
	// Extends is the model whose fields this one takes, its own written over them (resolve).
	Extends string `yaml:"extends"`
	// Like is Extends' name before it, still read in a file of the user's (warned).
	Like   string `yaml:"like"`
	Remove bool   `yaml:"remove"`

	// hubFiles are the files that wrote each repository of Hub, by its order (the last: read first).
	hubFiles map[string]hubOrigin
}

// hubOrigin is the file that last wrote a repository of a model's hub, and the place in the
// order the files were read of the one that named it first (a repository of a file read later
// is read first).
type hubOrigin struct {
	file string
	at   int
}

// npuEntry is a model's export for one NPU vendor (npu): sizes (the default on
// every generation: aspect ratio to WIDTHxHEIGHT), generations (overrides of sizes by generation)
// and edits (by aspect ratio, the references of each edit the export holds programs for).
type npuEntry struct {
	// Formats is no more (2026-12-03): the weights' formats are the recipe's, recorded in the
	// export. Read only to say so, as a user's file of before may still give them.
	Formats     any                          `yaml:"formats"`
	Sizes       map[string]string            `yaml:"sizes"`
	Generations map[string]map[string]string `yaml:"generations"`
	Edits       map[string][]string          `yaml:"edits"`
	// GenerationEdits are a generation's edits where they are not the default's, by aspect ratio.
	GenerationEdits map[string]map[string][]string `yaml:"generation_edits"`
}

// NPUVendors are the NPU vendors a model's npu names.
var NPUVendors = []string{"apple", "amd", "intel", "qualcomm"}

// targetEntry is a target of a model's targets.
type targetEntry struct {
	Version int `yaml:"version"`
}

type pickEntry struct {
	Machine int      `yaml:"machine"`
	Model   string   `yaml:"model"`
	On      []string `yaml:"on"`
	Remove  bool     `yaml:"remove"`
}

type categoryEntry struct {
	Aliases *[]string   `yaml:"aliases"`
	About   *string     `yaml:"about"`
	Picks   []pickEntry `yaml:"picks"`
	Remove  bool        `yaml:"remove"`
}

// tableFile is a definition file. NPUs and Builds are designed (docs/model-table.md) but not
// read yet: a file that has them gets a warning. Sources, Search and Cache were read before the
// sources moved to the environment (BONSAIAI_MODEL_SOURCE: docs/cache-sharing-design.md 7): a file that
// has them is refused with what to do.
type tableFile struct {
	Version    int                       `yaml:"version"`
	Models     map[string]*modelEntry    `yaml:"models"`
	Categories map[string]*categoryEntry `yaml:"categories"`
	Aliases    map[string]string         `yaml:"aliases"`
	Sources    any                       `yaml:"sources"`
	Search     any                       `yaml:"search"`
	NPUs       any                       `yaml:"npus"`
	Builds     any                       `yaml:"builds"`
	Cache      any                       `yaml:"cache"`
	// Policy are items of the model policy (+nsfw, -license:non-commercial), read before PolicyEnv's.
	Policy []string `yaml:"policy"`
	// Chips are what some chips' Neural Engines take less of (Chips): a file over another changes
	// the chips it names.
	Chips map[string]recipe.Chip `yaml:"chips"`
	// Hub is where bonsaiai-dev models hf push puts the conversions (docs/prebuilt.md 4.6).
	Hub *struct {
		// Push is the namespace on Hugging Face (an account or an organization): the
		// repositories are PUSH/MODEL.
		Push string `yaml:"push"`
	} `yaml:"hub"`
}

// order is a file's models and categories in the order written (maps lose it).
type order struct {
	Models     yaml.MapSlice `yaml:"models"`
	Categories yaml.MapSlice `yaml:"categories"`
}

// category is a category being merged: its picks by machine and the vendors they are for.
type category struct {
	aliases []string
	about   string
	picks   map[pickKey]pick
}

// pickKey is a column of a category (its machine's GB) and the NPU vendors a pick is for ("" for
// every one, else their names sorted and joined by commas).
type pickKey struct {
	machine int
	on      string
}

type pick struct {
	model string
	on    []string // the NPU vendors it is for (CategoryPick.On)
	file  string   // where it was written
	user  bool
}

// table merges definition files.
type table struct {
	log        io.Writer
	files      []string
	models     map[string]*modelEntry
	origin     map[string][]string // the files that wrote each model
	modelOrder []string
	cats       map[string]*category
	catOrder   []string
	aliases    map[string]string
	aliasFile  map[string]string
	removed    map[string]string // models a file removed, by the file
	// recipeLayers are the recipes files of the machine and the user's (RecipesFiles), recipeFile
	// the recipes merged (build)
	recipeLayers []*recipe.File
	recipeFile   *recipe.File
	policy       []Rule // the files' policy
	chips        map[string]recipe.Chip
	// noRecipes reads no recipes (runsRecipes false): the definitions as models.yaml gives them
	noRecipes bool
	hubPush   string // hub.push of the last file that gives it
	hubFile   string // that file
}

func newTable(log io.Writer) *table {
	return &table{log: log, models: map[string]*modelEntry{}, origin: map[string][]string{},
		cats: map[string]*category{}, aliases: map[string]string{}, aliasFile: map[string]string{}, removed: map[string]string{}}
}

func (t *table) warn(file, format string, args ...any) {
	if t.log != nil {
		fmt.Fprintf(t.log, "bonsaiai: %s: %s\n", file, fmt.Sprintf(format, args...))
	}
}

// add merges a file. The built-in one is read strictly: anything this bonsaiai does not know is an
// error. A user's file is too, except that a file of a newer version may have keys this bonsaiai
// does not know (warned and skipped), so that a file written for a newer bonsaiai still starts an
// older one.
func (t *table) add(name string, raw []byte, builtin bool) error {
	var head struct {
		Version int `yaml:"version"`
	}
	if err := yaml.Unmarshal(raw, &head); err != nil {
		return fmt.Errorf("chat: %s: %w", name, err)
	}
	opts := []yaml.DecodeOption{yaml.DisallowUnknownField()}
	switch {
	case head.Version == TableVersion:
	case head.Version > TableVersion && !builtin:
		t.warn(name, "version %d is newer than this bonsaiai's (%d): what it does not know is skipped", head.Version, TableVersion)
		opts = nil
	case head.Version == 0:
		return fmt.Errorf("chat: %s: no version (write version: %d at its top)", name, TableVersion)
	default:
		return fmt.Errorf("chat: %s: version %d is not one this bonsaiai reads (%d)", name, head.Version, TableVersion)
	}
	var f tableFile
	if err := yaml.UnmarshalWithOptions(raw, &f, opts...); err != nil {
		return fmt.Errorf("chat: %s: %s", name, yaml.FormatError(err, false, true))
	}
	var o order
	if err := yaml.Unmarshal(raw, &o); err != nil {
		return fmt.Errorf("chat: %s: %w", name, err)
	}
	for key, v := range map[string]any{"sources": f.Sources, "search": f.Search, "cache": f.Cache} {
		if v != nil {
			return fmt.Errorf("chat: %s: %s is not read any more: the sources are URLs in %s, %s_1, ... (a .env file can set them: docs/cache-sharing-design.md 7)", name, key, shared.SourceEnv, shared.SourceEnv)
		}
	}
	for key, v := range map[string]any{"npus": f.NPUs, "builds": f.Builds} {
		if v != nil {
			if builtin {
				return fmt.Errorf("chat: %s: %s is not read yet", name, key)
			}
			t.warn(name, "%s is not read by this version of bonsaiai yet (docs/model-table.md); skipped", key)
		}
	}
	for chip, c := range f.Chips {
		if !slices.Contains(Chips, chip) {
			return fmt.Errorf("chat: %s: chips %q is not one of %s", name, chip, strings.Join(Chips, ", "))
		}
		if t.chips == nil {
			t.chips = map[string]recipe.Chip{}
		}
		t.chips[chip] = c
	}
	if len(f.Policy) > 0 {
		if builtin {
			return fmt.Errorf("chat: %s: the built-in definitions have no policy", name)
		}
		rules, err := ParsePolicy(f.Policy, name)
		if err != nil {
			return err
		}
		t.policy = append(t.policy, rules...)
	}
	if f.Hub != nil && f.Hub.Push != "" {
		if !hubNamespace.MatchString(f.Hub.Push) {
			return fmt.Errorf("chat: %s: hub: push %q is not a namespace of Hugging Face (an account or an organization)", name, f.Hub.Push)
		}
		t.hubPush, t.hubFile = f.Hub.Push, name
	}
	t.files = append(t.files, name)
	for _, item := range o.Models {
		key := fmt.Sprint(item.Key)
		e := f.Models[key]
		if e == nil {
			continue
		}
		if err := t.addModel(name, key, e, builtin); err != nil {
			return err
		}
	}
	for _, item := range o.Categories {
		key := fmt.Sprint(item.Key)
		e := f.Categories[key]
		if e == nil {
			continue
		}
		if err := t.addCategory(name, key, e, builtin); err != nil {
			return err
		}
	}
	for from, to := range f.Aliases {
		t.aliases[from], t.aliasFile[from] = to, name
	}
	return nil
}

func (t *table) addModel(file, name string, e *modelEntry, builtin bool) error {
	if e.Like != "" {
		switch {
		case builtin:
			return fmt.Errorf("chat: %s: model %s: like is extends now", file, name)
		case e.Extends != "":
			return fmt.Errorf("chat: %s: model %s: both extends and like (like is extends' old name)", file, name)
		}
		t.warn(file, "model %s: like is extends now (write extends: %s)", name, e.Like)
		e.Extends, e.Like = e.Like, ""
	}
	old, ok := t.models[name]
	switch {
	case e.Remove:
		if !ok {
			t.warn(file, "remove: no model %s", name)
			return nil
		}
		delete(t.models, name)
		t.modelOrder = slices.DeleteFunc(t.modelOrder, func(n string) bool { return n == name })
		t.removed[name] = file
		return nil
	case !ok && e.From == nil && e.Extends == "":
		// an override of a model none defines: the built-in file may have dropped it
		if builtin {
			return fmt.Errorf("chat: %s: model %s has no from", file, name)
		}
		t.warn(file, "no model %s to override (it has no from or extends); skipped", name)
		return nil
	case !ok:
		t.models[name] = &modelEntry{}
		t.modelOrder = append(t.modelOrder, name)
		old = t.models[name]
	}
	merge(old, e)
	if e.Hub != nil {
		if old.hubFiles == nil {
			old.hubFiles = map[string]hubOrigin{}
		}
		for repo := range *e.Hub {
			o, ok := old.hubFiles[repo]
			if !ok {
				o.at = len(t.files) // the order is of the file that named the repository first
			}
			o.file = file
			old.hubFiles[repo] = o
		}
	}
	t.origin[name] = append(t.origin[name], file)
	return nil
}

// merge sets the fields of dst that src gives.
func merge(dst, src *modelEntry) {
	// memory and bytes: a table changes the vendors it names
	for _, f := range []struct{ d, s **PerVendor }{{&dst.Machine, &src.Machine}, {&dst.Memory, &src.Memory}, {&dst.Bytes, &src.Bytes}} {
		if *f.s != nil && *f.d != nil {
			m := (**f.d).Over(**f.s)
			defer func(d **PerVendor) { *d = &m }(f.d)
		}
	}
	if src.Device != nil && dst.Device != nil {
		m := maps.Clone(*dst.Device)
		maps.Copy(m, *src.Device)
		defer func() { dst.Device = &m }()
	}
	if src.Targets != nil && dst.Targets != nil {
		m := maps.Clone(*dst.Targets)
		maps.Copy(m, *src.Targets)
		defer func() { dst.Targets = &m }()
	}
	if src.Hub != nil && dst.Hub != nil {
		m := map[string]map[string]string{}
		for repo, pins := range *dst.Hub {
			m[repo] = maps.Clone(pins)
		}
		for repo, pins := range *src.Hub {
			if m[repo] == nil {
				m[repo] = map[string]string{}
			}
			maps.Copy(m[repo], pins)
		}
		defer func() { dst.Hub = &m }()
	}
	if src.Export != nil && dst.Export != nil {
		m := maps.Clone(*dst.Export)
		maps.Copy(m, *src.Export)
		defer func() { dst.Export = &m }()
	}
	if src.Exports != nil && dst.Exports != nil {
		m := map[string]map[string]string{}
		for target, pins := range *dst.Exports {
			m[target] = maps.Clone(pins)
		}
		for target, pins := range *src.Exports {
			if m[target] == nil {
				m[target] = map[string]string{}
			}
			maps.Copy(m[target], pins)
		}
		defer func() { dst.Exports = &m }()
	}
	if src.Files != nil && dst.Files != nil {
		m := maps.Clone(*dst.Files)
		maps.Copy(m, *src.Files)
		defer func() { dst.Files = &m }()
	}
	if src.Recipe != nil && dst.Recipe != nil {
		r := recipe.MergeModel(*dst.Recipe, *src.Recipe)
		defer func() { dst.Recipe = &r }()
	}
	if src.Variants != nil && dst.Variants != nil {
		m := maps.Clone(*dst.Variants)
		maps.Copy(m, *src.Variants)
		defer func() { dst.Variants = &m }()
	}
	if src.Chips != nil && dst.Chips != nil {
		m := maps.Clone(*dst.Chips)
		maps.Copy(m, *src.Chips)
		defer func() { dst.Chips = &m }()
	}
	if src.Agent != nil && dst.Agent != nil {
		a := *dst.Agent
		mergeFields(reflect.ValueOf(&a).Elem(), reflect.ValueOf(src.Agent).Elem())
		defer func() { dst.Agent = &a }()
	}
	mergeFields(reflect.ValueOf(dst).Elem(), reflect.ValueOf(src).Elem())
}

// mergeFields sets the fields of the struct d that s gives: pointers that are not nil, strings
// that are not empty, and those of the structs within (RunEntry).
func mergeFields(d, s reflect.Value) {
	for i := range s.NumField() {
		f := s.Field(i)
		switch f.Kind() {
		case reflect.Pointer:
			if !f.IsNil() {
				d.Field(i).Set(f)
			}
		case reflect.String:
			if f.String() != "" {
				d.Field(i).Set(f)
			}
		case reflect.Struct:
			mergeFields(d.Field(i), f)
		}
	}
}

func (t *table) addCategory(file, name string, e *categoryEntry, builtin bool) error {
	c, ok := t.cats[name]
	if e.Remove {
		if ok {
			delete(t.cats, name)
			t.catOrder = slices.DeleteFunc(t.catOrder, func(n string) bool { return n == name })
		}
		return nil
	}
	if !ok {
		c = &category{picks: map[pickKey]pick{}}
		t.cats[name] = c
		t.catOrder = append(t.catOrder, name)
	}
	if e.Aliases != nil {
		c.aliases = *e.Aliases
	}
	if e.About != nil {
		c.about = *e.About
	}
	for _, p := range e.Picks {
		switch {
		case p.Machine <= 0:
			return fmt.Errorf("chat: %s: category %s: a pick needs machine (GB of memory)", file, name)
		case p.Remove:
			// the column, every vendor's pick in it
			maps.DeleteFunc(c.picks, func(k pickKey, _ pick) bool { return k.machine == p.Machine })
		case p.Model == "":
			return fmt.Errorf("chat: %s: category %s: the pick of %d GB has no model", file, name, p.Machine)
		default:
			for _, v := range p.On {
				if !slices.Contains(catalog.Vendors, v) {
					return fmt.Errorf("chat: %s: category %s: the pick of %d GB is on %q, not an NPU's vendor (%s)", file, name, p.Machine, v, strings.Join(catalog.Vendors, ", "))
				}
			}
			on := slices.Sorted(slices.Values(p.On))
			key := pickKey{p.Machine, strings.Join(on, ",")}
			if len(on) == 0 {
				// a pick for every vendor replaces the column, the vendors' own picks in it too
				maps.DeleteFunc(c.picks, func(k pickKey, _ pick) bool { return k.machine == p.Machine })
			} else {
				// a vendor in two picks of a column: the later one's
				maps.DeleteFunc(c.picks, func(k pickKey, _ pick) bool {
					return k.machine == p.Machine && k.on != "" && slices.ContainsFunc(on, func(v string) bool { return slices.Contains(strings.Split(k.on, ","), v) })
				})
			}
			c.picks[key] = pick{model: p.Model, on: on, file: file, user: !builtin}
		}
	}
	return nil
}

// kinds are the kinds a model may have, with the commands that run them.
var kinds = map[Kind]string{
	KindChat:       "bonsaiai-chat (chat, agent, serve)",
	KindEmbed:      "bonsaiai-chat (search, serve)",
	KindTranscribe: "bonsaiai-audio transcribe",
	KindSpeech:     "bonsaiai-audio tts",
	KindDecision:   "bonsaiai-chat systemone",
	KindImage:      "bonsaiai-image generate",
	KindDepth:      "bonsaiai-image depth",
	KindFace:       "bonsaiai-image face-detect",
	KindPitch:      "bonsaiai-audio pitch",
	KindPose:       "bonsaiai-image pose",
	KindDetect:     "bonsaiai-image detect",
	KindOCR:        "bonsaiai-image ocr",
	KindLabel:      "bonsaiai-image label, embed",
	KindSegment:    "bonsaiai-image segment",
	KindNotes:      "bonsaiai-audio notes",
	KindMusic:      "bonsaiai-audio generate",
	KindSFX:        "bonsaiai-audio generate -m sfx",
}

// build makes the catalog, the categories and the aliases of what was merged.
func (t *table) build() ([]Model, []Category, map[string]string, error) {
	var errs []error
	var catalog []Model
	byName := map[string]bool{}
	var recipes *recipe.File
	var err error
	if t.noRecipes {
		// a run of pinned exports: the recipes are a build's (docs/design/self-contained-exports.md)
		recipes = &recipe.File{Version: 1, Models: map[string]recipe.Model{}}
	} else if recipes, err = t.recipes(); err != nil {
		return nil, nil, nil, err
	}
	t.recipeFile = recipes
	for _, name := range t.modelOrder {
		e, err := t.resolve(name, nil)
		if err != nil {
			errs = append(errs, err)
			continue
		}
		m, err := toModel(name, e)
		if err == nil {
			err = applyRecipe(recipes, &m, t.recipeOf(recipes, name))
		}
		if err != nil {
			errs = append(errs, fmt.Errorf("chat: %s: %w", strings.Join(t.origin[name], ", "), err))
			continue
		}
		m.Files = t.origin[name]
		catalog = append(catalog, m)
		byName[name] = true
	}
	var categories []Category
	for _, name := range t.catOrder {
		c := t.cats[name]
		cat := Category{Name: name, Aliases: c.aliases, About: c.about}
		for k, p := range c.picks {
			machine := k.machine
			if !byName[p.model] {
				if file, ok := t.removed[p.model]; ok {
					t.warn(file, "category %s: %s, the model of %d GB, is removed; the column is dropped", name, p.model, machine)
					continue
				}
				if p.user {
					t.warn(p.file, "category %s: no model %s for %d GB; skipped", name, p.model, machine)
					continue
				}
				errs = append(errs, fmt.Errorf("chat: %s: category %s: no model %s", p.file, name, p.model))
				continue
			}
			cat.Picks = append(cat.Picks, CategoryPick{Machine: machine, Model: p.model, On: p.on})
		}
		if len(cat.Picks) == 0 {
			continue
		}
		slices.SortFunc(cat.Picks, func(a, b CategoryPick) int {
			return cmp.Or(a.Machine-b.Machine, cmp.Compare(strings.Join(a.On, ","), strings.Join(b.On, ",")))
		})
		categories = append(categories, cat)
	}
	aliases := map[string]string{}
	for from, to := range t.aliases {
		file := t.aliasFile[from]
		switch {
		case from == to:
		case !byName[from] || !byName[to]:
			if file == Builtin && t.removed[from] == "" && t.removed[to] == "" {
				errs = append(errs, fmt.Errorf("chat: %s: alias %s: %s: no such model", file, from, to))
			} else {
				t.warn(file, "alias %s: %s: no such model; skipped", from, to)
			}
		default:
			aliases[from] = to
		}
	}
	return catalog, categories, aliases, errors.Join(errs...)
}

// resolve is a model's entry with the fields of the model it extends that it leaves (all but
// the tag, and the pins of its files and conversions). Its recipe is merged apart (recipes).
func (t *table) resolve(name string, seen []string) (*modelEntry, error) {
	e, ok := t.models[name]
	if !ok {
		return nil, fmt.Errorf("chat: %s: extends %s: no such model", strings.Join(t.origin[seen[len(seen)-1]], ", "), name)
	}
	if e.Extends == "" {
		return e, nil
	}
	if slices.Contains(seen, name) {
		return nil, fmt.Errorf("chat: models %s each extend the next", strings.Join(append(seen, name), ", "))
	}
	base, err := t.resolve(e.Extends, append(seen, name))
	if err != nil {
		return nil, err
	}
	out := *base
	out.Tag, out.Extends, out.Recipe = nil, "", e.Recipe
	if e.From != nil {
		out.SHA256 = nil // the files of another repository are not the base's
	}
	out.Hub, out.hubFiles = e.Hub, e.hubFiles // nor are its conversions
	out.Exports = e.Exports                   // nor the pins of the base's (their folders are the base's)
	out.Export = e.Export                     // nor the one of them it runs
	if out.Variants != nil {                  // nor the variants' (their own exports)
		vs := map[int]*variantEntry{}
		for gb, v := range *out.Variants {
			if v != nil && v.Export != nil {
				c := *v
				c.Export = nil
				v = &c
			}
			vs[gb] = v
		}
		out.Variants = &vs
	}
	merge(&out, &modelEntry{Family: e.Family, Tag: e.Tag, Kind: e.Kind, From: e.From, Arch: e.Arch, Machine: e.Machine,
		Memory: e.Memory, Bytes: e.Bytes, Features: e.Features, NoThink: e.NoThink, Sampling: e.Sampling, Agent: e.Agent, About: e.About, SHA256: e.SHA256, Device: e.Device, ExpertsCore: e.ExpertsCore, ExpertsPrefetch: e.ExpertsPrefetch, ExpertsSwap: e.ExpertsSwap, File: e.File, Files: e.Files, With: e.With,
		License: e.License, Content: e.Content, RunEntry: e.RunEntry, Variants: e.Variants, Chips: e.Chips, NotOn: e.NotOn,
		Settings: e.Settings, Programs: e.Programs})
	return &out, nil
}

// toModel is the catalog's entry of a merged model.
func toModel(name string, e *modelEntry) (Model, error) {
	m := Model{Name: name}
	get := func(p *string) string {
		if p == nil {
			return ""
		}
		return *p
	}
	m.Family, m.Tag, m.About, m.Arch, m.File = get(e.Family), get(e.Tag), get(e.About), get(e.Arch), get(e.File)
	if e.ExpertsCore != nil {
		m.ExpertsCore = *e.ExpertsCore
	}
	if e.ExpertsPrefetch != nil {
		m.ExpertsPrefetch = *e.ExpertsPrefetch
	}
	if e.ExpertsSwap != nil {
		m.ExpertsSwap = *e.ExpertsSwap
	}
	if e.ExpertsPlans != nil {
		m.ExpertsPlans = maps.Clone(*e.ExpertsPlans)
	}
	if e.Files != nil {
		m.RepoFiles = maps.Clone(*e.Files)
	}
	if e.License != nil {
		m.License = *e.License
		if m.License.ID == "" || m.License.Accept && m.License.URL == "" {
			return m, fmt.Errorf("model %s: a license needs its id (and a url to accept it)", name)
		}
		if m.License.Class != "" && !slices.Contains(LicenseClasses, m.License.Class) {
			return m, fmt.Errorf("model %s: license class %q is not one of %s", name, m.License.Class, strings.Join(LicenseClasses, ", "))
		}
	}
	if e.Content != nil {
		for _, c := range *e.Content {
			if !slices.Contains(Contents, c) {
				return m, fmt.Errorf("model %s: content %q is not one of %s", name, c, strings.Join(Contents, ", "))
			}
		}
		m.Content = slices.Clone(*e.Content)
	}
	m.Kind = Kind(get(e.Kind))
	if _, ok := kinds[m.Kind]; !ok {
		var ks []string
		for k := range kinds {
			ks = append(ks, string(k))
		}
		slices.Sort(ks)
		return m, fmt.Errorf("model %s: kind %q is not one of %s", name, m.Kind, strings.Join(ks, ", "))
	}
	src := get(e.From)
	repo, ok := strings.CutPrefix(src, "hf:")
	if !ok {
		return m, fmt.Errorf("model %s: from %q is not hf:OWNER/NAME (a model of your own: put it in a source as original/OWNER/NAME with its bonsaiai-lock.json)", name, src)
	}
	repo, m.Revision, _ = strings.Cut(repo, "@")
	if strings.Count(repo, "/") != 1 || !safeName(repo) || strings.HasSuffix(repo, "/") {
		return m, fmt.Errorf("model %s: from %q is not hf:OWNER/NAME", name, src)
	}
	m.Repo = repo
	if e.Targets != nil {
		m.Targets = map[string]int{}
		for t, v := range *e.Targets {
			if v == nil || v.Version < 1 {
				return m, fmt.Errorf("model %s: targets: %s needs a version of 1 or more", name, t)
			}
			m.Targets[t] = v.Version
		}
	}
	if e.Develop != nil {
		m.Develop = *e.Develop
	}
	if e.Exports != nil {
		var err error
		if m.Pins, m.Slots, err = toPins(*e.Exports); err != nil {
			return m, fmt.Errorf("model %s: exports: %w", name, err)
		}
	}
	if e.Export != nil {
		var err error
		if m.RunExports, err = toRunExports(m.Pins, *e.Export); err != nil {
			return m, fmt.Errorf("model %s: export: %w", name, err)
		}
	}
	if e.Hub != nil {
		var err error
		if m.Hub, err = toHub(*e.Hub, e.hubFiles); err != nil {
			return m, fmt.Errorf("model %s: hub: %w", name, err)
		}
	}
	if e.SHA256 != nil {
		for f, d := range *e.SHA256 {
			if len(d) != 64 || strings.Trim(strings.ToLower(d), "0123456789abcdef") != "" {
				return m, fmt.Errorf("model %s: sha256 of %s is not 64 hex digits", name, f)
			}
		}
		m.SHA256 = *e.SHA256
	}
	if e.Machine != nil {
		for v, gb := range *e.Machine {
			if gb <= 0 || gb != float64(int(gb)) {
				return m, fmt.Errorf("model %s: machine %v of %q is not a whole number of GB", name, gb, v)
			}
		}
		m.Machine = int(e.Machine.For(""))
		if len(*e.Machine) > 1 || (*e.Machine)[""] == 0 {
			m.MachineBy = maps.Clone(*e.Machine)
		}
	}
	if e.Memory != nil {
		m.MemoryBy, m.Memory = maps.Clone(*e.Memory), e.Memory.For("")
	}
	if e.Bytes != nil {
		m.BytesBy, m.Bytes = maps.Clone(*e.Bytes), e.Bytes.For("")
	}
	if e.NoThink != nil {
		m.NoThink = *e.NoThink
	}
	m.Sampling = e.Sampling
	m.Agent = e.Agent
	if e.Features != nil {
		for _, f := range *e.Features {
			if !slices.ContainsFunc(Features, func(k struct{ Name, About string }) bool { return k.Name == f }) {
				return m, fmt.Errorf("model %s: feature %q is not one of the features bonsaiai-chat models explains", name, f)
			}
		}
		m.Features = slices.Clone(*e.Features)
	}
	if e.Device != nil {
		for v, d := range *e.Device {
			if !slices.Contains(Vendors, v) || !slices.Contains(Devices, d) {
				return m, fmt.Errorf("model %s: device %s: %s: the vendors are %s, the devices %s", name, v, d,
					strings.Join(Vendors, ", "), strings.Join(Devices, ", "))
			}
		}
		m.Device = maps.Clone(*e.Device)
	}
	if e.With != nil {
		m.With = map[string]string{}
		for role, src := range *e.With {
			repo, ok := strings.CutPrefix(src, "hf:")
			r, _, _ := strings.Cut(repo, "@")
			if !ok || role == "" || !safeName(role) || strings.Contains(role, "/") || strings.Count(r, "/") != 1 || !safeName(r) || strings.HasSuffix(r, "/") {
				return m, fmt.Errorf("model %s: with %s: %q is not hf:OWNER/NAME", name, role, src)
			}
			m.With[role] = repo
		}
	}
	if m.Tag != "" && m.Family == "" {
		return m, fmt.Errorf("model %s: a tag needs a family", name)
	}
	if e.NotOn != nil {
		for _, c := range *e.NotOn {
			if !slices.Contains(Chips, c) {
				return m, fmt.Errorf("model %s: not_on %q is not one of %s", name, c, strings.Join(Chips, ", "))
			}
		}
		m.NotOn = slices.Clone(*e.NotOn)
	}
	if e.NPU != nil {
		m.NPU = map[string]NPUSpec{}
		for vendor, ne := range *e.NPU {
			if !slices.Contains(NPUVendors, vendor) {
				return m, fmt.Errorf("model %s: npu %q is not one of %s", name, vendor, strings.Join(NPUVendors, ", "))
			}
			if ne == nil {
				return m, fmt.Errorf("model %s: npu %s has no sizes", name, vendor)
			}
			if ne.Formats != nil {
				return m, fmt.Errorf("model %s: npu %s formats is no more: the weights' formats are the recipe's (recipe: {apple: {convert: {text_format: ..., dit_format: ...}}}), or the settings' text-format and dit-format", name, vendor)
			}
			spec := NPUSpec{ByGen: map[string]map[string][2]int{}}
			parse := func(where string, sizes map[string]string) (map[string][2]int, error) {
				out := map[string][2]int{}
				for aspect, wh := range sizes {
					if !imgaspect.ValidName(aspect) {
						return nil, fmt.Errorf("model %s: npu %s %s: %q is not an aspect ratio's name (W:H, 1:2, 21:9; a letter after for another size of it, 1:1s)", name, vendor, where, aspect)
					}
					var w, h int
					if _, err := fmt.Sscanf(wh, "%dx%d", &w, &h); err != nil || w <= 0 || h <= 0 || fmt.Sprintf("%dx%d", w, h) != wh {
						return nil, fmt.Errorf("model %s: npu %s %s %s: %q is not WIDTHxHEIGHT", name, vendor, where, aspect, wh)
					}
					out[aspect] = [2]int{w, h}
				}
				return out, nil
			}
			var err error
			if spec.Sizes, err = parse("sizes", ne.Sizes); err != nil {
				return m, err
			}
			for gen, sizes := range ne.Generations {
				if vendor == "apple" && !slices.Contains(Chips, gen) {
					return m, fmt.Errorf("model %s: npu apple generations %q is not one of %s", name, gen, strings.Join(Chips, ", "))
				}
				if spec.ByGen[gen], err = parse("generations "+gen, sizes); err != nil {
					return m, err
				}
			}
			for a, refs := range ne.Edits {
				if _, ok := spec.Sizes[a]; !ok {
					return m, fmt.Errorf("model %s: npu %s edits %q is not one of its sizes", name, vendor, a)
				}
				if len(refs) == 0 {
					return m, fmt.Errorf("model %s: npu %s edits %s lists no references", name, vendor, a)
				}
			}
			spec.Edits = ne.Edits
			for gen, edits := range ne.GenerationEdits {
				if vendor == "apple" && !slices.Contains(Chips, gen) {
					return m, fmt.Errorf("model %s: npu apple generation_edits %q is not one of %s", name, gen, strings.Join(Chips, ", "))
				}
				for a, refs := range edits {
					if _, ok := spec.Edits[a]; !ok {
						return m, fmt.Errorf("model %s: npu %s generation_edits %s %q is not one of its edits", name, vendor, gen, a)
					}
					if len(refs) == 0 {
						return m, fmt.Errorf("model %s: npu %s generation_edits %s %s lists no references", name, vendor, gen, a)
					}
				}
			}
			spec.EditsByGen = ne.GenerationEdits
			m.NPU[vendor] = spec
		}
	}
	if e.Settings != nil {
		m.Settings = catalog.SettingsFor(*e.Settings, catalog.HereVendor)
	}
	if e.Programs != nil {
		m.Programs = map[string][]string{}
		for k, ps := range *e.Programs {
			if k == "" || len(ps) == 0 {
				return m, fmt.Errorf("model %s: programs %q names no files", name, k)
			}
			for _, p := range ps {
				if !filepath.IsAbs(p) {
					return m, fmt.Errorf("model %s: programs %s: %q is not an absolute path", name, k, p)
				}
			}
			m.Programs[k] = slices.Clone(ps)
		}
	}
	run, err := toRun(e.RunEntry)
	if err != nil {
		return m, fmt.Errorf("model %s: %w", name, err)
	}
	if !run.Zero() && m.Kind != KindChat {
		return m, fmt.Errorf("model %s: prefill, format, context, paged, tier and codes are for chat models (bonsaiai-chat)", name)
	}
	m.Run = run
	if e.Variants != nil {
		if m.Variants, err = toVariants(m, *e.Variants); err != nil {
			return m, fmt.Errorf("model %s: %w", name, err)
		}
	}
	if e.Chips != nil {
		if m.Chips, err = toChips(m, *e.Chips); err != nil {
			return m, fmt.Errorf("model %s: %w", name, err)
		}
	}
	return m, nil
}
