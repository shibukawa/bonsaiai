// Package airole is what the ai package and its packages of models (ai/speech, ai/text,
// ai/vision) agree on: how a kind of model is made ready and loaded. It is internal so that the
// packages of models are bonsaiai's own; an app gets its uses from them.
package airole

import (
	"context"
	"fmt"
	"io"
	"slices"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/airpc"
	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/catalog"
	"github.com/shibukawa/bonsaiai/internal/npuspec"
)

// Role is a kind of use: what its models are, how one is made ready and how it is loaded.
type Role struct {
	// Name is the role's name (transcribe, translate, speak, depth, faces).
	Name string
	// Kinds are the kinds of the definitions' models that fill the role; Feature, when not "",
	// is a feature the model must have besides (translation).
	Kinds   []catalog.Kind
	Feature string
	// Prepare makes the model ready as the command of its kind does on its first run: it takes
	// what is missing from the shared layers or downloads it, and converts the programs unless
	// a layer has them. It returns the files Load reads.
	Prepare func(PrepareEnv) (Files, error)
	// FetchInputs, when not nil, downloads what Prepare's conversion reads (the checkpoint),
	// converting nothing. ai.Plan.Run calls it when its download of a model ahead (Prepare in a
	// ctx of store.WithFetchOnly) found the conversion in no source (a *NotFetchedError) on a
	// machine that converts (store.InputsAhead): the checkpoint then comes while another model
	// compiles, not at this one's build (DA3-BASE's 500 MB waited through FLUX.2 klein's compile,
	// 2026-11-30). A role sets it beside Prepare, outside the packages that convert: those are
	// hashed for the exports' versions (internal/recipe CodeHash), and fetching changes no export.
	FetchInputs func(PrepareEnv) error
	// Parts, when not nil, says what Prepare and the first load will download and compile, before
	// they start: each part (a program of the export, the checkpoint's files), its bytes, whether
	// it is here and whether the first load compiles it. It reads (a source's entry.json, the
	// sizes of a repository's files) and fetches nothing. ai.Plan shows them (models list) and
	// Run draws a row for each (2026-12-01). A role sets it beside Prepare, outside the packages
	// that convert, as FetchInputs.
	Parts func(PrepareEnv) ([]Part, error)
	// Load loads the model from the files alone: no network, no conversion.
	Load func(ctx context.Context, f Files, env LoadEnv) (io.Closer, error)
	// Revision counts the changes to what Prepare makes that call for preparing again: a store
	// prepared by an earlier revision counts as not prepared.
	Revision int
	// NamedExports says that Prepare takes the setting export (ai.ExportSetting): the name of an
	// export the definitions pin for the model beside its own (DA3-SMALL's multi-view
	// da3-small-mv3.amd-npu2), taken from the sources as the model's own is. "models prepare"
	// then takes that name (ai.ModelsApp), and a command runs it by it.
	NamedExports bool
	// Usable, when not nil, says whether what Prepare made still runs here (nil when it does):
	// a store whose files depend on what this machine had when it was prepared (ONNX Runtime's
	// library for a model it put on the CPU) counts as not prepared when that is gone, so that
	// Prepare decides again instead of the load failing.
	Usable func(Files) error
	// Remote is the role's model of an app whose models run in bonsaiaid (BONSAIAI_DAEMON): a value
	// of the type Load returns whose methods call h's, the model Load loaded in bonsaiaid's engine
	// (airpc.Call1(x.remote, ctx, "Estimate", img)). nil for a role that does not run through
	// bonsaiaid yet: an app of it runs with BONSAIAI_DAEMON=off.
	Remote func(h *airpc.Handle) io.Closer
	// LoadSettings are the names of LoadEnv.Settings that Load reads (ai.LoadSettings): Open
	// refuses another (CheckSettings), so that a name this version does not know (a newer
	// client's, through an older bonsaiaid) is not dropped without a word, and bonsaiaid tells its
	// clients the names of its roles (daemon.Hello.Roles).
	LoadSettings []string
}

// CheckSettings is nil when the role knows every name of set (LoadSettings).
func (r *Role) CheckSettings(set map[string]string) error {
	var unknown []string
	for k := range set {
		if !slices.Contains(r.LoadSettings, k) {
			unknown = append(unknown, k)
		}
	}
	if len(unknown) == 0 {
		return nil
	}
	slices.Sort(unknown)
	known := strings.Join(r.LoadSettings, ", ")
	if known == "" {
		known = "none"
	}
	return fmt.Errorf("ai: the role %s takes no setting %s (it takes %s)", r.Name, strings.Join(unknown, ", "), known)
}

// Accepts is nil when the role runs model m.
func (r *Role) Accepts(m catalog.Model) error {
	if !slices.Contains(r.Kinds, m.Kind) {
		return fmt.Errorf("ai: %s is a %s model, which the role %s does not run", m.Name, m.Kind, r.Name)
	}
	if r.Feature != "" && !slices.Contains(m.Features, r.Feature) {
		return fmt.Errorf("ai: %s has no %s, which the role %s needs", m.Name, r.Feature, r.Name)
	}
	return nil
}

// prefetchKey marks a context of WithPrefetch.
type prefetchKey struct{}

// WithPrefetch is ctx for a Prepare that ai.Plan.Run calls ahead, to download a model while it
// compiles the one before (it converts nothing: the store's FetchOnly is set too). A role whose
// Prepare does more than fetch and convert through the store (the tests' fakes) returns at once.
func WithPrefetch(ctx context.Context) context.Context {
	return context.WithValue(ctx, prefetchKey{}, true)
}

// Prefetch reports whether ctx is WithPrefetch's.
func Prefetch(ctx context.Context) bool {
	v, _ := ctx.Value(prefetchKey{}).(bool)
	return v
}

// Part is a part of what a model's preparing makes ready: a program (compiled at the first
// load) and the files it is downloaded in, or files it is converted from (a checkpoint's).
type Part struct {
	// Name names it as the bars of its download and its load do (dit_single_0.aimodel,
	// transformer/diffusion_pytorch_model.safetensors); Of is what it is of (an export's name,
	// a repository), shown before it.
	Name, Of string
	// Bytes is its size, 0 when not known; Here says it is on this machine (nothing downloaded).
	Bytes int64
	Here  bool
	// Functions is how many functions the program has (its sizes), each compiled at its first
	// load; 0 or 1 for one. FunctionNames are their names (s1024x1024, s1024x1024_refh1), as the
	// Neural Engine's compiler names its procedures: how far a compile is (ai's compiler's log).
	Functions     int
	FunctionNames []string
	// Compile: the first load compiles it for the NPU. Built: it is converted here (no source has
	// the export), not downloaded. Input: a file it is converted from (a checkpoint's), not run.
	Compile, Built, Input bool
	// Compiled: a program to compile that is compiled on this machine already (the NPU's
	// compiler's cache holds it), its load a matter of seconds. Prebuilt: one not compiled that
	// a prebuilt program for this chip makes (its compile finished on the device, a few times
	// faster). A partly prepared model counted all its programs as to compile: 19 of 40 compiled
	// showed hours left (2026-12-01).
	Compiled, Prebuilt bool
}

// Download is the bytes of p to download: none when it is here or built here.
func (p Part) Download() int64 {
	if p.Here || p.Built {
		return 0
	}
	return p.Bytes
}

// PrepareEnv is what a role's Prepare is given.
type PrepareEnv struct {
	Ctx   context.Context
	Model catalog.Model
	// Base is the model of the definitions Model was made from by the app (ai.Definition's Extends):
	// what it shares where its settings do not change it (the export of AMD's NPU, found by the
	// model's name). It is Model itself for a model of the definitions.
	Base catalog.Model
	// Dir is the model's directory of programs (chat.ModelDir).
	Dir string
	// NPU is what the programs are converted for.
	NPU NPU
	Log io.Writer
}

// LoadEnv is what a role's Load is given.
type LoadEnv struct {
	// Model is the model's name in the definitions, and Def its definition (its Device, Settings
	// and Programs among the rest).
	Model string
	Def   catalog.Model
	NPU   NPU
	// AllowOffNPU loads a model part of whose programs the NPU's compiler placed off it (on the
	// GPU or the CPU), which a role that checks the placement refuses otherwise.
	AllowOffNPU bool
	// Cache is the compile cache.
	Cache string
	Log   io.Writer
	// Settings are how the app runs the role's models beyond their definition, settings that
	// change nothing of what is prepared (ai.LoadSettings); nil for none.
	Settings map[string]string
}

// Files are what a role's Prepare made and its Load reads: paths by name (files, or the
// directories of programs and exports) and settings that are not paths.
type Files struct {
	Paths  map[string][]string `json:"paths,omitempty"`
	Values map[string]string   `json:"values,omitempty"`
}

// Set names paths; no paths, or only empty ones, name nothing.
func (f *Files) Set(name string, paths ...string) {
	paths = slices.DeleteFunc(slices.Clone(paths), func(p string) bool { return p == "" })
	if len(paths) == 0 {
		return
	}
	if f.Paths == nil {
		f.Paths = map[string][]string{}
	}
	f.Paths[name] = paths
}

// SetValue names a setting; an empty one names nothing.
func (f *Files) SetValue(name, value string) {
	if value == "" {
		return
	}
	if f.Values == nil {
		f.Values = map[string]string{}
	}
	f.Values[name] = value
}

// Path is the first path of name, "" for none.
func (f Files) Path(name string) string {
	if p := f.Paths[name]; len(p) > 0 {
		return p[0]
	}
	return ""
}

// NPU is this machine's NPU as the models are prepared for it and run on it.
type NPU struct {
	// Vendor is amd, apple, intel or qualcomm (npuspec's vendors); "" without an NPU.
	Vendor string
	// Target names what the programs are for, as the shared layers name it: coreai, intel or
	// amd-xdna2 (cache.AMDTarget); "" when no NPU runs here (the programs are converted, not
	// loaded).
	Target string
	// Device is the device backend to open (llm.FindDevice, "" for the NPU found).
	Device string
	// Format is the program format the converted models are made in (llm.Options.Backend); ""
	// on AMD's NPU, which runs exports of IRON.
	Format string
}

// CPU reports whether model m runs on the CPU on this NPU's machine (its definition's device).
func (n NPU) CPU(m catalog.Model) bool { return m.DeviceFor(n.Vendor) == "cpu" }

// AMD reports whether the NPU is AMD's, which runs IRON's exports instead of converted programs.
func (n NPU) AMD() bool { return n.Target == cache.AMDTarget }

// Here is this machine's NPU, picked as bonsaiai-chat, bonsaiai-audio and bonsaiai-image pick it
// (BONSAIAI_BACKEND, else the NPU found): the engine's (internal/chat sets it), which a client of
// bonsaiaid does not have; NPU{} (no NPU) without it.
var Here = func(ctx context.Context) NPU { return NPU{} }

// registered are the roles of the packages of models, in the order they were registered.
var registered []*Role

// Register adds r to the roles For finds: each package of models registers its roles, so that a
// tool (bonsaiai-dev models package) makes a model ready as the app would, by its kind alone.
func Register(r *Role) { registered = append(registered, r) }

// Capabilities are the registered roles' LoadSettings, by role: what bonsaiaid's engine takes
// (daemon.Hello.Roles).
func Capabilities() map[string][]string {
	out := map[string][]string{}
	for _, r := range registered {
		out[r.Name] = slices.Sorted(slices.Values(r.LoadSettings))
	}
	return out
}

// Lookup is the role registered as name (Role.Name), nil when none is: how bonsaiaid's engine finds
// the roles of an app's uses (internal/aihost), whose packages it imports.
func Lookup(name string) *Role {
	for _, r := range registered {
		if r.Name == name {
			return r
		}
	}
	return nil
}

// All are the roles registered, in the order they were registered: the roles a name is looked
// up for when no model of the definitions is named so (ai.ModelsApp: lfm3:8g).
func All() []*Role { return slices.Clone(registered) }

// Every are the roles registered that run m (Accepts), in the order they were registered: what
// a model is prepared for when it is named alone (ai.ModelsApp, bonsaiai models prepare).
func Every(m catalog.Model) []*Role {
	var out []*Role
	for _, r := range registered {
		if r.Accepts(m) == nil {
			out = append(out, r)
		}
	}
	return out
}

// Around, when set, is how every role's Prepare is run (Role.Make): what takes a model whole from
// the sources in place of preparing it, and packs what a prepare made (internal/chat qnnfiles.go:
// the packages compiled for Qualcomm's Hexagon NPU). It calls r.Prepare itself.
var Around func(r *Role, e PrepareEnv) (Files, error)

// Make is the role's Prepare as a plan and bonsaiai-dev models package run it: through Around.
func (r *Role) Make(e PrepareEnv) (Files, error) {
	if Around != nil {
		return Around(r, e)
	}
	return r.Prepare(e)
}

// For is the first role registered that runs m; nil when none does (or its package is not
// imported).
func For(m catalog.Model) *Role {
	for _, r := range registered {
		if r.Accepts(m) == nil {
			return r
		}
	}
	return nil
}

// ForTarget is the NPU of a target as the shared layers name it (amd-xdna2, coreai), to prepare
// a model for it on any machine: the programs are converted and put in the layers, not loaded,
// so no device of the target needs to be here. The target of an architecture (qnn-v81: the chat
// models' packages compiled for an HTP, internal/chat qnnprebuilt.go) is its NPU's (qnn).
func ForTarget(target string) (NPU, error) {
	if t, ok := npuspec.TargetOf(target); ok {
		return NPU{Vendor: t.Vendor, Target: t.Name, Device: t.Device, Format: t.Format}, nil
	}
	return NPU{}, fmt.Errorf("ai: no target %q to prepare models for (%s, %s, %s, %s-ARCH)", target, cache.AMDTarget, cache.CoreAITarget, cache.CoreMLTarget, cache.QNNTarget)
}
