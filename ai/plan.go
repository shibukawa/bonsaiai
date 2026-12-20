package ai

import (
	"bytes"
	"cmp"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/shibukawa/bonsaiai/internal/aieng"
	"github.com/shibukawa/bonsaiai/internal/airole"
	"github.com/shibukawa/bonsaiai/internal/catalog"
	"github.com/shibukawa/bonsaiai/internal/console"
	"github.com/shibukawa/bonsaiai/internal/daemon"
	shared "github.com/shibukawa/bonsaiai/internal/store"
)

// Plan is what making an app's models ready takes. Making it downloads nothing.
type Plan struct {
	Items []Item
	// NoCompile leaves out loading each model once at the end of its preparation. The first
	// load compiles the programs for the NPU, which takes from seconds to minutes (100 s for
	// Gemma 4 on the Neural Engine) and belongs to the machine: Run does it so that the app's
	// first use does not wait for it. Without it Run only downloads and converts, which needs
	// no NPU (a build machine, or an NPU another program is using).
	NoCompile bool
	// AcceptLicenses accepts the licenses that ask for it (Licenses' Accept) as Run comes to
	// their models, for an app that has shown them and has the user's agreement. Without it Run
	// fails with a *LicenseError at a model whose license is not accepted yet.
	AcceptLicenses bool
	// Quiet shows nothing: without it Run shows what it does on Log as bonsaiai's commands do. On
	// a terminal that is a line for each stage of each model with a spinner and its time,
	// redrawn until it is done; the downloads' and programs' own bars over it while they go;
	// what they log in gray; and the time of it all at the end. Elsewhere it is a line as each
	// begins and ends, and the logs. Either way fn is told it all (the logs' lines in
	// Progress.Message), for an app that shows it its own way.
	Quiet bool
	// Brief shows the stages alone, not the models' logs.
	Brief bool
	// AllowOffNPU compiles models part of whose programs the NPU's compiler places off the NPU
	// (ai.AllowOffNPU).
	AllowOffNPU bool
	// Log is where Run shows it (standard error when nil).
	Log io.Writer
	// Local makes the uses ready from what this machine has alone: no source is reached, nothing
	// is downloaded or converted, and what is missing is the error. A command does so for a
	// model its flags made of files that are here, on a machine that is no builder: nothing
	// else prepares such a model there ("models prepare" takes the definitions' names).
	Local bool

	store   Store
	npu     airole.NPU
	machine int
	turns   [][]string // App.InTurns
	// remote is the app of a plan bonsaiaid made (and runs), client its client, licenses what it
	// said of the models' licenses
	remote   *App
	client   *daemon.Client
	licenses []License
	// logTo is where a Quiet Run writes the models' logs (RunTo: bonsaiaid's, to its client)
	logTo io.Writer
	// builder is whether the process that prepares converts what the sources lack
	// (store.Builder: bonsaiaid's sources for a plan it made)
	builder bool
}

// Builder reports whether the machine that prepares the plan (bonsaiaid, or this process) is a
// builder: a source is written back to, so what the sources lack is converted and put there.
// Elsewhere a model is taken from the sources alone, and a command does not prepare one at its
// run ("models prepare" does).
func (p *Plan) Builder() bool { return p.builder }

// Item is a use of a plan.
type Item struct {
	// Use is the name the model is picked by and Role the role it fills.
	Use  string `json:"use"`
	Role string `json:"role"`
	// Model is the model's name in the definitions and Repo where it is downloaded from:
	// OWNER/NAME of Hugging Face.
	Model string `json:"model"`
	Repo  string `json:"repo"`
	About string `json:"about,omitempty"`
	// Why says how the model was picked: by the app for the machine's memory (Use.At, Use.As),
	// by a use or a family of the definitions (for 16 GB machines).
	Why string `json:"why,omitempty"`
	// Ready is true when the store has the model's files and programs: it loads without the
	// network. Bundle is the directory of Store.Prepared they are in, "" for this machine's
	// cache.
	Ready  bool   `json:"ready"`
	Bundle string `json:"bundle,omitempty"`
	// Compiled is true when the model has been loaded once on this machine's NPU, so that its
	// programs are compiled for it.
	Compiled bool `json:"compiled"`
	// Download is about how many bytes preparing it downloads: the model's size in the
	// definitions, 0 when its checkpoint is here (or it is Ready). It is the most: a shared
	// layer (Store.Models) may hold what was converted, and then the checkpoint is not
	// downloaded. On AMD's NPU it is the size of the model's export, which is taken from the
	// sources whether or not the checkpoint is here (and made here, of the checkpoint, only
	// when no source has it).
	Download int64 `json:"download_bytes"`
	// Disk is about how many bytes the model keeps on the disk to run (its conversion unpacked
	// and its tables), from the definitions' bytes (0: not known).
	Disk int64 `json:"disk_bytes"`
	// MemoryGB is what the model takes running, from the definitions (0: not known).
	MemoryGB float64 `json:"memory_gb"`
	// Parts are what preparing it downloads and compiles, part by part, as its role tells them
	// before it starts (the programs of its export, the checkpoint's files); nil when the role
	// does not tell. Download is then the bytes of those not here.
	Parts []Part `json:"parts,omitempty"`

	model   catalog.Model
	req     requirement
	exports []string // the Core AI exports its store's record names (prepared before)
}

// Part is a part of what preparing a use downloads and compiles: a program of its export,
// compiled at its first load, or a file of the checkpoint it is converted from.
type Part struct {
	// Name names it as the lines of its download and its load do; Of is what it is of (an
	// export, a repository).
	Name string `json:"name"`
	Of   string `json:"of,omitempty"`
	// Bytes is its size (0: not known); Here: on this machine already.
	Bytes int64 `json:"bytes"`
	Here  bool  `json:"here,omitempty"`
	// Functions is how many functions the program has (its sizes), each compiled at its first
	// load; 0 or 1 for one.
	Functions int `json:"functions,omitempty"`
	// FunctionNames are their names, as the Neural Engine's compiler's log names them (compileLog).
	FunctionNames []string `json:"function_names,omitempty"`
	// Compile: the first load compiles it for the NPU. Built: converted here (no source has the
	// export), not downloaded. Input: a file it is converted from, not run.
	Compile bool `json:"compile,omitempty"`
	Built   bool `json:"built,omitempty"`
	Input   bool `json:"input,omitempty"`
	// Compiled: a program compiled on this machine already (the NPU's compiler's cache holds it),
	// counted as done. Prebuilt: one that a prebuilt program for this chip makes, faster than a
	// compile (airole.Part).
	Compiled bool `json:"compiled,omitempty"`
	Prebuilt bool `json:"prebuilt,omitempty"`
}

// Download is the bytes of the part to download: none when it is here or built here.
func (p Part) Download() int64 {
	if p.Here || p.Built {
		return 0
	}
	return p.Bytes
}

// License is what a model's terms ask an app to show or agree to (models.yaml's license).
type License struct {
	Model string `json:"model"`
	Repo  string `json:"repo"`
	// ID names the license (apache-2.0, gemma); Class is what it allows of commercial use
	// (open, conditional, non-commercial); Terms says it in one line.
	ID    string `json:"id"`
	Class string `json:"class"`
	Terms string `json:"terms,omitempty"`
	// URL is where its text is: the license's, else the model's page.
	URL string `json:"url"`
	// Accept is true when the license asks to be agreed to before the model is downloaded;
	// Accepted when it has been (on this machine, or by BONSAIAI_ACCEPT_LICENSE).
	Accept   bool `json:"accept"`
	Accepted bool `json:"accepted"`
}

// LicenseError is Run's error at a model whose license asks to be accepted and is not.
type LicenseError struct{ License License }

func (e *LicenseError) Error() string {
	l := e.License
	terms := ""
	if l.Terms != "" {
		terms = ": " + l.Terms
	}
	return fmt.Sprintf("ai: %s is under the %s license (%s)%s, which asks to be accepted before the model is downloaded (Plan.AcceptLicenses, or %s=%s)",
		l.Model, l.ID, l.URL, terms, catalog.LicenseEnv, l.ID)
}

// resolve finds the model a requirement means for a machine of memory GB (0: this one, with the
// memory chosen for each model, bonsaiai memory), as bonsaiai's commands find it: by the name of the
// requirement's tier for that memory (Use.At), picked as a machine of its own memory would when
// it has one (Use.As).
func resolve(r requirement, memory int) (m catalog.Model, why string, err error) {
	name, tier := r.pick(cmp.Or(memory, aieng.Must().MachineMemory()))
	var log strings.Builder
	m, ok, err := aieng.Must().LookupOn(name, cmp.Or(r.as, memory), &log)
	if err != nil {
		return m, "", fmt.Errorf("ai: %w", err)
	}
	if !ok {
		return m, "", fmt.Errorf("ai: no model, family or use %q in the definitions (bonsaiai-chat models shows them)", name)
	}
	if err := r.role.Accepts(m); err != nil {
		return m, "", err
	}
	var whys []string
	if tier > 0 {
		whys = append(whys, fmt.Sprintf("%s on machines of %d GB and up, by the app", name, tier))
	}
	if r.as > 0 {
		whys = append(whys, fmt.Sprintf("picked as on a machine of %d GB, by the app", r.as))
	}
	if l := strings.TrimSpace(log.String()); l != "" {
		whys = append(whys, l)
	}
	return m, strings.Join(whys, "; "), nil
}

// Plan resolves the app's uses for the machine (or Memory) and finds what the store lacks. It
// sets the process's layers and reads the definitions as the app's Store says (modelstore.Open).
func (a *App) Plan(ctx context.Context) (*Plan, error) { return a.planFrom(ctx, false) }

// PlanHere is Plan from what this machine has alone: the parts of the uses that are not ready
// are looked for here and no source is asked for them (their Download is the definitions'
// size then). A command plans so before it runs its models: what is ready runs with no source
// reached, and on a machine that is no builder what is not ready is an error, or is made of
// what is here (Plan.Local), not a download. Plan asks the sources, for what a download takes.
func (a *App) PlanHere(ctx context.Context) (*Plan, error) { return a.planFrom(ctx, true) }

func (a *App) planFrom(ctx context.Context, here bool) (*Plan, error) {
	c, err := a.through(ctx)
	if err != nil {
		return nil, err
	}
	if c != nil {
		return a.planRemote(ctx, c, here)
	}
	return a.plan(ctx, a.requirements(), here)
}

func (a *App) plan(ctx context.Context, reqs []requirement, here bool) (*Plan, error) {
	openMu.Lock()
	defer openMu.Unlock()
	if err := a.Store.open(); err != nil {
		return nil, err
	}
	p := &Plan{store: a.Store, npu: airole.Here(ctx), machine: cmp.Or(a.memory, aieng.Must().MachineMemory()), turns: a.turns, builder: shared.Builder()}
	for _, r := range reqs {
		m, why, err := resolve(r, a.memory)
		if err != nil {
			return nil, err
		}
		if err := a.allowed(m); err != nil {
			return nil, err
		}
		it := Item{Use: r.name, Role: r.role.Name, Why: why, model: m, req: r,
			Model: m.Name, Repo: m.Source(), About: m.About, MemoryGB: m.MemoryFor(p.npu.Vendor), Disk: int64(m.BytesFor(p.npu.Vendor))}
		loc, err := a.Store.find(r.key(), p.npu, m, r.role.Revision, r.role.Usable)
		switch {
		case err == nil:
			// a prepared cache is read only: what it holds counts as compiled (the first load
			// compiles it, and nothing can be written there to say so); with no NPU, nothing is
			it.Ready, it.Compiled = true, loc.compiled() || loc.bundle || p.npu.Target == "" || p.npu.CPU(m)
			it.exports = exportsOf(loc.record.Files)
			if loc.bundle {
				it.Bundle = loc.root
			}
		case err != nil && !errors.Is(err, ErrNotPrepared) && !errors.Is(err, ErrBundleTarget):
			return nil, err
		}
		// what preparing it downloads: its checkpoint, unless that is here. On AMD's NPU a model
		// runs from an export, which the sources are asked for first whether or not the
		// checkpoint is here (chat.PrepareAMD): the export's size, the definitions' bytes for amd
		export := p.npu.AMD() && !p.npu.CPU(m)
		if !it.Ready && len(m.Programs) == 0 && (export || !aieng.Must().Downloaded(m)) {
			it.Download = int64(m.BytesFor(p.npu.Vendor))
		}
		p.Items = append(p.Items, it)
	}
	if here {
		ctx = shared.WithOffline(ctx) // the parts that are here; no source asked for the others
	}
	p.planParts(ctx)
	return p, nil
}

// partsTimeout is the most planParts waits for the sources (a NAS asleep, Hugging Face).
const partsTimeout = 20 * time.Second

// planParts asks the roles that tell them (airole.Role.Parts) for the parts of the uses not
// ready, all at once: each reads its export's entry here or in a source, or the sizes of its
// checkpoint's files. A use's Download is then what of them is not here (the definitions' size
// counted a model whose export was here, FLUX.2 klein's 7.8 GB of nothing, 2026-11-30).
func (p *Plan) planParts(ctx context.Context) {
	ctx, cancel := context.WithTimeout(ctx, partsTimeout)
	defer cancel()
	var wg sync.WaitGroup
	for i := range p.Items {
		it := &p.Items[i]
		if it.req.role == nil || it.Ready && it.Compiled {
			continue
		}
		wg.Add(1)
		go func() {
			defer wg.Done()
			mctx := aieng.Must().WithModel(prepareContext(ctx), it.model)
			var parts []airole.Part
			if it.req.role.Parts != nil {
				env := airole.PrepareEnv{Ctx: mctx, Model: it.model, Base: p.store.base(it.model), Dir: aieng.Must().ModelDir(it.model), NPU: p.npu}
				parts, _ = it.req.role.Parts(env)
			}
			if len(parts) == 0 {
				// a role that tells none: the exports of what it prepared before, here
				parts = exportParts(mctx, it.exports)
			}
			if len(parts) == 0 {
				return // the definitions' size stays
			}
			it.Parts = make([]Part, len(parts))
			var down int64
			unknown := false
			for k, pt := range parts {
				it.Parts[k] = Part{Name: pt.Name, Of: pt.Of, Bytes: pt.Bytes, Here: pt.Here, Functions: pt.Functions, FunctionNames: pt.FunctionNames, Compile: pt.Compile, Built: pt.Built, Input: pt.Input,
					Compiled: pt.Compiled, Prebuilt: pt.Prebuilt}
				down += pt.Download()
				// a file to download whose size no source told (a gated repository): not none
				unknown = unknown || !pt.Here && !pt.Built && pt.Bytes == 0
			}
			if !it.Ready && !unknown {
				it.Download = down
			}
		}()
	}
	wg.Wait()
}

// exportsOf are the Core AI exports (NAME.coreai) the paths of files are in or are; another
// kind's (AMD's) the store names by its directory, learned in the run instead.
func exportsOf(f airole.Files) []string {
	var out []string
	for _, paths := range f.Paths {
		for _, p := range paths {
			// up to the root: Dir of a Windows volume's root ("C:\") is the root again
			for d := p; d != "." && d != ""; d = filepath.Dir(d) {
				if filepath.Ext(d) == ".coreai" {
					if !slices.Contains(out, d) {
						out = append(out, d)
					}
					break
				}
				if filepath.Dir(d) == d {
					break
				}
			}
		}
	}
	slices.Sort(out)
	return out
}

// exportParts are the parts of the Core AI exports, here or in a source (chat.ExportParts):
// the parts of a role that tells none ahead (airole.Role.Parts), learned from the exports it
// prepared before or looked for now (store.WithExportSeen).
func exportParts(ctx context.Context, exports []string) []airole.Part {
	var parts []airole.Part
	for _, x := range exports {
		parts = append(parts, aieng.Must().ExportParts(ctx, x)...)
	}
	return parts
}

// toParts are parts as Item.Parts holds them.
func toParts(parts []airole.Part) []Part {
	out := make([]Part, len(parts))
	for k, pt := range parts {
		out[k] = Part{Name: pt.Name, Of: pt.Of, Bytes: pt.Bytes, Here: pt.Here, Functions: pt.Functions, Compile: pt.Compile, Built: pt.Built, Input: pt.Input}
	}
	return out
}

// Downloaded reports whether what preparing the item downloads is here (its parts all are), so
// that preparing it converts or registers what is here: false when its parts are not known.
func (it Item) Downloaded() bool {
	if len(it.Parts) == 0 {
		return false
	}
	for _, pt := range it.Parts {
		if !pt.Here && !pt.Built {
			return false // to download, its size known or not
		}
	}
	return true
}

// Target names the NPU the plan prepares for, as the shared layers name it: coreai, intel or
// amd-xdna2; "" when no NPU runs the models here (Run then downloads and converts only).
func (p *Plan) Target() string { return p.npu.Target }

// MachineGB is the memory of the machine the plan is for, in GB: this one's (BONSAIAI_MEMORY, else
// what it has), or the app's Memory. The uses picked their models for it, and MemoryGB is to fit
// in it beside everything else the machine runs.
func (p *Plan) MachineGB() int { return p.machine }

// usable is about how much of a machine's memory bonsaiai counts on for models, in GB, by the memory
// it has: MODEL.md's second row, what a user can give models without strain beside the OS and the
// everyday applications. It is a working assumption, not a limit of the machine (with an
// integrated GPU it also moves with the memory the GPU is given). The NPU's buffers are pinned
// memory that cannot be swapped out, so models over it may push other applications to swap.
var usable = [][2]float64{{8, 3}, {16, 9}, {24, 15}, {32, 22}, {48, 35}, {64, 50}}

// usableGB is usable for a machine of machine GB: between the table's machines in proportion,
// below 8 GB what is over 5 GB, above 64 GB all but 14 GB.
func usableGB(machine int) float64 {
	m := float64(machine)
	first, last := usable[0], usable[len(usable)-1]
	switch {
	case m <= first[0]:
		return max(0, m-(first[0]-first[1]))
	case m >= last[0]:
		return m - (last[0] - last[1])
	}
	for i := 1; ; i++ {
		if a, b := usable[i-1], usable[i]; m <= b[0] {
			return a[1] + (m-a[0])*(b[1]-a[1])/(b[0]-a[0])
		}
	}
}

// UsableGB is about how much of the plan's machine's memory (MachineGB) is left for models,
// beside the OS and the everyday applications (MODEL.md: about 3 GB of 8, 9 of 16, 15 of 24, 22
// of 32, 35 of 48, 50 of 64). MemoryGB is to stay under it: the NPU's buffers are pinned memory
// that cannot be swapped out, and models over it push the other applications to swap.
func (p *Plan) UsableGB() float64 { return usableGB(p.machine) }

// Fits reports whether the plan's models running together (MemoryGB) stay within what the
// machine has for models (UsableGB). An app whose plan does not fit picks smaller models for
// that memory (Use.At, Use.As) or runs its models one after another (Use.Release).
func (p *Plan) Fits() bool { return p.MemoryGB() <= p.UsableGB() }

// Ready reports whether every use is ready to load: Run downloads nothing.
func (p *Plan) Ready() bool {
	for _, it := range p.Items {
		if !it.Ready {
			return false
		}
	}
	return true
}

// Compiled reports whether every use is ready and compiled for this machine's NPU: Run has
// nothing to do.
func (p *Plan) Compiled() bool {
	for _, it := range p.Items {
		if !it.Ready || !it.Compiled {
			return false
		}
	}
	return true
}

// DiskBytes is about how many bytes the plan's models keep on the disk to run (the definitions'
// bytes). A model two uses pick counts once.
func (p *Plan) DiskBytes() int64 {
	var n int64
	for _, it := range p.models() {
		n += it.Disk
	}
	return n
}

// DownloadBytes is about how many bytes Run downloads. A model two uses pick counts once.
func (p *Plan) DownloadBytes() int64 {
	var n int64
	for _, it := range p.models() {
		n += it.Download
	}
	return n
}

// models is the plan's items, one for each model: the first use that picks it.
func (p *Plan) models() []Item {
	seen := map[string]bool{}
	var items []Item
	for _, it := range p.Items {
		if !seen[it.Model] {
			seen[it.Model] = true
			items = append(items, it)
		}
	}
	return items
}

// Need is what Run takes of the network and the disk for the plan's models that are not here
// (Plan.Need): what an app shows, and asks about, before it starts a download of gigabytes.
// The sizes are the definitions' and about: Download is the most (Item.Download), and a model
// whose definitions do not say adds nothing.
type Need struct {
	// Models are the models that are not here (Item.Ready false), each once.
	Models []string `json:"models"`
	// DownloadBytes is about how many bytes Run downloads; 0 when the checkpoints are here and
	// only their conversions are made.
	DownloadBytes int64 `json:"download_bytes"`
	// DiskBytes is about how many bytes the models keep on the disk once they are ready.
	DiskBytes int64 `json:"disk_bytes"`
	// FreeBytes is about how many bytes of the disk Run needs free at once: of each model the
	// larger of its download and what it keeps (a conversion downloaded is put in place as it
	// comes, unpacked; one made here from its checkpoint keeps the conversion, not the download).
	FreeBytes int64 `json:"free_bytes"`
}

// Need is what Run takes for the models that are not here; its Models are empty when every
// model is (Ready: Run downloads and converts nothing, it only compiles).
func (p *Plan) Need() Need {
	var n Need
	for _, it := range p.models() {
		if it.Ready {
			continue
		}
		n.Models = append(n.Models, it.Model)
		n.DownloadBytes += it.Download
		n.DiskBytes += it.Disk
		n.FreeBytes += max(it.Download, it.Disk)
	}
	return n
}

// MemoryGB is what the plan's models take running at once, from the definitions: whether they
// fit the machine together (the three models of an interpreter take about 6.7 GB). Of the uses
// the app runs one at a time (App.InTurns) the largest alone counts.
func (p *Plan) MemoryGB() float64 {
	var n float64
	largest := map[int]float64{} // of each group of InTurns
	for _, it := range p.Items {
		g := slices.IndexFunc(p.turns, func(g []string) bool { return slices.Contains(g, it.req.key()) })
		if g < 0 {
			n += it.MemoryGB
		} else {
			largest[g] = max(largest[g], it.MemoryGB)
		}
	}
	for _, m := range largest {
		n += m
	}
	return n
}

// InTurns are the groups of the plan's uses (their names) that the app runs one at a time
// (App.InTurns): of each, the largest counts in MemoryGB.
func (p *Plan) InTurns() [][]string {
	var out [][]string
	for _, g := range p.turns {
		var names []string
		for _, it := range p.Items {
			if slices.Contains(g, it.req.key()) {
				names = append(names, it.Use)
			}
		}
		if len(names) > 1 {
			out = append(out, names)
		}
	}
	return out
}

// Licenses are the models' terms to show before downloading them, one per model.
func (p *Plan) Licenses() []License {
	if p.remote != nil {
		return slices.Clone(p.licenses)
	}
	var out []License
	seen := map[string]bool{}
	for _, it := range p.Items {
		if seen[it.Model] {
			continue
		}
		seen[it.Model] = true
		out = append(out, license(it.model))
	}
	return out
}

func license(m catalog.Model) License {
	ml := m.License
	l := License{Model: m.Name, Repo: m.Source(), ID: ml.ID, Class: ml.Class, Terms: ml.Terms, URL: ml.URL, Accept: ml.Accept}
	if l.URL == "" && m.Repo != "" {
		l.URL = "https://huggingface.co/" + m.Repo
	}
	l.Accepted = !l.Accept || aieng.Must().AcceptLicense(m, false, false, nil, io.Discard) == nil
	return l
}

// Stage is a step of preparing a use.
type Stage string

const (
	StageQueued     Stage = "queued"     // waiting for its download or its build (Run tells every use first)
	StageDownload   Stage = "download"   // downloading what it lacks, converting nothing, while others build
	StageDownloaded Stage = "downloaded" // its download done, waiting for its build (Bytes: what came)
	StagePrepare    Stage = "prepare"    // converting (and downloading what the download left)
	StageCompile    Stage = "compile"    // loading once: compiling the programs for the NPU
	StageLoad       Stage = "load"       // loading for a Get, from the NPU compiler's cache (WithLoading)
	StageDone       Stage = "done"
)

// Progress is what Run reports as it goes.
type Progress struct {
	Use, Role, Model string
	Stage            Stage
	Item, Items      int // the use's place among those Run works on, from 1
	// Message is a line of what is being done (a download, a conversion), for a log; "" when
	// the stage begins or ends.
	Message string
	// Expected is how long the stage's load took here the last time (StageCompile, StageLoad),
	// 0 when not known, and Since when the stage began.
	Expected time.Duration
	Since    time.Time
	// Fraction is how far the stage's work now is (0 to 1; negative when not known) and Detail
	// what it is (a file's bytes downloading, a program compiling): of the bar its preparing or
	// its compile has going (StageDownload, StagePrepare, StageCompile).
	Fraction float64 `json:"fraction"`
	Detail   string  `json:"detail,omitempty"`
	// Bytes is what the model's downloads have here so far, of about TotalBytes (Item.Download,
	// or what the downloads tell when more): StageQueued tells TotalBytes alone, StageDownload and
	// StagePrepare both (0 when nothing is downloaded); then the stage's Fraction is Bytes of
	// TotalBytes and Detail starts with them, the speed and the time left.
	Bytes      int64 `json:"bytes,omitempty"`
	TotalBytes int64 `json:"total_bytes,omitempty"`
	// Planned are the use's parts (Item.Parts), told with StageQueued; Parts how those going on
	// and done in the stage now go (its downloads, its programs' loads), by the names of their
	// bars.
	Planned []Part         `json:"planned,omitempty"`
	Parts   []PartProgress `json:"parts,omitempty"`
	// Left is about how long compiling its programs takes still (StageQueued: all of them;
	// StageCompile: those not loaded yet), by the compiles this machine made before of programs
	// of their size; 0 when not known.
	Left time.Duration `json:"left,omitempty"`
}

// PartProgress is how a part of a use goes in a stage (Progress.Parts): the bar of its download
// or its load going on, and how many of them ended (a program loaded once at each size).
type PartProgress struct {
	Name string `json:"name"`
	// Download: a download, a copy or an unpacking; else a program's load (its compile).
	Download bool `json:"download,omitempty"`
	// Function is the function of the program loading now (its size: s1024x1024), "" for all.
	Function string    `json:"function,omitempty"`
	Active   bool      `json:"active,omitempty"`
	Fraction float64   `json:"fraction"`
	Detail   string    `json:"detail,omitempty"`
	Since    time.Time `json:"since"`
	// FunctionsDone of FunctionsTotal are compiled of a program compiling, as the Neural Engine
	// compiler's log tells (0 of 0 when it tells nothing).
	FunctionsDone  int `json:"functions_done,omitempty"`
	FunctionsTotal int `json:"functions_total,omitempty"`
	// Ended is the bars of it that ended, the last's result and when.
	Ended   int       `json:"ended,omitempty"`
	Result  string    `json:"result,omitempty"`
	EndedAt time.Time `json:"ended_at"`
}

// partName is the part a bar's label names, as Item.Parts name them: "  [ 3/13] dit_blocks_0.aimodel",
// "  loading dit_single_0.aimodel", "downloading model.safetensors from owner/name" name
// dit_blocks_0.aimodel, dit_single_0.aimodel and model.safetensors; a function of a program
// (x.aimodel#s512x512) its program; a program of a size (504x504/vit.aimodel) or an export's one
// (NAME.coreai/model.aimodel) as airole.ProgramName names it.
func partName(label string) string {
	l := strings.TrimSpace(label)
	if strings.HasPrefix(l, "[") {
		if i := strings.Index(l, "] "); i > 0 {
			l = strings.TrimSpace(l[i+2:])
		}
	}
	for _, p := range []string{"loading ", "downloading ", "copying ", "unpacking "} {
		l = strings.TrimPrefix(l, p)
	}
	l, _, _ = strings.Cut(l, " from ")
	l, _, _ = strings.Cut(l, " (") // "c262144-q8 (Qwen3-0.6B)": a chat package, its model after
	l, _, _ = strings.Cut(l, "#")
	return airole.ProgramName(l)
}

// lineWriter calls fn with each line written to it, on \n or \r (a progress bar redrawn).
type lineWriter struct {
	mu   sync.Mutex
	buf  []byte
	last string
	fn   func(string)
}

func (w *lineWriter) Write(b []byte) (int, error) {
	w.mu.Lock()
	defer w.mu.Unlock()
	w.buf = append(w.buf, b...)
	for {
		i := bytes.IndexAny(w.buf, "\r\n")
		if i < 0 {
			return len(b), nil
		}
		line := strings.TrimSpace(stripANSI(string(w.buf[:i])))
		w.buf = w.buf[i+1:]
		if line != "" && line != w.last {
			w.last = line
			w.fn(line)
		}
	}
}

// stripANSI removes the escape sequences of colors and cursor moves.
func stripANSI(s string) string {
	if !strings.Contains(s, "\x1b") {
		return s
	}
	var sb strings.Builder
	for i := 0; i < len(s); i++ {
		if s[i] != 0x1b {
			sb.WriteByte(s[i])
			continue
		}
		i++
		if i < len(s) && s[i] == '[' {
			for i++; i < len(s) && (s[i] < 0x40 || s[i] > 0x7e); i++ {
			}
		}
	}
	return sb.String()
}

// Run makes the uses ready, in order, as bonsaiai's commands do on their first run. For each that
// is not ready it takes what is missing from the shared layers or downloads it (checked against
// the definitions' sha256 where they have one), converts the programs unless a layer has them,
// and puts what it downloaded and made into the layers that take it (Store.Models). Then, unless
// NoCompile, it loads each use that was not loaded on this machine before once, which compiles
// its programs for the NPU, and writes it into the store. fn (nil for none) is called in Run's
// goroutine or a download's, one call at a time. A Run cut off (ctx, a network error) goes on from
// where it stopped when run again. The uses are downloaded two at a time and built (converted, then
// compiled) one at a time as their downloads end: one compiles while the next downloads.
func (p *Plan) Run(ctx context.Context, fn func(Progress)) (err error) {
	told := fn
	var show *display
	if !p.Quiet {
		w := p.Log
		if w == nil {
			w = os.Stderr
		}
		show = newDisplay(w, p.Brief)
		defer func() { show.finish(err) }()
	}
	fn = func(pr Progress) {
		if show != nil {
			show.stage(pr)
		}
		if told != nil {
			told(pr)
		}
	}
	if p.remote != nil {
		// bonsaiaid prepares and compiles: the stages are shown here, the models' logs as they come
		var log io.Writer
		if show != nil && !p.Brief {
			log = show.log
		}
		return p.runRemote(ctx, fn, log)
	}
	compile := !p.NoCompile && p.npu.Target != ""
	var watch *compileLog
	if compile {
		// the compiles of before for the estimates, and this run's kept for the next
		seedCompileTimes()
		if p.compilesFunctions() {
			// the compiler's log, read from the start: its first lines of a compile come all at
			// once as it begins, and a reader started at a program's load would miss them; ended
			// (the command killed) as Run returns
			wctx, stop := context.WithCancel(ctx)
			defer stop()
			watch = startCompileLog(wctx)
		}
	}
	// a machine that writes back to no source takes what the sources hold and converts nothing,
	// nor downloads a checkpoint: what they lack is an error that names it (a builder, a source
	// written back to, converts it and puts it there for the others: store.Builder)
	pctx := prepareContext(ctx)
	if p.Local {
		pctx = localContext(ctx)
	}
	var todo []int
	for i, it := range p.Items {
		if !it.Ready || compile && !it.Compiled && !p.npu.CPU(it.model) {
			todo = append(todo, i)
		}
	}
	// the logs of the models' preparing: the terminal's (in gray) or the plan's own
	var term io.Writer
	switch {
	case show != nil:
		term = show.log
	case p.logTo != nil:
		term = p.logTo
	}
	// the licenses: accepted (AcceptLicenses) before the downloads begin; one not accepted stops
	// Run with a LicenseError when its model's turn to build comes, after the models before it
	held := map[int]bool{} // todo's indices of the models whose license is not accepted
	for n, i := range todo {
		it := &p.Items[i]
		if it.Ready {
			continue
		}
		if l := license(it.model); !l.Accepted {
			if !p.AcceptLicenses {
				held[n] = true
				continue
			}
			if err := aieng.Must().AcceptLicense(it.model, true, false, nil, cmp.Or[io.Writer](term, io.Discard)); err != nil {
				return fmt.Errorf("ai: %w", err)
			}
		}
	}
	// fn is called from the downloads' goroutines too: one call at a time
	var fnMu sync.Mutex
	emit := func(pr Progress) {
		fnMu.Lock()
		defer fnMu.Unlock()
		fn(pr)
	}
	reports := make([]*itemReport, len(todo))
	for n, i := range todo {
		it := &p.Items[i]
		reports[n] = &itemReport{base: Progress{Use: it.Use, Role: it.Role, Model: it.Model, Item: n + 1, Items: len(todo)}, emit: emit, term: term, expect: it.Download, planned: it.Parts, watch: watch}
		reports[n].set(StageQueued)
	}
	// A pipeline: what is missing is downloaded, two models at a time and converting nothing
	// (shared.WithFetchOnly), and each model downloaded is built in the order they end: converted
	// (what the download left: on a machine that is no builder, nothing), then compiled for the
	// NPU, one model at a time (a conversion and a compile take the CPU and memory, the second the
	// Neural Engine too). The network then goes on while a model compiles (an image model's first
	// compile takes 1 to 3 hours on an M3).
	// on a machine that converts, what a conversion reads (a checkpoint) comes ahead too
	dctx, cancel := context.WithCancel(airole.WithPrefetch(shared.WithInputsAhead(shared.WithFetchOnly(pctx))))
	var wg sync.WaitGroup
	defer wg.Wait()
	defer cancel()
	downloaded := make(chan int, len(todo)) // todo's indices, as their downloads end
	slots := make(chan struct{}, downloadsAtOnce)
	var downloads sync.WaitGroup
	for n, i := range todo {
		it := p.Items[i]
		if it.Ready {
			downloaded <- n
			continue
		}
		if held[n] {
			continue
		}
		wg.Add(1)
		downloads.Add(1)
		go func() {
			defer wg.Done()
			defer downloads.Done()
			defer func() { downloaded <- n }()
			select {
			case slots <- struct{}{}:
			case <-dctx.Done():
				return
			}
			defer func() { <-slots }()
			r := reports[n]
			r.set(StageDownload)
			// what fails is left to the build, which downloads it again and reports it; what the
			// role fetches on a log of its own (the shared exports') goes to the row too
			out := r.writer()
			env := airole.PrepareEnv{Ctx: r.seeing(console.WithLog(aieng.Must().WithModel(dctx, it.model), out)), Model: it.model,
				Base: p.store.base(it.model), Dir: aieng.Must().ModelDir(it.model), NPU: p.npu, Log: out}
			_, err := it.req.role.Make(env)
			fetchInputs(it.req.role, env, err)
			r.learnParts(env.Ctx)
			// its build waits for the one before: the row says so, not "downloading" (2026-11-30)
			r.set(StageDownloaded)
		}()
	}
	if len(held) > 0 {
		// last, so that the models before them are made ready first
		wg.Add(1)
		go func() {
			defer wg.Done()
			downloads.Wait()
			for n := range todo {
				if held[n] {
					downloaded <- n
				}
			}
		}()
	}
	for range todo {
		var n int
		select {
		case n = <-downloaded:
		case <-ctx.Done():
			return ctx.Err()
		}
		it, r := &p.Items[todo[n]], reports[n]
		out := r.writer()
		var rec *record
		if it.Ready {
			loc, err := p.store.find(it.req.key(), p.npu, it.model, it.req.role.Revision, it.req.role.Usable)
			if err != nil {
				return err
			}
			rec = loc.record
		} else {
			if held[n] {
				return &LicenseError{License: license(it.model)}
			}
			r.set(StagePrepare)
			dir := aieng.Must().ModelDir(it.model)
			files, err := it.req.role.Make(airole.PrepareEnv{Ctx: r.seeing(console.WithLog(aieng.Must().WithModel(pctx, it.model), out)), Model: it.model, Base: p.store.base(it.model), Dir: dir, NPU: p.npu, Log: out})
			if err != nil {
				if p.Local {
					// the sources were not asked: what is missing is not here, no more
					return fmt.Errorf("ai: preparing %s (%s): %w", it.Use, it.Model, notHere(err))
				}
				return fmt.Errorf("ai: preparing %s (%s): %w", it.Use, it.Model, notInSources(err))
			}
			r.learnParts(pctx)
			rec = &record{Model: it.Model, Role: it.Role, Run: it.model.Run, Spec: spec(it.model, targetKey(p.npu)), MemoryGB: it.MemoryGB, Files: files,
				Prepared: time.Now().UTC().Truncate(time.Second), Revision: it.req.role.Revision}
			// written before the load, so that a compile cut off does not download again
			if err := p.store.put(ctx, it.req.key(), p.npu, rec); err != nil {
				return err
			}
			it.Ready, it.Download = true, 0
		}
		if p.npu.CPU(it.model) {
			it.Compiled = true // nothing to compile for the NPU
		}
		if compile && !it.Compiled {
			r.set(StageCompile)
			t0 := time.Now()
			// the model in the context too: what a load converts (a size at its first picture) is made from its recipe
			l, err := it.req.role.Load(console.WithLog(aieng.Must().WithModel(pctx, it.model), out), rec.Files, airole.LoadEnv{Model: it.Model, Def: it.model, NPU: p.npu, Cache: p.store.cacheDir(), Log: out, AllowOffNPU: p.AllowOffNPU})
			if err != nil {
				return fmt.Errorf("ai: loading %s (%s) once: %w", it.Use, it.Model, err)
			}
			if w, ok := l.(Warmer); ok {
				if err := w.Warm(console.WithLog(pctx, out)); err != nil {
					l.Close()
					return fmt.Errorf("ai: compiling %s (%s): %w", it.Use, it.Model, err)
				}
			}
			if err := l.Close(); err != nil {
				return err
			}
			rec.markCompiled()
			rec.Compile = time.Since(t0)
			if err := p.store.put(ctx, it.req.key(), p.npu, rec); err != nil {
				return err
			}
			it.Compiled = true
		}
		r.set(StageDone)
	}
	// what was made here is on its way to the sources written back to: wait for it, so that a
	// process that ends after Run does not cut it off (ctx's end leaves the rest for the next run)
	shared.Flush(ctx)
	return ctx.Err()
}

// fetchInputs calls the role's FetchInputs after its Prepare of a download ahead returned err,
// when err says the conversion is in no source and this machine converts (store.InputsAhead):
// what the build converts from then comes while the model before compiles. What fails is left to
// the build, which downloads it again and reports it.
func fetchInputs(role *airole.Role, env airole.PrepareEnv, err error) {
	var nf notFetched
	if errors.As(err, &nf) && role.FetchInputs != nil && shared.InputsAhead(env.Ctx) {
		role.FetchInputs(env)
	}
}

// downloadsAtOnce is the models Run downloads together: two, as browsers took of a host in HTTP
// 1.0's time; the builds after are one at a time and take longer, so more would not end sooner.
const downloadsAtOnce = 2

// itemReport is what Run tells of a use it makes ready: its stage, the lines of its log and the
// bars its preparing and its compile start (console.Tracker), as Progress.
type itemReport struct {
	base Progress
	emit func(Progress)
	term io.Writer // where the log's lines go too: the terminal's, or the plan's log

	expect  int64  // the bytes it downloads, about (Item.Download)
	planned []Part // its parts (Item.Parts), told with StageQueued (and once learned: learnParts)

	seenMu sync.Mutex
	seen   []string // the exports its preparing looked for (store.WithExportSeen)

	watch *compileLog // the Neural Engine compiler's log, nil when not read

	mu       sync.Mutex
	stage    Stage
	since    time.Time
	bars     []*itemBar // started and not done, the last shown
	last     time.Time  // when a bar's progress was last told
	finished int64      // the bytes of the downloads done
	loaded   int        // the programs loaded in the stage (load bars done), the last's name and result
	lastLoad string
	lastLine string          // the last line of the log in the stage
	learned  bool            // planned was learned in the run (learnParts): told with each Progress
	parts    []*PartProgress // of the stage, by their bars' names (Progress.Parts)
	rateAt   time.Time       // when the bytes were first told in the stage, and how many then
	rateFrom int64
}

// seeing is ctx that keeps the exports the preparing in it looks for.
func (r *itemReport) seeing(ctx context.Context) context.Context {
	return shared.WithExportSeen(ctx, func(export string) {
		r.seenMu.Lock()
		if !slices.Contains(r.seen, export) {
			r.seen = append(r.seen, export)
		}
		r.seenMu.Unlock()
	})
}

// learnParts takes, for a use whose parts were not known ahead (its role tells none), those of
// the exports its preparing looked for (here, or in a source), and tells them with its next
// Progress (Planned): the rows then count its programs as those of the others (2026-12-01).
func (r *itemReport) learnParts(ctx context.Context) {
	r.mu.Lock()
	known := len(r.planned) > 0
	r.mu.Unlock()
	if known {
		return
	}
	r.seenMu.Lock()
	seen := slices.Clone(r.seen)
	r.seenMu.Unlock()
	parts := exportParts(ctx, seen)
	if len(parts) == 0 {
		return
	}
	r.mu.Lock()
	r.planned, r.learned = toParts(parts), true
	r.mu.Unlock()
}

// set tells that the use goes on to stage s.
func (r *itemReport) set(s Stage) {
	r.mu.Lock()
	r.stage, r.since, r.bars, r.rateAt, r.parts = s, time.Now(), nil, time.Time{}, nil
	r.loaded, r.lastLoad, r.lastLine = 0, "", ""
	pr := r.progress()
	r.mu.Unlock()
	r.emit(pr)
}

// progress is the Progress of the stage now (r.mu held): while it downloads, the bytes of all
// the model's files (a model is many files, two at a time from the sources); else the last
// bar's share and detail.
func (r *itemReport) progress() Progress {
	pr := r.base
	pr.Stage, pr.Since, pr.Fraction = r.stage, r.since, -1
	if r.learned {
		pr.Planned = r.planned
	}
	known := map[string]time.Duration{} // the time left of programs compiling, by the compiler's log
	now := time.Now()
	for _, pp := range r.parts {
		p := *pp
		if p.Active && !p.Download {
			// a program compiling: its share by its functions compiled (the compiler's log) and
			// this machine's compiles of before (the console's bar goes by the bytes alone)
			for _, pt := range r.planned {
				if pt.Name != p.Name || !pt.Compile || pt.Compiled {
					continue
				}
				st, logged := r.watch.progress(pt.FunctionNames, p.Since)
				if frac, left, detail, ok := compileShare(pt, compileEstimate(pt), p.Since, now, st, logged); ok {
					p.Fraction, p.Detail = frac, detail
					if logged {
						p.FunctionsDone, p.FunctionsTotal = st.Done, cmp.Or(st.Total, functionsOf(pt))
						if left > 0 || st.Done >= p.FunctionsTotal {
							known[pt.Name] = left // else no time a function is known yet
						}
					}
				}
			}
		}
		pr.Parts = append(pr.Parts, p)
	}
	if r.stage == StageCompile && len(r.planned) > 0 {
		loaded, since := map[string]bool{}, map[string]time.Time{}
		for _, pp := range r.parts {
			switch {
			case pp.Download:
			case pp.Ended > 0 && !pp.Active:
				loaded[pp.Name] = true
			case pp.Active:
				since[pp.Name] = pp.Since
			}
		}
		pr.Left = compileLeft(r.planned, loaded, since, known)
	}
	var last *itemBar
	if n := len(r.bars); n > 0 {
		last = r.bars[n-1]
	}
	switch r.stage {
	case StageQueued:
		pr.TotalBytes, pr.Planned = r.expect, r.planned
		pr.Left = compileLeft(r.planned, nil, nil, nil)
		return pr
	case StageDownloaded:
		pr.Bytes, pr.TotalBytes = r.finished, r.finished
		return pr
	case StageDownload, StagePrepare:
		done, known, has := r.finished, r.finished, r.finished > 0
		for _, b := range r.bars {
			if b.hasBytes {
				done, known, has = done+b.done, known+max(b.total, b.done), true
			}
		}
		if !has && (r.stage != StageDownload || r.expect == 0) {
			break // a conversion's bars: as other stages'
		}
		total := max(r.expect, known)
		pr.Bytes, pr.TotalBytes = done, total
		pr.Fraction = float64(done) / float64(max(total, 1))
		detail := sizes(done, total)
		if has && r.rateAt.IsZero() {
			r.rateAt, r.rateFrom = time.Now(), done
		}
		if t := time.Since(r.rateAt).Seconds(); has && t >= 2 && done > r.rateFrom {
			rate := float64(done-r.rateFrom) / t
			detail += fmt.Sprintf("  %.1f MB/s  %s left", rate/1e6, console.Duration(time.Duration(float64(total-done)/rate*float64(time.Second))))
		}
		if last != nil {
			detail += "  " + barName(last.label)
		}
		pr.Detail = detail
		return pr
	}
	// a compile loads its programs one after another (twenty of an image model): how many are
	// loaded and the one loading, or the last loaded between them (a picture's step runs), so that
	// the row shows it goes on (a row of "compiling" alone for minutes, 2026-11-30)
	count := ""
	if r.loaded > 0 {
		count = fmt.Sprintf("%d loaded", r.loaded)
	}
	switch {
	case last != nil:
		// the numbers first: a narrow row cuts its end (console.Board)
		pr.Fraction = last.frac
		pr.Detail = strings.Join(slices.DeleteFunc([]string{count, last.detail, barName(last.label)}, func(s string) bool { return s == "" }), "  ")
	case r.loaded > 0:
		pr.Detail = count + "  last " + r.lastLoad
	default:
		// no bar yet: what the log said last (a step that draws no bar, FLUX.2 klein's compile
		// a minute long with nothing on its row, 2026-11-30)
		pr.Detail = r.lastLine
	}
	return pr
}

// barName is a bar's label as a row shows it after the numbers: what the row's phase says
// ("downloading") and where from left out.
func barName(label string) string {
	label = strings.TrimPrefix(strings.TrimSpace(label), "downloading ")
	label, _, _ = strings.Cut(label, " from ")
	return label
}

// sizes is bytes of total for a person: "1.23 / 7.75 GB", "38 / 541 MB".
func sizes(n, total int64) string {
	unit, div, f := "GB", 1e9, "%.2f / %.2f %s"
	if total < 1e9 {
		unit, div, f = "MB", 1e6, "%.0f / %.0f %s"
	}
	return fmt.Sprintf(f, float64(n)/div, float64(total)/div, unit)
}

// writer is the log a role's Prepare or Load writes: its lines go to r.term and are told as
// Progress.Message, and the bars started on it are told as the stage's Fraction and Detail.
func (r *itemReport) writer() io.Writer {
	lines := &lineWriter{fn: func(line string) {
		r.mu.Lock()
		if l := strings.TrimSpace(line); l != "" {
			r.lastLine = l
		}
		pr := r.progress()
		r.mu.Unlock()
		pr.Message = line
		r.emit(pr)
	}}
	return &itemLog{r: r, lines: lines}
}

// itemLog is an itemReport's writer.
type itemLog struct {
	r     *itemReport
	lines *lineWriter
}

func (l *itemLog) Write(b []byte) (int, error) {
	if l.r.term != nil {
		l.r.term.Write(b)
	}
	return l.lines.Write(b)
}

// Track takes a bar started on the log (console.Tracker).
func (l *itemLog) Track(label string) console.Tracked {
	return l.track(label, true)
}

func (l *itemLog) track(label string, download bool) *itemBar {
	b := &itemBar{log: l, label: label, frac: -1}
	name := partName(label)
	l.r.mu.Lock()
	l.r.bars = append(l.r.bars, b)
	for _, pp := range l.r.parts {
		if pp.Name == name && pp.Download == download {
			b.part = pp
		}
	}
	if b.part == nil {
		b.part = &PartProgress{Name: name, Download: download}
		l.r.parts = append(l.r.parts, b.part)
	}
	b.part.Active, b.part.Fraction, b.part.Detail, b.part.Since = true, -1, "", time.Now()
	_, b.part.Function, _ = strings.Cut(strings.TrimSpace(label), "#")
	l.r.mu.Unlock()
	return b
}

// TrackLoad takes a program's load bar (console.LoadTracker): the row counts them.
func (l *itemLog) TrackLoad(label string) console.Tracked {
	b := l.track(label, false)
	b.load = true
	return b
}

// itemBar is a bar an itemLog tracks.
type itemBar struct {
	log    *itemLog
	label  string
	frac   float64
	detail string
	// a download's bytes (console.TrackedBytes)
	done, total int64
	hasBytes    bool
	load        bool          // a program's load (TrackLoad)
	part        *PartProgress // its part (r.parts), guarded by r.mu
}

// Bytes tells the bytes of a download's bar.
func (b *itemBar) Bytes(done, total int64) {
	r := b.log.r
	r.mu.Lock()
	b.done, b.total, b.hasBytes = done, total, true
	r.mu.Unlock()
}

// Update tells the bar's progress, ten times a second at most.
func (b *itemBar) Update(frac float64, detail string) {
	r := b.log.r
	r.mu.Lock()
	b.frac, b.detail = frac, detail
	if b.part != nil {
		b.part.Fraction, b.part.Detail = frac, detail
	}
	now := time.Now()
	tell := now.Sub(r.last) >= 100*time.Millisecond
	var pr Progress
	if tell {
		r.last = now
		pr = r.progress()
	}
	r.mu.Unlock()
	if tell {
		r.emit(pr)
	}
}

// Done ends the bar: its line goes to the log, as a bar leaves it.
func (b *itemBar) Done(result string) {
	r := b.log.r
	r.mu.Lock()
	var name string
	var since time.Time
	if b.part != nil {
		name, since = b.part.Name, b.part.Since
	}
	for i, x := range r.bars {
		if x == b {
			r.bars = append(r.bars[:i], r.bars[i+1:]...)
			if b.hasBytes {
				r.finished += b.done
			}
			if b.load {
				r.loaded++
				r.lastLoad = strings.TrimSpace(strings.TrimPrefix(barName(b.label), "loading ") + " " + result)
			}
			if pp := b.part; pp != nil {
				pp.Active, pp.Ended, pp.Result, pp.EndedAt = false, pp.Ended+1, result, time.Now()
			}
			break
		}
	}
	pr := r.progress()
	r.mu.Unlock()
	if b.load && name != "" {
		// a compile's time, kept at once, as the program's (its bytes and functions) when planned
		for _, pt := range r.planned {
			if pt.Compile && pt.Name == name {
				noteCompile(pt, time.Since(since))
			}
		}
	}
	r.emit(pr) // the part's end, at once
	fmt.Fprintf(b.log, "%s %s\n", b.label, result)
}

// Warmer is a model that makes some of its programs at its first use of a kind of input (a
// picture's size): Warm loads them all once, which compiles them for the NPU. Run calls it on
// the model it loads once to compile (not NoCompile), so that a use prepared with Run does not
// wait for a compile, nor touch the network, at any input.
type Warmer interface {
	Warm(ctx context.Context) error
}

// Prepare is the app's Plan and its Run: everything made ready in one call, for a command line
// tool. Apps that show what is downloaded first call Plan and Run.
func (a *App) Prepare(ctx context.Context, fn func(Progress)) error {
	p, err := a.Plan(ctx)
	if err != nil {
		return err
	}
	return p.Run(ctx, fn)
}

// display is what Run shows of itself on a terminal or a log (Plan.Quiet): a row for each use it
// makes ready (console.Board), from its download to its compile, all of them at once; the models'
// logs above them, in gray on a terminal.
type display struct {
	w     io.Writer // where the rows go
	log   io.Writer // where the models' logs go: in gray on a terminal
	start time.Time

	board    *console.Board
	labels   []string    // the rows', told by StageQueued before the board starts
	started  []time.Time // when each row left waiting
	ended    []bool
	bytes    []int64 // each row's bytes downloaded and to download (Progress.Bytes, TotalBytes)
	total    []int64
	rateAt   time.Time // when bytes were first downloaded, and the bytes then
	rateFrom int64
	planned  [][]Part         // each row's parts (Progress.Planned)
	left     []time.Duration  // each row's compile still to go, as last told (Progress.Left)
	compiled []map[string]int // each row's programs loaded, by name: the loads of each
}

func newDisplay(w io.Writer, brief bool) *display {
	d := &display{w: w, log: w, start: time.Now()}
	switch f, ok := w.(*os.File); {
	case brief:
		d.log = io.Discard
	case ok:
		d.log = console.Log(f)
	}
	return d
}

// stage shows pr on its row: Run tells every use first (StageQueued), then each one's stages and
// its bars' progress as they go.
func (d *display) stage(pr Progress) {
	if pr.Item < 1 {
		return
	}
	// a line of the log (shown above the rows by the log itself) is told with the row's detail,
	// which may be that line (itemReport.progress)
	i := pr.Item - 1
	if d.board == nil {
		if len(d.labels) < pr.Items {
			d.labels = append(d.labels, make([]string, pr.Items-len(d.labels))...)
			d.bytes = append(d.bytes, make([]int64, pr.Items-len(d.bytes))...)
			d.total = append(d.total, make([]int64, pr.Items-len(d.total))...)
		}
		d.labels[i] = fmt.Sprintf("%s (%s)", pr.Use, pr.Model)
		d.total[i] = pr.TotalBytes
		if len(d.planned) < pr.Items {
			d.planned = append(d.planned, make([][]Part, pr.Items-len(d.planned))...)
		}
		d.planned[i] = pr.Planned
		if len(d.left) < pr.Items {
			d.left = append(d.left, make([]time.Duration, pr.Items-len(d.left))...)
		}
		d.left[i] = pr.Left
		if pr.Stage == StageQueued && slices.Contains(d.labels, "") {
			return // the rows are drawn once all are told
		}
		d.board = console.NewBoard(d.w, d.labels)
		d.started, d.ended = make([]time.Time, len(d.labels)), make([]bool, len(d.labels))
		d.compiled = make([]map[string]int, len(d.labels))
		d.planned = append(d.planned, make([][]Part, len(d.labels)-len(d.planned))...)
		d.left = append(d.left, make([]time.Duration, len(d.labels)-len(d.left))...)
		for k := range d.labels {
			// what each will take, on its row while it waits
			summary := partsSummary(d.planned[k])
			if d.left[k] > 0 {
				summary += ", ~" + console.Duration(d.left[k]) + " to compile"
			}
			d.board.Set(k, console.PhaseWaiting, -1, strings.TrimPrefix(summary, ", "))
		}
	}
	if i >= len(d.ended) || d.ended[i] {
		return
	}
	if pr.Stage != StageQueued && d.started[i].IsZero() {
		d.started[i] = time.Now()
	}
	if pr.Planned != nil && pr.Stage != StageQueued {
		d.planned[i] = pr.Planned // learned in the run (itemReport.learnParts)
	}
	switch pr.Stage {
	case StageDownload, StagePrepare:
		if pr.TotalBytes > 0 {
			d.bytes[i], d.total[i] = pr.Bytes, pr.TotalBytes
		}
	case StageDownloaded:
		// what came, in place of the estimate (Item.Download: the size in the definitions, of a
		// model whose exports were here all along too, DA3-BASE's 500 MB of nothing, 2026-12-01);
		// what its build downloads after is told by its StagePrepare
		d.bytes[i], d.total[i] = pr.Bytes, pr.Bytes
	case StageCompile, StageDone:
		d.total[i] = d.bytes[i] // downloaded: what was to download was this (Item.Download is the most)
	}
	defer d.footer()
	switch pr.Stage {
	case StageCompile:
		d.left[i] = pr.Left
	case StageDone:
		d.left[i] = 0
	}
	d.parts(i, pr)
	switch pr.Stage {
	case StageDownload:
		d.board.Set(i, console.PhaseDownload, pr.Fraction, pr.Detail)
	case StageDownloaded:
		detail := "nothing downloaded ahead"
		if pr.Bytes > 0 {
			detail = "downloaded " + strings.TrimSpace(strings.SplitN(sizes(pr.Bytes, pr.Bytes), " / ", 2)[1])
		}
		d.board.Set(i, console.PhaseToBuild, -1, detail+"; builds after the one before")
	case StagePrepare:
		d.board.Set(i, console.PhaseConvert, pr.Fraction, pr.Detail)
	case StageCompile:
		detail := pr.Detail
		if n := compileParts(d.planned[i]); n > 0 {
			// how far of all its programs; what goes on is in its parts' lines
			detail = fmt.Sprintf("%d/%d programs", d.done(i), n)
			if pr.Left > 0 {
				detail += "  ~" + console.Duration(pr.Left) + " left (estimated)"
			}
		}
		d.board.Set(i, console.PhaseCompile, pr.Fraction, detail)
	case StageDone:
		d.ended[i] = true
		d.board.Done(i, "ready in "+console.Duration(time.Since(d.started[i])), false)
	}
}

// parts shows the parts of row i under it as pr tells them (Progress.Parts): each going on, with
// its bar; the programs loaded so far and the last; those to come. A row in no stage of work has
// none. On no terminal a line is written at each part's end.
func (d *display) parts(i int, pr Progress) {
	switch pr.Stage {
	case StageDownload, StagePrepare, StageCompile:
	default:
		d.board.SetSubs(i, nil)
		return
	}
	if d.compiled[i] == nil {
		d.compiled[i] = map[string]int{}
	}
	var subs []console.SubRow
	going := map[string]bool{}
	var last *PartProgress
	for k := range pr.Parts {
		pp := &pr.Parts[k]
		if pp.Active {
			going[pp.Name] = true
			label := strings.TrimSpace(pp.Name + " " + pp.Function)
			if pp.Ended > 0 {
				label += fmt.Sprintf(" (load %d)", pp.Ended+1) // a program loaded again at another size
			}
			subs = append(subs, console.SubRow{Mark: "▸", Label: label, Active: true, Frac: pp.Fraction, Since: pp.Since, Detail: pp.Detail})
		}
		if pp.Ended == 0 {
			continue
		}
		if last == nil || pp.EndedAt.After(last.EndedAt) {
			last = pp
		}
		if !pp.Download && pp.Ended > d.compiled[i][pp.Name] {
			d.compiled[i][pp.Name] = pp.Ended
			d.board.Note(fmt.Sprintf("%s: loaded %s %s (%d/%d programs)", d.labels[i], pp.Name, pp.Result, d.done(i), compileParts(d.planned[i])))
		}
	}
	if pr.Stage == StageCompile {
		if n := len(d.compiled[i]); n > 0 {
			detail := ""
			if last != nil {
				detail = "last " + last.Name + " " + last.Result
			}
			subs = append(subs, console.SubRow{Mark: "✓", Label: fmt.Sprintf("%d loaded", n), Detail: detail})
		}
		var rest []string
		for _, pt := range d.planned[i] {
			if pt.Compile && !pt.Compiled && d.compiled[i][pt.Name] == 0 && !going[pt.Name] {
				rest = append(rest, pt.Name)
			}
		}
		if len(rest) > 0 {
			names := strings.Join(rest[:min(len(rest), 3)], ", ")
			if len(rest) > 3 {
				names += ", …"
			}
			subs = append(subs, console.SubRow{Mark: "·", Label: fmt.Sprintf("%d to compile", len(rest)), Detail: names})
		}
	}
	d.board.SetSubs(i, subs)
}

// done is how many of row i's planned programs have loaded, or were compiled before
// (Part.Compiled).
func (d *display) done(i int) int {
	n := 0
	for _, pt := range d.planned[i] {
		if pt.Compile && (pt.Compiled || d.compiled[i][pt.Name] > 0) {
			n++
		}
	}
	return n
}

// ProgramsToCompile says how many of parts' programs the first load compiles: "40 programs", "1
// program", "21 of 40 programs" when 19 are compiled here already (Part.Compiled); "" for none.
func ProgramsToCompile(parts []Part) string {
	all, n := 0, 0
	for _, pt := range parts {
		if pt.Compile {
			all++
			if !pt.Compiled {
				n++
			}
		}
	}
	switch {
	case n == 0:
		return ""
	case n < all:
		return fmt.Sprintf("%d of %d programs", n, all)
	case n == 1:
		return "1 program"
	}
	return fmt.Sprintf("%d programs", n)
}

// CompileTime is about how long the first load of the item's programs compiles them (those not
// compiled here before), by the compiles this machine made before of programs of their size; 0
// when not known (no part told, none to compile, or no compile of this machine tells yet).
func (it Item) CompileTime() time.Duration {
	seedCompileTimes()
	return compileLeft(it.Parts, nil, nil, nil)
}

// compileParts is how many of parts the first load compiles.
func compileParts(parts []Part) int {
	n := 0
	for _, pt := range parts {
		if pt.Compile {
			n++
		}
	}
	return n
}

// partsSummary is what a use's parts come to, for its row while it waits: "40 programs, 3.4 GB to
// download", "21 of 40 programs" when 19 are compiled already; "" when they are not known.
func partsSummary(parts []Part) string {
	var down int64
	for _, pt := range parts {
		down += pt.Download()
	}
	var out []string
	if s := ProgramsToCompile(parts); s != "" {
		out = append(out, s)
	}
	if down > 0 {
		out = append(out, strings.SplitN(sizes(down, down), " / ", 2)[1]+" to download")
	}
	return strings.Join(out, ", ")
}

// footer shows the rows' sum under them: the uses ready, the bytes downloaded and to download,
// with the time left at the speed so far (the board adds the time since it began).
func (d *display) footer() {
	ready := 0
	for _, e := range d.ended {
		if e {
			ready++
		}
	}
	line := fmt.Sprintf("%d/%d ready", ready, len(d.ended))
	programs, loaded := 0, 0
	for k := range d.planned {
		n := compileParts(d.planned[k])
		programs += n
		switch {
		case k < len(d.ended) && d.ended[k]:
			loaded += n // ready: compiled, whatever its loads said
		case k < len(d.compiled):
			loaded += d.done(k)
		}
	}
	if programs > 0 {
		line += fmt.Sprintf("  programs %d/%d", loaded, programs)
		// the builds go one after another: their compiles' estimates add up
		var left time.Duration
		for k, l := range d.left {
			if k < len(d.ended) && !d.ended[k] {
				left += l
			}
		}
		if left > 0 {
			line += ", ~" + console.Duration(left) + " to compile"
		}
	}
	var done, total int64
	for i := range d.total {
		done, total = done+d.bytes[i], total+max(d.total[i], d.bytes[i])
	}
	if total > 0 {
		line += "  downloaded " + sizes(done, total)
		if done > 0 && d.rateAt.IsZero() {
			d.rateAt, d.rateFrom = time.Now(), done
		}
		if t := time.Since(d.rateAt).Seconds(); done < total && !d.rateAt.IsZero() && t >= 2 && done > d.rateFrom {
			rate := float64(done-d.rateFrom) / t
			line += fmt.Sprintf("  %.1f MB/s, %s left", rate/1e6, console.Duration(time.Duration(float64(total-done)/rate*float64(time.Second))))
		}
	}
	d.board.SetFooter(line)
}

// finish ends the rows (one cut off by err as stopped) and shows the time of it all, or that
// there was nothing to do.
func (d *display) finish(err error) {
	if d.board != nil {
		for i, ended := range d.ended {
			if !ended && !d.started[i].IsZero() {
				d.board.Done(i, "stopped after "+console.Duration(time.Since(d.started[i])), true)
			}
		}
		d.board.Close()
	}
	switch {
	case err != nil:
	case d.board != nil:
		fmt.Fprintf(d.w, "done in %s\n", console.Duration(time.Since(d.start)))
	default:
		fmt.Fprintln(d.w, "nothing to do")
	}
}
