// Package catalog is the data of bonsaiai's model definitions (models.yaml): the models, their
// kinds, licenses, memory and variants, and the machine's chip they are read for. It holds no
// engine: a client of bonsaiaid reads it (docs/design/bonsaiaid.md, "Clients without the engine"), and
// internal/chat, which reads the files and runs the models, names its types.
package catalog

import (
	"cmp"
	"fmt"
	"maps"
	"path"
	"slices"
	"strconv"
	"strings"
)

// ExpertsSwap is models.yaml's experts_swap: how a row's choice of a mixture of experts' experts
// goes for ones in memory, up to Experts of its lowest chosen (0: none) for ones of the next Look
// within Margin, in calls of at most Rows rows (internal/llm/experts.Swap, the same fields).
type ExpertsSwap struct {
	Experts int     `yaml:"experts"`
	Look    int     `yaml:"look"`
	Margin  float64 `yaml:"margin"`
	Rows    int     `yaml:"rows"`
}

// Kind is what a model is for.
type Kind string

const (
	KindChat       Kind = "chat"        // generates text: the chat completions API
	KindEmbed      Kind = "embedding"   // turns a text into a vector: the embeddings API
	KindTranscribe Kind = "transcribe"  // speech to text: bonsaiai-audio transcribe
	KindSpeech     Kind = "speech"      // text to speech: bonsaiai-audio tts
	KindDecision   Kind = "decision"    // answers about a state: bonsaiai-chat systemone
	KindImage      Kind = "image"       // draws a picture from a prompt: bonsaiai-image generate
	KindDepth      Kind = "depth"       // the depth of a picture: bonsaiai-image depth
	KindFace       Kind = "face-detect" // the faces in a picture: bonsaiai-image face-detect
	KindPitch      Kind = "pitch"       // the pitch of a voice or an instrument: bonsaiai-audio pitch
	KindPose       Kind = "pose"        // people's keypoints in an image: bonsaiai-image pose
	KindDetect     Kind = "detect"      // the objects in an image, boxes and labels: bonsaiai-image detect
	KindOCR        Kind = "ocr"         // the text in an image, lines and boxes: bonsaiai-image ocr
	KindLabel      Kind = "label"       // labels of an image and embeddings of images and texts: bonsaiai-image label, embed
	KindSegment    Kind = "segment"     // the mask of a thing a point or a box picks: bonsaiai-image segment
	KindNotes      Kind = "notes"       // the notes of audio, as MIDI: bonsaiai-audio notes
	KindMusic      Kind = "music"       // music from a style: bonsaiai-audio generate
	KindSFX        Kind = "sfx"         // sound effects from a text: bonsaiai-audio generate -m sfx
)

// NPUSpec is a model's export for one NPU vendor (models.yaml's npu): the picture sizes that are the default on every generation of the vendor's NPU (Sizes: the aspect ratio's name,
// then width and height), the sizes a generation overrides (ByGen: by generation, a chip on
// Apple, xdna1 or xdna2 on AMD), and the edits the export holds programs for (Edits: by aspect
// ratio, the references of each as bonsaiai-image names them: "1", "2@half", "1+2@half", ...).
type NPUSpec struct {
	Sizes map[string][2]int
	ByGen map[string]map[string][2]int
	Edits map[string][]string
	// EditsByGen are a generation's edits where they are not Edits' (npu's generation_edits), by
	// aspect ratio: an export of its own for that generation, as its other sizes make one.
	EditsByGen map[string]map[string][]string
}

// EditsOn are the edits of the aspect ratios on generation gen: its own where it has them, the
// default's otherwise ("" or an unknown generation: the default).
func (s NPUSpec) EditsOn(gen string) map[string][]string {
	return mergeByGen(s.Edits, s.EditsByGen, gen)
}

// SizesOn are the picture sizes of the aspect ratios on generation gen: its override where it has
// one, the default otherwise ("" or an unknown generation: the default).
func (s NPUSpec) SizesOn(gen string) map[string][2]int {
	return mergeByGen(s.Sizes, s.ByGen, gen)
}

func mergeByGen[K comparable, V any](base map[K]V, byGen map[string]map[K]V, gen string) map[K]V {
	out := make(map[K]V, len(base))
	maps.Copy(out, base)
	maps.Copy(out, byGen[gen])
	return out
}

// Sampling is a model's own way of drawing the next token (models.yaml's sampling), for the
// requests that do not say: each field given replaces the default's (text.DefaultSampling), the
// others stay (Over).
type Sampling struct {
	Temperature *float64 `yaml:"temperature" json:"temperature,omitempty"`
	TopK        *int     `yaml:"top_k" json:"top_k,omitempty"`
	TopP        *float64 `yaml:"top_p" json:"top_p,omitempty"`
	Repetition  *float64 `yaml:"repetition" json:"repetition,omitempty"`
}

// Agent is how a coding agent (bonsaiai-agent) runs the model when its flags do not say
// (models.yaml's agent): each field given replaces the agent's default, and a file over another
// changes the fields it gives. A small model fails a task in its own way (Gemma 4 E2B writes its
// code in the answer and is cut short, gpt-oss thinks past the default budget), so the rules and
// the lengths that help one are its own.
type Agent struct {
	// System replaces the opening of the agent's system prompt (bonsaiai-agent --system).
	System *string `yaml:"system" json:"system,omitempty"`
	// Rules are lines added to the rules of the agent's system prompt, after its own.
	Rules *[]string `yaml:"rules" json:"rules,omitempty"`
	// Think is whether the model thinks before it answers in the agent (--think, --no-think).
	Think *bool `yaml:"think" json:"think,omitempty"`
	// ThinkBudget is the most tokens of its thinking (--think-budget), MaxTokens of an answer
	// (-n), Steps the most rounds of a task (--steps).
	ThinkBudget *int `yaml:"think_budget" json:"think_budget,omitempty"`
	MaxTokens   *int `yaml:"max_tokens" json:"max_tokens,omitempty"`
	Steps       *int `yaml:"steps" json:"steps,omitempty"`
	// CodeSearch is how the model finds code (--code-search): explore (the tool explore and
	// the code's map after ls and grep), hints (the map's hints alone, no new tool) or grep
	// (neither: the default). A model that does not call explore, or one too slow to spend
	// rounds on it, does better without it (agentbench's scrum track, 2026-12-29).
	CodeSearch *string `yaml:"code_search" json:"code_search,omitempty"`
}

// Over is base with the fields s gives in place of its own: temperature, top k, top p and the
// repetition penalty. A nil s is base.
func (s *Sampling) Over(temperature float64, topK int, topP, repetition float64) (float64, int, float64, float64) {
	if s == nil {
		return temperature, topK, topP, repetition
	}
	if s.Temperature != nil {
		temperature = *s.Temperature
	}
	if s.TopK != nil {
		topK = *s.TopK
	}
	if s.TopP != nil {
		topP = *s.TopP
	}
	if s.Repetition != nil {
		repetition = *s.Repetition
	}
	return temperature, topK, topP, repetition
}

// Model is a model of the definitions (models.yaml).
type Model struct {
	Name     string // what -use and the API call it
	Kind     Kind
	Features []string // what it can do besides its kind, from Features
	Repo     string   // the Hugging Face repository it is downloaded from
	Revision string   // the repository's revision to download ("": main)
	// Targets are the versions of the model's conversions by target (models.yaml's targets).
	Targets map[string]int
	// Develop marks a model in development (models.yaml's develop).
	Develop bool
	// Pins are the conversions models.yaml's exports pin: by target, then export (a slot's pin
	// by its export's name too).
	Pins map[string]map[string]Pin
	// Slots are the pins of models.yaml's exports keyed by what the export is for, not by its
	// name (a Core AI export's slot: llm.Build.Slot): by target, then slot. A run finds its export
	// by the slot it computes without the recipes (docs/design/self-contained-exports.md).
	Slots map[string]map[string]Pin
	// RunExports are the exports of Pins the model runs, by target, where a target pins several
	// (models.yaml's export; a variant's over it: On): a run takes the export by its name and pin,
	// reading no recipe.
	RunExports map[string]string
	// Hub are the repositories of the model's conversions on Hugging Face (models.yaml's hub),
	// in the order they are read: those of the files read last first.
	Hub []HubRepo
	// SHA256 pins the repository's files by name.
	SHA256 map[string]string
	// Arch is the structure the definitions name (llm.Lookup), "" for the one config.json says.
	Arch string
	// Files are the definition files that wrote the model (ModelFiles).
	Files []string
	Bytes float64 // the size of the download (0: unknown), for a vendor BytesBy does not name (BytesFor)
	// BytesBy is the size of the download, and of what the model keeps in the cache to run, by
	// the NPU's vendor (PerVendor).
	BytesBy PerVendor
	About   string
	// NoThink is the model's own default of answering without thinking first, which -think
	// given on the command line, reasoning_effort or enable_thinking override (Qwen3.5's 0.8B
	// and 2B: their chat templates think only when asked, and the 0.8B thinks to the budget on
	// simple questions, docs/design/llm-qwen.md).
	NoThink bool
	// Sampling is the model's own sampling for the requests that do not say (nil: the
	// default's; gpt-oss's thinking goes round in circles at the default's temperature of 0.1).
	Sampling *Sampling
	// Agent is how bonsaiai-agent runs the model when its flags do not say (nil: the agent's
	// defaults).
	Agent *Agent
	// Device is where the model runs by the vendor of the machine's NPU (Vendors: "amd",
	// "apple", "intel"), Devices: "npu" or "cpu"; a vendor it leaves out runs it on the NPU
	// (DeviceFor).
	Device map[string]string
	// Family and Tag name the model as FAMILY:TAG (plamo3translate:2b). The family alone picks
	// the tag for the machine's memory: the one of the largest Machine that the machine has.
	Family, Tag string
	// Machine is the least memory of a machine, in GB, that the model is recommended for when its
	// family is named without a tag (MODEL.md's columns: 8, 16, 24, 32, 48, 64): the largest of
	// MachineBy, which has it by the NPU's vendor where they differ (MachineFor).
	Machine int
	// RunsOn is the machine's memory in GB On chose the model's form for, 0 where it was not
	// asked (the definition's form): what a setting by memory reads (chat.PrefillFor), so that
	// bonsaiai-dev models package --memory 16 makes a 16 GB machine's on a larger one
	RunsOn    int
	MachineBy PerVendor
	// Memory is what the model takes running, in GB: its NPU buffers and the process after a short
	// conversation (MODEL.md, "at start"), for a vendor MemoryBy does not name. MemoryBy has it by
	// the NPU's vendor (MemoryFor).
	Memory   float64
	MemoryBy PerVendor
	// Run is how bonsaiai-chat runs a chat model when its flags do not say (models.yaml's prefill,
	// format, context and paged), on a machine of Machine GB.
	Run Run
	// Variants change Memory and Run on machines of more memory, by the least memory (GB) of each
	// (models.yaml's variants): On is the model as a machine runs it. Lookup and Catalog have it
	// as it is; Resolve, ResolveFor and Pick give it On the machine.
	Variants map[int]Variant
	// Chips change Run on the Macs that take a chip's Core AI exports (ExportChips: the M1's, and
	// the M2's for it and the later ones), over the variant of the machine's memory: a chip
	// whose Neural Engine holds less runs the model in smaller programs (models.yaml's chips).
	Chips map[string]Run
	// AMDExport is how tools/amd/iron_export_lm.py exports the model for AMD's NPU when its
	// export is not here: the exporter's model and options (PrepareAMD), from its recipe
	// (model-recipes.yaml amd: the args but {in} and {out}); none for a model AMD's NPU has no
	// form of from that script.
	AMDExport []string
	// AMDScript is the script of tools/amd that makes the export from AMDExport (its recipe's):
	// "" for iron_export_lm.py, or flm_prepare.py, flm_gemma4_prepare.py or
	// flm_nemotronh_prepare.py (a dense Qwen3.5's, a Gemma 4 E4B's or a Nemotron-H's export for AMD
	// FastFlowLM's overlays alone, which the same arguments' form gives: MODEL, then its options)
	AMDScript string
	// Recipe is the model whose recipe (model-recipes.yaml) this one is made by: its own, else
	// that of the model it is like (models.yaml like); "" for none.
	Recipe string
	// ExpertsCore are the experts of each layer that every kind of text runs (models.yaml's
	// experts_core), wired from the first run when the experts do not all fit (Config.Experts).
	ExpertsCore [][]int
	// ExpertsPrefetch is how many of the next layer's guessed experts the host brings in ahead
	// (models.yaml's experts_prefetch; 0: as many as a token picks).
	ExpertsPrefetch int
	// ExpertsSwap is how a row's choice of experts goes for ones in memory (models.yaml's
	// experts_swap; none when its Experts is 0).
	ExpertsSwap ExpertsSwap
	// ExpertsPlans are the plans of the experts the host runs in internal/lowbit's formats by
	// name (models.yaml's experts_plans, which Run.Experts names): the recipe's apple.experts
	// written where a run reads them, as a Mac that takes pinned exports reads no recipe.
	ExpertsPlans map[string]string
	// File is the model's checkpoint file in a repository that holds several models (Anima's
	// diffusion models: anima-turbo-v1.2.safetensors), "" when the repository is the one model.
	File string
	// RepoFiles are the files of its repository the code reads by name, by target or role
	// (models.yaml files: coreai, amd; checkpoint, model): FilesFor.
	RepoFiles map[string][]string
	// With are the other repositories the model reads, by role (an OCR's detector): OWNER/NAME
	// or OWNER/NAME@REVISION as fetch takes them. Their files' sha256 are SHA256's ROLE/FILE.
	With map[string]string
	// NPU is the model's export for each NPU vendor (models.yaml's npu: apple, amd, intel); a
	// vendor it leaves out has none.
	NPU map[string]NPUSpec
	// NotOn are the chips (Chips) a family or a category does not pick the model on: it is too
	// slow there (PLaMo 3 Translate 8B on an M1, over the 2.8 GiB its Neural Engine runs at full
	// speed). Its name and FAMILY:TAG still run it.
	NotOn []string
	// License is the weights' license (models.yaml's license): its id, where it is, its class,
	// and whether the user accepts it before the first download or run (AcceptLicense).
	License License
	// Content is what the model may make that the policy refuses unless allowed (Contents: nsfw).
	Content []string
	// Settings are how the model's role prepares and runs it beyond the fields above (models.yaml's
	// settings: a speech model's format; a setting by vendor, Setting, as this machine's NPU's
	// vendor has it, HereVendor), and Programs files converted beforehand that the role uses as
	// they are, by the name it reads them as (models.yaml's programs).
	Settings map[string]string
	Programs map[string][]string
}

// DirName is the model's directory in the models' directory: its repository's name, so that
// models of one repository (LFM3-Audio-2B and its speech) share the download.
// FilesFor are the files of the model's repository of target or role (models.yaml files), an
// error naming the model when the definitions give none: a new release or size of a model
// changes them there, not in the code.
func (m Model) FilesFor(target string) ([]string, error) {
	if fs := m.RepoFiles[target]; len(fs) > 0 {
		return fs, nil
	}
	return nil, fmt.Errorf("model %s: models.yaml gives no files: %s (the files of its repository the code reads for %s)", m.Name, target, target)
}

func (m Model) DirName() string {
	if m.Repo == "" {
		return m.Name
	}
	return path.Base(m.Repo)
}

// Source is the repository as fetch takes it: OWNER/NAME, or OWNER/NAME@REVISION when pinned.
func (m Model) Source() string {
	if m.Revision != "" {
		return m.Repo + "@" + m.Revision
	}
	return m.Repo
}

// Static reports whether m is a static embedding model (models.yaml's settings: static), run on
// the CPU from its checkpoint as it is (internal/staticembed): nothing is converted for it.
func (m Model) Static() bool {
	v, _ := strconv.ParseBool(m.Settings["static"])
	return v
}

// DeviceFor is where m runs on a machine whose NPU is vendor's: its definition's Device, "npu"
// where it names none.
func (m Model) DeviceFor(vendor string) string {
	if d, ok := m.Device[vendor]; ok {
		return d
	}
	return "npu"
}

// PerVendor is a value by the vendor of the machine's NPU (Vendors); "" holds the one for the
// vendors it does not name. A definition writes it as one number (every vendor) or as a table
// of vendors (memory: {amd: 3.5, apple: 4.1}): what a model takes and downloads can differ by
// NPU (Anima-Turbo: 3.5 GB on AMD's, 4.1 on Apple's). The table may also name Apple's chips
// (Chips) where one differs from the others (memory: {amd: 2.2, apple: 3.1, M1: 1.7}: an M1
// does not load LFM3-1.7B's whole program of short conversations).
type PerVendor map[string]float64

// For is the value for vendor: on Apple's, this machine's chip's when the table names it, else
// the vendor's own, else the one for every vendor, else the largest of the table (a vendor it
// leaves out is not assumed to need less).
func (p PerVendor) For(vendor string) float64 {
	if vendor == "apple" {
		if c := ChipName(); c != "" {
			if v, ok := p[c]; ok {
				return v
			}
		}
	}
	if v, ok := p[vendor]; ok {
		return v
	}
	if v, ok := p[""]; ok {
		return v
	}
	m := 0.0
	for _, v := range p {
		m = max(m, v)
	}
	return m
}

// UnmarshalYAML reads a number or a table of vendors and chips.
func (p *PerVendor) UnmarshalYAML(unmarshal func(any) error) error {
	var one float64
	if err := unmarshal(&one); err == nil {
		*p = PerVendor{"": one}
		return nil
	}
	var by map[string]float64
	if err := unmarshal(&by); err != nil {
		return fmt.Errorf("a number or a table of vendors (%s) and chips (%s)", strings.Join(Vendors, ", "), strings.Join(Chips, ", "))
	}
	for v := range by {
		if !slices.Contains(Vendors, v) && !slices.Contains(Chips, v) {
			return fmt.Errorf("%q is not a vendor (%s) or a chip (%s)", v, strings.Join(Vendors, ", "), strings.Join(Chips, ", "))
		}
	}
	*p = by
	return nil
}

// MarshalYAML writes p as UnmarshalYAML reads it: a number for every vendor, else the table.
func (p PerVendor) MarshalYAML() (any, error) {
	if v, ok := p[""]; ok && len(p) == 1 {
		return v, nil
	}
	return map[string]float64(p), nil
}

// over is p with q written over it: q's number replaces p, q's table changes the vendors it
// names.
func (p PerVendor) Over(q PerVendor) PerVendor {
	if _, one := q[""]; one || p == nil {
		return maps.Clone(q)
	}
	r := maps.Clone(p)
	maps.Copy(r, q)
	return r
}

// MachineFor is the least memory of a machine whose NPU is vendor's, in GB, that m is
// recommended for (Machine where MachineBy does not differ by vendor): LFM2-8B-A1B is for 16 GB
// on Apple's (its experts in the process's memory), for 8 GB on AMD's (16 of each layer's 32
// experts on the NPU).
func (m Model) MachineFor(vendor string) int {
	if m.MachineBy == nil {
		return m.Machine
	}
	return int(m.MachineBy.For(vendor))
}

// MemoryFor is what m takes running on a machine whose NPU is vendor's, in GB (0: unknown).
func (m Model) MemoryFor(vendor string) float64 { return m.MemoryBy.For(vendor) }

// BytesFor is the size of m's download on a machine whose NPU is vendor's, which is also what it
// keeps in the cache to run (its conversion unpacked, as Hugging Face holds it; 0: unknown).
func (m Model) BytesFor(vendor string) float64 { return m.BytesBy.For(vendor) }

// HubRepo is a repository of a model's conversions on Hugging Face (models.yaml's hub).
type HubRepo struct {
	Repo string // OWNER/NAME
	// Pins are the commit each target reads (amd-xdna2, apple, coreai-ARCH): 40 hex digits, or
	// main (to try what is there now).
	Pins map[string]string
	// File is the definition file that wrote the repository last (Builtin for the built-in one).
	File string
}

// Over is r with the fields o gives.

// License is a model's license in models.yaml:
//
//	license: {id: qwen-research, url: https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/blob/main/LICENSE,
//	          class: non-commercial, terms: "research and evaluation only, not commercial use", accept: true}
//
// With Accept, the license restricts what the weights may be used for (non-commercial ones): the
// user accepts it once before the model is first downloaded or run (AcceptLicense), and the
// acceptance is kept in LicensesFile.
type License struct {
	// ID names the license: an SPDX identifier (apache-2.0) or the license's own name
	// (qwen-research). Acceptances are kept by it, so models of one license ask once.
	ID string `yaml:"id"`
	// URL is where the license's text is.
	URL string `yaml:"url"`
	// Terms is what it allows, in one line, shown when asking.
	Terms string `yaml:"terms"`
	// Class is what it allows of commercial use (LicenseClasses: open, conditional,
	// non-commercial), which the model policy reads (license:non-commercial).
	Class string `yaml:"class"`
	// Accept makes AcceptLicense ask.
	Accept bool `yaml:"accept"`
}

// Pin is a conversion models.yaml's exports pin (bonsaiai-dev models pin writes them): the folder
// of its entry in a source, converted/MODEL/TARGET/EXPORT/At (vN, vN-HASH or v0-HASH), and the
// digest of what it holds (store.Entry.Digest). It is taken from that folder in any source, in
// the model's repository on Hugging Face at the commit its hub pins, or here, when its entry has
// that digest, whatever its recipe (the tools that made it): what changes the pinned exports'
// bytes changes the pin.
type Pin struct {
	// Export is the export's name of a pin of a slot (Slots): its folder in a source is
	// converted/MODEL/TARGET/EXPORT/At. "" for a pin keyed by the export's name.
	Export string
	At     string
	Digest string
}

func (p Pin) String() string {
	if p.Export != "" {
		return p.Export + "/" + p.At + " " + p.Digest
	}
	return p.At + " " + p.Digest
}

// Version is the version of the pin's folder (N of vN or vN-HASH; 0 of v0-HASH).
func (p Pin) Version() int {
	n := 0
	for _, c := range strings.TrimPrefix(p.At, "v") {
		if c < '0' || c > '9' {
			break
		}
		n = n*10 + int(c-'0')
	}
	return n
}

// OfVersion reports whether the pin is of version v of its export (models.yaml targets, or
// model-recipes.yaml amd.version): its folder's version is v; v0-HASH stands for version 1 too,
// the version of the exports pinned before the recipes gave versions (2026-11-23). A pin of
// another version is not taken (placeOf), so that raising a recipe's version does not take the
// bytes of before.
func (p Pin) OfVersion(v int) bool {
	return p.Version() == v || p.Version() == 0 && v <= 1
}

// Run is how bonsaiai-chat runs a chat model when its flags do not say: models.yaml's prefill,
// format, context, paged and tier, the defaults of --prefill, --format, --context, --paged and
// --tier ("" and 0: bonsaiai-chat's own).
type Run struct {
	Prefill string // PrefillAuto, PrefillOn or PrefillOff
	Format  string // the weight format of its programs (lut8, int8, ...)
	Context int    // tokens of a prompt and its answer together
	Paged   int    // the chunk length to split it at its attention with, -1 never
	// Tier is the caches shorter than the context to run on while a conversation is short, as
	// --tier takes them (Tiers): auto, none or a list. LFM3-1.7B has none on a machine of 8 GB,
	// where the whole program of short conversations would hold its weights a second time
	// (3.1 GB against 1.7), and auto from 16 GB.
	Tier string
	// Codes is the hash of the lookup tables chosen against the activations (GPTQ) that its
	// programs are converted with (Setup.CodesHash): Qwen2.5-Coder's 4 bit tables, which
	// rounding alone leaves far from the model (docs/design/llm-qwen.md).
	Codes string
	// Experts is the format of the experts the host runs (llm.HostRouted): a name of the model's
	// recipe's apple.experts (a plan of internal/lowbit's 2 and 3 bit formats: Qwen4-35B-A3B's on
	// 16 and 24 GB), or mxfp4 (also for ""), the pack of the checkpoint's MXFP4.
	Experts string
	// KV is the format a model split at its attention (llm.Paged: Qwen4-35B-A3B, gpt-oss-20b)
	// holds its long caches in on the host (decode.ParseKVFormat: f16, int8 or int4; "" for the
	// attention programs' chunks): int8 and int4 for a long context in less memory.
	KV string
	// FormatFor is another weight format for some tensors of its programs, comma separated
	// SUBSTRING=FORMAT rules as --format-for takes them (Setup.FormatFor, in the programs' names):
	// FrogNano-4B's mlp.gate_proj=lut4 on an M1, whose Neural Engine holds less (Chips).
	FormatFor string
	// Drafter is the drafter its Core AI programs draft with, OWNER/NAME@COMMIT as the recipe's
	// apple.convert drafter names one, in its place (Setup.Drafter): Gemma 4 E4B's MTP assistant on
	// an M1 alone (Chips), whose recipe has none for the later chips.
	Drafter string
}

// over is r with the fields o gives.
func (r Run) Over(o Run) Run {
	return Run{Prefill: cmp.Or(o.Prefill, r.Prefill), Format: cmp.Or(o.Format, r.Format),
		Context: cmp.Or(o.Context, r.Context), Paged: cmp.Or(o.Paged, r.Paged), Tier: cmp.Or(o.Tier, r.Tier),
		Codes: cmp.Or(o.Codes, r.Codes), Experts: cmp.Or(o.Experts, r.Experts), KV: cmp.Or(o.KV, r.KV),
		FormatFor: cmp.Or(o.FormatFor, r.FormatFor), Drafter: cmp.Or(o.Drafter, r.Drafter)}
}

// zero reports whether r gives nothing.
func (r Run) Zero() bool { return r == Run{} }

// Variant is a model's settings on a machine of more memory than its Machine (models.yaml's
// variants): what it takes running and how it runs, the fields it gives replacing the model's.
// Qwen3-1.7B reads prompts with a program of its own from 16 GB and with the one that generates
// on 8 GB; LFM3-1.7B has its whole program of short conversations from 16 GB.
type Variant struct {
	Memory PerVendor // nil: the model's
	Run    Run
	// AMDExport replaces the model's (nil: the model's), from its recipe's variant of the same
	// GB: gpt-oss-20b keeps 16 of its 32 experts a layer on AMD's NPU on 16 GB, all of them from 24 GB
	AMDExport []string
	// RunExports replace the model's of the targets they name (models.yaml's variant export).
	RunExports map[string]string
	// Settings change the model's settings they name, for the vendors they name (models.yaml's
	// variant settings, a table by vendor as the model's: {format: {qualcomm: fp16}}): any kind of
	// model, where Run is a chat model's.
	Settings map[string]Setting
}

// On is the model as a machine of machine GB runs it: with the variant of the largest memory the
// machine has (Variants), or as it is when none is that small, and the run of the machine's chip
// (Chips) over it.
func (m Model) On(machine int) Model { return m.OnChip(machine, ChipName()) }

// OnChip is On for a Mac of chip (of Chips; "" for none of Apple's): the run of the chip whose
// exports it takes (ExportChipOf) over that of its memory.
func (m Model) OnChip(machine int, chip string) Model {
	m = m.onMemory(machine)
	if r, ok := m.Chips[ExportChipOf(chip)]; ok {
		m.Run = m.Run.Over(r)
	}
	return m
}

// onMemory is the model with the variant of the largest memory a machine of machine GB has.
func (m Model) onMemory(machine int) Model {
	m.RunsOn = machine
	best := 0
	for gb := range m.Variants {
		if gb <= machine && gb > best {
			best = gb
		}
	}
	if best == 0 {
		return m
	}
	v := m.Variants[best]
	if v.Memory != nil {
		m.MemoryBy = m.MemoryBy.Over(v.Memory)
		m.Memory = m.MemoryBy.For("")
	}
	m.Run = m.Run.Over(v.Run)
	if v.AMDExport != nil {
		m.AMDExport = v.AMDExport
	}
	if set := SettingsFor(v.Settings, HereVendor); set != nil {
		settings := maps.Clone(m.Settings)
		if settings == nil {
			settings = map[string]string{}
		}
		maps.Copy(settings, set)
		m.Settings = settings
	}
	if v.RunExports != nil {
		run := maps.Clone(m.RunExports)
		if run == nil {
			run = map[string]string{}
		}
		maps.Copy(run, v.RunExports)
		m.RunExports = run
	}
	return m
}

// Vendors are the NPU vendors a model's Device names (types.Vendor's names).
var Vendors = []string{"amd", "apple", "intel", "qualcomm"}

// Devices are where a model runs: the NPU, or the CPU beside it (a small model can cost less
// there: YuNet on AMD's NPU took 16 times the energy of the CPU, docs/amd-npu-models.md 17).
var Devices = []string{"npu", "cpu"}
