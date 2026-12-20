package ai

import (
	"cmp"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"maps"
	"slices"
	"strings"

	"github.com/goccy/go-yaml"

	"github.com/shibukawa/bonsaiai/internal/aieng"
	"github.com/shibukawa/bonsaiai/internal/catalog"
	devenv "github.com/shibukawa/bonsaiai/internal/dev"
	"github.com/shibukawa/bonsaiai/modelstore"
)

// Definition is a model an app makes as it runs, as a definition file would (models.yaml): most
// often another model of the definitions (Extends) with settings of its own, a weight format, the
// CPU, or programs converted beforehand. It is a model of its own name, prepared and kept apart
// from the one it extends, so that a model always runs as its definition says. A command makes
// one from its flags (--format, --cpu, the files of programs converted by hand) and runs it by
// its name:
//
//	d := ai.Definition{Extends: "whisper-large-v3-turbo", Settings: map[string]string{"format": "lut4"}}
//	app := ai.NewApp("transcriber").Define(d)
//	stt := speech.Transcribe(d.ID())
type Definition struct {
	// Name is the model's name; "" makes one from Extends and the rest (ID).
	Name string
	// Extends is the model of the definitions whose fields this one takes (models.yaml's
	// extends): its name, not a family or a use (Catalog.Find gives the name a family or a use
	// picks).
	Extends string
	// Like is Extends' old name, read when Extends is "".
	//
	// Deprecated: use Extends.
	Like string
	// Kind is what the model is (chat, transcribe, speech, ...), and From where it is downloaded
	// from: hf:OWNER/NAME or hf:OWNER/NAME@REVISION. Both are Extends' when "".
	Kind, From string
	// Arch is the structure (bonsaiai-dev convert -archs), "" for Extends' or config.json's.
	Arch string
	// About says what it is, for the lists.
	About string
	// Device is where it runs: npu, or cpu (bonsaiai's CPU interpreter or the CPU's runtime, as its
	// role runs it), on every NPU; "" for Extends'.
	Device string
	// Format, Context, Paged, Prefill and Tier are how a chat model runs (models.yaml's format,
	// context, paged, prefill, tier); the zero value for Extends'.
	Format         string
	Context, Paged int
	Prefill, Tier  string
	// MemoryGB is what it takes running, 0 for Extends'.
	MemoryGB float64
	// Settings are how its role prepares and runs it beyond the fields above, by name (models.yaml's
	// settings): each role says the names it reads (the speech models' format, a chat model's
	// draft). Programs are files converted beforehand, by the name its role reads them as
	// (models.yaml's programs: absolute paths): the role uses them as they are.
	Settings map[string]string
	Programs map[string][]string
}

// ExportSetting is the setting of a model run from an export the definitions pin for the model
// it extends by name (PinnedExport), for a role that takes it (airole.Role.NamedExports).
const ExportSetting = "export"

// PinnedExport is the model that runs model's export the definitions pin under the name export
// beside the model's own (Catalog.PinnedExport: DA3-SMALL's da3-small-mv3.amd-npu2, its form of
// several views). A command runs it by the export's name, and "models prepare" with that name
// prepares this same model (ModelsApp), so that the run finds it prepared.
func PinnedExport(model, export string) Definition {
	return Definition{Extends: model, Settings: map[string]string{ExportSetting: export}}
}

// Base is the model d extends: Extends, else Like.
func (d Definition) Base() string { return cmp.Or(d.Extends, d.Like) }

// ID is the model's name: Name, else Base with a hash of the rest (whisper-large-v3-turbo+3f2a9c1d),
// the same for the same definition, so that a command run again with the same flags finds the
// model it prepared before. The hash is of the definition as it was written before extends was
// like's name, so that the models prepared then are found.
func (d Definition) ID() string {
	if d.Name != "" {
		return d.Name
	}
	raw, _ := d.yaml("", true)
	sum := sha256.Sum256(raw)
	return cmp.Or(d.Base(), "model") + "+" + hex.EncodeToString(sum[:4])
}

// entry is the model as a definition file writes it.
type entry struct {
	Like     string              `yaml:"like,omitempty"` // in ID's hash alone
	Extends  string              `yaml:"extends,omitempty"`
	Family   *string             `yaml:"family,omitempty"`
	Kind     string              `yaml:"kind,omitempty"`
	From     string              `yaml:"from,omitempty"`
	Arch     string              `yaml:"arch,omitempty"`
	About    string              `yaml:"about,omitempty"`
	Device   map[string]string   `yaml:"device,omitempty"`
	Memory   float64             `yaml:"memory,omitempty"`
	Format   string              `yaml:"format,omitempty"`
	Context  int                 `yaml:"context,omitempty"`
	Paged    int                 `yaml:"paged,omitempty"`
	Prefill  string              `yaml:"prefill,omitempty"`
	Tier     string              `yaml:"tier,omitempty"`
	Settings map[string]string   `yaml:"settings,omitempty"`
	Programs map[string][]string `yaml:"programs,omitempty"`
}

// yaml is the definition as a definition file of its own, the model named name; for ID's hash
// (hash), with the model it extends written as like, as before extends.
func (d Definition) yaml(name string, hash bool) ([]byte, error) {
	e := entry{Kind: d.Kind, From: d.From, Arch: d.Arch, About: d.About, Memory: d.MemoryGB,
		Format: d.Format, Context: d.Context, Paged: d.Paged, Prefill: d.Prefill, Tier: d.Tier,
		Settings: maps.Clone(d.Settings), Programs: maps.Clone(d.Programs)}
	if hash {
		e.Like = d.Base()
	} else {
		e.Extends = d.Base()
	}
	if d.Base() != "" {
		// not of its family: a family, or a use, never picks a model an app made
		none := ""
		e.Family = &none
	}
	if d.Device != "" {
		e.Device = map[string]string{}
		for _, v := range catalog.Vendors {
			e.Device[v] = d.Device
		}
	}
	file := struct {
		Version int               `yaml:"version"`
		Models  map[string]*entry `yaml:"models"`
	}{catalog.TableVersion, map[string]*entry{name: &e}}
	return yaml.Marshal(file)
}

// Define adds models the app makes as it runs (Definition) to the definitions its Store reads:
// the app's uses may then name them by their ID.
func (a *App) Define(defs ...Definition) *App {
	a.Store.Definitions = append(a.Store.Definitions, defs...)
	return a
}

// definitions are the Store's Definitions as the texts modelstore reads.
func definitions(defs []Definition) ([]modelstore.Definitions, error) {
	var out []modelstore.Definitions
	seen := map[string]bool{}
	for _, d := range defs {
		id := d.ID()
		if strings.ContainsAny(id, ":/\\ ") {
			return nil, fmt.Errorf("ai: a defined model's name %q has a colon, a slash or a space", id)
		}
		if d.Base() == "" && (d.Kind == "" || d.From == "") {
			return nil, fmt.Errorf("ai: the defined model %s needs Extends, or Kind and From", id)
		}
		if seen[id] {
			continue
		}
		seen[id] = true
		raw, err := d.yaml(id, false)
		if err != nil {
			return nil, fmt.Errorf("ai: %s: %w", id, err)
		}
		out = append(out, modelstore.Definitions{Name: "the app's definition of " + id, YAML: raw})
	}
	return out, nil
}

// spec is what makes two preparations of a model for target (targetKey) differ beyond its name and
// its run (record.Run): its device, settings and programs, and for AMD's NPU the export the
// machine's memory picks and its pin. AMD's exports are not in the spec of another target's
// record: a new pin for AMD's NPU (LFM3-Omni-2B's v8, 2026-12-20) changes nothing the Neural
// Engine runs, and would have every Mac prepare the model again.
func spec(m catalog.Model, target string) string {
	amd := strings.HasPrefix(target, "amd-")
	var parts []string
	for _, v := range slices.Sorted(maps.Keys(m.Device)) {
		parts = append(parts, "device."+v+"="+m.Device[v])
	}
	for _, k := range slices.Sorted(maps.Keys(m.Settings)) {
		if runSettings[k] {
			continue
		}
		parts = append(parts, "settings."+k+"="+m.Settings[k])
	}
	for _, k := range slices.Sorted(maps.Keys(m.Programs)) {
		parts = append(parts, "programs."+k+"="+strings.Join(m.Programs[k], ","))
	}
	// the export of AMD's NPU of a model whose variants change it (gpt-oss-20b, LFM2-8B-A1B: their
	// experts in places below 16 or 24 GB): what is prepared on a machine of one memory is not
	// that of another
	for _, v := range m.Variants {
		if amd && v.AMDExport != nil {
			parts = append(parts, "amd.export="+strings.Join(m.AMDExport, " "))
			break
		}
	}
	// the export of AMD's NPU the model runs of those models.yaml pins, and its pin (as
	// chat.AMDRunName picks it: export.TARGET, else the only one pinned): a record prepared
	// before the pin or the export changed (LFM3's 12288 for its 64512, 2026-12-20) would run the
	// old one, which no reader of AMD's NPU then fetches again
	for _, t := range slices.Sorted(maps.Keys(m.Pins)) {
		if !amd || !strings.HasPrefix(t, "amd-") {
			continue
		}
		name := m.RunExports[t]
		if name == "" && len(m.Pins[t]) == 1 {
			for n := range m.Pins[t] {
				name = n
			}
		}
		if p, ok := m.Pins[t][name]; ok {
			parts = append(parts, "export."+t+"="+name+" "+p.String())
		}
	}
	// the developers' rewrites over the recipe's (internal/recipe.RewritesFor): what is prepared
	// with them is not what is prepared without
	if v := devenv.Value("rewrite"); v != "" {
		parts = append(parts, "dev.rewrite="+v)
	}
	return strings.Join(parts, ";")
}

// runSettings are the settings that do not change what is prepared, only what the run takes besides
// it: speech, the speech model of a chat model's own voice (ai/text/engine speak.go), which a Mac
// or a Snapdragon, whose chat model does not speak, has as well. Out of the spec, a record of before
// it stays the model's.
var runSettings = map[string]bool{"speech": true}

// base is the model of the definitions m was made from by the app (Definition.Extends, through the
// app's definitions made from others), m itself for one it did not make.
func (s Store) base(m catalog.Model) catalog.Model {
	for range len(s.Definitions) + 1 {
		i := slices.IndexFunc(s.Definitions, func(d Definition) bool { return d.ID() == m.Name })
		if i < 0 || s.Definitions[i].Base() == "" {
			return m
		}
		b, ok := aieng.Must().Lookup(s.Definitions[i].Base())
		if !ok {
			return m
		}
		m = b
	}
	return m
}
