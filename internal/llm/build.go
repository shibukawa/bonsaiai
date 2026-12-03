package llm

import (
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strconv"

	"github.com/shibukawa/bonsaiai/internal/cache"
)

// Build is what an export was made with (docs/design/self-contained-exports.md): the values of
// its conversion, its parts' formats, the chips its prebuilt programs are for and the programs
// left to the device, the rewrites built into it. A run reads it from the export (BuildFile) in
// place of the recipes (model-recipes.yaml), which only what makes an export reads: whichever
// binary runs the export, and whatever its recipes say now, the export says what it is.
type Build struct {
	// Version is the format of this record (BuildVersion); a run refuses one it does not know.
	Version int `json:"version"`
	// Slot is what the export is for among its model's exports for its target, in terms a run
	// computes without the recipes (the part, the chip, the form, the size: text/M1, 640x480):
	// models.yaml's exports pin it by this (bonsaiai-dev models pin), and a run finds it so.
	Slot string `json:"slot,omitempty"`
	// Convert are the values the conversion was made with, by their names in the code's terms
	// (format, quant, format_for, group, qchunk, seqs, ...): the recipe's (apple.convert, merged
	// with the user's) and those the code chose where it gave none (SetConvert).
	Convert map[string]any `json:"convert,omitempty"`
	// Parts are the formats of the export's parts where they differ (dit, vae, text); a part it
	// does not name is of Convert's format, else fp16.
	Parts map[string]BuildPart `json:"parts,omitempty"`
	// Prebuilt says which chips' prebuilt programs of the export are taken, and its programs
	// each chip compiles on the device instead (nil: none taken but with
	// BONSAIAI_COREAI_PREBUILT=any).
	Prebuilt *BuildPrebuilt `json:"prebuilt,omitempty"`
	// Rewrites are the ways operations are written that some Neural Engines do not run
	// (apple.rewrite: sin: series), as the export was converted.
	Rewrites map[string]string `json:"rewrites,omitempty"`
}

// BuildPart is a part's record in a Build.
type BuildPart struct {
	Format string `json:"format,omitempty"`
}

// BuildPrebuilt is a Build's prebuilt programs: the architectures of the Neural Engine
// (coreai-build's names, h13g ...) they are taken for, and by architecture the programs (their
// names without .aimodel, relative to the export) compiled on the device instead.
type BuildPrebuilt struct {
	Archs  []string            `json:"archs,omitempty"`
	Device map[string][]string `json:"device,omitempty"`
}

// Taken reports whether the prebuilt program (its name without .aimodel; "" for the export as
// a whole) for arch is taken: arch is one of Archs, or any (BONSAIAI_COREAI_PREBUILT=any), and
// the program is not left to the device on arch (Left), which any does not override.
func (p *BuildPrebuilt) Taken(program, arch string, any bool) bool {
	if p.Left(program, arch) {
		return false
	}
	return any || p != nil && slices.Contains(p.Archs, arch)
}

// Left reports whether the program (its name without .aimodel) is compiled on the device on
// arch whatever prebuilt programs there are.
func (p *BuildPrebuilt) Left(program, arch string) bool {
	return p != nil && program != "" && slices.Contains(p.Device[arch], program)
}

// BuildVersion is the version of Build this bonsaiai writes and reads.
const BuildVersion = 1

// BuildFile is the file of an export (a Core AI export's folder, NAME.coreai) that holds its
// Build.
const BuildFile = "build.json"

// ErrNoBuild is ReadBuild's error for an export made before it held a Build: read as before,
// by its name and the code's defaults.
var ErrNoBuild = errors.New("llm: the export holds no build record")

// ReadBuild reads the Build of export (a folder).
func ReadBuild(export string) (*Build, error) {
	raw, err := os.ReadFile(filepath.Join(export, BuildFile))
	if errors.Is(err, fs.ErrNotExist) {
		return nil, ErrNoBuild
	}
	if err != nil {
		return nil, err
	}
	var b Build
	if err := json.Unmarshal(raw, &b); err != nil {
		return nil, fmt.Errorf("llm: %s: %w", filepath.Join(export, BuildFile), err)
	}
	if b.Version != BuildVersion {
		return nil, fmt.Errorf("llm: %s is of build version %d, which this bonsaiai does not read (%d): fetch or make the export again", filepath.Join(export, BuildFile), b.Version, BuildVersion)
	}
	return &b, nil
}

// WriteBuild writes b as the Build of export, its version set.
func WriteBuild(export string, b *Build) error {
	b.Version = BuildVersion
	raw, err := json.MarshalIndent(b, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(filepath.Join(export, BuildFile), append(raw, '\n'), 0o644)
}

// SetConvert records a value a conversion took (the recipe's, or the code's where the recipe
// gave none) in b, made when nil.
func (b *Build) SetConvert(key string, v any) {
	if b.Convert == nil {
		b.Convert = map[string]any{}
	}
	b.Convert[key] = v
}

// String is the convert value of key as a string ("" when it has none).
func (b *Build) String(key string) string {
	if b == nil {
		return ""
	}
	switch v := b.Convert[key].(type) {
	case string:
		return v
	case float64:
		return strconv.FormatFloat(v, 'f', -1, 64)
	case nil:
		return ""
	default:
		return fmt.Sprint(v)
	}
}

// Int is the convert value of key as a whole number (ok false when it has none).
func (b *Build) Int(key string) (int, bool) {
	if b == nil {
		return 0, false
	}
	switch v := b.Convert[key].(type) {
	case float64:
		return int(v), true
	case int:
		return v, true
	case string:
		n, err := strconv.Atoi(v)
		return n, err == nil
	}
	return 0, false
}

// Ints is the convert value of key as whole numbers (nil when it has none).
func (b *Build) Ints(key string) []int {
	if b == nil {
		return nil
	}
	var out []int
	switch v := b.Convert[key].(type) {
	case []any:
		for _, x := range v {
			switch n := x.(type) {
			case float64:
				out = append(out, int(n))
			case int:
				out = append(out, n)
			}
		}
	case []int:
		out = slices.Clone(v)
	case float64:
		out = []int{int(v)}
	}
	return out
}

// Strings is the convert value of key as strings (nil when it has none).
func (b *Build) Strings(key string) []string {
	if b == nil {
		return nil
	}
	switch v := b.Convert[key].(type) {
	case []any:
		var out []string
		for _, x := range v {
			out = append(out, fmt.Sprint(x))
		}
		return out
	case []string:
		return slices.Clone(v)
	case string:
		return []string{v}
	}
	return nil
}

// PartFormat is the format of part: its own, else the conversion's (format), else fp16.
func (b *Build) PartFormat(part string) string {
	if b != nil {
		if p, ok := b.Parts[part]; ok && p.Format != "" {
			return p.Format
		}
		if f := b.String("format"); f != "" {
			return f
		}
	}
	return "fp16"
}

// BuildOf, when not nil, is the Build of the Core AI export at dir as what makes it knows it
// (internal/chat: its model's recipe, as merged with the user's). An export made here gets it
// when it is marked whole (cache.WriteDone), unless its conversion wrote its own (WriteBuild);
// nil, or a nil Build, writes none.
var BuildOf func(export string) *Build

func init() { cache.Finishing = writeBuild }

// writeBuild writes the Build of what path marks whole in a Core AI export: the folder it is (an
// export, NAME.coreai, or a folder of one put in the sources on its own: DA3's sizes), else the
// export a program or a file of it is in. What the conversion recorded itself (AddBuild) stays,
// and BuildOf's fills what it left out (the slot, the prebuilt programs, the recipe's values).
// Only for an export made here: one taken from a source (its entry.json) is as it came.
func writeBuild(path string) error {
	if BuildOf == nil {
		return nil
	}
	export := buildUnit(path)
	if export == "" {
		return nil
	}
	if _, err := os.Stat(filepath.Join(export, "entry.json")); err == nil {
		return nil
	}
	have, err := ReadBuild(export)
	if err != nil && !errors.Is(err, ErrNoBuild) {
		return err
	}
	b := BuildOf(export)
	if b == nil && have == nil {
		return nil
	}
	return WriteBuild(export, mergeBuild(have, b))
}

// RefreshBuild writes the Build of the export unit again from what it holds now (BuildOf over what
// its conversion recorded): when it is whole and put in the sources, its programs all written (a
// chat model's attention programs come after its marks).
func RefreshBuild(unit string) error {
	if BuildOf == nil {
		return nil
	}
	have, err := ReadBuild(unit)
	if err != nil && !errors.Is(err, ErrNoBuild) {
		return err
	}
	b := BuildOf(unit)
	if b == nil && have == nil {
		return nil
	}
	return WriteBuild(unit, mergeBuild(have, b))
}

// mergeBuild is have (what a conversion recorded) with what it leaves out taken from base.
func mergeBuild(have, base *Build) *Build {
	if have == nil {
		return base
	}
	if base == nil {
		return have
	}
	out := *have
	if out.Slot == "" {
		out.Slot = base.Slot
	}
	// the prebuilt programs of what the export holds now: made again at each mark, as an export
	// of several programs (a chat model's) is marked as each is written. But for one its
	// conversion said takes none (an empty record: FLUX.2's programs all left to the device)
	if p := out.Prebuilt; p == nil || len(p.Archs) > 0 || len(p.Device) > 0 {
		out.Prebuilt = base.Prebuilt
	}
	for k, v := range base.Convert {
		if _, ok := out.Convert[k]; !ok {
			out.SetConvert(k, v)
		}
	}
	if out.Parts == nil {
		out.Parts = base.Parts
	}
	if out.Rewrites == nil {
		out.Rewrites = base.Rewrites
	}
	return &out
}

// AddBuild records in the Build of the Core AI export unit (made here, before its mark) what its
// conversion took beyond the recipe's values, or what only it knows (its parts' formats, the
// rewrites, the values the code chose): set changes the record, made empty when it has none. The
// record is completed when the export is marked whole (cache.WriteDone).
func AddBuild(unit string, set func(*Build)) error {
	b, err := ReadBuild(unit)
	if errors.Is(err, ErrNoBuild) {
		b, err = &Build{}, nil
	}
	if err != nil {
		return err
	}
	set(b)
	return WriteBuild(unit, b)
}

// buildUnit is the folder of path's Build (writeBuild), "" when path is in no Core AI export.
func buildUnit(path string) string {
	root := coreAIExportOf(path)
	if root == "" {
		return ""
	}
	if fi, err := os.Stat(path); err == nil && fi.IsDir() && filepath.Ext(path) != ".aimodel" {
		return filepath.Clean(path)
	}
	return root
}

// ReadBuildOf reads the Build nearest to path in its Core AI export: path's own folder's, else
// the folders' above it up to the export (NAME.coreai). ErrNoBuild when none holds one.
func ReadBuildOf(path string) (*Build, error) {
	root := coreAIExportOf(path)
	if root == "" {
		return nil, ErrNoBuild
	}
	for p := filepath.Clean(path); ; p = filepath.Dir(p) {
		if b, err := ReadBuild(p); !errors.Is(err, ErrNoBuild) {
			return b, err
		}
		if p == root || filepath.Dir(p) == p {
			return nil, ErrNoBuild
		}
	}
}

// coreAIExportOf is the Core AI export (NAME.coreai) or the Core ML package (NAME.mlpackage, a
// Mac's programs of apple.target coreml: Supertonic's) path is or is in, "" for none.
func coreAIExportOf(path string) string {
	for p := filepath.Clean(path); ; p = filepath.Dir(p) {
		if ext := filepath.Ext(p); ext == ".coreai" || ext == ".mlpackage" {
			if fi, err := os.Stat(p); err == nil && fi.IsDir() {
				return p
			}
			return ""
		}
		if parent := filepath.Dir(p); parent == p {
			return ""
		}
	}
}
