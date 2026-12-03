package chat

import (
	"cmp"
	"context"
	"github.com/shibukawa/bonsaiai/internal/syncx"
	"maps"
	"path/filepath"
	"slices"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/backend/coreai"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/recipe"
)

func init() {
	llm.BuildOf = buildOf
	llm.Starting = func(ctx context.Context, path string) {
		if m, ok := ctx.Value(modelKey{}).(Model); ok {
			startedFor.Store(filepath.Clean(path), m)
		}
	}
}

// startedFor holds the model of each export or program whose conversion started in a context
// of one (llm.Starting): the model its build record is of, where models share a folder
// (RTMDet's, MOSS v2.0 and -lut8) and the folder alone names the wrong one.
var startedFor syncx.SyncMap[string, Model]

// builtModel is the model of the export (or a folder of it) whose conversion started here
// (startedFor), else the one whose directory holds it.
func builtModel(export string) (Model, bool) {
	for p := filepath.Clean(export); ; p = filepath.Dir(p) {
		if m, ok := startedFor.Load(p); ok {
			return m, true
		}
		// the programs of the export too (a program's StartProgram of one inside it)
		var found Model
		ok := false
		startedFor.Range(func(k string, m Model) bool {
			if strings.HasPrefix(k, p+string(filepath.Separator)) {
				found, ok = m, true
				return false
			}
			return true
		})
		if ok {
			return found, true
		}
		if ext := filepath.Ext(p); ext == ".coreai" || ext == ".mlpackage" || filepath.Dir(p) == p {
			break
		}
	}
	m, _, ok := modelOfDir(export)
	return m, ok
}

// buildOf is the Build of a Core AI export made here (llm.BuildOf) as its model's recipe says
// it (docs/design/self-contained-exports.md): the recipe's apple.convert as merged with the
// user's (what the conversion took of it), and the chips whose prebuilt programs of it are
// taken, with the programs each leaves to the device. A conversion records what it chose
// beyond the recipe itself (llm.WriteBuild before its mark). nil for an export of no model of
// the definitions, or no recipe.
func buildOf(export string) *llm.Build {
	m, ok := builtModel(export)
	if !ok {
		return nil
	}
	f, err := recipe.Get()
	if err != nil {
		return nil
	}
	by := cmp.Or(m.Recipe, m.Name)
	if f.AppleVersion(by) == 0 {
		return nil
	}
	b := &llm.Build{}
	for k, v := range f.ConvertOf(by) {
		b.SetConvert(k, v)
	}
	b.Prebuilt = prebuiltOf(f.AppleOf(by), export)
	b.Slot = slotOf(m, export)
	return b
}

// prebuiltOf is the prebuilt programs of export a's recipe takes: its archs when it has
// apple.prebuilt (none taken else), and by arch the programs of the export its rules leave to
// the device (Apple.Left).
func prebuiltOf(a recipe.Apple, export string) *llm.BuildPrebuilt {
	if !a.Prebuilt || len(a.Archs) == 0 {
		return nil
	}
	p := &llm.BuildPrebuilt{Archs: slices.Clone(a.Archs)}
	assets, _ := coreai.Assets([]string{export})
	name := filepath.Base(export)
	for _, arch := range a.Archs {
		for _, dir := range assets {
			program := strings.TrimSuffix(filepath.Base(dir), ".aimodel")
			if _, left := a.Left(name, program, arch); left {
				if p.Device == nil {
					p.Device = map[string][]string{}
				}
				p.Device[arch] = append(p.Device[arch], program)
			}
		}
	}
	for arch := range maps.Keys(p.Device) {
		slices.Sort(p.Device[arch])
		p.Device[arch] = slices.Compact(p.Device[arch])
	}
	return p
}
