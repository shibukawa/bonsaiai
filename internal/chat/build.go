package chat

import (
	"cmp"
	"maps"
	"path/filepath"
	"slices"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/backend/coreai"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/recipe"
)

func init() { llm.BuildOf = buildOf }

// buildOf is the Build of a Core AI export made here (llm.BuildOf) as its model's recipe says
// it (docs/design/self-contained-exports.md): the recipe's apple.convert as merged with the
// user's (what the conversion took of it), and the chips whose prebuilt programs of it are
// taken, with the programs each leaves to the device. A conversion records what it chose
// beyond the recipe itself (llm.WriteBuild before its mark). nil for an export of no model of
// the definitions, or no recipe.
func buildOf(export string) *llm.Build {
	m, _, ok := modelOfDir(export)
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
