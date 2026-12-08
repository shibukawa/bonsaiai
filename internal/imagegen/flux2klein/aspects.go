package flux2klein

import (
	"fmt"

	"github.com/shibukawa/bonsaiai/internal/backend/amd"
	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/imagegen/aspect"
)

// NPUGeneration is the generation of this machine's NPU of vendor as models.yaml names it: the
// chip on Apple, xdna1 or xdna2 on AMD, "" when it is not known (the default sizes then).
func NPUGeneration(vendor string) string {
	switch vendor {
	case "apple":
		return chat.Chip()
	case "amd":
		return amd.Generation()
	}
	return ""
}

// NPUAspects are the picture sizes of m's export for vendor's NPU on generation gen: models.yaml
// npu's sizes, with the generation's overrides, by their aspect ratios' names, in the exports'
// order (aspect.Sorted: the eight of aspect.All first, then a model's others, 1:2 or 21:9).
func NPUAspects(m chat.Model, vendor, gen string) ([]aspect.Aspect, error) {
	spec, ok := m.NPU[vendor]
	if !ok {
		return nil, fmt.Errorf("%s has no %s sizes in models.yaml (npu)", m.Name, vendor)
	}
	out := aspect.Sorted(spec.SizesOn(gen))
	if len(out) == 0 {
		return nil, fmt.Errorf("%s has no %s sizes in models.yaml (npu)", m.Name, vendor)
	}
	return out, nil
}
