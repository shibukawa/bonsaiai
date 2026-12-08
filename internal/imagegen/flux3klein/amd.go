package flux3klein

import (
	"context"
	"io"

	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/imagegen/exportprep"
)

// AMDTool is the IRON exporter of FLUX.3 klein (tools/amd, built into bonsaiai).
const AMDTool = "iron_flux3klein.py"

// AMDExportVersion is the version of PrepareAMD's exports (a key of the shared layers:
// chat.PinnedRecipe), raised by hand when what PrepareAMD passes AMDTool changes.
const AMDExportVersion = 2

// amdExport is FLUX.3 klein's export for AMD's NPU of every size its caller gives (models.yaml npu.amd's
// eight; the first's graphs hold the banks). An export of its name here that lacks a size asked
// for (the one of 1024 x 1024 and 512 x 512 alone before, docs/design/image-amd.md) is replaced.
// Took: IRON's kernels built already, as FLUX.2 klein's export leaves them (their first build
// takes longer).
var amdExport = exportprep.AMD{
	Label: "FLUX.3 klein", Pkg: "flux3klein",
	Tool: AMDTool, Version: AMDExportVersion,
	Took:     "about 11 minutes once IRON's kernels are built",
	IsExport: IsIronExport, Sizes: IronSizes,
	Replace: true,
}

// AMDExportName is the name of the export for AMD's NPU of every size its caller gives
// (exportprep.ExportName).
func AMDExportName(name string) string { return exportprep.ExportName(name) }

// AMDRecipe is what PrepareAMD's export of m at sizes is made from (a key of the shared layers):
// chat.PinnedRecipe and the exporter's arguments. nil when the definitions pin none of m's files.
func AMDRecipe(m chat.Model, sizes [][2]int) map[string]string { return amdExport.Recipe(m, sizes) }

// PrepareAMD makes an export of FLUX.3 klein (m) for AMD's NPU of every size of sizes that draws
// pictures of w x h ready and returns its directory (exportprep.AMD.Prepare).
func PrepareAMD(ctx context.Context, m chat.Model, sizes [][2]int, w, h int, log io.Writer) (string, error) {
	return amdExport.Prepare(ctx, m, sizes, w, h, log)
}
