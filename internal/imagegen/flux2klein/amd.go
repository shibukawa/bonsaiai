package flux2klein

import (
	"context"
	"io"

	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/imagegen/exportprep"
)

// AMDTool is the IRON exporter of FLUX.2 klein (tools/amd, built into bonsaiai).
const AMDTool = "iron_flux2klein.py"

// AMDExportVersion is the version of PrepareAMD's exports (a key of the shared layers:
// chat.PinnedRecipe), raised by hand when what PrepareAMD passes AMDTool changes.
const AMDExportVersion = 2

// amdExport is FLUX.2 klein's export for AMD's NPU. An export of its name here that lacks a size asked
// for (the one of 16:9 at 1360 x 752 before, docs/design/image-models.md) is replaced. Took: IRON's
// kernel cache empty.
var amdExport = exportprep.AMD{
	Label: "FLUX.2 klein", Pkg: "flux2klein",
	Tool: AMDTool, Version: AMDExportVersion,
	Took: "about 30 minutes", Makes: ", the blocks for up to 4 references too",
	IsExport: isIronExport, Sizes: IronSizes,
	Replace: true,
}

// AMDExportName is the name of the export for AMD's NPU of every size its caller gives
// (exportprep.ExportName).
func AMDExportName(name string) string { return exportprep.ExportName(name) }

// AMDRecipe is what PrepareAMD's export of m at sizes (several: one export of them all, the
// first laid out as an export of its own) is made from (a key of the shared layers):
// chat.PinnedRecipe and the exporter's arguments (AMDTool's defaults otherwise: the blocks for
// every mix of up to 4 references of the picture's size and of half its sides, and the VAE's
// encoders of those sizes). nil when the definitions pin none of m's files.
func AMDRecipe(m chat.Model, sizes ...[2]int) map[string]string { return amdExport.Recipe(m, sizes) }

// PrepareAMD makes an export of FLUX.2 klein (m) for AMD's NPU of every size of sizes that draws
// pictures of w x h ready, as bonsaiai-chat makes its models' (chat.PrepareAMD), and returns its
// directory (exportprep.AMD.Prepare).
func PrepareAMD(ctx context.Context, m chat.Model, sizes [][2]int, w, h int, log io.Writer) (string, error) {
	return amdExport.Prepare(ctx, m, sizes, w, h, log)
}
