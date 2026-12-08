package ming

import (
	"context"
	"io"

	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/imagegen/exportprep"
)

// AMDTool is the IRON exporter of Ming-Image (tools/amd, built into bonsaiai): the DiT, the VAE and,
// through iron_export_lm.py iron_bailing:Bailing, the text encoder (text/).
const AMDTool = "iron_ming_dit.py"

// AMDExportVersion is the version of PrepareAMD's exports (a key of the shared layers:
// chat.PinnedRecipe), raised by hand when what PrepareAMD passes AMDTool changes.
const AMDExportVersion = 1

// amdExport is Ming-Image's export for AMD's NPU of every size its caller gives.
var amdExport = exportprep.AMD{
	Label: "Ming-Image", Pkg: "ming",
	Tool: AMDTool, Version: AMDExportVersion,
	Took:     "about an hour (the text encoder's 15B experts quantized, the DiT's 15 banks)",
	IsExport: IsIronExport, Sizes: Sizes,
}

// AMDExportName is the name of the export for AMD's NPU of every size its caller gives
// (exportprep.ExportName).
func AMDExportName(name string) string { return exportprep.ExportName(name) }

// AMDRecipe is what PrepareAMD's export of m at sizes is made from (a key of the shared layers).
// nil when the definitions pin none of m's files.
func AMDRecipe(m chat.Model, sizes [][2]int) map[string]string { return amdExport.Recipe(m, sizes) }

// PrepareAMD makes an export of Ming-Image (m) for AMD's NPU of every size of sizes that draws
// pictures of w x h and returns its directory (exportprep.AMD.Prepare).
func PrepareAMD(ctx context.Context, m chat.Model, sizes [][2]int, w, h int, log io.Writer) (string, error) {
	return amdExport.Prepare(ctx, m, sizes, w, h, log)
}
