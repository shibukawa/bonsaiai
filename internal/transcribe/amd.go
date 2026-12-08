package transcribe

import (
	"context"
	"fmt"
	"io"
	"path/filepath"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/chat"
)

// AMDTool is the IRON exporter of Whisper (tools/amd, built into bonsaiai); CohereAMDTool
// Cohere Transcribe's. A model's is its recipe's script (AMDToolOf).
const (
	AMDTool       = "iron_whisper.py"
	CohereAMDTool = "iron_cohere_asr.py"
)

// AMDToolOf is the exporter of model m's export for AMD's NPU: CohereAMDTool for Cohere
// Transcribe (models.yaml's family cohere-transcribe, or a checkpoint of CohereLabs'
// cohere-transcribe repositories), else Whisper's AMDTool. Told from the definitions, not the
// recipe, which a run does not read (docs/design/self-contained-exports.md); the recipe's script
// is the same (internal/prep's TestAMDRecipes, and RunAMDRecipe refuses another).
func AMDToolOf(m chat.Model) string {
	if m.Family == cohereFamily || strings.HasPrefix(m.Repo, "CohereLabs/cohere-transcribe") {
		return CohereAMDTool
	}
	return AMDTool
}

// cohereFamily is Cohere Transcribe's family in models.yaml.
const cohereFamily = "cohere-transcribe"

// AMDExportVersion is the version of PrepareAMD's exports (a key of the shared layers:
// chat.PinnedRecipe), raised by hand when what PrepareAMD passes AMDTool changes.
const AMDExportVersion = 1

// AMDFiles are the repository's files AMDTool and CohereAMDTool read.
var AMDFiles = []string{"config.json", "generation_config.json", "tokenizer.json", "model.safetensors"}

// AMDExportName is the name of the export for AMD's NPU: NAME.amd-npu2 in lower case.
func AMDExportName(name string) string { return strings.ToLower(name) + ".amd-npu2" }

// AMDRecipe is what PrepareAMD's export of m is made from (a key of the shared layers); nil when
// the definitions pin none of m's files.
func AMDRecipe(m chat.Model) map[string]string {
	return chat.PinnedRecipe(m, AMDToolOf(m), AMDExportVersion)
}

// PrepareAMD makes the export of Whisper or Cohere Transcribe (m, its exporter AMDToolOf) for
// AMD's NPU ready and returns its directory: the export (AMDExportName) here
// (cache.ExportRoots; one made by hand goes in the sources written back to), else from the
// shared layers, else it downloads the checkpoint and exports it with IRON in IRON's environment
// (chat.IRONEnv) into the cache's entries/amd-xdna2, and puts it in the sources written back to.
func PrepareAMD(ctx context.Context, m chat.Model, log io.Writer) (string, error) {
	if log == nil {
		log = io.Discard
	}
	name := AMDExportName(m.Name)
	if d := cache.FindExport(name, IsIronExport); d != "" {
		chat.ShareMadeByHand(m, d, log)
		return d, nil
	}
	// the export models.yaml pins, by its name and pin: no recipe read (the recipe's below only
	// when no source has it, docs/design/self-contained-exports.md)
	if d, err := chat.AMDPinned(ctx, m, name, IsIronExport, log); err != nil {
		return "", err
	} else if d != "" {
		return d, nil
	}
	tool := AMDToolOf(m)
	out := filepath.Join(chat.AMDRoot(), name)
	imported := []chat.SharedRecipe{{Kind: chat.ImportKind, Recipe: chat.ImportedRecipe(m, cache.AMDTarget, name)}}
	err := chat.SharedExportOr(ctx, chat.ExportKind(tool), AMDRecipe(m), imported, out, log, func() error {
		python, err := chat.IRONPython(ctx)
		if err != nil {
			return fmt.Errorf("%s has no export for AMD's NPU here (%s) or in the sources, and making one needs IRON (amd/IRON with mlir-aie and Peano, Python 3.12): %w. Install it as INSTALL_AMD.md says and set %s to its virtual environment or to a script that sets it up, or put an export made elsewhere in a source (bonsaiai-dev sources import)",
				m.Name, out, err, chat.IRONEnv)
		}
		fmt.Fprintf(log, "%s: no export for AMD's NPU here or in the sources; downloading the checkpoint and exporting it with IRON (about a minute once IRON's kernels are built)\n", m.Name)
		want := make([]chat.File, len(AMDFiles))
		for i, f := range AMDFiles {
			want[i] = chat.File{Repo: m.Repo, Name: f}
		}
		if err := chat.FetchFiles(ctx, want, log); err != nil {
			return err
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		return chat.RunAMDRecipe(ctx, python, m, chat.InVar(chat.RepoDir(m.Repo)), out, log, tool)
	})
	if err != nil {
		return "", err
	}
	if !IsIronExport(out) {
		return "", fmt.Errorf("transcribe: %s is no whole export of %s", out, tool)
	}
	return out, nil
}
