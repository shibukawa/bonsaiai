package flux3klein

import (
	"context"
	"fmt"
	"io"
	"path/filepath"

	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/imagegen/exportprep"
	"github.com/shibukawa/bonsaiai/internal/imagegen/imageslot"
)

// Setup is what Prepare makes ready.
type Setup struct {
	// Dir holds the exports; the checkpoint is the repository's files (chat.RepoDir).
	Dir string
	// Repo is the Hugging Face repository (black-forest-labs/flux-3-image-klein).
	Repo string
	// Name names the export, and is the model of the definitions whose recipe a build converts it
	// by (FromRecipe).
	Name string
	// Slot is the export's slot (imageslot.Apple of imageslot.Image: AppleSlotSetup): the export
	// models.yaml pins for it is taken, of whatever formats and statistics it was made with. ""
	// (options of one's own) names the export as a build does.
	Slot string
	ConvertOptions
	Log io.Writer
}

// Prepare makes FLUX.3 klein ready in s.Dir for Apple's Neural Engine (exportprep.Apple.Prepare):
// the export models.yaml pins for s.Slot, else it downloads the checkpoint files that are missing
// and converts it. The recipe and the statistics are read only to convert one (none pinned, or
// the pinned one in no source), which records what it was made with in its build.json.
func Prepare(ctx context.Context, s Setup) (string, error) {
	var o ConvertOptions
	built := false
	build := func() (string, error) {
		// as a build names it (the recipe's, the statistics')
		if !built {
			var err error
			if o, err = buildSetup(ctx, s, s.Log); err != nil {
				return "", err
			}
			built = true
		}
		return ExportName(s.Name, o), nil
	}
	return exportprep.Apple{
		Dir: s.Dir, Model: s.Name, Log: s.Log,
		Name:  func() (string, bool, error) { return imageslot.ExportName(ctx, s.Dir, s.Slot, build) },
		Build: build,
		Note: func(out string) string {
			n := fmt.Sprintf("converting %s (Qwen3-VL %s, DiT %s): several minutes; the first load then compiles the programs for the NPU",
				filepath.Base(out), o.TextFormat, o.DitFormat)
			if o.Stats == "" {
				n = fmt.Sprintf("models.yaml defines no activation statistics of %s (with: %s): the DiT's lut8 tables are spaced evenly, which loses fine detail; see docs/design/README.md (FLUX.3 klein)\n",
					s.Name, chat.CalibrationRole) + n
			}
			return n
		},
		Convert: func(out string, log io.Writer) error { return Convert(chat.RepoDir(s.Repo), out, o, log) },
		Record:  func(_ context.Context, out string) error { return recordBuild(out, o) },
	}.Prepare(ctx)
}
