package flux3klein

import (
	"context"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime/debug"
	"time"

	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/imagegen/imageslot"
	"github.com/shibukawa/bonsaiai/internal/llm"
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

// Prepare makes FLUX.3 klein ready in s.Dir for Apple's Neural Engine: it downloads the checkpoint
// files that are missing, converts the export that is missing and returns its directory.
// NAME.done, written last, says an export is whole; one cut off is converted again. The export
// is the one models.yaml pins for s.Slot; the recipe and the statistics are read only to convert
// one (none pinned, or the pinned one in no source), which records what it was made with in its
// build.json.
func Prepare(ctx context.Context, s Setup) (string, error) {
	log := s.Log
	if log == nil {
		log = io.Discard
	}
	var o ConvertOptions
	name, pinned, err := imageslot.ExportName(ctx, s.Dir, s.Slot, func() (string, error) {
		var err error
		o, err = buildSetup(ctx, s, log)
		return ExportName(s.Name, o), err
	})
	if err != nil {
		return "", err
	}
	out := filepath.Join(s.Dir, name)
	if llm.FetchExport(ctx, out, out+".done") { // here, or from the shared layers
		return out, nil
	}
	if pinned {
		// the pinned export is in no source: converted here, as a build names it (the recipe's,
		// the statistics')
		if o, err = buildSetup(ctx, s, log); err != nil {
			return "", err
		}
		out = filepath.Join(s.Dir, ExportName(s.Name, o))
		if llm.FetchExport(ctx, out, out+".done") {
			return out, nil
		}
	}
	want, err := chat.RepoFiles(ctx, s.Name, "coreai")
	if err != nil {
		return "", err
	}
	if err := chat.FetchFiles(ctx, want, log); err != nil {
		return "", err
	}
	if err := llm.MayConvert(ctx, out); err != nil {
		return "", err
	}
	if err := ctx.Err(); err != nil {
		return "", err
	}
	if err := os.MkdirAll(s.Dir, 0o755); err != nil {
		return "", err
	}
	if err := os.RemoveAll(out); err != nil {
		return "", err
	}
	if o.Stats == "" {
		fmt.Fprintf(log, "models.yaml defines no activation statistics of %s (with: %s): the DiT's lut8 tables are spaced evenly, which loses fine detail; see docs/design/README.md (FLUX.3 klein)\n",
			s.Name, chat.CalibrationRole)
	}
	fmt.Fprintf(log, "converting %s (Qwen3-VL %s, DiT %s): several minutes; the first load then compiles the programs for the NPU\n",
		filepath.Base(out), o.TextFormat, o.DitFormat)
	t0 := time.Now()
	// the model the build record is of (its slot): the family's folder names none (llm.Starting)
	if llm.Starting != nil {
		llm.Starting(ctx, out)
	}
	if err := Convert(chat.RepoDir(s.Repo), out, o, log); err != nil {
		return "", err
	}
	fmt.Fprintf(log, "converted in %s\n", time.Since(t0).Round(time.Second))
	debug.FreeOSMemory()
	if err := recordBuild(out, o); err != nil {
		return "", err
	}
	if err := cache.WriteDone(out+".done", out); err != nil {
		return "", err
	}
	llm.ShareExport(ctx, out)
	return out, nil
}
