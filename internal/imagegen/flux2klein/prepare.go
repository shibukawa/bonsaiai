package flux2klein

import (
	"context"
	"fmt"
	"io"
	"os"
	"path/filepath"

	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/imagegen/exportprep"
)

// Setup is what Prepare makes ready.
type Setup struct {
	// Dir holds the exports; the checkpoint is the repository's files (chat.RepoDir).
	Dir string
	// Repo is the Hugging Face repository (black-forest-labs/FLUX.2-klein-4B).
	Repo string
	// Name names the export (FLUX.2-klein-4B), and is the model of the definitions whose recipe a
	// build converts it by (FromRecipe).
	Name string
	// Slot is the export's slot (imageslot.Apple of imageslot.Image: AppleSlotSetup): the export
	// models.yaml pins for it is taken, of whatever formats and groups it was made with. ""
	// (options of one's own) names the export as a build does.
	Slot string
	ConvertOptions
	Log io.Writer
}

// Prepare makes FLUX.2 klein ready in s.Dir for Apple's Neural Engine, as bonsaiai-chat makes its
// models ready (exportprep.Apple.Prepare): the export models.yaml pins for s.Slot, else it
// downloads the checkpoint files that are missing and converts it, with its DeviceExport when it
// has one. The recipe is read only to convert one (none pinned, or the pinned one in no source),
// which records what it was made with in its build.json.
func Prepare(ctx context.Context, s Setup) (string, error) {
	var o ConvertOptions
	return exportprep.Apple{
		Dir: s.Dir, Model: s.Name, Log: s.Log,
		Name: func() (string, bool, error) { return exportName(ctx, s) },
		Build: func() (string, error) {
			// the options and the name a build gives them (the recipe's)
			var err error
			o, err = buildOptions(s)
			return ExportName(s.Name, o), err
		},
		Clear: func(out string) []string { return []string{out, DeviceExport(out)} },
		Note: func(out string) string {
			return fmt.Sprintf("converting %s (%dx%d, Qwen3 %s, DiT %s): a few minutes; the first load then compiles the programs for the NPU",
				filepath.Base(out), o.Width, o.Height, o.TextFormat, o.DitFormat)
		},
		Convert: func(out string, log io.Writer) error { return Convert(chat.RepoDir(s.Repo), out, o, log) },
		Record: func(ctx context.Context, out string) error {
			// the DeviceExport, when the export has one, is whole too (converted with it)
			if dout := DeviceExport(out); fileExists(filepath.Join(dout, "manifest.json")) {
				if err := exportprep.Finish(ctx, dout, func(d string) error { return recordBuild(d, o, true) }); err != nil {
					return err
				}
			}
			return recordBuild(out, o, false)
		},
	}.Prepare(ctx)
}

func fileExists(p string) bool {
	_, err := os.Stat(p)
	return err == nil
}

// fetchCheckpoint downloads the files of model name's repository Convert reads (models.yaml
// files: coreai) that are missing, for the conversion of out (llm.MayConvert: none in a ctx that
// only fetches).
func fetchCheckpoint(ctx context.Context, name, out string, log io.Writer) error {
	want, err := chat.RepoFiles(ctx, name, "coreai")
	if err != nil {
		return err
	}
	return exportprep.FetchCheckpoint(ctx, want, out, log)
}
