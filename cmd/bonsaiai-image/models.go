package main

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strings"

	"github.com/shibukawa/bonsaiai/ai"
	aicli "github.com/shibukawa/bonsaiai/ai/cli"
	"github.com/shibukawa/bonsaiai/ai/cli/konghelper"
	"github.com/shibukawa/bonsaiai/internal/catalog"
)

// acceptLicenses is --accept-license.
var acceptLicenses bool

// yes is --yes: a model that is not here is downloaded without asking.
var yes bool

// expandHome is path with a leading ~ made the home directory.
func expandHome(path string) string {
	if path == "~" || strings.HasPrefix(path, "~/") || strings.HasPrefix(path, "~"+string(filepath.Separator)) {
		home, _ := os.UserHomeDir()
		return filepath.Join(home, path[1:])
	}
	return path
}

// isPath reports whether --model names a directory (an export) rather than a model of the
// definitions: a name with a path separator or a leading . or ~ (./export for one here).
func isPath(name string) bool {
	return strings.ContainsAny(name, `/\`) || strings.HasPrefix(name, ".") || strings.HasPrefix(name, "~")
}

// freeName is the first of base, "stem (2).ext", "stem (3).ext", ... that does not exist and
// is not one of taken (names given out already for this run).
func freeName(base string, taken ...string) string {
	free := func(p string) bool {
		_, err := os.Lstat(p)
		return errors.Is(err, os.ErrNotExist) && !slices.Contains(taken, p)
	}
	if free(base) {
		return base
	}
	ext := filepath.Ext(base)
	stem := strings.TrimSuffix(base, ext)
	for i := 2; ; i++ {
		p := fmt.Sprintf("%s (%d)%s", stem, i, ext)
		if free(p) {
			return p
		}
	}
}

// openFile shows path in the system's viewer (open on macOS, the file's association on
// Windows, xdg-open elsewhere when there is a display). It does not wait for the viewer.
func openFile(path string) error {
	var c *exec.Cmd
	switch runtime.GOOS {
	case "darwin":
		c = exec.Command("open", path)
	case "windows":
		c = exec.Command("rundll32", "url.dll,FileProtocolHandler", path)
	default:
		if os.Getenv("DISPLAY") == "" && os.Getenv("WAYLAND_DISPLAY") == "" {
			return errors.New("no display")
		}
		c = exec.Command("xdg-open", path)
	}
	if err := c.Start(); err != nil {
		return err
	}
	go c.Wait() // xdg-open returns at once; the process may end first
	return nil
}

// required are the models bonsaiai-image runs when none is named: generate's --model
// (main_test checks they agree), which a bare "models prepare" makes ready.
var required = []string{"image"}

// ModelsCmd is "bonsaiai-image models": the required model and every model of the commands
// (models list), made ready ahead of their runs (prepare, download), with the licenses accepted
// by bonsaiai-image's own --accept-license and --yes (flags of every command).
type ModelsCmd struct {
	Brief    ModelsBriefCmd      `cmd:"" default:"withargs" hidden:"" help:"A line a model: the required one and the optional ones, their tags, kinds, downloads and the uses that pick them here; then the commands that follow (the command when none is named)."`
	List     ModelsListCmd       `cmd:"" help:"The required model (what generate runs when none is named: here or not, what it takes to download and compile) and the optional ones: the image, depth, face-detect, pose, detect, ocr, label and segment models of the definitions, their exports and what each use and family picks for a machine's memory."`
	Prepare  ModelsPrepareCmd    `cmd:"" aliases:"compile" help:"Make the models named ready, the required one when none is: take them from the sources, then load each once on this machine's NPU, which compiles its programs; they run without the network after."`
	Download ModelsDownloadCmd   `cmd:"" help:"Take the models named from the sources, the required one when none is, without loading them (no NPU needed); their first run compiles them."`
	Outdated konghelper.Outdated `cmd:"" help:"Which conversions of the cache this BonsaiAI would not take as they are (an earlier version, lowering or commit of what they are made from), of every command's models, and whether the sources hold the current ones. Changes nothing."`
	Update   ModelsUpdateCmd     `cmd:"" help:"Make the outdated conversions current (only those of the models named, when some are): remove them and prepare their models again (from the sources; on a builder, converted where the sources lack them). One the sources do not hold is kept on a machine that is no builder. --yes goes on without asking."`
}

// kinds are the kinds of the models of bonsaiai-image's commands.
var kinds = []catalog.Kind{catalog.KindImage, catalog.KindDepth, catalog.KindFace, catalog.KindPose, catalog.KindDetect, catalog.KindOCR,
	catalog.KindLabel, catalog.KindSegment}

// ModelsBriefCmd is "bonsaiai-image models [KIND]": a line a model, the required one first
// (konghelper.ListBrief), then the commands that follow.
type ModelsBriefCmd struct {
	Kind string `arg:"" optional:"" enum:"image,depth,face-detect,pose,detect,ocr,label,segment," default:"" help:"Only image, depth, face-detect, pose, detect, ocr, label or segment models."`
}

// Run lists the models.
func (c *ModelsBriefCmd) Run(app *ai.App) error {
	cat, err := (ai.Store{}).Catalog()
	if err != nil {
		return err
	}
	ks := []string{c.Kind}
	if c.Kind == "" {
		ks = nil
		for _, k := range kinds {
			ks = append(ks, string(k))
		}
	}
	konghelper.ListBrief(os.Stdout, app, cat, required, ks...)
	return nil
}

// ModelsListCmd is "bonsaiai-image models list [KIND]": the required model as its plan shows it
// (konghelper.ListRequired), then the models of the definitions (models.yaml) of the commands'
// kinds, whether their exports are here, and what each use and family picks for each machine's
// memory.
type ModelsListCmd struct {
	Kind string `arg:"" optional:"" enum:"image,depth,face-detect,pose,detect,ocr,label,segment," default:"" help:"Only image, depth, face-detect, pose, detect, ocr, label or segment models (and not the required one)."`
}

// Run lists the models.
func (c *ModelsListCmd) Run(ctx context.Context, app *ai.App) error {
	// the definitions as ai reads them (its catalog: the built-in, the machine's and the user's)
	cat, err := (ai.Store{}).Catalog()
	if err != nil {
		return err
	}
	if c.Kind != "" {
		listModels(os.Stdout, cat, catalog.Kind(c.Kind))
	} else {
		if err := konghelper.ListRequired(ctx, app, os.Stdout, required...); err != nil {
			return err
		}
		listModels(os.Stdout, cat, kinds...)
	}
	konghelper.Next(os.Stdout, app, false, required...)
	return nil
}

// modelsNamed are ModelsPrepareCmd's and ModelsDownloadCmd's.
type modelsNamed struct {
	Quiet  bool     `short:"q" help:"Only the stages, not the lines of the downloads."`
	Models []string `arg:"" optional:"" name:"model" help:"Models of the definitions (their names, OWNER/NAME, or a use: the model it picks for this machine's memory); the required one when none is named."`
}

func (m modelsNamed) options() aicli.PrepareOptions {
	models := m.Models
	if len(models) == 0 {
		models = required
	}
	return aicli.PrepareOptions{AcceptLicenses: acceptLicenses, Yes: yes, Quiet: m.Quiet, Models: models}
}

// ModelsPrepareCmd is models prepare [MODEL...]
type ModelsPrepareCmd struct{ modelsNamed }

func (c ModelsPrepareCmd) Run(ctx context.Context, app *ai.App) error {
	return aicli.Prepare(ctx, app, c.options())
}

// ModelsDownloadCmd is models download [MODEL...]
type ModelsDownloadCmd struct{ modelsNamed }

func (c ModelsDownloadCmd) Run(ctx context.Context, app *ai.App) error {
	return aicli.Download(ctx, app, c.options())
}

// ModelsUpdateCmd is models update [MODEL...] (konghelper.RunUpdate), with bonsaiai-image's own
// --yes and --accept-license.
type ModelsUpdateCmd struct {
	Models []string `arg:"" optional:"" name:"model" help:"Only these models' conversions (their names in the definitions); every outdated one when none is named."`
	DryRun bool     `short:"n" help:"Show what would be removed and prepared again, and do nothing."`
	Quiet  bool     `short:"q" help:"Only the stages, not the lines of the downloads."`
}

func (c ModelsUpdateCmd) Run(ctx context.Context, app *ai.App) error {
	return konghelper.RunUpdate(ctx, app, konghelper.UpdateOptions{Models: c.Models, DryRun: c.DryRun, Yes: yes, AcceptLicenses: acceptLicenses, Quiet: c.Quiet})
}
