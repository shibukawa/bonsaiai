package flux3klein

import (
	"context"
	"io"
	"path/filepath"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/imagegen/aspect"
	"github.com/shibukawa/bonsaiai/internal/imagegen/flux2klein"
	"github.com/shibukawa/bonsaiai/internal/imagegen/imageslot"
	"github.com/shibukawa/bonsaiai/internal/llm"
)

// The export's name: by the slot models.yaml pins (docs/design/self-contained-exports.md), else
// from the recipe and whether models.yaml defines activation statistics ("x2" in the name:
// chat.Calibration) as a build does.

// AppleSlotSetup is the Setup of model m's Core AI export on Apple's chip gen (chat.Chip): every
// size of models.yaml npu.apple in one export, in dir, of formats text and dit when a setting
// names them. Its Slot is the export's when neither does (imageslot.Apple): the export models.yaml
// pins for it is taken.
func AppleSlotSetup(m chat.Model, gen, dir, text, dit string) (Setup, error) {
	as, err := flux2klein.NPUAspects(m, "apple", gen)
	if err != nil {
		return Setup{}, err
	}
	s := Setup{Dir: dir, Repo: m.Repo, Name: m.Name, ConvertOptions: ConvertOptions{Sizes: aspect.SizesOf(as), TextFormat: text, DitFormat: dit}}
	if text == "" && dit == "" {
		s.Slot = imageslot.Apple(m, imageslot.Image, gen)
	}
	return s, nil
}

// ExportPath is where Prepare takes s's export, neither fetched nor converted (airole.Role.Parts),
// and whether models.yaml pins it (s.Slot). Unpinned, the name a build gives it (statsMarked).
func ExportPath(ctx context.Context, s Setup) (string, bool, error) {
	name, pinned, err := imageslot.ExportName(ctx, s.Dir, s.Slot, func() (string, error) {
		o, err := buildOptions(statsMarked(ctx, s.ConvertOptions, s.Name), s.Name)
		if err != nil {
			return "", err
		}
		return ExportName(s.Name, o), nil
	})
	if err != nil {
		return "", false, err
	}
	return filepath.Join(s.Dir, name), pinned, nil
}

// buildOptions are o as a build converts them for model name: what they leave out from its
// recipe (FromRecipe). Only the build path reads the recipe.
func buildOptions(o ConvertOptions, name string) (ConvertOptions, error) {
	if err := o.FromRecipe(name); err != nil {
		return o, err
	}
	o.defaults()
	return o, nil
}

// buildSetup is s's options as a build converts them: the activation statistics models.yaml
// defines (chat.FetchCalibration: fetched from the sources; options naming a file of their own
// take it) and the recipe's values.
func buildSetup(ctx context.Context, s Setup, log io.Writer) (ConvertOptions, error) {
	o := s.ConvertOptions
	if o.Stats == "" {
		p, err := chat.FetchCalibration(ctx, s.Name)
		if err != nil {
			return o, err
		}
		o.Stats = p
	}
	return buildOptions(o, s.Name)
}

// statsMarked is o with a mark of statistics when models.yaml defines them for model name and o
// names none: what names an export ("x2") as a build makes it, without fetching them.
func statsMarked(ctx context.Context, o ConvertOptions, name string) ConvertOptions {
	if _, _, _, ok := chat.Calibration(ctx, name); ok && o.Stats == "" {
		o.Stats = chat.CalibrationRole
	}
	return o
}

// recordBuild records in the build record of the export out (llm.AddBuild, before its mark) what
// it was converted with beyond the recipe: its parts' formats (a setting may name others), its
// programs' groups and whether the DiT's tables are fitted to the activations (StatsFile).
func recordBuild(out string, o ConvertOptions) error {
	return llm.AddBuild(out, func(b *llm.Build) {
		b.SetConvert("text_format", o.TextFormat)
		b.SetConvert("dit_format", o.DitFormat)
		b.SetConvert("text_group", o.TextGroup)
		b.SetConvert("single_group", o.SingleGroup)
		b.SetConvert("text_rows", o.TextRows)
		b.SetConvert("fitted_tables", o.Stats != "")
		b.Parts = map[string]llm.BuildPart{"text": {Format: o.TextFormat}, "dit": {Format: o.DitFormat}}
	})
}

func init() {
	// FLUX.3 klein's Core AI export by slot, as a build names it: every size of models.yaml
	// npu.apple, its DiT's tables fitted when models.yaml defines statistics (statsMarked)
	chat.RegisterSlots(chat.KindImage, func(ctx context.Context, m chat.Model, chip string) (map[string]string, error) {
		if !strings.HasPrefix(m.Family, "flux3-klein") {
			return nil, nil
		}
		if _, ok := m.NPU["apple"]; !ok {
			return nil, nil
		}
		s, err := AppleSlotSetup(m, chip, filepath.Join(chat.ModelsDir(), "FLUX.3-klein"), "", "")
		if err != nil {
			return nil, err
		}
		o, err := buildOptions(statsMarked(chat.WithModel(ctx, m), s.ConvertOptions, s.Name), s.Name)
		if err != nil {
			return nil, err
		}
		return map[string]string{s.Slot: ExportName(s.Name, o)}, nil
	})
}
