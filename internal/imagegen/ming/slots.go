package ming

import (
	"context"
	"fmt"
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
// size and edit of models.yaml npu.apple in one export, in dir, of the DiT's format dit when a
// setting names one. Its Slot is the export's when none does (imageslot.Apple): the export
// models.yaml pins for it is taken.
func AppleSlotSetup(m chat.Model, gen, dir, dit string) (Setup, error) {
	as, err := flux2klein.NPUAspects(m, "apple", gen)
	if err != nil {
		return Setup{}, err
	}
	edits, err := AppleEdits(m, gen)
	if err != nil {
		return Setup{}, err
	}
	s := Setup{Dir: dir, Repo: m.Repo, Name: m.Name,
		ConvertOptions: ConvertOptions{Image: ImageOptions{DitFormat: dit, Sizes: aspect.SizesOf(as), Edits: edits}}}
	if dit == "" {
		s.Slot = imageslot.Apple(m, imageslot.Image, gen)
	}
	return s, nil
}

// AppleEdits are the sizes of m's edits on Apple's chip gen (models.yaml npu.apple edits): Ming
// edits from one reference of the picture's size ("1") alone.
func AppleEdits(m chat.Model, gen string) ([][2]int, error) {
	es, err := flux2klein.NPUEdits(m, "apple", gen)
	if err != nil {
		return nil, err
	}
	var out [][2]int
	for _, e := range es {
		if len(e.Refs) != 1 || len(e.Refs[0]) != 1 || e.Refs[0][0] != 1 {
			return nil, fmt.Errorf("%s edits from one reference of the picture's size (\"1\"); models.yaml npu.apple edits names %v at %d x %d", m.Name, e.Refs, e.Width, e.Height)
		}
		out = append(out, [2]int{e.Width, e.Height})
	}
	return out, nil
}

// exportName is the name of s's export in s.Dir and whether models.yaml pins it (s.Slot), else
// the name a build gives it (buildOptions).
func exportName(ctx context.Context, s Setup) (string, bool, error) {
	return imageslot.ExportName(ctx, s.Dir, s.Slot, func() (string, error) {
		o, err := buildOptions(s)
		if err != nil {
			return "", err
		}
		return ExportName(s.Name, o), nil
	})
}

// buildOptions are s's options as a build converts them: what they leave out from the recipe of
// model s.Name (FromRecipe), and a mark of the activation statistics when models.yaml defines them
// and the options name none (chat.CalibrationRole: a build fetches them, Prepare). Only the build
// path reads the recipe.
func buildOptions(s Setup) (ConvertOptions, error) {
	o := s.ConvertOptions
	if err := FromRecipe(s.Name, &o); err != nil {
		return o, err
	}
	if _, _, _, ok := chat.Calibration(context.Background(), s.Name); ok && o.Image.Stats == "" {
		o.Image.Stats = chat.CalibrationRole
	}
	o.defaults()
	return o, nil
}

// recordBuild records in the build record of the export out (llm.AddBuild, before its mark) what
// it was converted with beyond the recipe: its parts' formats (a setting may name the DiT's), its
// programs' groups and whether the DiT's tables are fitted to the activations (chat.Calibration).
func recordBuild(out string, o ConvertOptions) error {
	return llm.AddBuild(out, func(b *llm.Build) {
		set := func(key string, v any, ok bool) {
			if ok {
				b.SetConvert(key, v)
			}
		}
		set("text_format", o.Text.Format, o.Text.Format != "")
		set("experts_format", o.Text.ExpertsFormat, o.Text.ExpertsFormat != "")
		set("experts_group", o.Text.ExpertsGroup, o.Text.ExpertsGroup > 0)
		set("experts_quant", o.Text.ExpertsQuant, o.Text.ExpertsQuant != "")
		set("dit_format", o.Image.DitFormat, o.Image.DitFormat != "")
		set("vae_format", o.Image.VaeFormat, o.Image.VaeFormat != "")
		set("group", o.Image.Group, o.Image.Group > 0)
		set("qchunk", o.Image.QChunk, o.Image.QChunk > 0)
		b.SetConvert("fitted_tables", o.Image.Stats != "")
		b.Parts = map[string]llm.BuildPart{}
		for part, f := range map[string]string{"text": o.Text.Format, "experts": o.Text.ExpertsFormat, "dit": o.Image.DitFormat, "vae": o.Image.VaeFormat} {
			if f != "" {
				b.Parts[part] = llm.BuildPart{Format: f}
			}
		}
	})
}

func init() {
	// Ming-Image's Core AI export by slot, as a build here names it: every size and edit of
	// models.yaml npu.apple, its DiT's tables fitted when the statistics are here
	chat.RegisterSlots(chat.KindImage, func(ctx context.Context, m chat.Model, chip string) (map[string]string, error) {
		if !strings.HasPrefix(m.Family, "ming-image") {
			return nil, nil
		}
		if _, ok := m.NPU["apple"]; !ok {
			return nil, nil
		}
		s, err := AppleSlotSetup(m, chip, filepath.Join(chat.ModelsDir(), "Ming-Image"), "")
		if err != nil {
			return nil, err
		}
		o, err := buildOptions(s)
		if err != nil {
			return nil, err
		}
		return map[string]string{s.Slot: ExportName(s.Name, o)}, nil
	})
}
