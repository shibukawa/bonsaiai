package anima

import (
	"context"
	"path/filepath"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/imagegen/aspect"
	"github.com/shibukawa/bonsaiai/internal/imagegen/imageslot"
	"github.com/shibukawa/bonsaiai/internal/llm"
)

// The exports' names: by the slot models.yaml pins for a Core AI export
// (docs/design/self-contained-exports.md), else as a build does; and what a build records in a
// Core AI export's build.json.

// exportName is the name of s's export in s.Dir and whether models.yaml pins it (s.Slot, a Core
// AI export's), else the name a build gives it (buildOptions).
func exportName(ctx context.Context, s Setup) (string, bool, error) {
	build := func() (string, error) {
		o, err := buildOptions(s)
		if err != nil {
			return "", err
		}
		return ExportName(o), nil
	}
	if s.Backend != llm.BackendCoreAI {
		name, err := build()
		return name, false, err
	}
	return imageslot.ExportName(ctx, s.Dir, s.Slot, build)
}

// fillRecipe is FromRecipe (recipe.go sets it: the recipe's values are in its fingerprint, not in
// the conversion's code hash).
var fillRecipe func(name string, o *ConvertOptions) error

// buildOptions are s's options as a build converts them: a Core AI export's what they leave out
// from the recipe of model s.Name (FromRecipe; the build path alone reads it), and the code's
// defaults (Formats, DefaultGroup) for the rest.
func buildOptions(s Setup) (ConvertOptions, error) {
	o := s.ConvertOptions
	o.Only = nil
	if o.Backend == llm.BackendCoreAI && s.Name != "" && fillRecipe != nil {
		if err := fillRecipe(s.Name, &o); err != nil {
			return o, err
		}
	}
	text, dit := Formats(o.Backend)
	if o.TextFormat == "" {
		o.TextFormat = text
	}
	if o.DitFormat == "" {
		o.DitFormat = dit
	}
	if o.Group <= 0 {
		o.Group = DefaultGroup(o.Backend, o.Width, o.Height)
	}
	return o, nil
}

// recordBuild records in the build record of the Core AI export out (llm.AddBuild, before its
// mark) what it was converted with beyond the recipe: its parts' formats and the per-tensor rules
// (a setting may name others), its programs' groups and chunks, and the diffusion model's file.
func recordBuild(out string, o ConvertOptions) error {
	if o.Backend != llm.BackendCoreAI {
		return nil
	}
	return llm.AddBuild(out, func(b *llm.Build) {
		b.SetConvert("text_format", o.TextFormat)
		b.SetConvert("dit_format", o.DitFormat)
		b.SetConvert("group", o.Group)
		if o.QChunk > 0 {
			b.SetConvert("qchunk", o.QChunk)
		}
		if len(o.FormatFor) > 0 {
			b.SetConvert("format_for", o.FormatFor)
		}
		b.SetConvert("dit", o.Dit)
		b.Parts = map[string]llm.BuildPart{"text": {Format: o.TextFormat}, "dit": {Format: o.DitFormat}}
	})
}

// AppleSetup is the Setup of model m's Core AI export of every aspect ratio (the weights once,
// new-model-checklist.md 11.4) in dir, as bonsaiai-image generate makes it: o's options (a
// setting's) over the model's, the rest the recipe's when it is converted. Its Slot is the
// export's (imageslot.Image) when o names nothing of its own (formats, groups, chunks, the
// diffusion model): the export models.yaml pins for it is taken.
func AppleSetup(m chat.Model, dir string, o ConvertOptions) Setup {
	own := o.TextFormat != "" || o.DitFormat != "" || o.Group > 0 || o.QChunk > 0 || o.FormatFor != nil || (o.Dit != "" && o.Dit != m.File)
	o.Backend = llm.BackendCoreAI
	if o.Width == 0 || o.Height == 0 {
		o.Width, o.Height = 1024, 1024
	}
	if o.Dit == "" {
		o.Dit = m.File
	}
	if o.Repo == "" {
		o.Repo = m.Source()
	}
	if o.Diffusers == "" {
		o.Diffusers = m.With["diffusers"]
	}
	o.Sizes = aspect.SizesOf(AspectsOf(m, "apple"))
	s := Setup{Dir: dir, Name: m.Name, ConvertOptions: o}
	if !own {
		s.Slot = imageslot.Apple(m, imageslot.Image, "")
	}
	return s
}

func init() {
	// Anima's Core AI export by slot, as a build names it: every aspect ratio, of the model's
	// diffusion model (models.yaml file)
	chat.RegisterSlots(chat.KindImage, func(ctx context.Context, m chat.Model, chip string) (map[string]string, error) {
		if !strings.HasPrefix(m.Family, "anima") || m.File == "" {
			return nil, nil
		}
		s := AppleSetup(m, filepath.Join(chat.ModelsDir(), "Anima"), ConvertOptions{})
		o, err := buildOptions(s)
		if err != nil {
			return nil, err
		}
		return map[string]string{s.Slot: ExportName(o)}, nil
	})
}

// AspectsOf are the sizes the exports of model m are made for on vendor's NPU (amd, apple, intel):
// models.yaml npu.VENDOR.sizes, else those of any vendor it gives, else Aspects, in the exports'
// order (aspect.Sorted). A size of another aspect ratio (1:2) is a line of models.yaml.
func AspectsOf(m chat.Model, vendor string) []aspect.Aspect {
	if spec, ok := m.NPU[vendor]; ok && len(spec.Sizes) > 0 {
		return aspect.Sorted(spec.Sizes)
	}
	for _, v := range chat.NPUVendors {
		if spec, ok := m.NPU[v]; ok && len(spec.Sizes) > 0 {
			return aspect.Sorted(spec.Sizes)
		}
	}
	return aspect.All
}
