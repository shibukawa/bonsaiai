package flux2klein

import (
	"context"
	"path/filepath"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/imagegen/imageslot"
	"github.com/shibukawa/bonsaiai/internal/llm"
)

// The exports' names: by the slot models.yaml pins (docs/design/self-contained-exports.md), else
// from the recipe as a build does; and what a build records in the export's build.json.

// SlotDevice is the part of the slot (imageslot.Apple) of the DeviceExport beside the export of
// every size and edit (imageslot.Image).
const SlotDevice = "device"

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
// model s.Name (FromRecipe). Only the build path reads the recipe.
func buildOptions(s Setup) (ConvertOptions, error) {
	o := s.ConvertOptions
	o.Only = nil
	if err := o.FromRecipe(s.Name); err != nil {
		return o, err
	}
	o.defaults()
	return o, nil
}

// exportOptions are s's options as the export out was made with them: its formats and groups
// from its build record (build.json), else its manifest's, the recipe's for the rest (an export
// of before build.json). PrepareDevice converts the DeviceExport of out with them, which writes
// out's manifest again as it is.
func exportOptions(s Setup, out string) (ConvertOptions, error) {
	o := s.ConvertOptions
	o.Only = nil
	if b, err := llm.ReadBuildOf(out); err == nil {
		if f := b.String("text_format"); f != "" {
			o.TextFormat = f
		}
		if f := b.String("dit_format"); f != "" {
			o.DitFormat = f
		}
		for key, p := range map[string]*int{"text_group": &o.TextGroup, "double_group": &o.DoubleGroup, "single_group": &o.SingleGroup} {
			if n, ok := b.Int(key); ok && n > 0 {
				*p = n
			}
		}
	} else if m, err := ReadProgramManifest(out); err == nil {
		if f := m.Formats["text"]; f != "" {
			o.TextFormat = f
		}
		if f := m.Formats["dit"]; f != "" {
			o.DitFormat = f
		}
		if m.Dit.DoubleGroup > 0 {
			o.DoubleGroup = m.Dit.DoubleGroup
		}
		if m.Dit.SingleGroup > 0 {
			o.SingleGroup = m.Dit.SingleGroup
		}
	}
	if err := o.FromRecipe(s.Name); err != nil {
		return o, err
	}
	o.defaults()
	return o, nil
}

// recordBuild records in the build record of the export out (llm.AddBuild, before its mark) what
// it was converted with beyond the recipe: its parts' formats (a setting or models.yaml npu.apple
// may name others) and its programs' groups. device marks a DeviceExport, whose programs are all
// compiled on the device (coreai.LeftToDevice): no prebuilt is taken of it.
func recordBuild(out string, o ConvertOptions, device bool) error {
	return llm.AddBuild(out, func(b *llm.Build) {
		b.SetConvert("text_format", o.TextFormat)
		b.SetConvert("dit_format", o.DitFormat)
		b.SetConvert("text_group", o.TextGroup)
		b.SetConvert("double_group", o.DoubleGroup)
		b.SetConvert("single_group", o.SingleGroup)
		b.Parts = map[string]llm.BuildPart{"text": {Format: o.TextFormat}, "dit": {Format: o.DitFormat}}
		if device {
			b.Prebuilt = &llm.BuildPrebuilt{}
		}
	})
}

// AppleSlotSetup is the Setup of model m's Core AI export on Apple's chip gen (chat.Chip),
// drawing at its first size: every size and edit of models.yaml npu.apple in one export, in its
// formats unless text or dit name others (a setting), in dir. Its Slot is the export's when
// neither does (imageslot.Apple): the export models.yaml pins for it is taken.
func AppleSlotSetup(m chat.Model, gen, dir, text, dit string) (Setup, error) {
	as, err := NPUAspects(m, "apple", gen)
	if err != nil {
		return Setup{}, err
	}
	o, err := AppleOptions(m, gen, as[0].Width, as[0].Height, text, dit)
	if err != nil {
		return Setup{}, err
	}
	s := Setup{Dir: dir, Repo: m.Repo, Name: m.Name, ConvertOptions: o}
	if text == "" && dit == "" {
		s.Slot = imageslot.Apple(m, imageslot.Image, gen)
	}
	return s, nil
}

func init() {
	// FLUX.2 klein's Core AI exports by slot, as a build names them: the export of every size and
	// edit of models.yaml npu.apple, and the DeviceExport beside it (made when an edit's step
	// is of PrebuiltKeys keys or more)
	chat.RegisterSlots(chat.KindImage, func(ctx context.Context, m chat.Model, chip string) (map[string]string, error) {
		if !strings.HasPrefix(m.Family, "flux2-klein") {
			return nil, nil
		}
		if _, ok := m.NPU["apple"]; !ok {
			return nil, nil
		}
		s, err := AppleSlotSetup(m, chip, "", "", "")
		if err != nil {
			return nil, err
		}
		o, err := buildOptions(s)
		if err != nil {
			return nil, err
		}
		name := ExportName(s.Name, o)
		return map[string]string{
			imageslot.Apple(m, imageslot.Image, chip): name,
			imageslot.Apple(m, SlotDevice, chip):      filepath.Base(DeviceExport(name)),
		}, nil
	})
}
