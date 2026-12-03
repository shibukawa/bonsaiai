package prep

import (
	"cmp"
	"fmt"
	"path/filepath"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/airole"
	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/imagegen/anima"
	"github.com/shibukawa/bonsaiai/internal/imagegen/flux2klein"
	"github.com/shibukawa/bonsaiai/internal/imagegen/flux3klein"
	"github.com/shibukawa/bonsaiai/internal/imagegen/ming"
)

// image: the Core AI exports bonsaiai-image generate draws with, of every size it takes (--size):
// FLUX.2 klein one of every size and edit of models.yaml npu.apple and one beside it of the edits
// of 1024, Anima one of every aspect, FLUX.3 klein one of every size of models.yaml npu.apple.
func init() {
	Register(&Preparer{Name: "image", Kinds: []chat.Kind{chat.KindImage}, Prepare: coreAIOnly(func(e airole.PrepareEnv, f *airole.Files) error {
		m := e.Model
		ctx := chat.WithModel(e.Ctx, m)
		switch {
		case strings.HasPrefix(m.Family, "flux2-klein"):
			// every size and edit of models.yaml npu.apple in one export (the weights once), as
			// bonsaiai-image generate makes it (the one pinned for its slot), and the export beside it
			// of the edits of a reference of 1024 (flux2klein.DeviceExport)
			setup, err := flux2klein.AppleSlotSetup(m, flux2klein.NPUGeneration("apple"), filepath.Join(chat.ModelsDir(), "FLUX.2-klein"), "", "")
			if err != nil {
				return err
			}
			setup.Log = e.Log
			dir, err := flux2klein.Prepare(ctx, setup)
			if err != nil {
				return err
			}
			dd, err := flux2klein.PrepareDevice(ctx, setup)
			if err != nil {
				return fmt.Errorf("the edits of 1024: %w", err)
			}
			f.Set("export", dir)
			if dd != "" {
				f.Set("device", dd)
			}
		case strings.HasPrefix(m.Family, "flux3-klein"):
			s, err := flux3klein.AppleSlotSetup(m, flux2klein.NPUGeneration("apple"), filepath.Join(chat.ModelsDir(), "FLUX.3-klein"), "", "")
			if err != nil {
				return err
			}
			s.Log = e.Log
			dir, err := flux3klein.Prepare(ctx, s)
			if err != nil {
				return err
			}
			f.Set("export", dir)
		case strings.HasPrefix(m.Family, "ming-image"):
			// every size and edit of models.yaml npu.apple in one export, as bonsaiai-image generate
			// makes it (the one pinned for its slot)
			s, err := ming.AppleSlotSetup(m, flux2klein.NPUGeneration("apple"), filepath.Join(chat.ModelsDir(), "Ming-Image"), "")
			if err != nil {
				return err
			}
			s.Log = e.Log
			dir, err := ming.Prepare(ctx, s)
			if err != nil {
				return err
			}
			f.Set("export", dir)
		case strings.HasPrefix(m.Family, "anima"):
			// every aspect ratio in one export, as bonsaiai-image generate makes it (the one pinned
			// for its slot; converted, its --size 1:1 and the rest from the recipe)
			s := anima.AppleSetup(m, filepath.Join(chat.ModelsDir(), "Anima"), anima.ConvertOptions{})
			s.Log = e.Log
			dir, err := anima.Prepare(ctx, s)
			if err != nil {
				return err
			}
			f.Set("export", dir)
		default:
			return fmt.Errorf("no image model of bonsaiai-image generate of the family %q", cmp.Or(m.Family, "(none)"))
		}
		return nil
	})})
}
