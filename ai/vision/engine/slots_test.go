package engine

import (
	"context"
	"github.com/shibukawa/bonsaiai/internal/recipe/recipetest"
	"maps"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/vision/depth"
	"github.com/shibukawa/bonsaiai/internal/vision/face"
	"github.com/shibukawa/bonsaiai/internal/vision/moge"
	"github.com/shibukawa/bonsaiai/internal/vision/ocr"
	"github.com/shibukawa/bonsaiai/internal/vision/segment"
	"github.com/shibukawa/bonsaiai/internal/vision/siglip"
)

// TestVisionSlotPins: each vision role's Core AI export is named by its slot's pin in the
// definitions when they pin one (an export of another format than the recipe's, or of another
// version), and as a build names it from the recipe when they do not; the slots its kind
// registers (chat.SlotsOf) give the build's name for the same slot.
func TestVisionSlotPins(t *testing.T) {
	t.Setenv(cache.RootEnv, t.TempDir())
	models := chat.ModelsDir()
	ocrDet := []int{1, 3, 736, 1280}
	ocrRec := []int{8, 3, ocr.Height, 320}
	for _, c := range []struct {
		model, slot string
		// pinned is the export the definitions pin for slot, built the one a build names
		pinned, built string
		// name is the export's name (EXPORT of converted/MODEL/coreai/EXPORT) a run takes
		name func(ctx context.Context, m chat.Model) (string, error)
	}{
		{"RTMDet-tiny", "640x640", "rtmdet-rtmdet-tiny-coco-r1-lut8-640.coreai", "rtmdet-rtmdet-tiny-coco-r1-fp16-640.coreai",
			func(ctx context.Context, m chat.Model) (string, error) {
				return programExport(detectProgram(ctx, m, m, llm.BackendCoreAI))
			}},
		{"RTMO-s", "640x640", "rtmo-r2-lut8-640.coreai", "rtmo-r2-fp16-640.coreai",
			func(ctx context.Context, m chat.Model) (string, error) {
				return programExport(poseProgram(ctx, m, m, llm.BackendCoreAI))
			}},
		{"EfficientSAM-Ti", "encoder", "efficientsam_ti_encoder-r1-lut8-1024.coreai", "efficientsam_ti_encoder-r1-fp16-1024.coreai",
			func(ctx context.Context, m chat.Model) (string, error) {
				name, _, err := segment.EncoderName(ctx, llm.BackendCoreAI, "efficientsam_ti_encoder.onnx", chat.ModelDir(m))
				return name + ".coreai", err
			}},
		{"PP-OCRv6-small", "det/1280x736", "det-r1-lut8-1280x736.coreai", "det-r1-fp16-1280x736.coreai",
			func(ctx context.Context, m chat.Model) (string, error) {
				stem, _, err := ocr.ProgramStem(ctx, filepath.Join(models, "PP-OCRv6_small_det_onnx"), "det", llm.BackendCoreAI, ocrDet)
				return stem + ".coreai", err
			}},
		{"PP-OCRv6-small", "rec/8x320x48", "rec-r1-lut8-8x320x48.coreai", "rec-r1-fp16-8x320x48.coreai",
			func(ctx context.Context, m chat.Model) (string, error) {
				stem, _, err := ocr.ProgramStem(ctx, filepath.Join(models, "PP-OCRv6_small_rec_onnx"), "rec", llm.BackendCoreAI, ocrRec)
				return stem + ".coreai", err
			}},
		{"YuNet", "640x480", "yunet-r1-lut8-640x480.coreai", "yunet-r1-fp16-640x480.coreai",
			func(ctx context.Context, m chat.Model) (string, error) {
				stem, err := face.ProgramStem(ctx, chat.ModelDir(m), llm.BackendCoreAI, 640, 480)
				return stem + ".coreai", err
			}},
		// no recipe value in these names: the pin's version is taken
		{"siglip2-base-patch16-224", siglip.Slot, "siglip2-base-patch16-224-v9.coreai", "siglip2-base-patch16-224-v1.coreai",
			func(ctx context.Context, m chat.Model) (string, error) {
				return filepath.Base(siglip.ExportDir(ctx, models, m.Name, siglip.FormatCoreAI)), nil
			}},
		{"DA3-SMALL", "504x504", "da3-small-v9.coreai/504x504", "da3-small-v1.coreai/504x504",
			func(ctx context.Context, m chat.Model) (string, error) {
				return filepath.Base(depth.ExportDir(models, m.Name, llm.BackendCoreAI)) + "/504x504", nil
			}},
		{"moge-2-vits", "700x700", "moge-2-vits-v9.coreai/700x700", "moge-2-vits-v2.coreai/700x700",
			func(ctx context.Context, m chat.Model) (string, error) {
				return filepath.Base(moge.ExportDir(models, m.Name, llm.BackendCoreAI)) + "/700x700", nil
			}},
	} {
		t.Run(c.model+"/"+c.slot, func(t *testing.T) {
			m, ok := chat.Lookup(c.model)
			if !ok {
				t.Fatalf("no model %s", c.model)
			}
			m.Slots = nil
			slots, err := chat.SlotsOf(context.Background(), m, "")
			if err != nil {
				t.Fatal(err)
			}
			if slots[c.slot] != c.built {
				t.Errorf("slot %s is %q, not %q (of %v)", c.slot, slots[c.slot], c.built, slices.Sorted(maps.Keys(slots)))
			}
			if err := chat.CheckSlots(context.Background(), m); err != nil {
				t.Error(err)
			}
			use(t, m)
			if got, err := c.name(chat.WithModel(context.Background(), m), m); err != nil || got != c.built {
				t.Errorf("unpinned: %s, %v; want %s", got, err, c.built)
			}
			m.Slots = map[string]map[string]chat.Pin{cache.CoreAITarget: {c.slot: {Export: c.pinned, At: "v4", Digest: "sha256:" + strings.Repeat("0", 64)}}}
			use(t, m)
			recipetest.NoReads(t, c.slot+"'s pinned name", func() {
				if got, err := c.name(chat.WithModel(context.Background(), m), m); err != nil || got != c.pinned {
					t.Errorf("pinned: %s, %v; want %s", got, err, c.pinned)
				}
			})
		})
	}
}

// programExport is the export's name of a program of llm.ProgramPath (NAME.coreai/model.aimodel).
func programExport(path string, err error) (string, error) {
	return filepath.Base(filepath.Dir(path)), err
}

// use makes m the catalog's model of its name for the rest of the test (what a run looks up by
// its name: depth's exports).
func use(t *testing.T, m chat.Model) {
	saved := slices.Clone(chat.Catalog)
	t.Cleanup(func() { chat.Catalog = saved })
	for i := range chat.Catalog {
		if chat.Catalog[i].Name == m.Name {
			chat.Catalog[i] = m
		}
	}
}
