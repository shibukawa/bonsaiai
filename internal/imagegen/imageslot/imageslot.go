// Package imageslot names the Core AI exports of the image models (FLUX.2 klein, FLUX.3 klein,
// Anima, Ming-Image) by their slots (chat.SlotsFunc, docs/design/self-contained-exports.md): a run
// takes the export models.yaml pins for its slot, and computes the name from the recipe only when
// none is pinned (a build). It names exports and writes none: no recipe's apple.code holds it.
package imageslot

import (
	"context"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/llm"
)

// Image is the slot of the export that holds every part of a model and every size it draws
// (the image models' Core AI exports are one export each: docs/design/image-models.md).
const Image = "image"

// Apple is the slot of model m's Core AI export part on Apple's chip gen (chat.Chip; "" for the
// default): part alone, or PART/CHIP when models.yaml npu.apple gives gen sizes or edits of its
// own (generations, generation_edits), which make the chip's export another. A run and a build
// compute it alike, from the definitions alone.
func Apple(m chat.Model, part, gen string) string {
	spec := m.NPU["apple"]
	if gen != "" && (len(spec.ByGen[gen]) > 0 || len(spec.EditsByGen[gen]) > 0) {
		return part + "/" + gen
	}
	return part
}

// ExportName is the name (NAME.coreai, in its folder) of the Core AI export for slot of the model
// ctx is for (chat.WithModel, else the one whose directory holds dir), and whether models.yaml
// pins it: the pinned export's (chat.CoreAIStem), else build's, the name a build computes from
// the recipe. An empty slot (options the definitions do not give: a format a setting asks for,
// sizes of one's own) always builds.
func ExportName(ctx context.Context, dir, slot string, build func() (string, error)) (name string, pinned bool, err error) {
	ext := "." + llm.BackendCoreAI
	if slot == "" {
		name, err = build()
		return name, false, err
	}
	pinned = true
	stem, err := chat.CoreAIStem(ctx, dir, slot, func() (string, error) {
		pinned = false
		n, err := build()
		return strings.TrimSuffix(n, ext), err
	})
	if err != nil {
		return "", false, err
	}
	return stem + ext, pinned, nil
}
