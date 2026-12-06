package depth

import (
	"context"
	"fmt"
	"path/filepath"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/llm"
)

// The Core AI exports of the depth models by slot (chat.Slots): a folder of each size in the
// export of Prepare (da3-small-v1.coreai/504x504), its slot the size (504x504). DA3 and MoGe-2 are
// of one kind: MoGe-2's package adds its own (FamilySlots).

// Slot is the slot of the Core AI export of size w x h: the size's folder in the export.
func Slot(w, h int) string { return fmt.Sprintf("%dx%d", w, h) }

// FamilySlots are the slots of the depth models of a family other than DA3's (moge), set by their
// packages: chat.RegisterSlots takes one function for the kind.
var FamilySlots = map[string]chat.SlotsFunc{}

// ExportFolder is the folder (NAME-vN.FORMAT) of the export of Prepare of model name, of
// version, for backend, holding sizes: on Core AI the one models.yaml pins the model's sizes in
// (chat.PinnedExport of a size's Slot: NAME-vN.coreai/504x504), else as a build names it. The
// sizes of an export share its folder: the first size pinned gives it.
func ExportFolder(name string, version int, backend string, sizes [][2]int) string {
	folder := fmt.Sprintf("%s-v%d.%s", strings.ToLower(name), version, ExportFormat(backend))
	if backend != llm.BackendCoreAI {
		return folder
	}
	m, ok := chat.Lookup(name)
	if !ok {
		return folder
	}
	for _, sz := range sizes {
		if p, ok := chat.PinnedExport(m, Slot(sz[0], sz[1])); ok {
			if top, _, ok := strings.Cut(p, "/"); ok && filepath.Ext(top) == ".coreai" {
				return top
			}
		}
	}
	return folder
}

// ExportDir is the export Prepare makes of DA3 name for backend in the models' directory dir
// (dir/NAME/NAME-vN.FORMAT, ExportFolder).
func ExportDir(dir, name, backend string) string {
	return filepath.Join(dir, name, ExportFolder(name, ExportVersion, backend, Sizes))
}

// SizeSlots are the Core AI exports of the sizes of the export folder by slot, as
// chat.SlotsFunc gives them.
func SizeSlots(folder string, sizes [][2]int) map[string]string {
	out := map[string]string{}
	for _, sz := range sizes {
		out[Slot(sz[0], sz[1])] = folder + "/" + Slot(sz[0], sz[1])
	}
	return out
}

func init() {
	chat.RegisterSlots(chat.KindDepth, func(ctx context.Context, m chat.Model, chip string) (map[string]string, error) {
		if f := FamilySlots[m.Family]; f != nil {
			return f(ctx, m, chip)
		}
		// DA3's: as a build names them (no recipe value in their names)
		return SizeSlots(fmt.Sprintf("%s-v%d.coreai", strings.ToLower(m.Name), ExportVersion), Sizes), nil
	})
}
