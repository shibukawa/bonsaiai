package engine

import (
	"context"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/chat"
)

// Every image model the generator draws on Apple's Neural Engine has its Core AI exports' slots
// (each family's chat.SlotsFunc), on every chip that makes exports of its own and the others, and
// no two of its slots name one export; no two models share an export.
func TestImageSlots(t *testing.T) {
	owner := map[string]string{}
	for _, m := range chat.Catalog {
		if m.Kind != chat.KindImage || familyOf(m) == "" {
			continue
		}
		ctx := chat.WithModel(context.Background(), m)
		if err := chat.CheckSlots(ctx, m); err != nil {
			t.Error(err)
		}
		for _, chip := range append([]string{""}, chat.ExportChips...) {
			slots, err := chat.SlotsOf(ctx, m, chip)
			if err != nil {
				t.Fatalf("%s on %q: %v", m.Name, chip, err)
			}
			if len(slots) == 0 {
				t.Errorf("%s on %q: no slots", m.Name, chip)
			}
			for slot, name := range slots {
				if o, ok := owner[name]; ok && o != m.Name {
					t.Errorf("%s's %s is %s's too (%s)", m.Name, slot, o, name)
				}
				owner[name] = m.Name
			}
		}
	}
}
