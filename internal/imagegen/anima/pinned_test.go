package anima

import (
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/chat"
)

// TestFilesPinned checks that models.yaml pins the sha256 of every file Prepare downloads for each
// Anima of the catalog, so that a download with flipped bits is caught (chat.Fetch checks them).
func TestFilesPinned(t *testing.T) {
	if err := chat.LoadModels(nil, false, nil); err != nil {
		t.Fatal(err)
	}
	n := 0
	for _, m := range chat.Catalog {
		if m.Kind != chat.KindImage || !strings.HasPrefix(m.Family, "anima") {
			continue
		}
		n++
		if m.File == "" {
			t.Errorf("%s: no file", m.Name)
		}
		if m.With["diffusers"] == "" {
			t.Errorf("%s: no with diffusers", m.Name)
		}
		for _, f := range Files(ConvertOptions{Dit: m.File, Repo: m.Source(), Diffusers: m.With["diffusers"]}) {
			if _, ok := chat.Pinned(f.Repo, f.Name); !ok {
				t.Errorf("%s: %s of %s is not pinned", m.Name, f.Name, f.Repo)
			}
		}
	}
	if n == 0 {
		t.Fatal("no Anima in the catalog")
	}
}
