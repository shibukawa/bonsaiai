package ai

import (
	"slices"
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/airole"
	"github.com/shibukawa/bonsaiai/internal/catalog"
)

// TestPinnedExport: an export the definitions pin for a model by name beside its own is found
// by that name, and the model made of it is the same for "models prepare" and for the command
// that runs it (their Definitions' IDs), so that the run finds what was prepared.
func TestPinnedExport(t *testing.T) {
	cat := &Catalog{Models: []ModelInfo{
		{Name: "DA3-SMALL", Kind: "depth", Exports: []string{"da3-small-mv3.amd-npu2", "da3-small.amd-npu2"}},
		{Name: "DA3-SMALL+1234abcd", Kind: "depth", Defined: true, Exports: []string{"da3-small-mv3.amd-npu2"}},
		{Name: "LFM3-1.7B", Kind: "chat", Exports: []string{"LFM3-1.7B.amd-npu2-q4"}},
	}}
	m, export, ok := cat.PinnedExport("DA3-Small-MV3.amd-npu2")
	if !ok || m.Name != "DA3-SMALL" || export != "da3-small-mv3.amd-npu2" {
		t.Errorf("an export by its name: %q of %q, %v", export, m.Name, ok)
	}
	if _, _, ok := cat.PinnedExport("DA3-SMALL"); ok {
		t.Error("a model's name is not an export's")
	}
	if _, _, ok := cat.PinnedExport("da3-base-mv3.amd-npu2"); ok {
		t.Error("an export the definitions do not pin was found")
	}

	d := PinnedExport("DA3-SMALL", "da3-small-mv3.amd-npu2")
	// what a command's flags make of it (cmd/bonsaiai-image: Extends, Device, Settings, Programs)
	same := Definition{Extends: "DA3-SMALL", Settings: map[string]string{ExportSetting: "da3-small-mv3.amd-npu2"}}
	if d.ID() != same.ID() || !strings.HasPrefix(d.ID(), "DA3-SMALL+") {
		t.Errorf("the model of the export: %s, a command's %s", d.ID(), same.ID())
	}
	if other := PinnedExport("DA3-SMALL", "da3-small.amd-npu2"); other.ID() == d.ID() {
		t.Errorf("two exports make one model %s", d.ID())
	}

	// "models prepare NAME": the uses of the model's roles that take an export by name
	depth := catalog.Model{Name: "DA3-SMALL", Kind: catalog.KindDepth}
	var want []string
	for _, r := range airole.Every(depth) {
		if r.NamedExports {
			want = append(want, r.Name+":"+d.ID())
		}
	}
	t.Logf("the uses of the roles linked that take an export by name: %v", want)
	out := NewApp("test")
	err := exportUses(out, cat, "da3-small-mv3.amd-npu2")
	var got []string
	for _, r := range out.reqs {
		got = append(got, r.key())
	}
	if len(want) == 0 {
		// no package of depth models is linked: the export is of no role here
		if err == nil || !strings.Contains(err.Error(), "bonsaiai models prepare DA3-SMALL") {
			t.Errorf("an export of no role: %v", err)
		}
	} else if err != nil || !slices.Equal(got, want) || len(out.Store.Definitions) != 1 || out.Store.Definitions[0].ID() != d.ID() {
		t.Errorf("the uses of the export: %v (%v), want %v; definitions %v", got, err, want, out.Store.Definitions)
	}
	// an export of a model whose roles run it by the model's name alone
	if err := exportUses(NewApp("test"), cat, "LFM3-1.7B.amd-npu2-q4"); err == nil || !strings.Contains(err.Error(), "is an export of LFM3-1.7B") {
		t.Errorf("a chat model's export: %v", err)
	}
	if err := exportUses(NewApp("test"), cat, "no-such-thing"); err == nil || !strings.Contains(err.Error(), `no model "no-such-thing"`) {
		t.Errorf("a name of nothing: %v", err)
	}
}
