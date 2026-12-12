package chat

import (
	"context"
	"encoding/json"
	"github.com/shibukawa/bonsaiai/internal/recipe/recipetest"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/llm"
)

// slotModel is a chat model of the definitions as LFM3-1.7B's: no tiers on 8 GB, tier auto from
// 16 GB, and a variant of 32 GB that changes its memory alone; its exports pinned by slot.
func slotModel(pins map[string]Pin) Model {
	return Model{Name: "Slot-Chat", Kind: KindChat, Repo: "owner/slot-chat", Machine: 8, Run: Run{Tier: "none"},
		Variants: map[int]Variant{16: {Run: Run{Tier: "auto"}}, 32: {Memory: PerVendor{"apple": 4}}},
		Slots:    map[string]map[string]Pin{cache.CoreAITarget: pins}}
}

// TestChatForms: a variant that changes how the model runs is a form of its own, one that
// changes its memory alone is the form below it.
func TestChatForms(t *testing.T) {
	var names []string
	for _, f := range chatForms(slotModel(nil), "M2") {
		names = append(names, f.name)
	}
	if !slices.Equal(names, []string{"", "16g"}) {
		t.Errorf("forms %q, want the model's and 16g", names)
	}
}

// TestSlotsOfRun: a run of a form's settings has the slots of the machine's chip (the M2's on an
// M3) and the form; one that sets its own context, tiers or drafts has none, and builds.
func TestSlotsOfRun(t *testing.T) {
	m := slotModel(nil)
	saved := Catalog
	t.Cleanup(func() { Catalog = saved })
	Catalog = []Model{m}
	defer ActAsChip("M3")()
	s, err := formSetup(m, m.On(16).Run)
	if err != nil {
		t.Fatal(err)
	}
	r := slotsOfRun(s, llm.BackendCoreAI)
	if r == nil || r.chip != "M2" || r.form != "16g" {
		t.Fatalf("slots of the 16 GB form: %+v, want M2's of 16g", r)
	}
	if got := modelSlot(r.chip, r.form); got != "chat/M2/16g" {
		t.Errorf("slot %s, want chat/M2/16g", got)
	}
	base, _ := formSetup(m, m.On(8).Run)
	if r := slotsOfRun(base, llm.BackendCoreAI); r == nil || r.form != "" {
		t.Errorf("slots of the model's form: %+v, want form \"\"", r)
	}
	for name, change := range map[string]func(*Setup){
		"context": func(s *Setup) { s.Context = 4096 },
		"tier":    func(s *Setup) { s.Tiers = []int{2048} },
		"draft":   func(s *Setup) { s.Draft = 4 },
		"format":  func(s *Setup) { s.Format = "lut8" },
		"mtp":     func(s *Setup) { s.MTP = MTPOff },
	} {
		o := s
		change(&o)
		if r := slotsOfRun(o, llm.BackendCoreAI); r != nil {
			t.Errorf("a run of its own %s has slots %+v: it must build", name, r)
		}
	}
	if r := slotsOfRun(s, llm.BackendCoreML); r != nil {
		t.Errorf("Core ML has slots %+v", r)
	}
}

// TestSlotsOfChip: a model that runs otherwise on the M1 (Model.Chips) has the M1's form there:
// its format rules in the run's Setup, its side programs in slots of their own (mtp/M1), while
// the M2 and the later chips keep the shared ones; a run of other rules builds.
func TestSlotsOfChip(t *testing.T) {
	m := slotModel(nil)
	m.Chips = map[string]Run{"M1": {Format: "lut6", FormatFor: "mlp.gate_proj=lut4", Prefill: PrefillOff}}
	saved := Catalog
	t.Cleanup(func() { Catalog = saved })
	Catalog = []Model{m}
	undo := ActAsChip("M1")
	s, err := formSetup(m, m.On(16).Run)
	if err != nil {
		t.Fatal(err)
	}
	if s.Format != "lut6" || !slices.Equal(s.FormatFor, []string{"mlp.gate_proj=lut4"}) || s.Prefill != PrefillOff {
		t.Fatalf("the M1's setup: %+v", s)
	}
	r := slotsOfRun(s, llm.BackendCoreAI)
	if r == nil || r.chip != "M1" || r.form != "16g" {
		t.Fatalf("slots on an M1: %+v", r)
	}
	if got := mtpSlot(r.m, r.chip, r.form); got != "mtp/M1/16g" {
		t.Errorf("the M1's mtp slot %s, want mtp/M1/16g", got)
	}
	o := s
	o.FormatFor = []string{"mlp.up_proj=lut4"}
	if r := slotsOfRun(o, llm.BackendCoreAI); r != nil {
		t.Errorf("a run of other format rules has slots %+v: it must build", r)
	}
	undo()
	defer ActAsChip("M3")()
	s2, _ := formSetup(m, m.On(16).Run)
	r2 := slotsOfRun(s2, llm.BackendCoreAI)
	if r2 == nil || r2.chip != "M2" || s2.Format != "" || len(s2.FormatFor) != 0 {
		t.Fatalf("on an M3: %+v %+v", r2, s2)
	}
	if got := mtpSlot(r2.m, r2.chip, r2.form); got != "mtp/16g" {
		t.Errorf("the M2's mtp slot %s, want mtp/16g", got)
	}
}

// writeProgram writes a program's manifest NAME.parts.json in export, as convertShared does.
func writeProgram(t *testing.T, export, name string, seq, cacheLen int, meta map[string]string) string {
	t.Helper()
	man := llm.Manifest{Model: "slot-chat", Format: "lut4", Seq: seq, Cache: cacheLen, Target: "any", Backend: llm.BackendCoreAI,
		Parts: []llm.PartRecord{{Path: "model.part0.aimodel"}}, Meta: meta}
	raw, err := json.Marshal(man)
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(export, name+".parts.json")
	if err := os.WriteFile(path, raw, 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

// TestTakePinned: a run of the form takes the export its slot pins, by the pin's name and with
// the programs its manifests hold, whatever a build would name and convert now (the recipe's
// format lut6 here, the pinned export's lut4, and tiers a build on this chip would not have).
func TestTakePinned(t *testing.T) {
	t.Setenv(cache.RootEnv, t.TempDir())
	pdir := t.TempDir()
	const name = "lfm3-r9-lut4-grouped-rot-p8192-c4096-q8-c4096-q64-last-c262144-q8-c262144-q128-last.coreai"
	export := filepath.Join(pdir, name)
	if err := os.MkdirAll(export, 0o755); err != nil {
		t.Fatal(err)
	}
	meta := map[string]string{llm.MetaParam + llm.RotateParam: "1", llm.MetaParam + "hidden-out": "0"}
	var want [][]string
	for _, tier := range []struct{ cache, read int }{{4096, 64}, {262144, 128}} {
		gen := writeProgram(t, export, "c"+strconv.Itoa(tier.cache)+"-q8", 8, tier.cache, meta)
		read := writeProgram(t, export, "c"+strconv.Itoa(tier.cache)+"-q"+strconv.Itoa(tier.read)+"-last", tier.read, tier.cache, meta)
		want = append(want, []string{gen, read})
	}
	if err := cache.WriteDone(doneFile(export), filepath.Join(export, "c4096-q8.parts.json")); err != nil {
		t.Fatal(err)
	}
	m := slotModel(map[string]Pin{"chat/M2/16g": {Export: name, At: "v1", Digest: "sha256:" + strings.Repeat("0", 64)}})
	defer ActAsChip("M2")()
	r := &runSlots{m: m, chip: "M2", form: "16g"}
	c := Config{Name: m.Name}
	var ok bool
	var err error
	recipetest.NoReads(t, "takePinned", func() {
		ok, err = takePinned(context.Background(), &c, Setup{Format: "lut6"}, nil, nil, pdir, r)
	})
	if err != nil || !ok {
		t.Fatalf("takePinned: %v, %v", ok, err)
	}
	if len(c.Tiers) != len(want) {
		t.Fatalf("tiers %q, want %q", c.Tiers, want)
	}
	for i := range want {
		if !slices.Equal(c.Tiers[i], want[i]) {
			t.Errorf("tier %d: %q, want %q", i, c.Tiers[i], want[i])
		}
	}
	if !slices.Equal(c.Packages, want[1]) || !c.Rotated || c.MTP != nil {
		t.Errorf("packages %q, rotated %v, mtp %q: want the longest cache's, rotated, none", c.Packages, c.Rotated, c.MTP)
	}
	// the base form has no pin: the run builds
	if ok, err := takePinned(context.Background(), &Config{}, Setup{}, nil, nil, pdir, &runSlots{m: m, chip: "M2"}); ok || err != nil {
		t.Errorf("an unpinned slot taken: %v, %v", ok, err)
	}
	// programs that output their hidden states need the multi-token prediction layer's pin
	meta[llm.MetaParam+"hidden-out"] = "1"
	writeProgram(t, export, "c262144-q8", 8, 262144, meta)
	if ok, err := takePinned(context.Background(), &Config{}, Setup{}, nil, nil, pdir, r); ok || err != nil {
		t.Errorf("an export of hidden states taken without the layer's pin: %v, %v", ok, err)
	}
}

// TestPinnedTiers: the programs of an export of one cache, the one that checks drafts and
// replays the state rows first.
func TestPinnedTiers(t *testing.T) {
	export := t.TempDir()
	read := writeProgram(t, export, "q128-last", 128, 4096, nil)
	gen := writeProgram(t, export, "sr-q8", 8, 4096, nil)
	writeProgram(t, export, "model", 1, 0, nil)
	got, err := pinnedTiers(export)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 1 || !slices.Equal(got[0], []string{gen, read}) {
		t.Errorf("pinnedTiers = %q, want [[%s %s]]", got, gen, read)
	}
}
