package ai

import (
	"context"
	"errors"
	"github.com/shibukawa/bonsaiai/internal/catalog"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/airole"
	"github.com/shibukawa/bonsaiai/internal/chat"
)

func TestCatalogAndNormalize(t *testing.T) {
	ownDefinitions(t)
	// the use picks by the memory: cohere-transcribe-2.0 from 16 GB (nano below, as on a CI runner)
	t.Setenv(chat.MemoryEnv, "16")
	var f fakes
	stt := Define[*fakeModel](f.role("transcribe", "", chat.KindTranscribe), "transcribe")
	cat, err := testStore(t).Catalog()
	if err != nil {
		t.Fatal(err)
	}
	if len(cat.OfKind("transcribe")) == 0 || len(cat.Uses) == 0 || len(cat.Files) == 0 {
		t.Fatalf("catalog: %d transcribe models, %d uses, files %q", len(cat.OfKind("transcribe")), len(cat.Uses), cat.Files)
	}
	// a use is made the model's name
	u, def, err := Normalize(cat, stt)
	if err != nil || def != nil || u.Name() != "cohere-transcribe-2.0" {
		t.Errorf("transcribe: %q, %v, %v", u.Name(), def, err)
	}
	// a name of none lists the role's models
	_, _, err = Normalize(cat, Define[*fakeModel](stt.req.role, "nosuch"))
	var none *NoModelError
	if !errors.As(err, &none) || len(none.Models) == 0 {
		t.Errorf("nosuch: %v", err)
	}
	// another kind's model is refused
	if _, _, err := Normalize(cat, Define[*fakeModel](stt.req.role, "speech")); err == nil || errors.As(err, &none) {
		t.Errorf("speech as transcribe: %v", err)
	}
	// a repository not defined is a definition of the role's kind
	u, def, err = Normalize(cat, Define[*fakeModel](stt.req.role, "someone/whisper-tiny@abc"))
	if err != nil || def == nil || def.From != "hf:someone/whisper-tiny@abc" || def.Kind != "transcribe" || u.Name() != def.ID() {
		t.Errorf("repository: %q, %+v, %v", u.Name(), def, err)
	}
}

func TestDefinitionPreparedApart(t *testing.T) {
	ownDefinitions(t)
	var f fakes
	var seen []airole.PrepareEnv
	role := f.role("transcribe", "", chat.KindTranscribe)
	prepare := role.Prepare
	role.Prepare = func(e airole.PrepareEnv) (airole.Files, error) {
		if !airole.Prefetch(e.Ctx) {
			seen = append(seen, e)
		}
		return prepare(e)
	}
	ctx := context.Background()
	st := testStore(t)
	prog := filepath.Join(t.TempDir(), "encoder.xml")
	if err := os.WriteFile(prog, nil, 0o644); err != nil {
		t.Fatal(err)
	}
	d := Definition{Extends: "whisper-large-v3-turbo", Device: "cpu", Settings: map[string]string{"format": "lut4"}, Programs: map[string][]string{"encoder": {prog}}}
	if d.ID() != (Definition{Extends: d.Extends, Device: "cpu", Settings: map[string]string{"format": "lut4"}, Programs: d.Programs}).ID() {
		t.Error("the same definition has two IDs")
	}
	if d.ID() == (Definition{Extends: d.Extends, Settings: map[string]string{"format": "lut6"}}).ID() {
		t.Error("two definitions have one ID")
	}
	base := Define[*fakeModel](role, "whisper-large-v3-turbo")
	mine := Define[*fakeModel](role, d.ID())
	app := NewApp("test", base, mine).Define(d)
	app.Store.Models = st.Models
	if err := app.Prepare(ctx, nil); err != nil {
		t.Fatal(err)
	}
	if len(seen) != 2 {
		t.Fatalf("prepared %d models, want the base and the definition apart", len(seen))
	}
	// the two are built in the order their downloads end, whichever that is
	i := slices.IndexFunc(seen, func(e airole.PrepareEnv) bool { return e.Model.Name == d.ID() })
	if i < 0 {
		t.Fatalf("the definition %s was not prepared (%s, %s)", d.ID(), seen[0].Model.Name, seen[1].Model.Name)
	}
	m, b := seen[i].Model, seen[i].Base
	if m.Name != d.ID() || b.Name != "whisper-large-v3-turbo" || m.Repo != b.Repo || m.Family != "" || b.Family == "" {
		t.Errorf("the definition %s (family %q) of %s (family %q)", m.Name, m.Family, b.Name, b.Family)
	}
	if m.Settings["format"] != "lut4" || m.Programs["encoder"][0] != prog || m.DeviceFor("amd") != "cpu" || m.DeviceFor("intel") != "cpu" {
		t.Errorf("the definition's settings %v, programs %v, device %v", m.Settings, m.Programs, m.Device)
	}
	// on the CPU there is nothing to compile, and a family never picks it
	p, err := app.Plan(ctx)
	if err != nil || !p.Compiled() {
		t.Fatalf("plan after Prepare: %v, %+v", err, p)
	}
	if got, _, _, _ := chat.Pick("whisper", 64); got.Name == d.ID() {
		t.Error("the family whisper picks the app's definition")
	}
	// another definition under the same use is prepared again
	app2 := NewApp("test", Define[*fakeModel](role, d.ID())).Define(Definition{Name: d.ID(), Extends: d.Extends, Settings: map[string]string{"format": "lut8"}})
	app2.Store.Models = st.Models
	if p, err := app2.Plan(ctx); err != nil || p.Ready() {
		t.Errorf("the same name with other settings is ready: %v", err)
	}
}

func TestCompileOnLoad(t *testing.T) {
	ownDefinitions(t)
	var f fakes
	stt := Define[*fakeModel](f.role("transcribe", "", chat.KindTranscribe), "transcribe")
	ctx := context.Background()
	app := NewApp("test", stt)
	app.Store = testStore(t)
	p, err := app.Plan(ctx)
	if err != nil {
		t.Fatal(err)
	}
	p.NoCompile, p.Quiet = true, true
	if err := p.Run(ctx, nil); err != nil {
		t.Fatal(err)
	}
	rt, err := app.Open(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := stt.Get(ctx, rt); !errors.Is(err, ErrNotPrepared) {
		t.Errorf("not compiled, without CompileOnLoad: %v", err)
	}
	rt.Close()
	if rt, err = app.Open(ctx, CompileOnLoad()); err != nil {
		t.Fatal(err)
	}
	if _, err := stt.Get(ctx, rt); err != nil {
		t.Fatal(err)
	}
	rt.Close()
	if f.loads != 1 {
		t.Errorf("loads %d, want 1: CompileOnLoad's load compiles it", f.loads)
	}
	if p, err := app.Plan(ctx); err != nil || !p.Compiled() {
		t.Errorf("compiled by the load: %v", err)
	}
}

// A model whose variants change its export for AMD's NPU (LFM2-8B-A1B: 16 of 32 experts in
// places below 16 GB) is prepared again for another memory: the export is in its spec, so the
// record of one memory is not taken for the other.
func TestSpecOfAMDVariants(t *testing.T) {
	m := catalog.Model{Name: "x", AMDExport: []string{"lfm2moe", "--expert-places", "16"},
		Variants: map[int]catalog.Variant{16: {AMDExport: []string{"lfm2moe"}}}}
	small, big := spec(m.On(8), "amd-xdna2"), spec(m.On(16), "amd-xdna2")
	if small == big {
		t.Fatalf("the same spec on 8 and 16 GB: %q", small)
	}
	plain := catalog.Model{Name: "y", AMDExport: []string{"lfm3"}}
	if s := spec(plain, "amd-xdna2"); s != "" {
		t.Errorf("a model without such variants: spec %q", s)
	}
}

// The pinned export a model runs on AMD's NPU and its pin are in its spec: a record prepared
// before models.yaml pinned another (LFM3-Omni-2B's -c128000 from 16 GB, in place of the 12288
// it had) is prepared again instead of running the old one.
func TestSpecOfAMDPins(t *testing.T) {
	pin := func(d string) catalog.Pin { return catalog.Pin{At: "v7", Digest: "sha256:" + d} }
	m := catalog.Model{Name: "x",
		Pins:       map[string]map[string]catalog.Pin{"amd-xdna2": {"x-c64512": pin("a"), "x-c128000": pin("b")}},
		RunExports: map[string]string{"amd-xdna2": "x-c64512"},
		Variants:   map[int]catalog.Variant{16: {RunExports: map[string]string{"amd-xdna2": "x-c128000"}}}}
	small, big := spec(m.On(8), "amd-xdna2"), spec(m.On(16), "amd-xdna2")
	if small == big || !strings.Contains(small, "x-c64512") || !strings.Contains(big, "x-c128000") {
		t.Errorf("on 8 GB %q, on 16 GB %q", small, big)
	}
	one := catalog.Model{Name: "y", Pins: map[string]map[string]catalog.Pin{"amd-xdna2": {"y": pin("a")}}}
	again := catalog.Model{Name: "y", Pins: map[string]map[string]catalog.Pin{"amd-xdna2": {"y": pin("c")}}}
	if spec(one, "amd-xdna2") == spec(again, "amd-xdna2") {
		t.Errorf("another pin of its only export, the same spec %q", spec(one, "amd-xdna2"))
	}
	coreai := catalog.Model{Name: "z", Pins: map[string]map[string]catalog.Pin{"coreai": {"z.coreai": pin("a")}}}
	if s := spec(coreai, "amd-xdna2"); s != "" {
		t.Errorf("Core AI's pins: spec %q", s)
	}
	// the Neural Engine's record of a model pinned for AMD's NPU: a new AMD pin changes nothing it runs
	if a, b := spec(one, "coreai"), spec(again, "coreai"); a != "" || b != "" {
		t.Errorf("AMD's pins in Core AI's spec: %q, %q", a, b)
	}
	if s := spec(m.On(16), "coreai"); s != "" {
		t.Errorf("AMD's variant export in Core AI's spec: %q", s)
	}
}

// The speech model of a chat model's own voice (settings.speech) is not in its spec: it changes
// what the run takes, not what is prepared, and a Mac's record of before it stays the model's.
func TestSpecLeavesSpeech(t *testing.T) {
	plain := catalog.Model{Name: "x", Settings: map[string]string{"format": "lut8"}}
	voiced := catalog.Model{Name: "x", Settings: map[string]string{"format": "lut8", "speech": "x-TTS"}}
	if a, b := spec(plain, "coreai"), spec(voiced, "coreai"); a != b {
		t.Errorf("settings.speech in the spec: %q, %q", a, b)
	}
}
