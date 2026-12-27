package chat

import (
	"strconv"
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/catalog"
)

// LFM3-1.7B: tier none below 16 GB, auto from there, by its name, its tag, its family and a tag of memory.
func TestBuiltinVariants(t *testing.T) {
	if err := LoadModels(nil, false, nil); err != nil {
		t.Fatal(err)
	}
	m, ok := Lookup("LFM3-1.7B")
	// Memory is the largest of the vendors' (Qualcomm's 3.3 on ggml's graphs); Apple's changes with the variant,
	// and Qualcomm's (5.5, a cache of 131072 positions)
	if !ok || m.Run.Tier != "none" || m.Memory != 3.3 || m.Variants[16].Memory["qualcomm"] != 5.5 || m.MemoryFor("apple") != 1.7 || m.Variants[16].Run.Tier != "auto" {
		t.Fatalf("as defined: %+v", m)
	}
	for _, c := range []struct {
		machine        int
		tier           string
		memory         float64
		family, tagged string
	}{
		{8, "none", 1.7, "LFM3-1.7B", "LFM3-1.7B"},
		{16, "auto", 3.1, "LFM3-1.7B", "LFM3-1.7B"},
		{64, "auto", 3.1, "LFM3-1.7B", "LFM3-1.7B"},
	} {
		t.Setenv(MemoryEnv, strconv.Itoa(c.machine))
		got, ok, err := lookupFor("LFM3-1.7B", nil)
		if !ok || err != nil || got.Run.Tier != c.tier || got.MemoryFor("apple") != c.memory {
			t.Errorf("%d GB, by name: %+v %v", c.machine, got.Run, got.MemoryBy)
		}
		for _, name := range []string{"lfm3", "lfm3:1.7b"} {
			p, _, ok, err := Pick(name, c.machine)
			if !ok || err != nil || p.Name != c.family || p.Run.Tier != c.tier || p.MemoryFor("apple") != c.memory {
				t.Errorf("%d GB, %s: %s %+v %v (%v)", c.machine, name, p.Name, p.Run, p.MemoryBy, err)
			}
		}
	}
	// a tag of memory is that machine's variant, whatever this one has
	if p, _, _, _ := Pick("lfm3:16g", 8); p.Name != "LFM3-1.7B" || p.Run.Tier != "auto" {
		t.Errorf("lfm3:16g on 8 GB: %s %+v", p.Name, p.Run)
	}
	if p, _, _, _ := Pick("plamo3translate:0.8b", 16); p.Name != "plamo-3-translate-0.8b" || p.Run != (Run{}) {
		t.Errorf("plamo3translate:0.8b: %s %+v", p.Name, p.Run)
	}
}

// LFM3-1.7B: no whole program of short conversations on 8 GB (tier none),
// which would hold the weights a second time, and auto from 16 GB; the memory of 16 GB by the
// chip, an M1 not loading that program.
func TestBuiltinTier(t *testing.T) {
	if err := LoadModels(nil, false, nil); err != nil {
		t.Fatal(err)
	}
	defer func(f func() string) { catalog.ChipName = f }(catalog.ChipName)
	for _, c := range []struct {
		name          string
		machine       int
		tier          string
		m1, m3, other float64 // Apple's M1, an M3, AMD's
	}{
		{"LFM3-1.7B", 8, "none", 1.7, 1.7, 3.2},
		{"LFM3-1.7B", 16, "auto", 1.7, 3.1, 4.7},
		{"LFM3-1.7B", 64, "auto", 1.7, 3.1, 4.7},
	} {
		t.Setenv(MemoryEnv, strconv.Itoa(c.machine))
		got, ok, err := lookupFor(c.name, nil)
		if !ok || err != nil || got.Run.Tier != c.tier {
			t.Fatalf("%s on %d GB: tier %q (%v), want %q", c.name, c.machine, got.Run.Tier, err, c.tier)
		}
		catalog.ChipName = func() string { return "M1" }
		m1 := got.MemoryFor("apple")
		catalog.ChipName = func() string { return "M3" }
		if m3, amd := got.MemoryFor("apple"), got.MemoryFor("amd"); m1 != c.m1 || m3 != c.m3 || amd != c.other {
			t.Errorf("%s on %d GB: memory %v on an M1, %v on an M3, %v on AMD's; want %v, %v, %v", c.name, c.machine, m1, m3, amd, c.m1, c.m3, c.other)
		}
	}
	// a tier is auto, none or a list of caches
	for _, bad := range []string{`""`, "short", "0", "-4"} {
		if _, err := userFiles(t, "version: 1\nmodels:\n  LFM3-1.7B:\n    tier: "+bad+"\n"); err == nil {
			t.Errorf("tier: %s was taken", bad)
		}
	}
	if _, err := userFiles(t, "version: 1\nmodels:\n  LFM3-1.7B:\n    tier: \"512,2048\"\n    variants:\n      16: {tier: none}\n"); err != nil {
		t.Fatal(err)
	}
	if m, _ := Lookup("LFM3-1.7B"); m.Run.Tier != "512,2048" || m.On(16).Run.Tier != "none" || m.On(16).MemoryFor("amd") != 3.2 { // the user's variant in place of the built-in one
		t.Errorf("a file of the user's: %+v, on 16 GB %+v, AMD's memory %v", m.Run, m.On(16).Run, m.On(16).MemoryFor("amd"))
	}
	// codes are the 8 hex digits of a codes directory's hash, given down to the variants
	for _, bad := range []string{`""`, "abc", "0123456789", "zzzzzzzz"} {
		if _, err := userFiles(t, "version: 1\nmodels:\n  LFM3-1.7B:\n    codes: "+bad+"\n"); err == nil {
			t.Errorf("codes: %s was taken", bad)
		}
	}
	if _, err := userFiles(t, "version: 1\nmodels:\n  LFM3-1.7B:\n    codes: \"0a1b2c3d\"\n"); err != nil {
		t.Fatal(err)
	}
	if m, _ := Lookup("LFM3-1.7B"); m.Run.Codes != "0a1b2c3d" || m.On(16).Run.Codes != "0a1b2c3d" {
		t.Errorf("codes: %+v, on 16 GB %+v", m.Run, m.On(16).Run)
	}
}

func TestOn(t *testing.T) {
	m := Model{Machine: 8, Memory: 4, MemoryBy: PerVendor{"": 4}, Run: Run{Prefill: PrefillOff, Format: "lut6"},
		Variants: map[int]Variant{
			16: {Memory: PerVendor{"": 7}, Run: Run{Prefill: PrefillAuto}},
			32: {Run: Run{Format: "lut8", Context: 8192}},
		}}
	for _, c := range []struct {
		machine int
		want    Run
		memory  float64
	}{
		{4, Run{Prefill: PrefillOff, Format: "lut6"}, 4},
		{8, Run{Prefill: PrefillOff, Format: "lut6"}, 4},
		{16, Run{Prefill: PrefillAuto, Format: "lut6"}, 7},
		{24, Run{Prefill: PrefillAuto, Format: "lut6"}, 7},
		// the largest variant alone, over the model: not the 16 GB one's too
		{32, Run{Prefill: PrefillOff, Format: "lut8", Context: 8192}, 4},
	} {
		got := m.On(c.machine)
		if got.Run != c.want || got.Memory != c.memory || got.MemoryFor("apple") != c.memory {
			t.Errorf("On(%d) = %+v, %v; want %+v, %v", c.machine, got.Run, got.Memory, c.want, c.memory)
		}
	}
	// a variant's export for AMD's NPU (its recipe's) replaces the model's
	e := Model{Machine: 16, AMDExport: []string{"gptoss", "--expert-places", "16"},
		Variants: map[int]Variant{24: {AMDExport: []string{"gptoss"}}}}
	if got := e.On(16).AMDExport; len(got) != 3 {
		t.Errorf("on 16 GB: %v", got)
	}
	if got := e.On(32).AMDExport; len(got) != 1 || len(e.AMDExport) != 3 {
		t.Errorf("on 32 GB: %v (the model's %v)", got, e.AMDExport)
	}
	if m.Run.Prefill != PrefillOff || m.Memory != 4 {
		t.Error("On changed the model")
	}
	// a variant's table of vendors changes the vendors it names
	v := Model{Machine: 8, MemoryBy: PerVendor{"amd": 3, "apple": 4}, Variants: map[int]Variant{16: {Memory: PerVendor{"apple": 6}}}}
	if got := v.On(16); got.MemoryFor("amd") != 3 || got.MemoryFor("apple") != 6 {
		t.Errorf("by vendor: %v", got.MemoryBy)
	}
}

// A file of the user's sets how a model runs, changes the variants it names and keeps the others;
// a model like another takes its variants.
func TestUserVariants(t *testing.T) {
	warn, err := userFiles(t, `version: 1
models:
  LFM3-1.7B:
    format: lut6
    variants:
      32: {context: 8192}
  my-lfm:
    extends: LFM3-1.7B
    tag: mine
    paged: 1024
`)
	if err != nil || warn != "" {
		t.Fatal(err, warn)
	}
	m, _ := Lookup("LFM3-1.7B")
	if m.Run != (Run{Tier: "none", Format: "lut6"}) || len(m.Variants) != 2 || m.Variants[16].Run.Tier != "auto" {
		t.Errorf("LFM3-1.7B: %+v %+v", m.Run, m.Variants)
	}
	if got := m.On(32).Run; got != (Run{Tier: "none", Format: "lut6", Context: 8192}) {
		t.Errorf("on 32 GB: %+v", got)
	}
	d, _ := Lookup("my-lfm")
	if d.Run != (Run{Tier: "none", Format: "lut6", Paged: 1024}) || len(d.Variants) != 2 || d.Memory != 3.3 { // the largest of the vendors' (Qualcomm's)
		t.Errorf("like: %+v %+v %v", d.Run, d.Variants, d.Memory)
	}
}

func TestVariantErrors(t *testing.T) {
	chat := "version: 1\nmodels:\n  x:\n    from: hf:a/b\n    kind: chat\n    machine: 8\n"
	for _, tc := range []struct{ name, more, want string }{
		{"prefill", "    prefill: sometimes\n", "not auto, on or off"},
		{"context", "    context: -1\n", "positive"},
		{"paged", "    paged: -2\n", "or -1"},
		{"not above", "    variants:\n      8: {prefill: auto}\n", "not above machine"},
		{"nothing", "    variants:\n      16: {}\n", "gives nothing"},
		{"variant prefill", "    variants:\n      16: {prefill: never}\n", "variant of 16 GB: prefill"},
		{"unknown key", "    variants:\n      16: {memroy: 3}\n", "memroy"},
		{"drafter", "    chips:\n      M1: {drafter: test/drafter}\n", "not OWNER/NAME@COMMIT"},
		{"not chat", "    kind: depth\n    prefill: \"off\"\n", "for chat models"},
		// how an export for AMD's NPU is made is model-recipes.yaml's
		{"amd_export", "    amd_export: gptoss\n", "amd_export"},
		{"variant amd_export", "    variants:\n      16: {amd_export: gptoss}\n", "amd_export"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			file := chat + tc.more
			if strings.Contains(tc.more, "kind:") {
				file = strings.Replace(chat, "    kind: chat\n", "", 1) + tc.more
			}
			_, err := userFiles(t, file)
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Errorf("got %v, want an error with %q", err, tc.want)
			}
		})
	}
	// written without quotes, off is the word, not YAML 1.1's false
	if _, err := userFiles(t, chat+"    prefill: off\n"); err != nil {
		t.Errorf("prefill: off: %v", err)
	} else if m, _ := Lookup("x"); m.Run.Prefill != PrefillOff {
		t.Errorf("prefill: off read as %q", m.Run.Prefill)
	}
}

// TestMachineByVendor: machine by vendor via user override.
func TestMachineByVendor(t *testing.T) {
	if _, err := userFiles(t, `version: 1
models:
  vendor-moe:
    family: vendormoe
    tag: 8b
    kind: chat
    from: hf:test/vendor-moe
    machine: {apple: 16, amd: 8}
    memory: {amd: 3.2, apple: 8.0}
    variants:
      16: {memory: {amd: 5.8}}
`); err != nil {
		t.Fatal(err)
	}
	m, ok := Lookup("vendor-moe")
	if !ok || m.Machine != 16 || m.MachineFor("amd") != 8 || m.MachineFor("apple") != 16 || m.MachineFor("") != 16 {
		t.Fatalf("as defined: machine %d, by vendor %v", m.Machine, m.MachineBy)
	}
	defer func(f func() string) { HereVendor = f }(HereVendor)
	for _, c := range []struct {
		vendor  string
		machine int
		memory  float64
		why     string
	}{
		{"amd", 8, 3.2, "vendormoe on a machine of 8 GB: vendormoe:8b"},
		{"amd", 16, 5.8, "vendormoe on a machine of 16 GB: vendormoe:8b"},
		{"apple", 8, 8.0, "the smallest (none is recommended below 16 GB)"},
		{"apple", 16, 8.0, "vendormoe on a machine of 16 GB: vendormoe:8b"},
	} {
		HereVendor = func() string { return c.vendor }
		p, why, ok, err := Pick("vendormoe", c.machine)
		if !ok || err != nil || p.Name != "vendor-moe" || !strings.Contains(why, c.why) {
			t.Errorf("%s %d GB: %s, %q (%v)", c.vendor, c.machine, p.Name, why, err)
			continue
		}
		if got := p.MemoryFor(c.vendor); got != c.memory {
			t.Errorf("%s %d GB: memory %v, want %v", c.vendor, c.machine, got, c.memory)
		}
	}
}

// TestSettingsByVendor: a model's settings and its variants' are a value or a table by vendor,
// read for the machine's NPU (catalog.HereVendor); a variant's settings are for any kind of model.
func TestSettingsByVendor(t *testing.T) {
	saved := catalog.HereVendor
	t.Cleanup(func() { catalog.HereVendor = saved })
	const file = `version: 1
models:
  my-asr:
    kind: transcribe
    from: hf:test/asr
    machine: 16
    settings: {format: {qualcomm: int8, apple: lut8}, steps: "4"}
    variants:
      32: {memory: {qualcomm: 5.8}, settings: {format: {qualcomm: fp16}}}
`
	for _, tc := range []struct {
		vendor     string
		on16, on32 string // format
	}{
		{"qualcomm", "int8", "fp16"},
		{"apple", "lut8", "lut8"},
		{"intel", "", ""},
	} {
		catalog.HereVendor = func() string { return tc.vendor }
		if _, err := userFiles(t, file); err != nil {
			t.Fatal(err)
		}
		m, ok := Lookup("my-asr")
		if !ok {
			t.Fatal("no my-asr")
		}
		if m.Settings["steps"] != "4" {
			t.Errorf("%s: steps %q", tc.vendor, m.Settings["steps"])
		}
		for gb, want := range map[int]string{16: tc.on16, 32: tc.on32} {
			got, set := m.On(gb).Settings["format"]
			if got != want || set != (want != "") {
				t.Errorf("%s on %d GB: format %q (%v), want %q", tc.vendor, gb, got, set, want)
			}
		}
		if m.Settings["format"] != tc.on16 {
			t.Errorf("%s: On changed the model's settings: %v", tc.vendor, m.Settings)
		}
	}
	base := "version: 1\nmodels:\n  x:\n    from: hf:a/b\n    kind: transcribe\n    machine: 8\n"
	for _, tc := range []struct{ name, more, want string }{
		{"vendor", "    settings: {format: {qualcom: int8}}\n", "qualcom"},
		{"variant vendor", "    variants:\n      16: {settings: {format: {nvidia: fp16}}}\n", "nvidia"},
		{"variant empty", "    variants:\n      16: {settings: {format: {}}}\n", "gives nothing"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := userFiles(t, base+tc.more); err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Errorf("got %v, want an error with %q", err, tc.want)
			}
		})
	}
}

// TestChips: a model's chips change how it runs on the Macs that take a chip's exports, over the
// variant of the machine's memory: the M1's on an M1 (an M1 Pro too), the M2's on an M2 and the
// later chips; a file over another changes the chips it names.
func TestChips(t *testing.T) {
	warn, err := userFiles(t, `version: 1
models:
  chip-chat:
    family: chipchat
    tag: 4b
    kind: chat
    from: hf:test/chip-chat
    machine: 8
    format: lut8
    variants:
      16: {tier: auto}
    chips:
      M1: {format: lut6, format_for: [mlp.gate_proj=lut4, embed_tokens=lut6r], prefill: "off", drafter: "test/drafter@0123456789abcdef"}
      M2: {context: 8192}
`)
	if err != nil || warn != "" {
		t.Fatal(err, warn)
	}
	m, _ := Lookup("chip-chat")
	for _, c := range []struct {
		chip string
		gb   int
		want Run
	}{
		{"M1", 16, Run{Format: "lut6", FormatFor: "mlp.gate_proj=lut4,embed_tokens=lut6r", Prefill: PrefillOff, Tier: "auto", Drafter: "test/drafter@0123456789abcdef"}},
		{"M1", 8, Run{Format: "lut6", FormatFor: "mlp.gate_proj=lut4,embed_tokens=lut6r", Prefill: PrefillOff, Drafter: "test/drafter@0123456789abcdef"}},
		{"M2", 16, Run{Format: "lut8", Context: 8192, Tier: "auto"}},
		{"M4", 16, Run{Format: "lut8", Context: 8192, Tier: "auto"}},
		{"", 16, Run{Format: "lut8", Tier: "auto"}},
	} {
		if got := m.OnChip(c.gb, c.chip).Run; got != c.want {
			t.Errorf("%s, %d GB: %+v, want %+v", c.chip, c.gb, got, c.want)
		}
	}
	defer ActAsChip("M1")()
	if got := m.On(16).Run; got.Format != "lut6" {
		t.Errorf("On on an M1: %+v", got)
	}
}

func TestChipErrors(t *testing.T) {
	chat := "version: 1\nmodels:\n  x:\n    from: hf:a/b\n    kind: chat\n    machine: 8\n"
	for _, tc := range []struct{ name, more, want string }{
		{"later chip", "    chips:\n      M3: {format: lut6}\n", "M3"},
		{"nothing", "    chips:\n      M1: {}\n", "gives nothing"},
		{"format_for", "    chips:\n      M1: {format_for: [mlp lut4]}\n", "not SUBSTRING=FORMAT"},
		{"not chat", "    kind: depth\n    chips:\n      M1: {format: lut6}\n", "for chat models"},
		{"unknown key", "    chips:\n      M1: {fromat: lut6}\n", "fromat"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			file := chat + tc.more
			if strings.Contains(tc.more, "kind:") {
				file = strings.Replace(chat, "    kind: chat\n", "", 1) + tc.more
			}
			_, err := userFiles(t, file)
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Errorf("got %v, want an error with %q", err, tc.want)
			}
		})
	}
}
