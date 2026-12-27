package chat

import (
	"github.com/goccy/go-yaml"
	"github.com/shibukawa/bonsaiai/internal/catalog"

	"strings"
	"testing"
)

func TestPick(t *testing.T) {
	for _, c := range []struct {
		name    string
		machine int
		want    string
	}{
		{"plamo3translate", 16, "plamo-3-translate-8b"}, // not on an M1 (TestPickNotOn)
		{"plamo3translate", 8, "plamo-3-translate-0.8b"},
		{"plamo3translate", 4, "plamo-3-translate-0.8b"},
		{"PLaMo-3-Translate", 4, "plamo-3-translate-0.8b"}, // folded: case, '-'
		{"plamo3translate:2B", 4, "plamo-3-translate-2b"},  // a tag wins over the memory
		{"plamo3translate:0.8b", 64, "plamo-3-translate-0.8b"},
		{"translate", 16, "plamo-3-translate-0.8b"},
		{"translate", 24, "plamo-3-translate-8b"},
		{"translate:0.8b", 16, "plamo-3-translate-0.8b"},
		{"translation", 4, "plamo-3-translate-0.8b"},
		{"chat", 8, "LFM3-1.7B"},
		{"chat", 16, "gemma-4-E2B-it"},
		{"chat", 24, "gemma-4-E2B-it"},
		{"chat", 128, "gemma-4-E2B-it"},
		{"chat", 4, "LFM3-1.7B"},         // none fits: the smallest
		{"gemma4", 24, "gemma-4-E4B-it"},
		{"audio", 8, "LFM3-Audio-2B"},
		{"audio", 16, "LFM3-Omni-2B"},
		{"embed", 16, "plamo-embedding-1b"},
		// memory tags: MODEL.md's columns, whatever this machine has
		{"plamo3translate:8g", 64, "plamo-3-translate-0.8b"},
		{"plamo3translate:16g", 8, "plamo-3-translate-8b"},
		{"plamo3translate:24g", 8, "plamo-3-translate-8b"},
		{"plamo3translate:8b", 8, "plamo-3-translate-8b"},
		{"plamo3translate:4g", 64, "plamo-3-translate-0.8b"},
		{"chat:16GB", 8, "gemma-4-E2B-it"},
		{"chat:24g", 8, "gemma-4-E2B-it"},
		{"gemma4:8g", 64, "gemma-4-E2B-it"},
	} {
		m, why, ok, err := Pick(c.name, c.machine)
		if err != nil || !ok || m.Name != c.want {
			t.Errorf("Pick(%q, %d) = %s (%s), %v, %v; want %s", c.name, c.machine, m.Name, why, ok, err, c.want)
		}
	}
	if _, _, ok, _ := Pick("LFM3-1.7B", 16); ok {
		t.Error("a model's name is not a family")
	}
	if _, _, ok, _ := Pick("no-such", 16); ok {
		t.Error("no-such is a family")
	}
	if _, _, ok, err := Pick("audio:2b", 16); !ok || err == nil || !strings.Contains(err.Error(), "lfm3-omni:2b") {
		t.Errorf("a tag of two models of a category: %v, %v", ok, err)
	}
	if _, _, ok, err := Pick("plamo3translate:31b", 16); !ok || err == nil || !strings.Contains(err.Error(), "0.8b") {
		t.Errorf("unknown tag: %v, %v", ok, err)
	}
}

// Every pick of a category is in the catalog, and the categories and families do not share a
// name.
func TestCategories(t *testing.T) {
	fams := map[string]bool{}
	for _, m := range Catalog {
		if m.Family == "" || m.Tag == "" || m.Memory <= 0 {
			t.Errorf("%s: family %q, tag %q, memory %.1f", m.Name, m.Family, m.Tag, m.Memory)
		}
		fams[fold(m.Family)] = true
	}
	for _, c := range Categories {
		for _, n := range append([]string{c.Name}, c.Aliases...) {
			if fams[fold(n)] {
				t.Errorf("category name %s is a family's", n)
			}
		}
		for _, p := range c.Picks {
			byName(p.Model) // panics if missing
		}
	}
}

func TestMachineMemory(t *testing.T) {
	t.Setenv(MemoryEnv, "24GB")
	if n := MachineMemory(); n != 24 {
		t.Errorf("BONSAIAI_MEMORY=24GB: %d", n)
	}
	t.Setenv(MemoryEnv, "")
	if n := MachineMemory(); n <= 0 {
		t.Errorf("machine memory %d", n)
	}
}

func TestRouteByFamily(t *testing.T) {
	t.Setenv(MemoryEnv, "24") // translate picks the 8B from 24 GB
	names := []string{"LFM3-1.7B", "plamo-3-translate-8b"}
	if i, _, msg := route("translate", names, nil, KindChat, ""); i != 1 {
		t.Errorf("translate: %d %s", i, msg)
	}
	if i, _, msg := route("plamo3translate:8b", names, nil, KindChat, ""); i != 1 {
		t.Errorf("plamo3translate:8b: %d %s", i, msg)
	}
	if i, _, _ := route("plamo3translate:0.8b", names, nil, KindChat, ""); i != -1 {
		t.Errorf("a tag not loaded routed to %d", i)
	}
}

// TestImageMemoryTags checks the image families picked by a machine's memory written as a tag
// (bonsaiai-image generate -m image:8g), in any case, with or without a space, and of any size, not
// only MODEL.md's columns.
func TestImageMemoryTags(t *testing.T) {
	setPolicy(t, "+nsfw") // Anima's
	for name, want := range map[string]string{
		"image:8g": "FLUX.2-klein-4B", "image:8G": "FLUX.2-klein-4B", "image:8GB": "FLUX.2-klein-4B", "image:8 G": "FLUX.2-klein-4B",
		"image:12g": "FLUX.2-klein-4B", "image:4g": "FLUX.2-klein-4B", "depth:12g": "DA3-SMALL", "depth:100g": "DA3MONO-LARGE",
		"anima": "Anima-Aesthetic", "anima:64g": "Anima-Aesthetic", "anima:aesthetic": "Anima-Aesthetic", "anima-turbo": "Anima-Turbo", "moge:20g": "moge-2-vitl", "moge:8g": "moge-2-vits", "image:16g": "FLUX.2-klein-4B", "depth:64g": "DA3MONO-LARGE", "depth:8g": "DA3-SMALL", "depth:16g": "DA3MONO-LARGE",
	} {
		m, _, ok, err := Pick(name, 59)
		if !ok || err != nil || m.Name != want {
			t.Errorf("Pick(%q) = %s, %v, %v; want %s", name, m.Name, ok, err, want)
		}
	}
	// Anima-Base was dropped (docs/design/image-models.md): its tag no longer resolves
	if _, _, _, err := Pick("anima:base", 59); err == nil {
		t.Error("Pick(anima:base) resolved")
	}
}

func TestDevice(t *testing.T) {
	m, ok := Lookup("YuNet")
	if !ok {
		t.Fatal("no YuNet")
	}
	if m.DeviceFor("amd") != "cpu" || m.DeviceFor("apple") != "npu" || m.DeviceFor("intel") != "npu" {
		t.Errorf("YuNet's devices %v", m.Device)
	}
	// the ONNX models with no form for AMD's NPU say that they run on the CPU there
	for _, name := range []string{"swift-f0", "basic-pitch", "PP-OCRv6-small"} {
		if c, ok := Lookup(name); !ok || c.DeviceFor("amd") != "cpu" || c.DeviceFor("apple") != "npu" || c.DeviceFor("intel") != "npu" || DefinedDevice(c) != "" {
			t.Errorf("%s's devices %v", name, c.Device)
		}
	}
	t.Setenv("BONSAIAI_DEVICE", "")
	if d, why, _ := ChooseDevice(m, "amd", ""); d != "cpu" || !strings.Contains(why, "models.yaml") {
		t.Errorf("amd: %s (%s)", d, why)
	}
	if d, _, _ := ChooseDevice(m, "amd", "npu"); d != "npu" {
		t.Errorf("--device npu: %s", d)
	}
	t.Setenv("BONSAIAI_DEVICE", "NPU")
	if d, why, _ := ChooseDevice(m, "amd", ""); d != "npu" || why != "BONSAIAI_DEVICE" {
		t.Errorf("BONSAIAI_DEVICE: %s (%s)", d, why)
	}
	if _, _, err := ChooseDevice(m, "amd", "gpu"); err == nil {
		t.Error("--device gpu: no error")
	}
}

// TestDeviceMerge: a file over another changes the vendors it names and keeps the others.
func TestDeviceMerge(t *testing.T) {
	base := map[string]string{"amd": "cpu", "apple": "npu"}
	over := map[string]string{"amd": "npu"}
	dst := &modelEntry{Device: &base}
	merge(dst, &modelEntry{Device: &over})
	if got := *dst.Device; got["amd"] != "npu" || got["apple"] != "npu" || base["amd"] != "cpu" {
		t.Errorf("merged %v, base %v", got, base)
	}
}

func TestPerVendor(t *testing.T) {
	var e modelEntry
	if err := yaml.UnmarshalWithOptions([]byte("memory: {amd: 3.5, apple: 4.1}\nbytes: 5.9e9\n"), &e, yaml.DisallowUnknownField()); err != nil {
		t.Fatal(err)
	}
	for v, want := range map[string]float64{"amd": 3.5, "apple": 4.1, "intel": 4.1, "": 4.1} {
		if got := e.Memory.For(v); got != want {
			t.Errorf("memory for %q: %v, want %v", v, got, want)
		}
	}
	if got := e.Bytes.For("amd"); got != 5.9e9 {
		t.Errorf("bytes for amd: %v", got)
	}
	if err := yaml.Unmarshal([]byte("memory: {nvidia: 1}\n"), &e); err == nil {
		t.Error("an unknown vendor was taken")
	}
	// a table names a chip of Apple's where it differs: this machine's on Apple's NPU, and no
	// other vendor's
	defer func(f func() string) { catalog.ChipName = f }(catalog.ChipName)
	var c modelEntry
	if err := yaml.UnmarshalWithOptions([]byte("memory: {amd: 2.2, apple: 3.1, M1: 1.7}\n"), &c, yaml.DisallowUnknownField()); err != nil {
		t.Fatal(err)
	}
	for _, w := range []struct {
		chip, vendor string
		want         float64
	}{
		{"M1", "apple", 1.7}, {"M3", "apple", 3.1}, {"", "apple", 3.1},
		{"M1", "amd", 2.2}, {"M1", "intel", 3.1}, {"M1", "", 3.1},
	} {
		catalog.ChipName = func() string { return w.chip }
		if got := c.Memory.For(w.vendor); got != w.want {
			t.Errorf("memory for %q on %q: %v, want %v", w.vendor, w.chip, got, w.want)
		}
	}
	if err := yaml.Unmarshal([]byte("memory: {M9: 1}\n"), &c); err == nil {
		t.Error("an unknown chip was taken")
	}
	// a table over a number changes its vendors; a number over a table replaces it
	dst := &modelEntry{Memory: &PerVendor{"": 4.1}}
	merge(dst, &modelEntry{Memory: &PerVendor{"amd": 3.5}})
	if m := *dst.Memory; m.For("amd") != 3.5 || m.For("apple") != 4.1 {
		t.Errorf("table over a number: %v", m)
	}
	merge(dst, &modelEntry{Memory: &PerVendor{"": 2}})
	if m := *dst.Memory; m.For("amd") != 2 || len(m) != 1 {
		t.Errorf("number over a table: %v", m)
	}
}

// TestPickOn: a use's pick for some NPUs' vendors alone (on) is skipped on the others: the agent
// use's column of 16 GB is FrogNano-4B on Apple's, AMD's and Qualcomm's NPUs, and Intel's, with
// none there, takes the column of 8 GB. A file of your own replaces a vendor's
// pick, or the column with one for every vendor, over which a vendor's own pick wins.
func TestPickOn(t *testing.T) {
	defer func(f func() string) { HereVendor = f }(HereVendor)
	for _, c := range []struct {
		vendor  string
		machine int
		want    string
	}{
		{"apple", 16, "FrogNano-4B"},
		{"apple", 32, "FrogNano-4B"},
		{"apple", 8, "LFM3-1.7B"},
		{"amd", 16, "FrogNano-4B"},
		{"qualcomm", 16, "FrogNano-4B"},
		{"qualcomm", 32, "FrogNano-4B"},
		{"qualcomm", 8, "LFM3-1.7B"},
		{"intel", 16, "LFM3-1.7B"},
		{"", 16, "LFM3-1.7B"},
	} {
		HereVendor = func() string { return c.vendor }
		p, why, ok, err := Pick("agent", c.machine)
		if !ok || err != nil || p.Name != c.want {
			t.Errorf("%q, %d GB: %s (%s, %v), want %s", c.vendor, c.machine, p.Name, why, err, c.want)
		}
	}
	HereVendor = func() string { return "amd" }
	if p, _, _, err := Pick("chat", 16); err != nil || p.Name != "gemma-4-E2B-it" {
		t.Errorf("chat on AMD 16 GB: %s (%v)", p.Name, err)
	}
	// Gemma 4's family: E4B from 16 GB on Apple's (Google's MTP assistant), from 24 on AMD's
	for _, c := range []struct{ vendor, want string }{{"apple", "gemma-4-E4B-it"}, {"amd", "gemma-4-E2B-it"}} {
		HereVendor = func() string { return c.vendor }
		if p, _, _, err := Pick("gemma4", 16); err != nil || p.Name != c.want {
			t.Errorf("gemma4 on %s 16 GB: %s (%v), want %s", c.vendor, p.Name, err, c.want)
		}
	}
	HereVendor = func() string { return "qualcomm" }
	if _, err := userFiles(t, `version: 1
categories:
  agent:
    picks:
      - {machine: 16, model: LFM3-1.7B, on: [qualcomm]}
`); err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct{ vendor, want string }{{"qualcomm", "LFM3-1.7B"}, {"apple", "FrogNano-4B"}} {
		HereVendor = func() string { return c.vendor }
		if p, _, _, err := Pick("agent", 16); err != nil || p.Name != c.want {
			t.Errorf("%s's pick replaced, on %s: %s (%v), want %s", "qualcomm", c.vendor, p.Name, err, c.want)
		}
	}
	if _, err := userFiles(t, `version: 1
categories:
  agent:
    picks:
      - {machine: 16, model: gemma-4-E2B-it}
`); err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct{ vendor, want string }{{"qualcomm", "gemma-4-E2B-it"}, {"apple", "gemma-4-E2B-it"}, {"intel", "gemma-4-E2B-it"}} {
		HereVendor = func() string { return c.vendor }
		if p, _, _, err := Pick("agent", 16); err != nil || p.Name != c.want {
			t.Errorf("the column replaced, on %s: %s (%v), want %s", c.vendor, p.Name, err, c.want)
		}
	}
	if _, err := userFiles(t, `version: 1
categories:
  agent:
    picks:
      - {machine: 16, model: FrogNano-4B, on: [apple, nvidia]}
`); err == nil || !strings.Contains(err.Error(), `"nvidia"`) {
		t.Errorf("a pick on no NPU's vendor: %v", err)
	}
}
