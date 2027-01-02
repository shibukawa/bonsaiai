package chat

import (
	"context"
	"fmt"
	amdtools "github.com/shibukawa/bonsaiai/tools/amd"
	"io"
	"maps"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/cache"
	shared "github.com/shibukawa/bonsaiai/internal/store"
)

func TestAMDSuffix(t *testing.T) {
	for args, want := range map[string]string{
		"--max-seq-len 12288 --q4":                           "-q4",
		"--max-seq-len 4096 --q4 --mlp q6 --head q6":         "-q6",
		"--max-seq-len 4096":                                 "",
		"--q4 --mlp q8":                                      "-q8",
		"--max-seq-len 8192 --expert-places 16 --host-route": "-p16",
		"--q4 --expert-places 24":                            "-q4-p24",
		"--max-seq-len 64512 --q4 --joined-kv":               "-q4-c64512",
		"--max-seq-len 128000 --q4 --joined-kv":              "-q4-c128000",
	} {
		if got := amdSuffix(strings.Fields(args)); got != want {
			t.Errorf("%s: %q, want %q", args, got, want)
		}
	}
}

// The built-in definitions' amd_export: an exporter's model first, and the export names the
// exports made by hand have (Qwen3.5's small models in q6, the others in q4).
func TestAMDExportRecipes(t *testing.T) {
	want := map[string]string{"LFM3-1.7B": "-q4-c64512",
		"plamo-3-translate-2b": "-q4", "gemma-4-E2B-it": "-q4", "gpt-oss-20b": "-p16",
		"Qwen4-35B-A3B": "-q4-p48", "FrogNano-4B": "", "Nemotron-Labs-Cascade-3-30B-A3B": ""}
	for _, m := range Catalog {
		if len(m.AMDExport) == 0 {
			continue
		}
		if IsFLMTool(AMDScript(m)) { // FastFlowLM's overlays: MODEL is the script's choice
			if want := map[string]string{FLMTool: "qwen35", FLMGemma4Tool: "gemma4", FLMNemotronHTool: "nemotronh"}[AMDScript(m)]; m.AMDExport[0] != want {
				t.Errorf("%s: %s of model %q", m.Name, AMDScript(m), m.AMDExport[0])
			}
			if w := want[m.Name]; !strings.HasSuffix(AMDExportDir(m), m.Name+".amd-npu2"+w) {
				t.Errorf("%s: export %s, want the suffix %s", m.Name, AMDExportDir(m), w)
			}
			continue
		}
		// MODULE:NAME, a module of tools/amd whose hooks make NAME (iron_export_lm.py's protocol)
		module, name, _ := strings.Cut(m.AMDExport[0], ":")
		src, err := amdtools.Read(module + ".py")
		if err != nil || name == "" || !strings.Contains(string(src), "def bonsaiai_model(") || !strings.Contains(string(src), `"`+name+`"`) {
			t.Errorf("%s: amd_export starts with %q, no MODULE:NAME of tools/amd whose bonsaiai_model makes NAME", m.Name, m.AMDExport[0])
		}
		if w, ok := want[m.Name]; ok && !strings.HasSuffix(AMDExportDir(m), m.Name+".amd-npu2"+w) {
			t.Errorf("%s: export %s, want the suffix %s", m.Name, AMDExportDir(m), w)
		}
	}
	// gpt-oss-20b: 16 places a layer on 16 GB (an export of its own), every expert from 24 GB
	if m, _ := Lookup("Qwen4-35B-A3B"); !strings.HasSuffix(AMDExportDir(m.On(16)), "Qwen4-35B-A3B.amd-npu2-q4-p48") ||
		!strings.HasSuffix(AMDExportDir(m.On(24)), "Qwen4-35B-A3B.amd-npu2-q4-p192") ||
		!strings.HasSuffix(AMDExportDir(m.On(64)), "Qwen4-35B-A3B.amd-npu2-q4") || m.Machine != 16 {
		t.Errorf("Qwen4-35B-A3B: machine %d, on 16 GB %s, on 24 GB %s, on 64 GB %s", m.Machine, AMDExportDir(m.On(16)),
			AMDExportDir(m.On(24)), AMDExportDir(m.On(64)))
	}
	if m, _ := Lookup("gpt-oss-20b"); !strings.HasSuffix(AMDExportDir(m.On(16)), "gpt-oss-20b.amd-npu2-p16") ||
		!strings.HasSuffix(AMDExportDir(m.On(24)), "gpt-oss-20b.amd-npu2") || m.Machine != 16 {
		t.Errorf("gpt-oss-20b: machine %d, on 16 GB %s, on 24 GB %s", m.Machine, AMDExportDir(m.On(16)), AMDExportDir(m.On(24)))
	}
	// from 32 GB the Snapdragon's cache of 131072 positions (ggml-context), the AMD export 24's
	if m, _ := Lookup("gpt-oss-20b"); !strings.HasSuffix(AMDExportDir(m.On(32)), "gpt-oss-20b.amd-npu2") {
		t.Errorf("gpt-oss-20b: on 32 GB %s", AMDExportDir(m.On(32)))
	}
	for name := range want {
		if m, ok := Lookup(name); !ok || len(m.AMDExport) == 0 {
			t.Errorf("%s has no amd_export", name)
		}
	}
}

// gpt-oss-20b's cache on ggml's graphs: the recipe's 32768 positions below 32 GB, 131072 from it
// on a Snapdragon (the HTP session's room: docs/design/qualcomm-hexagon.md), none on another NPU.
func TestGptOssGGMLContext(t *testing.T) {
	defer func(f func() string) { HereVendor = f }(HereVendor)
	m, _ := Lookup("gpt-oss-20b")
	for _, c := range []struct {
		vendor string
		gb     int
		want   string
	}{{"qualcomm", 16, ""}, {"qualcomm", 24, "65536"}, {"qualcomm", 32, "131072"}, {"qualcomm", 64, "131072"}, {"amd", 32, ""}, {"apple", 32, ""}} {
		HereVendor = func() string { return c.vendor }
		if got := m.On(c.gb).Settings["ggml-context"]; got != c.want {
			t.Errorf("%s, %d GB: ggml-context %q, want %q", c.vendor, c.gb, got, c.want)
		}
	}
}

// gpt-oss-20b's package on ggml's graphs: its experts in Q2_K below 24 GB (qualcomm.ggml.requant
// q2k, export chat-q2k), the package itself from 24 GB.
func TestGptOssGGMLRequant(t *testing.T) {
	m, _ := Lookup("gpt-oss-20b")
	if got := GGMLRequants(m); !slices.Equal(got, []string{"q2k"}) {
		t.Fatalf("requants %v", got)
	}
	for _, c := range []struct {
		gb   int
		want string
	}{{16, "q2k"}, {23, "q2k"}, {24, ""}, {32, ""}} {
		t.Setenv(MemoryEnv, strconv.Itoa(c.gb))
		if got := GGMLRequantHere(m); got != c.want {
			t.Errorf("%d GB: %q, want %q", c.gb, got, c.want)
		}
		_, dir, _, err := ggmlPlace(m)
		if err != nil {
			t.Fatal(err)
		}
		if want := ggmlExport(c.want); filepath.Base(dir) != want {
			t.Errorf("%d GB: the package's folder %s, want %s", c.gb, dir, want)
		}
	}
}

// TestGGMLWant: hf check's entries of the ggml-hexagon packages (the package and those quantized
// again), on any machine's memory.
func TestGGMLWant(t *testing.T) {
	m, _ := Lookup("gpt-oss-20b")
	for _, gb := range []int{16, 64} {
		t.Setenv(MemoryEnv, strconv.Itoa(gb))
		if got := GGMLExports(m); !maps.Equal(got, map[string]int{"chat": m.Targets[cache.GGMLHexagonTarget], "chat-q2k": 1}) {
			t.Errorf("%d GB: exports %v", gb, got)
		}
		for export, path := range map[string]string{
			"chat":     fmt.Sprintf("converted/gpt-oss-20b/ggml-hexagon/chat/v%d", m.Targets[cache.GGMLHexagonTarget]),
			"chat-q2k": "converted/gpt-oss-20b/ggml-hexagon/chat-q2k/v1",
		} {
			want, ok := GGMLWant(m, shared.Entry{Kind: GGMLPackKind, Recipe: map[string]string{"export": export}})
			if !ok || want.Path != path || want.Recipe["export"] != export {
				t.Errorf("%d GB, %s: %v %s %v", gb, export, ok, want.Path, want.Recipe)
			}
		}
	}
	for _, e := range []shared.Entry{
		{Kind: GGMLPackKind, Recipe: map[string]string{"export": "chat-none"}},
		{Kind: GGMLPackKind, Recipe: map[string]string{"export": "other"}},
		{Kind: TablesKind, Recipe: map[string]string{"export": "chat"}},
	} {
		if _, ok := GGMLWant(m, e); ok {
			t.Errorf("%v: taken", e)
		}
	}
}

func TestFindAMDExport(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home) // the home on Windows
	m := Model{Name: "X", AMDExport: []string{"lfm3", "--q4", "--mlp", "q6"}}
	if d := FindAMDExport(m); d != "" {
		t.Fatalf("none: %s", d)
	}
	mk := func(name string, manifest bool) string {
		d := filepath.Join(home, "models", name)
		os.MkdirAll(d, 0o755)
		if manifest {
			os.WriteFile(filepath.Join(d, "manifest.json"), []byte("{}"), 0o644)
		}
		return d
	}
	plain := mk("X.amd-npu2", true)
	if d := FindAMDExport(m); d != plain {
		t.Errorf("by hand: %s", d)
	}
	mk("X.amd-npu2-q6", false) // cut off: no manifest
	if d := FindAMDExport(m); d != plain {
		t.Errorf("cut off: %s", d)
	}
	q6 := mk("X.amd-npu2-q6", true)
	if d := FindAMDExport(m); d != q6 {
		t.Errorf("its own: %s", d)
	}
}

func TestLastLine(t *testing.T) {
	l := &lastLine{w: io.Discard}
	l.Write([]byte("one\ntw"))
	if got := l.get(); got != "one" {
		t.Errorf("%q", got)
	}
	l.Write([]byte("o\n\n"))
	if got := l.get(); got != "two" {
		t.Errorf("%q", got)
	}
	l.Write([]byte("50%\r60%\r"))
	if got := l.get(); got != "60%" {
		t.Errorf("%q", got)
	}
}

// TestRunIRONStaleDone makes an export again whose out.done was there before: the caller did not
// take it (made with other tools, gemma-4's int8 table), so it is not of a process that made it
// while this one waited.
func TestRunIRONStaleDone(t *testing.T) {
	t.Setenv("BONSAIAI_CACHE", t.TempDir())
	t.Setenv("NPU_CACHE_HOME", t.TempDir())
	out := filepath.Join(t.TempDir(), "m.amd-npu2")
	os.MkdirAll(out, 0o755)
	os.WriteFile(filepath.Join(out, "f"), []byte("old"), 0o644)
	os.WriteFile(out+".done", nil, 0o644)
	// "python" writes the export: $1 is the script, $2 the directory it writes
	sh, err := exec.LookPath("sh") // /bin/sh; Git's on Windows
	if err != nil {
		t.Skip("no sh")
	}
	python := []string{sh, "-c", `mkdir -p "$2" && printf new > "$2/f"`, "sh"}
	if err := RunIRON(context.Background(), python, "m", "iron_export_lm.py", []string{ExportOut}, out, io.Discard, nil); err != nil {
		t.Fatal(err)
	}
	if b, _ := os.ReadFile(filepath.Join(out, "f")); string(b) != "new" {
		t.Errorf("f: %q, the export of before kept", b)
	}
	if _, err := os.Stat(out + ".done"); err != nil {
		t.Error("no out.done after it was made")
	}
}

// TestAMDExportOfSourcesFirst runs the recipe's own export (the one for the memory the model runs
// as) from the sources before an export made by hand here under another name (gpt-oss-20b's
// whole export in ~/models where the recipe's is its 16 places), and that one only when no source
// has the recipe's: never making it then.
func TestAMDExportOfSourcesFirst(t *testing.T) {
	ctx := context.Background()
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home) // the home on Windows
	t.Setenv(IRONEnv, filepath.Join(t.TempDir(), "no-iron"))
	share := t.TempDir()
	if _, err := withSources(t, []string{"file://" + filepath.ToSlash(share) + "?writeback=true"}); err != nil {
		t.Fatal(err)
	}
	m := Model{Name: "X", Repo: "o/x@c0ffee", AMDExport: []string{"lfm3", "--q4"}}
	own := "X.amd-npu2-q4"
	hand := filepath.Join(home, "models", "X.amd-npu2")
	os.MkdirAll(hand, 0o755)
	os.WriteFile(filepath.Join(hand, "manifest.json"), []byte(`{"by":"hand"}`), 0o644)

	// no source has the recipe's: the one made by hand runs, nothing is made or put
	if d, err := AMDExportOf(ctx, m, nil); err != nil || d != hand {
		t.Fatalf("without the recipe's in the sources: %s, %v", d, err)
	}
	if es, _ := shared.ListEntries(ctx, shared.Sources()[0]); len(es) != 0 {
		t.Errorf("put in the source: %v", es)
	}

	// a source has it (put by name, as bonsaiai-dev sources import and models pin do)
	made := filepath.Join(t.TempDir(), own)
	os.MkdirAll(made, 0o755)
	os.WriteFile(filepath.Join(made, "manifest.json"), []byte(`{"by":"source"}`), 0o644)
	if _, err := shared.Describe(made, PlaceEntry(ImportKind, m, cache.AMDTarget, own, ImportedRecipe(m, cache.AMDTarget, own))); err != nil {
		t.Fatal(err)
	}
	if err := shared.PutEntry(ctx, shared.Sources()[0], made); err != nil {
		t.Fatal(err)
	}
	d, err := AMDExportOf(ctx, m, nil)
	if err != nil || d != filepath.Join(AMDRoot(), own) || read(t, filepath.Join(d, "manifest.json")) != `{"by":"source"}` {
		t.Fatalf("with the recipe's in the sources: %s, %v", d, err)
	}
	// and from then on it is here
	if d2, _ := AMDExportOf(ctx, m, nil); d2 != d {
		t.Errorf("the second time: %s", d2)
	}
}
