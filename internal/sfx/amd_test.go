package sfx

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

// The text encoder's format is the recipe's unless the definitions' settings ask for one
// (text-format, in the Core AI conversion's names).
func TestWithText(t *testing.T) {
	args := []string{"/r", "{out}", "--text", "bf16"}
	for _, c := range []struct {
		text string
		want []string
	}{
		{"", args},
		{"lut8", []string{"/r", "{out}", "--text", "q8"}},
		{"int8", []string{"/r", "{out}", "--text", "q8"}},
		{"fp16", args},
	} {
		if got := withText(args, c.text); !slices.Equal(got, c.want) {
			t.Errorf("%q: %v, want %v", c.text, got, c.want)
		}
	}
	if got := withText([]string{"/r"}, "lut8"); !slices.Equal(got, []string{"/r", "--text", "q8"}) {
		t.Errorf("no --text: %v", got)
	}
	if withText(args, "lut8"); args[3] != "bf16" {
		t.Error("the recipe's args changed")
	}
}

// TestAMDWindows: an export of the pair groups over 30 and 60 seconds (model.json frames) is
// whole only with both windows' groups, and its Paths give both; one of none runs 30 s alone.
func TestAMDWindows(t *testing.T) {
	dir := t.TempDir()
	touch := func(rel string) {
		t.Helper()
		p := filepath.Join(dir, rel)
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte("{}"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	for _, f := range []string{"text/manifest.json", "dit-context/manifest.json", "dit-textkv/manifest.json", "host/text.safetensors",
		"host/timing.safetensors", "tokenizer/tokenizer.json"} {
		touch(f)
	}
	touch("text_encoder/config.json")
	cfg := `{"model_type":"qwen3","hidden_size":2048,"num_hidden_layers":28,"num_attention_heads":16,"num_key_value_heads":8,"head_dim":128,"intermediate_size":6144,"rms_norm_eps":1e-6,"rope_theta":1000000,"vocab_size":151936}`
	if err := os.WriteFile(filepath.Join(dir, "text_encoder", "config.json"), []byte(cfg), 0o644); err != nil {
		t.Fatal(err)
	}
	for _, st := range DACStages() {
		touch(fmt.Sprintf("dac-%d/manifest.json", st.Index))
	}
	for first := 0; first < DitLayers; first += 5 {
		touch(fmt.Sprintf("dit-pair-%d/manifest.json", first))
	}
	model := func(frames string) {
		t.Helper()
		js := `{"kind":"moss-sfx","group":5,"pair":true` + frames + `}`
		if err := os.WriteFile(filepath.Join(dir, "model.json"), []byte(js), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	model("")
	if !IsIronExport(dir) {
		t.Fatal("an export of 30 s alone is not whole")
	}
	model(`,"frames":[1500,3000]`)
	if IsIronExport(dir) {
		t.Fatal("an export of 60 s without dit-pair-f3000-N is whole")
	}
	for first := 0; first < DitLayers; first += 5 {
		touch(fmt.Sprintf("dit-pair-f3000-%d/manifest.json", first))
	}
	if !IsIronExport(dir) {
		t.Fatal("an export of 30 and 60 s is not whole")
	}
	p, err := AMDPaths(dir)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(p.Frames, []int{1500, 3000}) || p.TextKV == "" || filepath.Base(p.Blocks[1]) != "dit-pair-5" ||
		len(p.Windows[3000]) != 6 || filepath.Base(p.Windows[3000][5]) != "dit-pair-f3000-25" {
		t.Errorf("AMDPaths: frames %v, textkv %q, blocks %v, windows %v", p.Frames, p.TextKV, p.Blocks, p.Windows)
	}
	if g := (&Generator{p: p}); g.MaxSeconds() != 60 || g.FramesFor(45) != 3000 || g.FramesFor(30) != 1500 {
		t.Errorf("Generator: max %d s, 45 s over %d frames, 30 s over %d", g.MaxSeconds(), g.FramesFor(45), g.FramesFor(30))
	}
	var m ironModel
	m.Frames, m.Pair = []int{1500, 3000}, true
	if err := m.check(); err != nil {
		t.Error(err)
	}
	for _, bad := range []ironModel{{Frames: []int{3000}, Pair: true}, {Frames: []int{1500, 3000}}, {Frames: []int{1500, 2000}, Pair: true}} {
		if bad.check() == nil {
			t.Errorf("%+v: no error", bad)
		}
	}
	if got := groupDirOf(dir, 25, true, 3000); got != filepath.Join(dir, "dit-pair-f3000-25") {
		t.Errorf("groupDirOf: %s", got)
	}
	if pairRows(Frames) != 1536 || pairRows(3000) != 3072 {
		t.Errorf("pairRows: %d, %d", pairRows(Frames), pairRows(3000))
	}
}
