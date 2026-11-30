package main

import (
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/alecthomas/kong"
	"github.com/shibukawa/hwnpu/ai"
)

func TestFlags(t *testing.T) {
	var c cli
	p, err := kong.New(&c)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := p.Parse(nil); err != nil {
		t.Fatal(err)
	}
	if c.Listen != "127.0.0.1:8080" || c.Model != "LFM3-1.7B" || !c.Others || c.UnloadAfter != 10*time.Minute || c.ThinkBudget != 1024 || c.Think != nil {
		t.Errorf("defaults %+v", c)
	}
	if _, err := p.Parse([]string{"-m", "", "--no-others", "--default", "Qwen3.5-0.8B", "--unload-after", "0"}); err != nil {
		t.Fatal(err)
	}
	if len(split(c.Model)) != 0 || c.Others || c.Default != "Qwen3.5-0.8B" || c.UnloadAfter != 0 {
		t.Errorf("given %+v", c)
	}
}

// An export's directory is a model like the one it was exported from, named by the directory.
func TestExport(t *testing.T) {
	for name, want := range map[string]bool{"LFM3-1.7B": false, "LiquidAI/LFM3-1.7B": false, "~/models/x.amd-npu2": true, "./x": true, "/abs/x": true} {
		if isPath(name) != want {
			t.Errorf("isPath(%q) = %v", name, !want)
		}
	}
	dir := filepath.Join(t.TempDir(), "my export")
	if _, err := export(nil, dir); err == nil {
		t.Error("a directory without manifest.json")
	}
	os.MkdirAll(dir, 0o755)
	os.WriteFile(filepath.Join(dir, "manifest.json"), []byte("{}"), 0o644)
	d, err := export(&ai.Catalog{}, dir)
	if err != nil || d.Name != "my_export" || d.Like != "LFM3-1.7B" || d.Programs["iron"][0] != dir {
		t.Errorf("export %+v, %v", d, err)
	}
}
