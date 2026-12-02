package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/alecthomas/kong"
	"github.com/shibukawa/bonsaiai/ai"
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
	if err != nil || d.Name != "my_export" || d.Extends != "LFM3-1.7B" || d.Programs["iron"][0] != dir {
		t.Errorf("export %+v, %v", d, err)
	}
}

// The API keys come from --api-key and --api-key-file; an address other than the machine's own
// wants one, unless --no-api-key.
func TestKeys(t *testing.T) {
	file := filepath.Join(t.TempDir(), "keys")
	os.WriteFile(file, []byte("# the team's\nk2\n\n k3 \n"), 0o600)
	c := cli{Listen: "0.0.0.0:8080", APIKey: "k1", APIKeyFile: file}
	keys, err := c.keys()
	if err != nil || len(keys) != 3 || keys[0] != "k1" || keys[2] != "k3" {
		t.Errorf("keys %q, %v", keys, err)
	}
	if _, err := (&cli{Listen: "0.0.0.0:8080"}).keys(); err == nil || !strings.Contains(err.Error(), "--api-key") {
		t.Errorf("no key on the network: %v", err)
	}
	if _, err := (&cli{Listen: ":8080", NoAPIKey: true}).keys(); err != nil {
		t.Errorf("--no-api-key: %v", err)
	}
	if keys, err := (&cli{Listen: "127.0.0.1:8080"}).keys(); err != nil || len(keys) != 0 {
		t.Errorf("loopback: %q %v", keys, err)
	}
}
