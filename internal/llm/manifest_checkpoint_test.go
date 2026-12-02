package llm

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/cache"
)

// An export made on another machine names the checkpoint in that machine's cache: it is read
// from the same place in this one's.
func TestLocalCheckpoint(t *testing.T) {
	root := t.TempDir()
	cache.SetRoot(root)
	t.Cleanup(func() { cache.SetRoot("") })
	for _, rel := range []string{"original/openai/gpt-oss-20b/model.safetensors.index.json", "derived/Qwen/Qwen3.6-35B-A3B/model.safetensors.index.json", "experts/openai/gpt-oss-20b/experts.safetensors"} {
		local := filepath.Join(root, rel)
		if err := os.MkdirAll(filepath.Dir(local), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(local, []byte("{}"), 0o644); err != nil {
			t.Fatal(err)
		}
		other := filepath.Join("/Users/someone/Library/Caches/bonsaiai", rel)
		if got := localCheckpoint(other); got != local {
			t.Errorf("localCheckpoint(%s) = %s, want %s", other, got, local)
		}
		if got := localCheckpoint(local); got != local {
			t.Errorf("localCheckpoint(%s) = %s, want it kept", local, got)
		}
	}
	missing := "/Users/someone/Library/Caches/bonsaiai/original/none/model.safetensors"
	if got := localCheckpoint(missing); got != missing {
		t.Errorf("localCheckpoint(%s) = %s, want it kept", missing, got)
	}
}

// The pack of the experts is taken in place of the checkpoint an export names, the release's or
// a derived one's (Qwen3.6: a machine that took the pack from the sources has no derived
// checkpoint), whatever the derived folder's revision.
func TestLocalCheckpointPack(t *testing.T) {
	root := t.TempDir()
	cache.SetRoot(root)
	t.Cleanup(func() { cache.SetRoot("") })
	pack := filepath.Join(root, "experts", "Qwen", "Qwen3.6-35B-A3B", "experts.safetensors")
	if err := os.MkdirAll(filepath.Dir(pack), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(pack, []byte("{}"), 0o644); err != nil {
		t.Fatal(err)
	}
	for _, rel := range []string{"derived/Qwen/Qwen3.6-35B-A3B/model.safetensors.index.json", "derived/Qwen/Qwen3.6-35B-A3B@abc123/model.safetensors.index.json", "original/Qwen/Qwen3.6-35B-A3B/model.safetensors.index.json"} {
		other := filepath.Join("/Users/someone/Library/Caches/bonsaiai", filepath.FromSlash(rel))
		if got := localCheckpoint(other); got != pack {
			t.Errorf("localCheckpoint(%s) = %s, want the pack %s", other, got, pack)
		}
	}
}
