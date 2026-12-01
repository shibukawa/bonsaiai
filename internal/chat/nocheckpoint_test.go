package chat

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/llm"
)

// bonsaiai-dev models fetch --no-checkpoint: FetchWeights downloads nothing, it says what is not
// here (llm.NotFetchedError), and gives a checkpoint already here as before.
func TestFetchWeightsNoCheckpoint(t *testing.T) {
	t.Setenv("BONSAIAI_CACHE", t.TempDir())
	t.Setenv("BONSAIAI_MODEL_SOURCE", "")
	ctx := llm.WithNoCheckpoint(context.Background())
	const repo = "example/no-such-model"

	_, err := FetchWeights(ctx, repo, nil)
	var nf *llm.NotFetchedError
	if !errors.As(err, &nf) {
		t.Fatalf("FetchWeights without the checkpoint here: %v, want a NotFetchedError", err)
	}

	// several files: the index and every file it names
	dir := RepoDir(repo)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	index := filepath.Join(dir, "model.safetensors.index.json")
	if err := os.WriteFile(index, []byte(`{"weight_map":{"a":"model-1.safetensors","b":"model-2.safetensors"}}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "model-1.safetensors"), nil, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := FetchWeights(ctx, repo, nil); !errors.As(err, &nf) {
		t.Fatalf("FetchWeights with a shard missing: %v, want a NotFetchedError", err)
	}
	if err := os.WriteFile(filepath.Join(dir, "model-2.safetensors"), nil, 0o644); err != nil {
		t.Fatal(err)
	}
	if p, err := FetchWeights(ctx, repo, nil); err != nil || p != filepath.Join(dir, "model.safetensors") {
		t.Fatalf("FetchWeights with every shard here: %q, %v", p, err)
	}
}
