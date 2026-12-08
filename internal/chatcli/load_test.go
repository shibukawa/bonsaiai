package chatcli

import (
	"slices"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/systemone"
)

// The memory to run a model as: a tag of memory over --memory, none (0) without either (bonsaiaid
// keeps it: internal/aiengine's TestKeepMemory).
func TestMemoryGiven(t *testing.T) {
	for _, c := range []struct {
		name   string
		memory int
		want   int
	}{
		{"LFM3-1.7B", 0, 0},
		{"LFM3-1.7B", 8, 8},
		{"lfm3:8g", 0, 8},
		{"lfm3:16gb", 8, 16},
		{"qwen3.5:2b", 8, 8},
		{"LFM3-1.7B", -1, 0},
	} {
		if got := memoryGiven(c.name, &ConvertFlags{Memory: c.memory}); got != c.want {
			t.Errorf("%s --memory %d: %d, want %d", c.name, c.memory, got, c.want)
		}
	}
}

// The defaults the command copies, so as to import no engine, are the engine's.
func TestDefaultsOfTheEngine(t *testing.T) {
	if MTPAuto != chat.MTPAuto || !slices.Equal(DefaultEmbedSeqs, chat.DefaultEmbedSeqs) || !slices.Equal(DefaultSystemSeqs, systemone.DefaultSeqs) {
		t.Errorf("mtp %q, embed seqs %v, systemone seqs %v: not internal/chat's and internal/systemone's", MTPAuto, DefaultEmbedSeqs, DefaultSystemSeqs)
	}
	if backendEnv != llm.BackendEnv || backendCoreML != llm.BackendCoreML || backendCoreAI != llm.BackendCoreAI {
		t.Errorf("backends %q %q %q: not internal/llm's", backendEnv, backendCoreML, backendCoreAI)
	}
}

func TestIsPath(t *testing.T) {
	for name, want := range map[string]bool{
		"LFM3-1.7B": false, "translate": false, "LiquidAI/LFM3-1.7B": false, "chat:16g": false,
		"~/models/LFM3-1.7B.amd-npu2": true, "./x": true, "/abs/x": true, "a/b/c": true,
	} {
		if IsPath(name) != want {
			t.Errorf("IsPath(%q) = %v", name, !want)
		}
	}
}
