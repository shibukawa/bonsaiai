package chat

import (
	"testing"

	"github.com/shibukawa/bonsaiai/internal/llm"
)

// Qwen4-35B-A3B on the Hexagon NPU has its program for prompts from 24 GB (the recipe's
// prefill_from): none on 16 GB unless asked, one on 32, and the Neural Engine's as they were.
func TestPrefillFor(t *testing.T) {
	m := modelNamed("Qwen4-35B-A3B")
	for _, c := range []struct {
		memory, backend, prefill, want string
	}{
		{"16", llm.BackendQNN, "", PrefillOff},
		{"16", llm.BackendQNN, PrefillAuto, PrefillOff},
		{"16", llm.BackendQNN, PrefillOn, PrefillOn},
		{"24", llm.BackendQNN, "", ""},
		{"32", llm.BackendQNN, PrefillAuto, PrefillAuto},
		{"16", llm.BackendCoreAI, "", ""},
	} {
		t.Setenv(MemoryEnv, c.memory)
		if got := PrefillFor(m.Name, m.Repo, c.backend, c.prefill, 0); got != c.want {
			t.Errorf("%s GB, %s, prefill %q: %q, want %q", c.memory, c.backend, c.prefill, got, c.want)
		}
	}
	lfm := modelNamed("LFM3-1.7B")
	t.Setenv(MemoryEnv, "8")
	if got := PrefillFor(lfm.Name, lfm.Repo, llm.BackendQNN, "", 0); got != "" {
		t.Errorf("LFM3-1.7B on 8 GB: %q", got)
	}
	// the form of another machine's memory (bonsaiai-dev models package --memory 16 on 32 GB)
	t.Setenv(MemoryEnv, "32")
	if got := PrefillFor(m.Name, m.Repo, llm.BackendQNN, "", m.On(16).RunsOn); got != PrefillOff {
		t.Errorf("the 16 GB form on 32 GB: %q, want off", got)
	}
}
