package chat

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/catalog"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/gptoss"
)

// deviceMoE is a mixture of experts whose experts run in a program of the Neural Engine
// (llm.Routed, not llm.HostRouted), as no architecture of the whitelist is now: gpt-oss with its
// host's experts hidden. Registered once, for TestPrepareMoEOnM1.
type deviceMoE struct{ llm.Routed }

func init() {
	llm.Register(&llm.Arch{Name: "test-device-moe", Title: "a test's MoE", ModelTypes: []string{"test_device_moe"},
		LoadConfig: func(raw []byte) (llm.Model, error) {
			c, err := gptoss.ParseConfig([]byte(strings.Replace(string(raw), "test_device_moe", "gpt_oss", 1)))
			if err != nil {
				return nil, err
			}
			return deviceMoE{c}, nil
		}})
}

// A mixture of experts (llm.Routed) is refused on an M1 before anything past config.json
// downloads: its experts' program needs gather_nd, which an M1's Neural Engine does not take.
func TestPrepareMoEOnM1(t *testing.T) {
	cacheHere(t)
	defer func(f func() string) { catalog.ChipName = f }(catalog.ChipName)
	catalog.ChipName = func() string { return "M1" }
	config := `{"model_type": "test_device_moe", "head_dim": 16,
		"hidden_size": 64, "intermediate_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4,
		"num_key_value_heads": 2, "num_local_experts": 4, "num_experts_per_tok": 2, "vocab_size": 256,
		"layer_types": ["sliding_attention", "full_attention"], "sliding_window": 16, "rms_norm_eps": 1e-5,
		"rope_theta": 150000, "max_position_embeddings": 256}`
	var asked []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		asked = append(asked, r.URL.Path)
		if r.URL.Path != "/org/moe/resolve/main/config.json" {
			http.NotFound(w, r)
			return
		}
		io.WriteString(w, config)
	}))
	defer srv.Close()
	defer func(u string) { hubURL = u }(hubURL)
	hubURL = srv.URL + "/"
	_, err := Prepare(context.Background(), Setup{Dir: filepath.Join(t.TempDir(), "moe"), Repo: "org/moe", Backend: "coreai", Log: io.Discard})
	if err == nil || !strings.Contains(err.Error(), "M2 or later") {
		t.Fatalf("Prepare on an M1: %v", err)
	}
	if len(asked) != 1 {
		t.Errorf("asked for %q, want config.json alone", asked)
	}
}
