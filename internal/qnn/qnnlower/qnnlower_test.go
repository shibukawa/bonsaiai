//go:build arm64

package qnnlower_test

import (
	"context"
	"github.com/shibukawa/bonsaiai/internal/qnn/qnnlower"
	"io"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/decode"
	"github.com/shibukawa/bonsaiai/internal/llm/qwen3"
	"github.com/shibukawa/bonsaiai/internal/llm/runner"
	"github.com/shibukawa/bonsaiai/internal/qnn"
)

// backend opens the HTP backend from $BONSAIAI_QNN_LIB copied alone into a temporary folder, so
// that it runs on the Hexagon NPU Runtime Driver, or from the QnnHtp.dll linked in when it is not
// set.
func backend(t *testing.T) *qnn.Backend {
	t.Helper()
	if os.Getenv("BONSAIAI_TEST_NPU") == "" {
		t.Skip("BONSAIAI_TEST_NPU not set")
	}
	dst := ""
	if src := os.Getenv(qnn.LibEnv); src != "" {
		dir, err := os.MkdirTemp("", "bonsaiai-qnn-")
		if err != nil {
			t.Fatal(err)
		}
		raw, err := os.ReadFile(src)
		if err != nil {
			t.Fatal(err)
		}
		dst = filepath.Join(dir, filepath.Base(src))
		if err := os.WriteFile(dst, raw, 0o755); err != nil {
			t.Fatal(err)
		}
	} else if !qnn.Linked() {
		t.Skipf("%s not set and QnnHtp.dll not linked", qnn.LibEnv)
	}
	api, err := qnn.Load(dst)
	if err != nil {
		t.Fatal(err)
	}
	var level uint32
	if os.Getenv("BONSAIAI_TEST_QNN_LOG") != "" {
		level = qnn.LogWarn // to the backend's default stream
	}
	b, err := api.NewBackend(level)
	if err != nil {
		t.Fatal(err)
	}
	if p := os.Getenv("BONSAIAI_TEST_QNN_PERF"); p != "" {
		if err := b.SetPerf(qnn.Perf(p)); err != nil {
			t.Fatal(err)
		}
	}
	if o := os.Getenv("BONSAIAI_TEST_QNN_O"); o != "" {
		qnnlower.Optimization, _ = strconv.Atoi(o)
	}
	t.Cleanup(func() { b.Close() })
	if b.UserDriver() == "" {
		t.Fatal("the backend did not take the Hexagon NPU Runtime Driver path")
	}
	return b
}

func relErr(got, want []float32) float64 {
	var num, den float64
	for i := range want {
		d := float64(got[i] - want[i])
		num += d * d
		den += float64(want[i]) * float64(want[i])
	}
	return math.Sqrt(num / max(den, 1e-30))
}

// A tiny Qwen3 (synthetic weights) with a KV cache, lowered to QNN and run step by step through
// decode.Session, gives the logits of the same MIL program on the CPU interpreter.
func TestTinyQwen3(t *testing.T) {
	b := backend(t)
	cfg, err := qwen3.ParseConfig([]byte(tinyQwen3))
	if err != nil {
		t.Fatal(err)
	}
	w := llm.NewSynthetic(cfg)
	path, err := llm.Convert(qwen3.Arch, cfg, w, filepath.Join(t.TempDir(), "m.mlpackage"), "none", 0,
		llm.Options{Seq: 1, Cache: 16, Format: "fp16"}, io.Discard)
	if err != nil {
		t.Fatal(err)
	}
	m, err := qnnlower.OpenPackage(b, path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	t.Logf("finalize %v, ops %v", m.Finalize, m.Program.Ops)
	{
		// the model as saved and read back, as a compile cache gives it
		bin, err := m.Binary()
		if err != nil {
			t.Fatal(err)
		}
		r, err := qnnlower.LoadBinary(b, bin, m.Meta())
		if err != nil {
			t.Fatal(err)
		}
		defer r.Close()
		m = r
	}
	sq, err := decode.New(decodeProgram(m), cfg)
	if err != nil {
		t.Fatal(err)
	}
	sc, cl, err := runner.OpenSession(context.Background(), nil, []string{path}, cfg)
	if err != nil {
		t.Fatal(err)
	}
	defer cl.Close()
	worst := 0.0
	for _, id := range []int32{3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 47} {
		row, err := llm.TokenRow(w, cfg, id)
		if err != nil {
			t.Fatal(err)
		}
		got, err := sq.Step([][]float32{row})
		if err != nil {
			t.Fatal(err)
		}
		want, err := sc.Step([][]float32{row})
		if err != nil {
			t.Fatal(err)
		}
		worst = max(worst, relErr(got, want))
	}
	t.Logf("worst relative error of the logits %.3g", worst)
	if worst > 5e-3 {
		t.Errorf("relative error %.3g", worst)
	}
}

// tinyQwen3 is a small Qwen3 with what Qwen3-0.6B has: grouped query attention, a head_dim apart
// from hidden_size / heads, Q and K norms, and the output layer tied to the embeddings.
const tinyQwen3 = `{"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "attention_bias": false,
	"attention_dropout": 0.0, "bos_token_id": 151643, "eos_token_id": 151645, "head_dim": 16,
	"hidden_act": "silu", "hidden_size": 48, "intermediate_size": 64, "max_position_embeddings": 40960,
	"max_window_layers": 3, "num_attention_heads": 4, "num_hidden_layers": 3, "num_key_value_heads": 2,
	"rms_norm_eps": 1e-06, "rope_scaling": null, "rope_theta": 1000000, "sliding_window": null,
	"tie_word_embeddings": true, "use_cache": true, "use_sliding_window": false, "vocab_size": 48}`

// decodeProgram returns the model as a decode.Program: its inputs and outputs are fp16 buffers
// by MIL name, which a run hands to QnnGraph_execute as client buffers.
func decodeProgram(m *qnnlower.Model) decode.Program {
	return decode.Program{In: m.In(), Out: m.Out(), InShape: m.Program.InShape, OutShape: m.Program.OutShape, Run: m.Run}
}

func argmax(v []float32) int32 {
	best := 0
	for i := range v {
		if v[i] > v[best] {
			best = i
		}
	}
	return int32(best)
}
