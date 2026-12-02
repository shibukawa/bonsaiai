package chat

import (
	"context"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/llm"
)

// TestConvertFormatIntel: a conversion for Intel's NPU takes the recipe's intel.convert.format,
// and the code's when the recipe gives none or no model is known; Core ML's is the code's.
func TestConvertFormatIntel(t *testing.T) {
	yunet, ok := Lookup("YuNet")
	if !ok {
		t.Fatal("no YuNet")
	}
	klein, ok := Lookup("FLUX.2-klein-4B") // no form for Intel's NPU: no intel.convert
	if !ok {
		t.Fatal("no FLUX.2-klein-4B")
	}
	for _, c := range []struct {
		ctx           context.Context
		backend, want string
	}{
		{WithModel(context.Background(), yunet), llm.BackendIntel, "fp16"},
		{WithModel(context.Background(), klein), llm.BackendIntel, "code"},
		{context.Background(), llm.BackendIntel, "code"},
		{WithModel(context.Background(), yunet), llm.BackendCoreML, "code"},
	} {
		if got, err := ConvertFormat(c.ctx, "", c.backend, "code"); err != nil || got != c.want {
			t.Errorf("%s: %q, %v; want %q", c.backend, got, err, c.want)
		}
	}
}
