package llm

import (
	"context"
	"errors"
	"testing"

	shared "github.com/shibukawa/hwnpu/internal/store"
)

// TestMayConvertFetching downloads what a conversion reads only in a download ahead
// (store.WithInputsAhead), not in a fetch of nothing converted alone nor without a checkpoint.
func TestMayConvertFetching(t *testing.T) {
	only := shared.WithFetchOnly(context.Background())
	for _, c := range []struct {
		name  string
		ctx   context.Context
		fetch bool
	}{
		{"fetch only", only, false},
		{"ahead", shared.WithInputsAhead(only), true},
		{"ahead, no checkpoint", shared.WithInputsAhead(shared.WithNoCheckpoint(only)), false},
	} {
		fetched := false
		err := MayConvertFetching(c.ctx, "/nowhere/x.coreai", func() error { fetched = true; return nil })
		var nf *NotFetchedError
		if !errors.As(err, &nf) || fetched != c.fetch {
			t.Errorf("%s: %v, fetched %v", c.name, err, fetched)
		}
	}
	// converting: nothing fetched ahead, the conversion fetches
	if err := MayConvertFetching(context.Background(), "/nowhere/x.coreai", func() error { t.Error("fetched"); return nil }); err != nil {
		t.Error(err)
	}
}
