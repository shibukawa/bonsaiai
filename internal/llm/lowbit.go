package llm

import (
	"context"

	"github.com/shibukawa/bonsaiai/internal/llm/experts"
)

// HostLowbit is a model whose host's experts can be written in internal/lowbit's formats of 2
// and 3 bits from its release (experts.WriteLowbitPack), for machines whose memory does not hold
// them in MXFP4 (Qwen4-35B-A3B's on 16 GB: models.yaml's experts, model-recipes.yaml's
// apple.experts).
type HostLowbit interface {
	HostRouted
	// LowbitRows are the release's experts of the Hugging Face repository repo, read from local
	// (its directory in the cache) when the release is there whole.
	LowbitRows(ctx context.Context, repo, local string) (experts.ExpertRows, error)
}
