package flmdec

import (
	"strings"

	"github.com/shibukawa/bonsaiai/internal/llm/nemotronh"
)

// A Nemotron-H config's derived sizes (nemotronh keeps its own unexported).

// NHInner is a Mamba-2 layer's values: its heads times their dimension.
func NHInner(c *nemotronh.Config) int { return c.MambaHeads * c.MambaHeadDim }

// NHConvDim is the Mamba-2 convolution's channels: x, B and C.
func NHConvDim(c *nemotronh.Config) int { return NHInner(c) + 2*c.NGroups*c.StateSize }

// NHInProj is in_proj's rows: z, xBC and dt.
func NHInProj(c *nemotronh.Config) int { return NHInner(c) + NHConvDim(c) + c.MambaHeads }

// NHHas says whether some block is of kind k.
func NHHas(c *nemotronh.Config, k byte) bool { return strings.IndexByte(c.Pattern, k) >= 0 }
