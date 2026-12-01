package ming

import (
	"math"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/imagegen/ming/mil"
)

func testDit(w, h int) mil.Dit {
	return mil.Dit{Width: w, Height: h, Hidden: 8, Heads: 1, HeadDim: 128, Latent: 64, Layers: 30, Refiners: 2,
		Axes: []int{32, 48, 48}, Theta: 256, CapRows: 512}
}

// The patches are Ming's patchify_and_embed's: (row, column) of 2 x 2 patches, each (dy, dx,
// channel); unpatchify is the inverse.
func TestNEPatchify(t *testing.T) {
	c := testDit(64, 32)
	lat := make([]float32, 16*4*8)
	for i := range lat {
		lat[i] = float32(i)
	}
	p := patchify(lat, c)
	// patch (row 1, column 2), dy 1, dx 0, channel 3: latent (3, 2*1+1, 2*2+0)
	if got, want := p[(1*c.GW()+2)*64+(1*2+0)*16+3], lat[(3*4+3)*8+4]; got != want {
		t.Errorf("patch value %g, want %g", got, want)
	}
	back := unpatchify(p, c)
	for i := range lat {
		if back[i] != lat[i] {
			t.Fatalf("value %d: %g back as %g", i, lat[i], back[i])
		}
	}
}

// A group takes the noise refiner's rows (first group), its layers' and the final layer's (last).
func TestGroupMods(t *testing.T) {
	c := testDit(512, 512)
	E := c.Hidden
	all := make([]float32, (mil.ModsPerBlock*(c.Refiners+c.Layers)+1)*E)
	for i := range all {
		all[i] = float32(i / E) // the row's number
	}
	g0 := groupMods(c, all, DitGroup{First: 0, Count: 5})
	if len(g0) != mil.DitMods(c, 0, 5)*E || g0[8*E] != 8 || g0[len(g0)-1] != 27 {
		t.Errorf("first group: %d rows, row 8 %g, last %g", len(g0)/E, g0[8*E], g0[len(g0)-1])
	}
	g5 := groupMods(c, all, DitGroup{First: 25, Count: 5})
	last := float32(mil.ModsPerBlock * (c.Refiners + c.Layers)) // the final layer's row
	if len(g5) != mil.DitMods(c, 25, 5)*E || g5[0] != float32(mil.ModsPerBlock*(c.Refiners+25)) || g5[len(g5)-1] != last {
		t.Errorf("last group: %d rows, first %g, last %g (want %g)", len(g5)/E, g5[0], g5[len(g5)-1], last)
	}
}

// A text row's three positions are one: Ling's video_rope is then the plain RoPE of the position.
func TestLingRopeText(t *testing.T) {
	l := mil.Ling{RotaryDim: 64, Theta: 600000}
	cos, sin := l.Rope([]mil.Position{{7, 7, 7}, {47, 47, -80}})
	for d := range 64 {
		a := 7 * 1 / math.Pow(600000, float64(2*(d%32))/64)
		if math.Abs(float64(cos[d])-math.Cos(a)) > 1e-5 || math.Abs(float64(sin[d])-math.Sin(a)) > 1e-5 {
			t.Fatalf("dim %d: %g %g, want %g %g", d, cos[d], sin[d], math.Cos(a), math.Sin(a))
		}
	}
	// a learned query's: dimension 1 (odd, under 24) takes w, 24 takes t
	a1, a24 := -80/math.Pow(600000, 2.0/64), 47/math.Pow(600000, 48.0/64)
	if math.Abs(float64(cos[64+1])-math.Cos(a1)) > 1e-5 || math.Abs(float64(cos[64+24])-math.Cos(a24)) > 1e-5 {
		t.Errorf("query row: dims 1 and 24 %g %g, want %g %g", cos[64+1], cos[64+24], math.Cos(a1), math.Cos(a24))
	}
}
