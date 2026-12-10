package flmdec

import "testing"

// TestPlanQwen4 checks Plan against the engine's plans for Qwen4-35B-A3B's rounds
// (qwen4_moe_decode.cpp's plan, as tabulated from it).
func TestPlanQwen4(t *testing.T) {
	for _, c := range []struct {
		name                  string
		N, K, force           int
		pk                    bool
		S, NC, NB, G, XU, WCh int
		pkWords               uint32
	}{
		{"hcd", 256, 8192, 0, false, 2, 16, 2, 1, 2, 151552, 0},
		{"hcu", 8192, 256, 0, false, 1, 1, 4, 8, 1, 151552, 0},
		{"shgu", 1024, 2048, 0, true, 1, 8, 4, 1, 1, 151552, 35520},
		{"shd", 2048, 512, 0, true, 1, 2, 4, 2, 1, 75776, 17760},
		{"out", 2048, 4096, 0, true, 1, 16, 4, 2, 2, 606208, 139712},
		{"in_g", 12352, 2048, 4, true, 1, 8, 4, 13, 1, 1970176, 453472},
		{"in_a", 9216, 2048, 0, true, 1, 8, 6, 6, 1, 1363968, 313760},
		{"lm", 248320, 2048, 0, true, 1, 8, 6, 162, 1, 36827136, 8460864},
	} {
		r, err := Plan(c.N, c.K, 0, c.force, c.pk)
		if err != nil {
			t.Fatal(err)
		}
		if r.S != c.S || r.NC != c.NC || r.NB != c.NB || r.G != c.G || r.XU != c.XU || r.WCh != c.WCh || (c.pk && r.PkWords != c.pkWords) {
			t.Errorf("%s: S %d nc %d nb %d G %d xu %d w_ch %d pk %d", c.name, r.S, r.NC, r.NB, r.G, r.XU, r.WCh, r.PkWords)
		}
	}
}
