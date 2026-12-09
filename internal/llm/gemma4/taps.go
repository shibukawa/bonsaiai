package gemma4

import (
	"fmt"
	"slices"
	"strconv"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/mlpackage"
)

// Taps parses the Arch param taps of a model of layers layers: the layers K whose entering hidden
// state a drafter reads (tap_K), in increasing order; none for "".
func Taps(v string, layers int) ([]int, error) {
	if v == "" {
		return nil, nil
	}
	var ks []int
	for _, f := range strings.Split(v, ",") {
		k, err := strconv.Atoi(strings.TrimSpace(f))
		if err != nil || k < 1 || k > layers || (len(ks) > 0 && k <= ks[len(ks)-1]) {
			return nil, fmt.Errorf("gemma4: taps %q: layers K from 1 to %d in increasing order", v, layers)
		}
		ks = append(ks, k)
	}
	return ks, nil
}

// taps are the layers K whose entering hidden state the program outputs (Arch param taps), nil
// for none; a bad value fails the build.
func (m *builder) taps() []int {
	ks, err := Taps(Arch.Param(m.opts.Options, "taps"), m.cfg.NumLayers)
	if err != nil {
		m.Fail("%v", err)
	}
	return ks
}

// tap outputs h, the hidden state after layer i (entering layer i+1), as tap_K for K = i+1 when
// the program's taps have it.
func (m *builder) tap(i int, h *mlpackage.Var) {
	if slices.Contains(m.taps(), i+1) {
		m.Output(h, fmt.Sprintf("tap_%d", i+1))
	}
}
