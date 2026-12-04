package bonsaiai

import (
	"path/filepath"
	"time"

	devenv "github.com/shibukawa/bonsaiai/internal/dev"
)

// timing (BONSAIAI_DEV=timing, internal/dev.TimeRun) sums each graph's runs (Request.Run: submit
// and wait) and the time between them, and writes them to stderr every 5 seconds: what a step of a
// model costs a part on any backend, to compare NPUs (docs/design/performance.md).
var timing = devenv.On("timing")

// graphName is what timing calls a graph: its folder and file, and its function.
func graphName(src GraphSource) string {
	n := filepath.Base(filepath.Dir(src.Path)) + "/" + filepath.Base(src.Path)
	if src.Function != "" {
		n += ":" + src.Function
	}
	return n
}

func recordRun(g *Graph, t0, t1 time.Time) {
	var in, out int
	for _, a := range g.args {
		if a.Kind == ArgInput {
			in += a.Bytes
		} else {
			out += a.Bytes
		}
	}
	devenv.TimeRun(g.name, t0, t1, in, out)
}
