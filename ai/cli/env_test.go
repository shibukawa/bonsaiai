package cli

import (
	"bytes"
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/aieng"
)

// env says that the app runs the models in its own process only when it does: with the engine
// linked, and BONSAIAI_DAEMON off, or auto without bonsaiaid or with other settings than its.
func TestEnvWhoRunsTheModels(t *testing.T) {
	was := aieng.E
	defer func() { aieng.E = was }()
	const own, none = "prepares and runs the models in its own process", "links no engine"
	for _, c := range []struct {
		mode, err string
		engine    bool
		want      string
	}{
		{"off", "", true, own},
		{"off", "", false, none},
		{"on", "no socket", true, "runs no model without it"},
		{"on", "no socket", false, "runs no model without it"},
		{"auto", "no socket", true, own},
		{"auto", "no socket", false, none},
		{"auto", "", true, own},
		{"auto", "", false, none},
	} {
		aieng.E = nil
		if c.engine {
			aieng.E = struct{ aieng.Engine }{}
		}
		var b bytes.Buffer
		writeEnv(&b, envJSON{App: "app", Through: "here", Error: c.err}, c.mode)
		line, _, _ := strings.Cut(b.String(), "\n")
		if !strings.Contains(line, c.want) || c.want != own && strings.Contains(line, own) {
			t.Errorf("%s, error %q, engine %v: %q, want %q", c.mode, c.err, c.engine, line, c.want)
		}
	}
}
