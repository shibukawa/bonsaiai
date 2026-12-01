package music

import (
	"path/filepath"
	"slices"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/llm"
)

// TestPlannedPrograms: Core AI's programs in their exports as prepare names them, Core ML's
// packages by their own names; the programs Open loads first.
func TestPlannedPrograms(t *testing.T) {
	s := Setup{Dir: "/m", Backend: llm.BackendCoreAI, Text: true, AudioStyle: true, Encoder: true}
	var got []string
	for _, p := range PlannedPrograms(s, "lut8") {
		got = append(got, filepath.ToSlash(p.Path))
		if p.Opened != (len(got) <= 3) {
			t.Errorf("%s opened %v", p.Path, p.Opened)
		}
	}
	want := []string{
		"/m/mrt2-small-r2-lut8.coreai/temporal.aimodel",
		"/m/mrt2-small-r2-lut8.coreai/depth.aimodel",
		"/m/mrt2-spectrostream-decoder-t41-r4-fp16.coreai/decoder.aimodel",
		"/m/mrt2-spectrostream-encoder-t41-r4-fp16.coreai/encoder.aimodel",
		"/m/mrt2-musiccoca-text-r1-fp16.coreai/text.aimodel",
		"/m/mrt2-musiccoca-music-r1-fp16.coreai/music.aimodel",
	}
	if !slices.Equal(got, want) {
		t.Errorf("Core AI %q, want %q", got, want)
	}
	s.Backend, s.Text, s.AudioStyle, s.Encoder = llm.BackendCoreML, false, false, false
	got = nil
	for _, p := range PlannedPrograms(s, "") {
		got = append(got, filepath.ToSlash(p.Path))
	}
	want = []string{"/m/mrt2-small-temporal-r2-lut8.mlpackage", "/m/mrt2-small-depth-r2-lut8.mlpackage", "/m/mrt2-small-decoder-t41-r4-fp16.mlpackage"}
	if !slices.Equal(got, want) {
		t.Errorf("Core ML %q, want %q", got, want)
	}
	// on Core AI a run reads no checkpoint: its exports hold what it had
	if f := PlannedFiles(Setup{Backend: llm.BackendCoreAI}, false); slices.Contains(f, Files[0]) {
		t.Errorf("run files %q hold the checkpoint", f)
	}
	if f := PlannedFiles(Setup{Backend: llm.BackendCoreAI}, true); !slices.Contains(f, Files[0]) {
		t.Errorf("conversion files %q lack the checkpoint", f)
	}
}
