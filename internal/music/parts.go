package music

// What a preparation of the music will download and compile, known before it starts (ai.Plan's
// parts): the names Prepare gives its programs, without converting or fetching anything. Kept
// apart from the files hashed as the music's conversion (model-recipes.yaml leaves it out,
// internal/recipe CodeHash): it names, it converts nothing (2026-12-01).

import (
	"cmp"
	"fmt"
	"path/filepath"
	"slices"

	"github.com/shibukawa/bonsaiai/internal/llm"
)

// PlannedProgram is a program Prepare makes of a Setup: its path (Core AI's in its export,
// llm.CoreAIExport's NAME.coreai/ROLE.aimodel; Core ML's NAME.mlpackage) and whether Open loads
// it (the encoder and MusicCoCa's sides load at their first use: a clip continued, a style).
type PlannedProgram struct {
	Path   string
	Opened bool
}

// PlannedPrograms are the programs Prepare makes of s for its backend (Core AI or Core ML; not
// Intel's), the language model's first, format the depth and temporal transformers' (Prepare's:
// s.Format, else the recipe's on Core AI, else lut8), as prepare names them.
func PlannedPrograms(s Setup, format string) []PlannedProgram {
	format = cmp.Or(format, "lut8")
	ext := ".mlpackage"
	coreai := s.Backend == llm.BackendCoreAI
	if coreai {
		ext = ".aimodel"
	}
	name := func(export, role, legacy string) string {
		if coreai {
			return filepath.Join(s.Dir, export+".coreai", role+ext)
		}
		return filepath.Join(s.Dir, legacy+ext)
	}
	lm := fmt.Sprintf("mrt2-small-r%d-%s", Revision, format)
	ss := func(kind string) string {
		return name(fmt.Sprintf("mrt2-spectrostream-%s-t%d-r%d-fp16", kind, DecodeFrames+decodeContext, ssRevision), kind,
			fmt.Sprintf("mrt2-small-%s-t%d-r%d-fp16", kind, DecodeFrames+decodeContext, ssRevision))
	}
	out := []PlannedProgram{
		{name(lm, "temporal", fmt.Sprintf("mrt2-small-temporal-r%d-%s", Revision, format)), true},
		{name(lm, "depth", fmt.Sprintf("mrt2-small-depth-r%d-%s", Revision, format)), true},
		{ss("decoder"), true},
	}
	if s.Encoder {
		out = append(out, PlannedProgram{ss("encoder"), false})
	}
	if s.Text {
		n := fmt.Sprintf("mrt2-musiccoca-text-r%d-fp16", musicCoCaRevision)
		out = append(out, PlannedProgram{name(n, "text", n), false})
	}
	if s.AudioStyle {
		n := fmt.Sprintf("mrt2-musiccoca-music-r%d-fp16", musicCoCaRevision)
		out = append(out, PlannedProgram{name(n, "music", n), false})
	}
	return out
}

// PlannedFiles are the files of s.Repo Prepare downloads: all of them when it converts a
// program (converting), else on Core AI only those a run reads outside the exports (convertOnly
// and the files MusicCoCa's exports hold left out: the exports hold what they had).
func PlannedFiles(s Setup, converting bool) []string {
	var out []string
	for _, f := range s.files() {
		if converting || s.Backend != llm.BackendCoreAI || !slices.Contains(convertOnly, f) && !exportHeld(f) {
			out = append(out, f)
		}
	}
	return out
}
