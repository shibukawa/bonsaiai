package experts

import (
	"embed"
	"slices"
)

// The texts the importance of the experts' columns is measured over for a pack in
// internal/lowbit's formats (chat's lowbit packs), 17419 tokens of Qwen4-35B-A3B's: the first
// parts of this project's docs/design/architecture.md (English), audio-models.ja.md (Japanese)
// and internal/llm/decode/decode.go (Go), as of 2026-12-05. Raise LowbitVersion when they change.
//
//go:embed calib
var calib embed.FS

// LowbitVersion is the version of the packs in internal/lowbit's formats a prepare writes: raised
// when the calibration's texts, the statistics' use or the formats change.
const LowbitVersion = 1

// CalibTexts are the calibration's texts.
func CalibTexts() []string {
	ents, _ := calib.ReadDir("calib")
	var out []string
	for _, e := range ents {
		b, _ := calib.ReadFile("calib/" + e.Name())
		out = append(out, string(b))
	}
	return slices.Clip(out)
}
