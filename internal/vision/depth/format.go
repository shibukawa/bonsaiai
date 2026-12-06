package depth

import "github.com/shibukawa/bonsaiai/internal/llm"

// The export's format and its programs' files, which MoGe's conversion takes too: its recipe
// lists this file alone of the package (model-recipes.yaml moge-2-*), not the depth models' runs.

// ownFormats are the program formats of the NPUs besides Apple's and Intel's that keep exports of
// their own, their programs made otherwise than Core ML's of the same names (backends.go).
var ownFormats = map[string]bool{}

// ExportFormat is an export's Format for a program format (llm.Options.Backend): "intel" for
// OpenVINO IR, "coreai" for Core AI's programs, an NPU's of ownFormats, else "coreml".
func ExportFormat(backend string) string {
	switch {
	case backend == llm.BackendIntel, backend == llm.BackendCoreAI, ownFormats[backend]:
		return backend
	}
	return "coreml"
}

// ConvertedFormat reports whether an export's Format is of programs Prepare converts by size
// (coreml, coreai, intel, an NPU's of ownFormats), not of an export of IRON.
func ConvertedFormat(format string) bool {
	return format == "coreml" || format == "coreai" || format == llm.BackendIntel || ownFormats[format]
}

// ProgramExt is the file name extension of a program of an export's Format.
func ProgramExt(format string) string { return llm.ProgramExt(ProgramBackend(format)) }

// ProgramBackend is the program format (llm.Options.Backend) of an export's Format ("" for an
// export before Format: coreml).
func ProgramBackend(format string) string {
	switch {
	case format == llm.BackendIntel, format == llm.BackendCoreAI, ownFormats[format]:
		return format
	}
	return llm.BackendCoreML
}
