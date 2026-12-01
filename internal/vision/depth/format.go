package depth

import "github.com/shibukawa/bonsaiai/internal/llm"

// The export's format and its programs' files, which MoGe's conversion takes too: its recipe
// lists this file alone of the package (model-recipes.yaml moge-2-*), not the depth models' runs.

// ExportFormat is an export's Format for a program format (llm.Options.Backend): "intel" for
// OpenVINO IR, "coreai" for Core AI's programs, else "coreml".
func ExportFormat(backend string) string {
	switch backend {
	case llm.BackendIntel, llm.BackendCoreAI:
		return backend
	}
	return "coreml"
}

// ProgramExt is the file name extension of a program of an export's Format.
func ProgramExt(format string) string { return llm.ProgramExt(ProgramBackend(format)) }

// ProgramBackend is the program format (llm.Options.Backend) of an export's Format ("" for an
// export before Format: coreml).
func ProgramBackend(format string) string {
	switch format {
	case llm.BackendIntel, llm.BackendCoreAI:
		return format
	}
	return llm.BackendCoreML
}
