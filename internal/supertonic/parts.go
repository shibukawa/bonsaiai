package supertonic

// What a prepare of Supertonic plans (airole.Role.Parts): the names of what Prepare downloads
// and converts, read, never fetched nor converted. Kept apart from prepare.go, which is hashed as
// the model's conversion (internal/recipe CodeHash, model-recipes.yaml leaves this file out):
// what is planned changes no program (2026-12-01).

import (
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/llm"
)

// Files are the repository's files Prepare downloads: the graphs and their tables (files) and
// the voices, in order.
func Files() []string {
	var names []string
	for f := range files {
		names = append(names, f)
	}
	slices.Sort(names)
	for _, v := range Voices {
		names = append(names, "voice_styles/"+v+".json")
	}
	return names
}

// ProgramNames are the names of the programs Prepare converts for the NPU (llm.ProgramPath's
// NAME) in format (Format), stage by stage and size by size, as Prepare names them.
func ProgramNames(format string) []string {
	var names []string
	for _, st := range stages {
		for _, size := range Sizes {
			names = append(names, programName(st, size, format))
		}
	}
	return names
}

// PackageNames are the names of the Core ML packages a Mac's Prepare of model m takes (the NPU's,
// llm.ProgramPath's NAME), stage by stage and size by size: those models.yaml pins for their
// slots, else as a build names them of the recipe's format (read only then).
func PackageNames(m chat.Model) []string {
	var names []string
	var format string
	for _, st := range stages {
		for _, size := range Sizes {
			if name, ok := pinnedName(m.Name, st, size); ok {
				names = append(names, name)
				continue
			}
			if format == "" {
				format = Format(m.Name, m.Source(), llm.BackendCoreML)
			}
			names = append(names, programName(st, size, format))
		}
	}
	return names
}

// ReadsGraph reports whether the program here at path (a stage's, of ProgramNames or
// PackageNames) is one a run reads its stage's graph beside: a program of a stage with a table
// made before its table's part file (TablePart). Prepare downloads the graphs for it.
func ReadsGraph(program string) bool {
	if _, err := os.Stat(program); err != nil {
		return false
	}
	base := filepath.Base(program)
	for _, st := range stages {
		if st.table != "" && strings.Contains(base, "-"+st.name+"-") {
			return !hasTablePart(program)
		}
	}
	return false
}
