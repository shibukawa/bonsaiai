package supertonic

// What a prepare of Supertonic plans (airole.Role.Parts): the names of what Prepare downloads
// and converts, read, never fetched nor converted. Kept apart from prepare.go, which is hashed as
// the model's conversion (internal/recipe CodeHash, model-recipes.yaml leaves this file out):
// what is planned changes no program (2026-12-01).

import (
	"slices"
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
