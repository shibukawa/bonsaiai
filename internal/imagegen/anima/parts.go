package anima

import (
	"context"
	"path/filepath"
)

// ExportPath is where Prepare takes s's export (s.Dir/NAME), neither fetched nor converted: what
// a prepare plans before it starts (airole.Role.Parts). The export s.Slot pins for the model ctx
// is for, else the one a build names: keep it as Prepare does. It reads the recipe only for the
// name a build gives (no pin): the options a build converts with (their files: Files) are
// BuildOptions'. model-recipes.yaml's apple.code leaves this file out of the conversion's hash:
// naming the export changes no export (2026-12-01).
func ExportPath(ctx context.Context, s Setup) (string, error) {
	name, _, err := exportName(ctx, s)
	if err != nil {
		return "", err
	}
	return filepath.Join(s.Dir, name), nil
}

// BuildOptions are the options a build converts s's export with (the recipe's for a Core AI
// export): what the files it is converted from are found by (Files).
func BuildOptions(s Setup) (ConvertOptions, error) { return buildOptions(s) }
