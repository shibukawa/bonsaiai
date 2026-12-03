package flux2klein

import (
	"context"
	"path/filepath"
)

// ExportPath is where Prepare takes s's export (s.Dir/NAME.coreai), neither fetched nor
// converted: what a prepare plans before it starts (airole.Role.Parts). The export s.Slot pins
// for the model ctx is for, else the one a build names. model-recipes.yaml's apple.code leaves
// this file out of the conversion's hash: naming the export changes no export.
func ExportPath(ctx context.Context, s Setup) (string, error) {
	name, _, err := exportName(ctx, s)
	if err != nil {
		return "", err
	}
	return filepath.Join(s.Dir, name), nil
}
