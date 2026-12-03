package anima

import (
	"context"
	"path/filepath"
)

// ExportPath is where Prepare takes s's export (s.Dir/NAME), neither fetched nor converted: what
// a prepare plans before it starts (airole.Role.Parts), and the options a build converts it with
// (their files: Files). The export s.Slot pins for the model ctx is for, else the one a build
// names: keep it as Prepare does. model-recipes.yaml's apple.code leaves this file out of the
// conversion's hash: naming the export changes no export (2026-12-01).
func ExportPath(ctx context.Context, s Setup) (export string, o ConvertOptions, err error) {
	o, err = buildOptions(s)
	if err != nil {
		return "", o, err
	}
	name, _, err := exportName(ctx, s)
	if err != nil {
		return "", o, err
	}
	return filepath.Join(s.Dir, name), o, nil
}
