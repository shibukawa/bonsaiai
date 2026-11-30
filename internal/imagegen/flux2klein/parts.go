package flux2klein

import "path/filepath"

// ExportPath is where Prepare makes s's export (s.Dir/NAME.coreai), neither fetched nor
// converted: what a prepare plans before it starts (airole.Role.Parts). model-recipes.yaml's
// apple.code leaves this file out of the conversion's hash: naming the export changes no export.
func ExportPath(s Setup) (string, error) {
	o := s.ConvertOptions
	o.Only = nil
	if err := o.FromRecipe(s.Name); err != nil {
		return "", err
	}
	o.defaults()
	return filepath.Join(s.Dir, ExportName(s.Name, o)), nil
}
