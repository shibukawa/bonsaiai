package anima

import "path/filepath"

// ExportPath is where Prepare makes s's export (s.Dir/NAME), neither fetched nor converted: what
// a prepare plans before it starts (airole.Role.Parts). It fills o as Prepare does before it
// names the export: keep the two alike. model-recipes.yaml's apple.code leaves this file out of
// the conversion's hash: naming the export changes no export (2026-12-01).
func ExportPath(s Setup) (export string, o ConvertOptions) {
	o = s.ConvertOptions
	o.Only = nil
	if o.Dit == "" {
		o.Dit = "anima-turbo-v1.1.safetensors"
	}
	text, dit := Formats(o.Backend)
	if o.TextFormat == "" {
		o.TextFormat = text
	}
	if o.DitFormat == "" {
		o.DitFormat = dit
	}
	if o.Group <= 0 {
		o.Group = DefaultGroup(o.Backend, o.Width, o.Height)
	}
	return filepath.Join(s.Dir, ExportName(o)), o
}
