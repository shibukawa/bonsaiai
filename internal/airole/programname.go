package airole

import (
	"path/filepath"
	"strconv"
	"strings"
)

// ProgramName is what a model's plan and its load bars call the program at path (ai.Plan's
// parts, Part.Name, chain.WithLoadBars): its file's name (vit.aimodel); with the size it
// is of when it is in a size's folder (504x504/vit.aimodel: every size of depth's export holds a
// vit.aimodel and a head.aimodel); its export's name when it is the export's one program
// (llm.ProgramPath's NAME.coreai/model.aimodel: NAME.coreai, as many models' programs are all
// model.aimodel). A function after # (llm.SplitFunction) is left out.
func ProgramName(path string) string {
	if i := strings.LastIndexByte(path, '#'); i > 0 && strings.EqualFold(filepath.Ext(path[:i]), ".aimodel") {
		path = path[:i]
	}
	path = filepath.Clean(path)
	base, parent := filepath.Base(path), filepath.Base(filepath.Dir(path))
	switch {
	case base == "model.aimodel" && filepath.Ext(parent) == ".coreai":
		return parent
	case IsSizeName(parent):
		return parent + "/" + base
	}
	return base
}

// IsSizeName reports whether name is a size's folder, WxH (504x504).
func IsSizeName(name string) bool {
	w, h, ok := strings.Cut(name, "x")
	if !ok {
		return false
	}
	a, err1 := strconv.Atoi(w)
	b, err2 := strconv.Atoi(h)
	return err1 == nil && err2 == nil && a > 0 && b > 0 && !strings.HasPrefix(w, "+") && !strings.HasPrefix(h, "+")
}
