package ai

import (
	"fmt"
	"io"
	"slices"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/airole"
	"github.com/shibukawa/bonsaiai/internal/catalog"
)

// ModelsApp is an app of the models named (by their names in the definitions, or OWNER/NAME,
// or a use of the definitions: image, music, the model it picks for this machine's memory),
// each a use for every role registered that runs it, on the store of app: what "bonsaiai models
// prepare MODEL..." and a command's "models prepare MODEL..." make ready, the same way an app's
// Plan and its Run do. The roles are those of the packages of models the program links (ai/text,
// ai/vision, ai/speech, ai/sound, ai/imagegen); a model none of them runs is an error. A name
// may also be an export the definitions pin for a model beside its own, which a command runs
// by that name (PinnedExport: da3-small-mv3.amd-npu2), for the roles that take one.
func ModelsApp(app *App, names ...string) (*App, error) {
	if len(names) == 0 {
		return nil, fmt.Errorf("ai: no model named to prepare")
	}
	cat, err := app.Store.Catalog()
	if err != nil {
		return nil, err
	}
	out := NewApp(app.Name)
	out.Store, out.memory = app.Store, app.memory
	out.Store.Definitions = slices.Clone(app.Store.Definitions) // exportUses adds to them
	for _, n := range names {
		mi, ok := cat.Model(n)
		if !ok {
			if u, picked := cat.use(n); picked {
				mi, ok = cat.Model(u)
			}
		}
		if !ok {
			if err := exportUses(out, cat, n); err != nil {
				return nil, err
			}
			continue
		}
		m := catalog.Model{Name: mi.Name, Kind: catalog.Kind(mi.Kind), Features: slices.Clone(mi.Features)}
		roles := airole.Every(m)
		if len(roles) == 0 {
			return nil, fmt.Errorf("ai: %s is a %s model, which no role of this program runs", mi.Name, mi.Kind)
		}
		for _, r := range roles {
			out.Use(Define[io.Closer](r, mi.Name))
		}
	}
	return out, nil
}

// use is the model the use named name (or one of its aliases) picks on this machine, ignoring
// case; false for no such use, or one that picks nothing here.
func (c *Catalog) use(name string) (string, bool) {
	for _, u := range c.Uses {
		if strings.EqualFold(u.Name, name) || slices.ContainsFunc(u.Aliases, func(a string) bool { return strings.EqualFold(a, name) }) {
			return u.Model, u.Model != ""
		}
	}
	return "", false
}

// exportUses adds to out the uses of the export the definitions pin under name: the model
// PinnedExport makes of it, for each role of its model that takes an export by name.
func exportUses(out *App, cat *Catalog, name string) error {
	mi, export, ok := cat.PinnedExport(name)
	if !ok {
		return fmt.Errorf("ai: the definitions have no model %q (bonsaiai models shows them)", name)
	}
	var roles []*airole.Role
	for _, r := range airole.Every(catalog.Model{Name: mi.Name, Kind: catalog.Kind(mi.Kind), Features: slices.Clone(mi.Features)}) {
		if r.NamedExports {
			roles = append(roles, r)
		}
	}
	if len(roles) == 0 {
		return fmt.Errorf("ai: %s is an export of %s, which is not run by that name: its model is what is prepared (bonsaiai models prepare %s)", export, mi.Name, mi.Name)
	}
	d := PinnedExport(mi.Name, export)
	out.Define(d)
	for _, r := range roles {
		out.Use(Define[io.Closer](r, d.ID()))
	}
	return nil
}
