package ai

import (
	"fmt"
	"io"
	"slices"
	"strings"

	"github.com/shibukawa/hwnpu/internal/airole"
	"github.com/shibukawa/hwnpu/internal/catalog"
)

// ModelsApp is an app of the models named (by their names in the definitions, or OWNER/NAME,
// or a use of the definitions: image, music, the model it picks for this machine's memory),
// each a use for every role registered that runs it, on the store of app: what "hwnpu models
// prepare MODEL..." and a command's "models prepare MODEL..." make ready, the same way an app's
// Plan and its Run do. The roles are those of the packages of models the program links (ai/text,
// ai/vision, ai/speech, ai/sound, ai/imagegen); a model none of them runs is an error.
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
	for _, n := range names {
		mi, ok := cat.Model(n)
		if !ok {
			if u, picked := cat.use(n); picked {
				mi, ok = cat.Model(u)
			}
		}
		if !ok {
			return nil, fmt.Errorf("ai: the definitions have no model %q (hwnpu models shows them)", n)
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
