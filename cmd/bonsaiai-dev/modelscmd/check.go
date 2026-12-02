package modelscmd

import (
	"fmt"
	"io"
	"os"
	"strings"

	"github.com/shibukawa/bonsaiai/cmd/bonsaiai-dev/devopt"
	"github.com/shibukawa/bonsaiai/internal/chat"
)

// CheckCmd is bonsaiai-dev models check: it reads the definitions and the recipes as every
// command does (the built-in files, the machine's, the user's, BONSAIAI_MODELS, BONSAIAI_RECIPES,
// --models), says what is wrong in them, and shows how they make the models named: what
// docker compose config is to compose.yaml.
type CheckCmd struct {
	Names []string `arg:"" optional:"" name:"MODEL" help:"Models to show as the definitions make them (their names, not a family or a use): the files that wrote them, the models they extend, their definitions and recipes merged."`
}

func (c CheckCmd) Run(d *devopt.Defs) error {
	if err := d.Load(); err != nil {
		return err
	}
	return check(os.Stdout, c.Names)
}

func check(w io.Writer, names []string) error {
	if len(names) == 0 {
		fmt.Fprintf(w, "%d models, read from:\n", len(chat.Catalog))
		for _, f := range chat.ModelFiles {
			fmt.Fprintf(w, "  %s\n", f)
		}
		return nil
	}
	for i, name := range names {
		x, err := chat.Explain(name)
		if err != nil {
			return err
		}
		if i > 0 {
			fmt.Fprintln(w)
		}
		// a models.yaml's model, its recipe within
		fmt.Fprintf(w, "# written by: %s\n", strings.Join(x.Files, ", "))
		if len(x.Extends) > 0 {
			fmt.Fprintf(w, "# extends: %s\n", strings.Join(x.Extends, " > "))
		}
		fmt.Fprintf(w, "%s:\n", x.Name)
		fmt.Fprint(w, indent(x.Definition, "  "))
		switch {
		case x.RecipeOf == "":
			fmt.Fprintln(w, "  # no recipe")
		default:
			if x.RecipeOf != x.Name {
				fmt.Fprintf(w, "  # the recipe of %s (it has none of its own)\n", x.RecipeOf)
			}
			fmt.Fprint(w, "  recipe:\n"+indent(x.Recipe, "    "))
		}
	}
	return nil
}

func indent(s, by string) string {
	var b strings.Builder
	for _, l := range strings.SplitAfter(s, "\n") {
		if l != "" {
			b.WriteString(by + l)
		}
	}
	return b.String()
}
