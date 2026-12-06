// Package exportprep is what the image models' preparations of their exports share: the order of
// the steps that make a Core AI export ready (Apple: the pinned export, the shared layers, the
// checkpoint, the conversion, the mark) and, for AMD's NPU, the export of every size in one that
// IRON makes (AMD: flux2klein, flux3klein, ming). What an export holds is the models' (their
// Convert, in their apple.code); this package is in none (model-recipes.yaml), as imageslot.
package exportprep

import (
	"context"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/recipe"
)

// AMD is an image model's export for AMD's NPU: every size its caller gives in one export of
// Tool's (the first's graphs laid out as an export of its own).
type AMD struct {
	// Label names the model in errors and the log ("FLUX.2 klein"); Pkg in the error of an export
	// IRON left unfinished ("flux2klein").
	Label, Pkg string
	// Tool is the IRON exporter (tools/amd, built into bonsaiai).
	Tool string
	// Version is the version of the exports (a key of the shared layers: chat.PinnedRecipe),
	// raised by hand when what Prepare passes Tool changes.
	Version int
	// Took is how long the export of every size took on a Ryzen AI 9 365, Makes what it makes
	// besides the sizes (", the blocks for up to 4 references too"; may be empty): for the log.
	Took, Makes string
	// IsExport reports whether a directory is a whole export of Tool's, Sizes the sizes it draws.
	IsExport func(dir string) bool
	Sizes    func(dir string) [][2]int
	// Replace sets aside an export of this name here that does not draw the size asked for (one
	// of the sizes before) for the one of every size from the sources (or IRON), and puts it back
	// when there is none.
	Replace bool
}

// ExportName is the name of the export for AMD's NPU of every size its caller gives:
// NAME.amd-npu2 in lower case, as the other models' (docs/design/image-amd.md).
func ExportName(name string) string {
	return strings.ToLower(name) + ".amd-npu2"
}

// SizeArg is a size as the exporters' --size takes it: N for N x N, else WxH.
func SizeArg(s [2]int) string {
	if s[0] == s[1] {
		return fmt.Sprint(s[0])
	}
	return fmt.Sprintf("%dx%d", s[0], s[1])
}

// SizeNames are sizes as WIDTHxHEIGHT, comma separated: "1024x1024, 512x512, ...".
func SizeNames(sizes [][2]int) string {
	s := make([]string, len(sizes))
	for i, z := range sizes {
		s[i] = fmt.Sprintf("%dx%d", z[0], z[1])
	}
	return strings.Join(s, ", ")
}

// Vars are the values of the recipe's placeholders (model-recipes.yaml): m's checkpoint and every
// size of sizes.
func (a AMD) Vars(m chat.Model, sizes [][2]int) map[string][]string {
	var ss []string
	for _, s := range sizes {
		ss = append(ss, SizeArg(s))
	}
	return map[string][]string{recipe.In: {chat.RepoDir(m.Repo)}, recipe.Sizes: ss}
}

// Recipe is what Prepare's export of m at sizes is made from (a key of the shared layers):
// chat.PinnedRecipe and the exporter's arguments. nil when the definitions pin none of m's files.
func (a AMD) Recipe(m chat.Model, sizes [][2]int) map[string]string {
	r := chat.PinnedRecipe(m, a.Tool, a.Version)
	if r != nil {
		r["args"] = strings.Join(chat.AMDOptions(m, a.Vars(m, sizes), a.Tool), " ")
	}
	return r
}

// Prepare makes an export of m for AMD's NPU that draws pictures of w x h ready and returns its
// directory: the export of every size of sizes (ExportName) here (cache.ExportRoots; one made by
// hand goes in the sources written back to: chat.ShareMadeByHand), else the one models.yaml pins
// (chat.AMDPinned), else from the shared layers (Recipe, or one made by hand that bonsaiai-dev
// sources import put there under its name), else it downloads the checkpoint (models.yaml files:
// amd) and exports every size of sizes in one with IRON in IRON's environment (chat.IRONEnv), in
// the cache's entries/amd-xdna2, and puts that in the sources written back to.
func (a AMD) Prepare(ctx context.Context, m chat.Model, sizes [][2]int, w, h int, log io.Writer) (string, error) {
	if !slices.Contains(sizes, [2]int{w, h}) {
		return "", fmt.Errorf("--size %dx%d: %s's export for AMD's NPU draws %s (tools/amd/%s --size exports another, run with -m DIR)",
			w, h, a.Label, SizeNames(sizes), a.Tool)
	}
	if log == nil {
		log = io.Discard
	}
	draws := func(d string) bool { return a.IsExport(d) && slices.Contains(a.Sizes(d), [2]int{w, h}) }
	name := ExportName(m.Name)
	if d := cache.FindExport(name, draws); d != "" {
		chat.ShareMadeByHand(m, d, log) // one made by hand here goes in the sources written back to
		return d, nil
	}
	// the export models.yaml pins, by its name and pin: no recipe read (the recipe's below only
	// when no source has it, docs/design/self-contained-exports.md)
	if d, err := chat.AMDPinned(ctx, m, name, draws, log); err != nil {
		return "", err
	} else if d != "" {
		return d, nil
	}
	out := filepath.Join(chat.AMDRoot(), name)
	if a.Replace && a.IsExport(out) {
		aside := out + ".replaced"
		os.RemoveAll(aside)
		if err := os.Rename(out, aside); err != nil {
			return "", err
		}
		os.Remove(out + ".done")
		fmt.Fprintf(log, "%s: does not draw %dx%d (an export of other sizes); getting the one of %s\n", name, w, h, SizeNames(sizes))
		defer func() {
			if a.IsExport(out) {
				os.RemoveAll(aside)
			} else {
				os.RemoveAll(out)
				os.Rename(aside, out)
			}
		}()
	}
	imported := []chat.SharedRecipe{{Kind: chat.ImportKind, Recipe: chat.ImportedRecipe(m, cache.AMDTarget, name)}}
	err := chat.SharedExportOr(ctx, chat.ExportKind(a.Tool), a.Recipe(m, sizes), imported, out, log, func() error {
		python, err := chat.IRONPython(ctx)
		if err != nil {
			return fmt.Errorf("%s has no export for AMD's NPU here (%s) or in the sources, and making one needs IRON (amd/IRON with mlir-aie and Peano, Python 3.12): %w. Install it as INSTALL_AMD.md says and set %s to its virtual environment or to a script that sets it up, or put an export made elsewhere in a source (bonsaiai-dev sources import)",
				m.Name, out, err, chat.IRONEnv)
		}
		fmt.Fprintf(log, "%s: no export for AMD's NPU here or in the sources; downloading the checkpoint and exporting it with IRON (%s in one%s; %s on a Ryzen AI 9 365)\n",
			m.Name, SizeNames(sizes), a.Makes, a.Took)
		want, err := chat.RepoFiles(ctx, m.Name, "amd")
		if err != nil {
			return err
		}
		if err := chat.FetchFiles(ctx, want, log); err != nil {
			return err
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		return chat.RunAMDRecipe(ctx, python, m, a.Vars(m, sizes), out, log, a.Tool)
	})
	if err != nil {
		return "", err
	}
	if !draws(out) {
		return "", fmt.Errorf("%s: %s is no whole export of %s at %dx%d", a.Pkg, out, a.Tool, w, h)
	}
	return out, nil
}
