package engine

import (
	"context"
	"fmt"
	"image"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/airole"
	hcache "github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/imagegen/anima"
	"github.com/shibukawa/bonsaiai/internal/imagegen/aspect"
	"github.com/shibukawa/bonsaiai/internal/imagegen/flux2klein"
	"github.com/shibukawa/bonsaiai/internal/imagegen/flux3klein"
	"github.com/shibukawa/bonsaiai/internal/imagegen/ming"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/recipe"
)

// exportFamily is the family of the export dir, "" for none.
func exportFamily(dir string) string {
	switch {
	case ming.IsIronExport(dir):
		return famMing
	case flux3klein.IsExport(dir):
		return famFlux3
	case flux2klein.IsExport(dir):
		return famKlein
	case anima.IsProgramExport(dir) || len(anima.IronSizes(dir)) > 0:
		return famAnima
	case ming.IsExport(dir):
		return famMing
	}
	return ""
}

// The helpers below are bonsaiai-image's (cmd/bonsaiai-image/backend.go and anima.go), for the
// devices and the exports the families run on.

// exportDevice is the device backend to open for an export of the program format: Core AI's for
// an export for Apple's Neural Engine (an older Core ML export is lowered to Core AI as it
// loads), else llm.ExportDevice's for the NPU's device.
func exportDevice(format string, n airole.NPU) string {
	if llm.AppleFormat(format) {
		return llm.BackendCoreAI
	}
	return llm.ExportDevice(format, n.Device)
}

// placement is the placement the families' programs are loaded with: strict, so that a program
// off the NPU, or one whose placement is not verified, says why, unless the app allows them.
func placement(e airole.LoadEnv) bonsaiai.Option {
	if e.AllowOffNPU {
		return bonsaiai.WithPlacement(bonsaiai.PlacementPrefer)
	}
	return bonsaiai.WithPlacement(bonsaiai.PlacementStrict)
}

// openAMD opens AMD's NPU for an export of IRON.
func openAMD(ctx context.Context, opts ...bonsaiai.Option) (*bonsaiai.Device, error) {
	return bonsaiai.Open(ctx, append(opts, bonsaiai.WithVendor(bonsaiai.VendorAMD))...)
}

// logfOf is a log's printf, a line each.
func logfOf(w io.Writer) func(format string, args ...any) {
	return func(format string, args ...any) {
		if w != nil {
			fmt.Fprintf(w, format+"\n", args...)
		}
	}
}

// aspectsAMD is the export of model m for AMD's NPU that draws w x h, of every aspect ratio by
// the name NAME.amd-npu2 (an older one of 1024 x 1024 alone by that name draws that size only),
// here or in the sources (chat.AMDNamed): made by hand with tool, which the error tells how to
// run for every aspect ratio when there is none. (bonsaiai-image's, cmd/bonsaiai-image/anima.go.)
func aspectsAMD(ctx context.Context, m chat.Model, w, h int, tool string, sizes func(dir string) [][2]int, log io.Writer) (string, error) {
	names := []string{strings.ToLower(m.Name) + ".amd-npu2"}
	draws := func(d string) bool { return isDir(d) && slices.Contains(sizes(d), [2]int{w, h}) }
	if d := chat.AMDNamed(ctx, m, names, draws, log); d != "" {
		return d, nil
	}
	return "", noAMDExport(m, w, h, tool)
}

// noAMDExport is the error of no export of model m for AMD's NPU that draws w x h: how to make one,
// as its recipe says (model-recipes.yaml: the script and its arguments, {sizes} every aspect
// ratio, {dit} models.yaml's file), so that no file or argument of the model is written here.
func noAMDExport(m chat.Model, w, h int, tool string) error {
	name := strings.ToLower(m.Name) + ".amd-npu2"
	var sizes []string
	for _, a := range aspect.All {
		if a.Width == a.Height {
			sizes = append(sizes, fmt.Sprint(a.Width))
		} else {
			sizes = append(sizes, fmt.Sprintf("%dx%d", a.Width, a.Height))
		}
	}
	out := shortHome(filepath.Join(chat.AMDRoot(), name))
	how := ""
	vars := map[string][]string{recipe.In: {"~/models/" + filepath.Base(m.Repo)}, recipe.Sizes: sizes, recipe.DiT: {m.File}}
	if c, err := chat.AMDCommand(m, vars, filepath.Base(tool)); err == nil {
		args := slices.Clone(c.Args)
		for i, a := range args {
			if a == chat.ExportOut {
				args[i] = out
			}
		}
		how = fmt.Sprintf(", or download %s and run\n  python tools/amd/%s %s", strings.TrimPrefix(m.Source(), "hf:"), c.Script, strings.Join(args, " "))
	}
	return fmt.Errorf("AMD's NPU runs exports of %s, and neither this machine (%s) nor the sources have one of %s that draws %dx%d: make it as its recipe says with\n  bonsaiai-dev models package %s/%s\n(which puts it in the sources written back to)%s\n(one export of all eight aspect ratios; see docs/amd-npu-models.md)",
		tool, strings.Join(hcache.ExportRoots(), ", "), m.Name, w, h, m.Name, hcache.AMDTarget, how)
}

// shortHome is path with the home directory written ~.
func shortHome(path string) string {
	if home, err := os.UserHomeDir(); err == nil {
		if rel, err := filepath.Rel(home, path); err == nil && filepath.IsLocal(rel) {
			return "~/" + filepath.ToSlash(rel)
		}
	}
	return path
}

func isDir(path string) bool {
	fi, err := os.Stat(path)
	return err == nil && fi.IsDir()
}

// points are sizes as points.
func points(sizes [][2]int) []image.Point {
	out := make([]image.Point, len(sizes))
	for i, s := range sizes {
		out[i] = image.Pt(s[0], s[1])
	}
	return out
}

// setting is the model's setting name, def when it has none.
func setting(m chat.Model, name, def string) string {
	if v := m.Settings[name]; v != "" {
		return v
	}
	return def
}
