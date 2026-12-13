package hfcmd

import (
	"fmt"
	"os"
	"path"
	"slices"
	"strings"
	"text/tabwriter"

	"github.com/shibukawa/bonsaiai/cmd/bonsaiai-dev/devopt"
	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/chat"
)

// SizesCmd is bonsaiai-dev models hf sizes: what each model downloads and keeps on the disk (the
// same: Hugging Face holds the conversions unpacked), by the NPU's vendor, from the conversions the
// layers hold (models.yaml's bytes).
type SizesCmd struct {
	Sel     []string `arg:"" optional:"" name:"N:MODEL" help:"Models (every model when left out), the layer they come from before :."`
	Write   string   `placeholder:"FILE" help:"Set models.yaml's bytes in FILE (the source tree's: models.yaml) to the sizes found, by vendor."`
	Verbose bool     `short:"v" help:"List the entries each size adds up."`
}

// vendorOf is the vendor of the NPU a group runs on (models.yaml's table of bytes).
var vendorOf = map[string]string{groupAMD: "amd", groupApple: "apple"}

func (s SizesCmd) Run(d *devopt.Defs) error {
	restore, err := useAMDGeneration(s.Sel)
	if err != nil {
		return err
	}
	defer restore()
	if err := load(d); err != nil {
		return err
	}
	ctx, stop := signalContext()
	defer stop()
	ls := layers()
	var sels []selector
	for _, a := range s.Sel {
		sel, err := parseSelector(a)
		if err != nil {
			return err
		}
		sels = append(sels, sel)
	}
	if len(sels) == 0 {
		for _, m := range chat.Catalog {
			sels = append(sels, selector{layer: -1, model: m})
		}
	}
	var src []byte
	if s.Write != "" {
		b, err := os.ReadFile(s.Write)
		if err != nil {
			return err
		}
		src = b
	}
	tw := tabwriter.NewWriter(os.Stdout, 0, 4, 2, ' ', 0)
	fmt.Fprintln(tw, "model\tvendor\tGB\tin models.yaml (bytes)\tnote")
	written := 0
	for _, sel := range sels {
		m := sel.model
		size := map[string]float64{}
		var lack []string
		for _, r := range rows(ctx, ls, sel.layer, m, true) {
			v := vendorOf[r.group]
			if qualcommGroup(r.group) {
				v = "qualcomm"
			}
			if qnnGroup(r.group) && m.Targets[cache.GGMLHexagonTarget] > 0 {
				continue // a Snapdragon runs the ggml-hexagon package: its size is Qualcomm's
			}
			if v == "" {
				continue // the CPU's Core ML packages: of no vendor's NPU (models.yaml's bytes is by vendor)
			}
			if len(r.entries) == 0 {
				lack = append(lack, v)
				continue
			}
			// AMD: the export of the model as it is, not its variants' (as bytes), whatever folder
			// of it is pinned (vN, or the recipe's v0-HASH), and the entries beside the exports
			// (any/: Qwen4's n-gram table)
			ents := r.entries
			if r.group == groupAMD {
				if ws, err := amdWants(ctx, m); err == nil && len(ws) > 0 {
					imp, _ := amdImported(m, ws[0])
					ents = slices.DeleteFunc(slices.Clone(ents), func(f found) bool {
						dir := path.Dir(f.want.Path)
						return path.Base(path.Dir(dir)) == cache.AMDTarget && dir != path.Dir(ws[0].Path) && dir != path.Dir(imp.Path)
					})
				}
			}
			// an HTP's: the package a run takes with models.yaml's settings (chat), not those of
			// other settings beside it
			if qnnGroup(r.group) {
				if def := slices.DeleteFunc(slices.Clone(ents), func(f found) bool { return path.Base(path.Dir(f.want.Path)) != "chat" }); len(def) > 0 {
					ents = def
				}
			}
			var n int64
			for _, f := range ents {
				n += f.got.Bytes() // unpacked: as Hugging Face holds it (stage) and the cache keeps it
			}
			size[v] = float64(n)
			note := ""
			if r.group == groupApple && len(ents) > 1 {
				// every form the sources hold (the M1's export beside the others', each size's):
				// models.yaml's bytes is one Mac's, which -v's list shows
				note = "all the forms held; a Mac takes its chip's"
			}
			fmt.Fprintf(tw, "%s\t%s\t%.2f\t%s\t%s\n", m.Name, v, float64(n)/1e9, gb(m.BytesFor(v)), note)
			if s.Verbose {
				for _, f := range ents {
					fmt.Fprintf(tw, "\t\t%.2f\t%s (%d bytes)\t\n", float64(f.got.Bytes())/1e9, f.from, f.got.Bytes())
				}
			}
		}
		if len(size) == 0 {
			continue
		}
		if src == nil {
			continue
		}
		// a vendor or chip the layers have nothing of keeps its value (Intel's: the checkpoint's;
		// the M1's form)
		for k, v := range m.BytesBy {
			if _, ok := size[k]; !ok && k != "" {
				size[k] = v
			}
		}
		if len(lack) > 0 {
			fmt.Fprintf(os.Stderr, "%s: no size for %s: none of its conversions in the layers (Core AI's: at its version)\n", m.Name, strings.Join(lack, ", "))
		}
		var parts []string
		for _, v := range slices.Sorted(mapKeys(size)) {
			parts = append(parts, fmt.Sprintf("%s: %.2fe9", v, size[v]/1e9))
		}
		out, err := fieldYAML(src, m.Name, "bytes", "{"+strings.Join(parts, ", ")+"}", "memory")
		if err != nil {
			fmt.Fprintf(os.Stderr, "%s: not written: %v\n", m.Name, err)
			continue
		}
		src = out
		written++
	}
	tw.Flush()
	if s.Write != "" {
		if err := os.WriteFile(s.Write, src, 0o644); err != nil {
			return err
		}
		fmt.Fprintf(os.Stderr, "bytes written for %d models in %s\n", written, s.Write)
	}
	return nil
}

func gb(n float64) string {
	if n <= 0 {
		return "-"
	}
	return fmt.Sprintf("%.2f", n/1e9)
}
