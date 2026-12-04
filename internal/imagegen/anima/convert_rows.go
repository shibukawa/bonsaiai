package anima

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"

	"github.com/shibukawa/bonsaiai/internal/console"
	"github.com/shibukawa/bonsaiai/internal/imagegen/anima/mil"
	"github.com/shibukawa/bonsaiai/internal/llm"
)

// convertRows is Convert of an export whose DiT runs over fixed rows (o.DitRows): the text
// encoder and the time part once, the DiT's groups and its final layer once a number of rows
// (mil.BlocksRows, FinalRows), the VAE's programs a size (its convolutions and its middle
// attention depend on it; o.VaeSplit's programs). An NPU whose graphs of several sizes cannot
// share a weight (Qualcomm's Hexagon NPU) holds the DiT once so for the sizes of about a
// megapixel. The manifest's Sizes give each size its rows' programs and its VAE.
func convertRows(ck Checkpoint, out string, o ConvertOptions, log io.Writer) error {
	if o.Backend != llm.BackendCoreML && o.Backend != llm.BackendIntel && !otherFormats[o.Backend] {
		return fmt.Errorf("anima: backend %q writes no DiT over fixed rows (Core ML packages or OpenVINO IR)", o.Backend)
	}
	if !slices.IsSorted(o.DitRows) {
		return fmt.Errorf("anima: dit_rows %v is not ascending", o.DitRows)
	}
	sizes := o.sizes()
	if !slices.Contains(sizes, [2]int{o.Width, o.Height}) {
		return fmt.Errorf("anima: %dx%d is not one of the sizes %v", o.Width, o.Height, sizes)
	}
	rowsOf := map[[2]int]int{}
	used := map[int]bool{}
	for _, sz := range sizes {
		if sz[0]%16 != 0 || sz[1]%16 != 0 || sz[0] <= 0 || sz[1] <= 0 {
			return fmt.Errorf("anima: %dx%d is no whole 16-pixel patches", sz[0], sz[1])
		}
		r := mil.RowsFor(o.DitRows, sz[0], sz[1])
		if r == 0 {
			return fmt.Errorf("anima: %dx%d has more patches than dit_rows %v hold", sz[0], sz[1], o.DitRows)
		}
		rowsOf[sz], used[r] = r, true
	}
	if o.Group <= 0 || mil.DitLayers%o.Group != 0 {
		return fmt.Errorf("anima: %d blocks are no whole groups of %d", mil.DitLayers, o.Group)
	}
	if o.Dit == "" {
		return fmt.Errorf("anima: no diffusion model (ConvertOptions.Dit): models.yaml's file of the model names it")
	}
	w, err := mil.OpenWeights(ck.Models, ck.Diffusers, o.Dit)
	if err != nil {
		return err
	}
	defer w.Close()
	if err := CheckFormatFor(o.FormatFor, w.Names()); err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Join(out, "text"), 0o755); err != nil {
		return err
	}
	var vcfg struct {
		Mean []float64 `json:"latents_mean"`
		Std  []float64 `json:"latents_std"`
	}
	raw, err := os.ReadFile(filepath.Join(ck.Diffusers, "vae", "config.json"))
	if err != nil {
		return err
	}
	if err := json.Unmarshal(raw, &vcfg); err != nil || len(vcfg.Mean) != 16 || len(vcfg.Std) != 16 {
		return fmt.Errorf("anima: vae/config.json has no 16 latents_mean and latents_std")
	}
	ext := llm.ProgramExt(o.Backend)
	jobs := console.NewJobs(log)
	write := func(p *mil.Part, format string, formatFor []string) string {
		name := p.Name + ext
		jobs.Add(name, func() (string, error) {
			opts := llm.Options{Backend: o.Backend, Format: format, FormatFor: formatFor}
			if _, err := llm.WritePart(filepath.Join(out, name), p, w, opts, nil); err != nil {
				return "", fmt.Errorf("anima: %s: %w", p.Name, err)
			}
			return format, nil
		})
		return name
	}
	m := &ProgramManifest{Backend: o.Backend, Width: o.Width, Height: o.Height, Dit: o.Dit,
		Formats: map[string]string{"text": o.TextFormat, "dit": o.DitFormat, "vae": "fp16"}, FormatFor: o.FormatFor}
	m.Text = write(mil.Text(), o.TextFormat, o.FormatFor)
	m.Time = write(mil.Time(), o.DitFormat, o.FormatFor)
	m.TimeRows = mil.TimeRows
	blocks, finals := map[int][]string{}, map[int]string{}
	for _, r := range o.DitRows {
		if !used[r] {
			continue
		}
		for first := 0; first < mil.DitLayers; first += o.Group {
			blocks[r] = append(blocks[r], write(mil.BlocksRows(r, first, o.Group, min(o.QChunk, r)), o.DitFormat, o.FormatFor))
		}
		finals[r] = write(mil.FinalRows(r), o.DitFormat, o.FormatFor)
	}
	for _, sz := range sizes {
		sp := SizeParts{Width: sz[0], Height: sz[1], Rows: rowsOf[sz], Blocks: blocks[rowsOf[sz]], Final: finals[rowsOf[sz]]}
		n := len(mil.VaeStages(sz[0], sz[1]))
		cuts := append(append([]int{0}, o.VaeSplit...), n)
		for j := 0; j+1 < len(cuts); j++ {
			from, to := cuts[j], cuts[j+1]
			if from >= to {
				return fmt.Errorf("anima: vae_split %v is not increasing stages under %d", o.VaeSplit, n)
			}
			p := mil.VaeRange(sz[0], sz[1], from, to, vcfg.Mean, vcfg.Std, o.QChunk)
			p.Name = fmt.Sprintf("%s_%dx%d", p.Name, sz[0], sz[1])
			sp.Vae = append(sp.Vae, write(p, "fp16", nil))
		}
		m.Sizes = append(m.Sizes, sp)
		if sz == [2]int{o.Width, o.Height} {
			m.Blocks, m.Final, m.Vae, m.Rows = sp.Blocks, sp.Final, sp.Vae, sp.Rows
		}
	}
	if err := jobs.Run(1 << 30); err != nil {
		return err
	}
	if err := writeTextFiles(ck, out, w); err != nil {
		return err
	}
	return WriteProgramManifest(out, m)
}
