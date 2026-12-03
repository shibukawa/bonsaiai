package ming

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime/debug"
	"strings"
	"time"

	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/imagegen/aspect"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/qwen35"
	"github.com/shibukawa/bonsaiai/internal/safetensors"
)

// ExportVersion is the layout of Convert's export, in its name: raised when its programs change.
// 2: the edits (ImageOptions.Edits); 3: the DiT in groups of 3 blocks (mil.DitGroups); 4: on an M2
// too (the DiT's layers each a kbias input of its own, mil.KeyBiasInput; the text's longest bucket
// 1088 rows, not 2048)
const ExportVersion = 4

// Files are the files of the repository Convert reads (models.yaml pins the large ones' sha256).
var Files = func() []string {
	out := []string{"mllm/config.json", "mllm/model.safetensors.index.json", "mllm/tokenizer.json", "mllm/tokenizer_config.json",
		"mllm/special_tokens_map.json", "mlp/config.json", "mlp/model.safetensors",
		"transformer/config.json", "transformer/diffusion_pytorch_model.safetensors.index.json",
		"connector/config.json", "connector/model.safetensors.index.json",
		"connector/model-00001-of-00002.safetensors", "connector/model-00002-of-00002.safetensors",
		"vae/config.json", "vae/diffusion_pytorch_model.safetensors", "scheduler/scheduler_config.json"}
	for i := 1; i <= 7; i++ {
		out = append(out, fmt.Sprintf("mllm/model-%05d-of-00007.safetensors", i))
	}
	for i := 1; i <= 5; i++ {
		out = append(out, fmt.Sprintf("transformer/diffusion_pytorch_model-%05d-of-00005.safetensors", i))
	}
	return out
}()

// ConvertOptions select what Convert writes.
type ConvertOptions struct {
	Text  TextOptions
	Image ImageOptions
}

// DefaultSizes are the eight sizes of models.yaml's npu.apple (FLUX.2 klein's on Apple): every
// one's patches a multiple of 32, as Ming's DiT pads them (aspect.All's 832 x 1248 is not).
var DefaultSizes = [][2]int{{1024, 1024}, {512, 512}, {768, 1152}, {768, 1024}, {704, 1280}, {1152, 768}, {1024, 768}, {1280, 704}}

// defaults fills what o leaves out: DefaultSizes.
func (o *ConvertOptions) defaults() {
	if len(o.Image.Sizes) == 0 {
		o.Image.Sizes = DefaultSizes
	}
}

// ExportName is the export's directory name for the model name and o.
func ExportName(name string, o ConvertOptions) string {
	f := o.Image.DitFormat
	if f == "" {
		f = "lut8"
	}
	if o.Image.Stats != "" {
		f += "x2"
	}
	return fmt.Sprintf("%s-%s-%s-v%d.coreai", strings.ToLower(name), aspect.Tag(o.Image.Sizes), f, ExportVersion)
}

// The export's parts (Convert): the derived Ling, the text encoder's programs, the image side's.
const (
	LingDir  = "ling"
	ImageDir = "image"
)

// Convert writes the export of Ming-Image's folder root into out: the derived Ling (DeriveMXFP4),
// the text encoder's programs (ConvertText), the image side's (ConvertImage, with the host's few
// weights and the configs beside them), so that a run reads the export alone.
func Convert(root, out string, o ConvertOptions, log io.Writer) error {
	o.defaults()
	ling := filepath.Join(out, LingDir)
	if !IsDerived(ling) {
		if err := DeriveMXFP4(qwen35.DirSource(filepath.Join(root, "mllm")), root, ling, log); err != nil {
			return err
		}
	}
	if err := ConvertText(ling, filepath.Join(out, TextDir), o.Text, log); err != nil {
		return err
	}
	return ConvertImage(root, filepath.Join(out, ImageDir), o.Image, log)
}

// hostWeights writes into dir what a run reads on the host: the transformer's timestep embedder
// and every adaLN_modulation (transformer/diffusion_pytorch_model.safetensors), mlp/'s learned
// queries (mlp/model.safetensors), and the configs of the transformer, the connector, the VAE and
// the scheduler, under the repository's names, so that dir opens as root does (mil.OpenWeights,
// mil.ReadDit).
func hostWeights(root, dir string) error {
	for _, f := range []string{"transformer/config.json", "connector/config.json", "vae/config.json", "scheduler/scheduler_config.json"} {
		b, err := os.ReadFile(filepath.Join(root, f))
		if err != nil {
			return err
		}
		if err := os.MkdirAll(filepath.Join(dir, filepath.Dir(f)), 0o755); err != nil {
			return err
		}
		if err := writeFile(filepath.Join(dir, f), b); err != nil {
			return err
		}
	}
	copyTensors := func(src, dst string, keep func(string) bool) error {
		var files []string
		if strings.HasSuffix(src, ".json") {
			var err error
			if files, err = shardFiles(src); err != nil {
				return err
			}
		} else {
			files = []string{src}
		}
		var outs []safetensors.Out
		var opened []*safetensors.File
		defer func() {
			for _, f := range opened {
				f.Close()
			}
		}()
		for _, p := range files {
			f, err := safetensors.Open(p)
			if err != nil {
				return err
			}
			opened = append(opened, f)
			for _, n := range f.Names() {
				if !keep(n) {
					continue
				}
				sec, t, err := f.Section(n)
				if err != nil {
					return err
				}
				outs = append(outs, safetensors.Out{Name: n, DType: t.DType, Shape: t.Shape, Size: sec.Size(), Data: sec})
			}
		}
		if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
			return err
		}
		return safetensors.Write(dst, outs, nil)
	}
	if err := copyTensors(filepath.Join(root, "transformer", "diffusion_pytorch_model.safetensors.index.json"),
		filepath.Join(dir, "transformer", "diffusion_pytorch_model.safetensors"),
		func(n string) bool {
			return strings.HasPrefix(n, "t_embedder.") || strings.Contains(n, "adaLN_modulation")
		}); err != nil {
		return err
	}
	return copyTensors(filepath.Join(root, "mlp", "model.safetensors"), filepath.Join(dir, "mlp", "model.safetensors"),
		func(n string) bool { return strings.HasPrefix(n, "query_tokens_dict.") })
}

// shardFiles are the files an index.json maps to.
func shardFiles(index string) ([]string, error) {
	b, err := os.ReadFile(index)
	if err != nil {
		return nil, err
	}
	m, err := weightMap(b)
	if err != nil {
		return nil, err
	}
	seen := map[string]bool{}
	var out []string
	for _, f := range m {
		if !seen[f] {
			seen[f] = true
			out = append(out, filepath.Join(filepath.Dir(index), f))
		}
	}
	return out, nil
}

// StatsFile is the DiT's activation statistics (E[x^2] of each matrix's input) the lut8 tables are
// fitted to (FitCodes): tools/ref/ref_ming_image.py dit --stats, 4 prompts at 512 x 512 apart
// from the ones the pictures are checked with. Prepare takes it from Setup.Dir when the options
// name none; without it the tables are spaced evenly.
const StatsFile = "ming-image.x2.safetensors"

// Setup is what Prepare makes ready.
type Setup struct {
	// Dir holds the exports; the checkpoint is the repository's files (chat.RepoDir).
	Dir string
	// Repo is the Hugging Face repository (inclusionAI/Ming-Image-0.2-Design).
	Repo string
	// Name names the export, and is the model of the definitions whose recipe the export is
	// converted by (FromRecipe).
	Name string
	// Slot is the export's slot (imageslot.Apple of imageslot.Image: AppleSlotSetup): the export
	// models.yaml pins for it is taken, of whatever formats and statistics it was made with. ""
	// (options of one's own) names the export as a build does.
	Slot string
	ConvertOptions
	Log io.Writer
}

// Prepare makes Ming-Image ready in s.Dir for Apple's Neural Engine: it downloads the
// checkpoint's files that are missing, converts the export that is missing and returns its
// directory. NAME.done, written last, says an export is whole. The export is the one models.yaml
// pins for s.Slot; the recipe is read only to convert one (none pinned, or the pinned one in no
// source), which records what it was made with in its build.json.
func Prepare(ctx context.Context, s Setup) (string, error) {
	log := s.Log
	if log == nil {
		log = io.Discard
	}
	name, pinned, err := exportName(ctx, s)
	if err != nil {
		return "", err
	}
	out := filepath.Join(s.Dir, name)
	if llm.FetchExport(ctx, out, out+".done") {
		return out, nil
	}
	// converted here: the formats and the programs' sizes the definitions leave out, the recipe's
	o, err := buildOptions(s)
	if err != nil {
		return "", err
	}
	if pinned {
		// the pinned export is in no source: the one this build makes, when it is here
		out = filepath.Join(s.Dir, ExportName(s.Name, o))
		if llm.FetchExport(ctx, out, out+".done") {
			return out, nil
		}
	}
	var want []chat.File
	for _, f := range Files {
		want = append(want, chat.File{Repo: s.Repo, Name: f})
	}
	if err := chat.FetchFiles(ctx, want, log); err != nil {
		return "", err
	}
	if err := llm.MayConvert(ctx, out); err != nil {
		return "", err
	}
	if err := os.MkdirAll(s.Dir, 0o755); err != nil {
		return "", err
	}
	if err := os.RemoveAll(out); err != nil {
		return "", err
	}
	fmt.Fprintf(log, "converting %s (Ling's experts to MXFP4, the programs): several minutes; the first load then compiles the programs for the NPU\n", filepath.Base(out))
	t0 := time.Now()
	// the model the build record is of (its slot): the family's folder names none (llm.Starting)
	if llm.Starting != nil {
		llm.Starting(ctx, out)
	}
	if err := Convert(chat.RepoDir(s.Repo), out, o, log); err != nil {
		return "", err
	}
	fmt.Fprintf(log, "converted in %s\n", time.Since(t0).Round(time.Second))
	debug.FreeOSMemory()
	if err := recordBuild(out, o); err != nil {
		return "", err
	}
	if err := cache.WriteDone(out+".done", out); err != nil {
		return "", err
	}
	llm.ShareExport(ctx, out)
	return out, nil
}

func weightMap(index []byte) (map[string]string, error) {
	var ix struct {
		WeightMap map[string]string `json:"weight_map"`
	}
	err := json.Unmarshal(index, &ix)
	return ix.WeightMap, err
}

// IsExport reports whether dir is an export of Convert.
func IsExport(dir string) bool {
	_, err := os.Stat(filepath.Join(dir, ImageDir, "image.json"))
	if err != nil {
		return false
	}
	_, err = os.Stat(filepath.Join(dir, TextDir, "text.json"))
	return err == nil
}
