package ming

import (
	"context"
	"fmt"
	"io"
	"path/filepath"
	"slices"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/recipe"
)

// AMDTool is the IRON exporter of Ming-Image (tools/amd, built into bonsaiai): the DiT, the VAE and,
// through iron_export_lm.py iron_bailing:Bailing, the text encoder (text/).
const AMDTool = "iron_ming_dit.py"

// AMDExportVersion is the version of PrepareAMD's exports (a key of the shared layers:
// chat.PinnedRecipe), raised by hand when what PrepareAMD passes AMDTool changes.
const AMDExportVersion = 1

// AMDFiles are the repository's files AMDTool reads: the language model (mllm/: its vision tower's
// tensors are in the shards too, left), the DiT, the VAE and the projection of the hidden states
// (mlp/).
var AMDFiles = []string{
	"mllm/config.json",
	"mllm/model.safetensors.index.json",
	"mllm/model-00001-of-00007.safetensors",
	"mllm/model-00002-of-00007.safetensors",
	"mllm/model-00003-of-00007.safetensors",
	"mllm/model-00004-of-00007.safetensors",
	"mllm/model-00005-of-00007.safetensors",
	"mllm/model-00006-of-00007.safetensors",
	"mllm/model-00007-of-00007.safetensors",
	"mllm/tokenizer.json",
	"mllm/tokenizer_config.json",
	"mllm/special_tokens_map.json",
	"transformer/config.json",
	"transformer/diffusion_pytorch_model.safetensors.index.json",
	"transformer/diffusion_pytorch_model-00001-of-00005.safetensors",
	"transformer/diffusion_pytorch_model-00002-of-00005.safetensors",
	"transformer/diffusion_pytorch_model-00003-of-00005.safetensors",
	"transformer/diffusion_pytorch_model-00004-of-00005.safetensors",
	"transformer/diffusion_pytorch_model-00005-of-00005.safetensors",
	"vae/config.json",
	"vae/diffusion_pytorch_model.safetensors",
	"mlp/config.json",
	"mlp/model.safetensors",
}

// AMDExportName is the name of the export for AMD's NPU of every size its caller gives:
// NAME.amd-npu2 in lower case, as the other image models'.
func AMDExportName(name string) string {
	return strings.ToLower(name) + ".amd-npu2"
}

// amdVars are the values of the recipe's placeholders (model-recipes.yaml): every size of sizes in
// one export.
func amdVars(m chat.Model, sizes [][2]int) map[string][]string {
	var ss []string
	for _, s := range sizes {
		if s[0] == s[1] {
			ss = append(ss, fmt.Sprint(s[0]))
		} else {
			ss = append(ss, fmt.Sprintf("%dx%d", s[0], s[1]))
		}
	}
	return map[string][]string{recipe.In: {chat.RepoDir(m.Repo)}, recipe.Sizes: ss}
}

// AMDRecipe is what PrepareAMD's export of m at sizes is made from (a key of the shared layers).
// nil when the definitions pin none of m's files.
func AMDRecipe(m chat.Model, sizes [][2]int) map[string]string {
	r := chat.PinnedRecipe(m, AMDTool, AMDExportVersion)
	if r != nil {
		r["args"] = strings.Join(chat.AMDOptions(m, amdVars(m, sizes), AMDTool), " ")
	}
	return r
}

// amdExportTime is how long the export of the eight sizes took on a Ryzen AI 9 365.
const amdExportTime = "about an hour (the text encoder's 15B experts quantized, the DiT's 15 banks)"

func sizeNames(sizes [][2]int) string {
	s := make([]string, len(sizes))
	for i, z := range sizes {
		s[i] = fmt.Sprintf("%dx%d", z[0], z[1])
	}
	return strings.Join(s, ", ")
}

// PrepareAMD makes an export of Ming-Image (m) for AMD's NPU that draws pictures of w x h and
// returns its directory: the export of every size of sizes here (cache.ExportRoots), else from the
// shared layers (AMDRecipe), else it downloads the checkpoint (AMDFiles) and exports every size in
// one with IRON (chat.IRONEnv), as flux3klein.PrepareAMD does.
func PrepareAMD(ctx context.Context, m chat.Model, sizes [][2]int, w, h int, log io.Writer) (string, error) {
	if !slices.Contains(sizes, [2]int{w, h}) {
		return "", fmt.Errorf("--size %dx%d: Ming-Image's export for AMD's NPU draws %s", w, h, sizeNames(sizes))
	}
	if log == nil {
		log = io.Discard
	}
	draws := func(d string) bool { return IsIronExport(d) && slices.Contains(Sizes(d), [2]int{w, h}) }
	name := AMDExportName(m.Name)
	if d := cache.FindExport(name, draws); d != "" {
		chat.ShareMadeByHand(m, d, log)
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
	imported := []chat.SharedRecipe{{Kind: chat.ImportKind, Recipe: chat.ImportedRecipe(m, cache.AMDTarget, name)}}
	err := chat.SharedExportOr(ctx, chat.ExportKind(AMDTool), AMDRecipe(m, sizes), imported, out, log, func() error {
		python, err := chat.IRONPython(ctx)
		if err != nil {
			return fmt.Errorf("%s has no export for AMD's NPU here (%s) or in the sources, and making one needs IRON: %w. Install it as INSTALL_AMD.md says and set %s, or put an export made elsewhere in a source (bonsaiai-dev sources import)",
				m.Name, out, err, chat.IRONEnv)
		}
		fmt.Fprintf(log, "%s: no export for AMD's NPU here or in the sources; downloading the checkpoint and exporting it with IRON (%s in one; %s on a Ryzen AI 9 365)\n",
			m.Name, sizeNames(sizes), amdExportTime)
		want := make([]chat.File, len(AMDFiles))
		for i, f := range AMDFiles {
			want[i] = chat.File{Repo: m.Repo, Name: f}
		}
		if err := chat.FetchFiles(ctx, want, log); err != nil {
			return err
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		return chat.RunAMDRecipe(ctx, python, m, amdVars(m, sizes), out, log, AMDTool)
	})
	if err != nil {
		return "", err
	}
	if !draws(out) {
		return "", fmt.Errorf("ming: %s is no whole export of %s at %dx%d", out, AMDTool, w, h)
	}
	return out, nil
}
