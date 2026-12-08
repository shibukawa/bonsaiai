package chat

import (
	"context"
	"fmt"
	"io"
	"path/filepath"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/experts"
)

// prepareHostExperts has the experts of model, which the CPU runs (llm.HostRouted), ready for a run,
// whatever was converted: the pack of the checkpoint's experts (ExpertsKind: from the sources,
// else packed here from the checkpoint, of a derived one (llm.HostDerived) the derived
// checkpoint's), so that a machine that takes the conversions from the sources reads neither
// the release nor the derived checkpoint (Qwen3.6: 17 GB of experts, not its 72 GB release).
// Apart from model.go: what the Core AI exports are made with is not here (model-recipes.yaml's code).
func prepareHostExperts(ctx context.Context, m Model, repo string, model llm.Model, checkpoint func() (string, error), log io.Writer) error {
	_, derived := model.(llm.HostDerived)
	return expertsPack(ctx, m, repo, model.(llm.HostRouted), derived, checkpoint, log)
}

// ExpertsKind is the kind of entry of the pack of a checkpoint's experts (experts.WritePack) for
// a model whose experts the host runs from its checkpoint as it is (llm.HostRouted: gpt-oss): a
// machine that prepares the model takes it from the sources in place of the checkpoint, and the
// host maps it whole (llm's localCheckpoint takes it for the checkpoint the export names).
const ExpertsKind = "experts"

// ExpertsDir is where the pack of repo's experts goes: the cache's experts/OWNER/NAME.
func ExpertsDir(repo string) string {
	base, _, _ := strings.Cut(repo, "@")
	return cache.Sub("experts", filepath.FromSlash(base))
}

// expertsRecipe is what the pack of model m's experts is made from (a key of the sources): the
// model, its checkpoint's commit and the pins of its files, the pack's version, and of a pack of
// a derived checkpoint's experts (llm.HostDerived) derivedVersion. nil when the commit is not
// known.
func expertsRecipe(ctx context.Context, m Model, repo string, derived bool) map[string]string {
	r := derivedRecipe(ctx, m, repo)
	if r == nil {
		return nil
	}
	if !derived {
		delete(r, "derived")
	}
	r["experts"] = fmt.Sprint(experts.PackVersion)
	return r
}

// expertsPack makes the pack of the experts of hm (ExpertsDir) unless it is here: from the
// sources, else written here from the checkpoint (checkpoint downloads it, or derives it from the
// release: derived) and put in those written back to. A machine that converts nothing (a prepare
// that is not a builder's) takes it from the sources or fails: it does not download the
// checkpoint in its place.
func expertsPack(ctx context.Context, m Model, repo string, hm llm.HostRouted, derived bool, checkpoint func() (string, error), log io.Writer) error {
	dir := ExpertsDir(repo)
	pack := func() error {
		path, err := checkpoint()
		if err != nil {
			return err
		}
		if index := path + ".index.json"; exists(index) && !exists(path) {
			path = index
		}
		rec := &experts.HostRecord{Checkpoint: path, Layers: map[int]experts.MXFP4{}, Act: hm.ExpertAct()}
		for _, l := range hm.RoutedLayers() {
			rec.Layers[l] = hm.HostExperts(l)
		}
		if log != nil {
			fmt.Fprintf(log, "packing the experts of %d layers for the CPU into %s\n", len(rec.Layers), filepath.Join(dir, experts.PackFile))
		}
		return experts.WritePack(rec, dir)
	}
	r := expertsRecipe(ctx, m, repo, derived)
	if r != nil && routersNoNorm(hm) {
		// a pack with the routers the guess reads on the layer's input as it is (Qwen4's: no norm
		// before them), which the packs of its model made before held none
		r["routers"] = "1"
	}
	return SharedExport(ctx, ExpertsKind, r, dir, log, pack)
}

// routersNoNorm reports whether hm's records name routers without a norm before them (Qwen4's,
// whose routers read the gated residual's mix): the guess of the next layer's experts then runs
// the next router on the layer's input itself.
func routersNoNorm(hm llm.HostRouted) bool {
	for _, l := range hm.RoutedLayers() {
		if n := hm.HostExperts(l); n.Router != "" && n.Norm == "" {
			return true
		}
	}
	return false
}
