package flux2klein

import (
	"context"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime/debug"
	"time"

	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/llm"
)

// Setup is what Prepare makes ready.
type Setup struct {
	// Dir holds the exports; the checkpoint is the repository's files (chat.RepoDir).
	Dir string
	// Repo is the Hugging Face repository (black-forest-labs/FLUX.2-klein-4B).
	Repo string
	// Name names the export (FLUX.2-klein-4B), and is the model of the definitions whose recipe a
	// build converts it by (FromRecipe).
	Name string
	// Slot is the export's slot (imageslot.Apple of imageslot.Image: AppleSlotSetup): the export
	// models.yaml pins for it is taken, of whatever formats and groups it was made with. ""
	// (options of one's own) names the export as a build does.
	Slot string
	ConvertOptions
	Log io.Writer
}

// Files are the files of the repository Convert reads (models.yaml pins the large ones' sha256);
// its single-file copy of the DiT is not fetched.
var Files = []string{
	"transformer/config.json",
	"transformer/diffusion_pytorch_model.safetensors",
	"scheduler/scheduler_config.json",
	"text_encoder/config.json",
	"text_encoder/model.safetensors.index.json",
	"text_encoder/model-00001-of-00002.safetensors",
	"text_encoder/model-00002-of-00002.safetensors",
	"tokenizer/tokenizer.json",
	"vae/config.json",
	"vae/diffusion_pytorch_model.safetensors",
}

// Prepare makes FLUX.2 klein ready in s.Dir for Apple's Neural Engine, as bonsaiai-chat makes its
// models ready: it downloads the checkpoint files that are missing, converts the export that is
// missing and returns its directory. NAME.done, written last, says an export is whole; one cut
// off is converted again. The export is the one models.yaml pins for s.Slot; the recipe is read
// only to convert one (none pinned, or the pinned one in no source), which records what it was
// made with in its build.json.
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
	if llm.FetchExport(ctx, out, out+".done") { // here, or from the shared layers
		return out, nil
	}
	// converted here: the options and the name a build gives them (the recipe's)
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
	if err := fetchCheckpoint(ctx, s.Repo, out, log); err != nil {
		return "", err
	}
	if err := os.MkdirAll(s.Dir, 0o755); err != nil {
		return "", err
	}
	dout := DeviceExport(out)
	for _, d := range []string{out, dout} {
		if err := os.RemoveAll(d); err != nil {
			return "", err
		}
	}
	fmt.Fprintf(log, "converting %s (%dx%d, Qwen3 %s, DiT %s): a few minutes; the first load then compiles the programs for the NPU\n",
		filepath.Base(out), o.Width, o.Height, o.TextFormat, o.DitFormat)
	t0 := time.Now()
	if err := Convert(chat.RepoDir(s.Repo), out, o, log); err != nil {
		return "", err
	}
	fmt.Fprintf(log, "converted in %s\n", time.Since(t0).Round(time.Second))
	debug.FreeOSMemory()
	// the DeviceExport, when the export has one, is whole too (converted with it)
	if _, err := os.Stat(filepath.Join(dout, "manifest.json")); err == nil {
		if err := recordBuild(dout, o, true); err != nil {
			return "", err
		}
		if err := cache.WriteDone(dout+".done", dout); err != nil {
			return "", err
		}
		llm.ShareExport(ctx, dout)
	}
	if err := recordBuild(out, o, false); err != nil {
		return "", err
	}
	if err := cache.WriteDone(out+".done", out); err != nil {
		return "", err
	}
	// a Core AI export goes in the shared layers that are written (llm.SharedExports)
	llm.ShareExport(ctx, out)
	return out, nil
}

// fetchCheckpoint downloads the files of the repository Convert reads that are missing, for the
// conversion of out (llm.MayConvert: none in a ctx that only fetches).
func fetchCheckpoint(ctx context.Context, repo, out string, log io.Writer) error {
	var want []chat.File
	for _, f := range Files {
		want = append(want, chat.File{Repo: repo, Name: f})
	}
	if err := chat.FetchFiles(ctx, want, log); err != nil {
		return err
	}
	if err := llm.MayConvert(ctx, out); err != nil {
		return err
	}
	return ctx.Err()
}
