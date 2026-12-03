package anima

import (
	"cmp"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"github.com/shibukawa/bonsaiai/internal/cache"
	"io"
	"os"
	"path/filepath"
	"runtime/debug"
	"strings"
	"time"

	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/imagegen/anima/mil"
	"github.com/shibukawa/bonsaiai/internal/imagegen/aspect"
	"github.com/shibukawa/bonsaiai/internal/imagegen/milpart"
	"github.com/shibukawa/bonsaiai/internal/llm"
)

// ExportVersion is the layout of the programs Convert writes. Prepare names its exports by it,
// so that an export of an earlier layout is not loaded by a later bonsaiai: 2 is the time part of
// mil.TimeRows rows and the patch embedding in the first group of blocks (docs/design/image-apple.md); 3 the
// silu of the DiT and the text written with exp and real_div (blocks.SiLU, docs/design/apple-neural-engine.md); 4
// the DiT's attention scale in the queries' norm, no multiply over the scores, its blocks' norms
// scaled with abs (milpart.AbsScaled; docs/design/image-apple.md) and its attentions a head at a time
// (milpart.HeadAttention; docs/design/image-apple.md).
const ExportVersion = 4

// PaddedExportVersion is the version of an Apple export whose patches are not a multiple of
// milpart.DeferredRows (880 x 1168, 752 x 1360 and their turns): its cross-attention's queries
// padded to one, which M2's and later Neural Engines' compiler takes (docs/design/amd.md). The
// other sizes' programs are as ExportVersion's, byte for byte, and keep its name.
const PaddedExportVersion = 5

// CoreAIExportVersion is the version of a Core AI export, padded or not: its VAE's residual
// blocks' silu in the exp form, which coreai-build places on the Neural Engine (mil.vaeRes), so
// that the stages can be prebuilt. Core ML's and OpenVINO IR's programs are as before. 7: the
// text's norms scaled by their abs (milpart.ScaledRMSNorm), the weights a program's functions
// share written once and the programs' locations compacted (llm.WriteAIFunctions, mlirbc; PR
// #384); the VAE's mid-block attention padded to whole query chunks, its padding's keys masked
// (mil.vaeAttn: 1360 x 752 and 752 x 1360 stopped an M3's Neural Engine), the PR's fused upsampler
// unused (mil.vaeUpFused).
const CoreAIExportVersion = 7

// exportVersion is the version in the name of o's export: CoreAIExportVersion for Core AI, else
// PaddedExportVersion when one of its sizes is padded.
func exportVersion(o ConvertOptions) int {
	if o.Backend == llm.BackendCoreAI {
		return CoreAIExportVersion
	}
	for _, sz := range o.sizes() {
		gh, gw := mil.Grid(sz[0], sz[1])
		if llm.AppleFormat(o.Backend) && (gh*gw)%milpart.DeferredRows != 0 {
			return PaddedExportVersion
		}
	}
	return ExportVersion
}

// File is a file Prepare downloads: Name of the Hugging Face repository Repo.
type File struct{ Repo, Name string }

// Files are the files Prepare downloads for o's diffusion model (Dit): of the official split
// files (o.Repo, models.yaml's from) the diffusion model and Qwen3-0.6B, and of the Diffusers
// version (o.Diffusers, models.yaml's with.diffusers) what Convert reads besides (the VAE and its
// config, the two tokenizers). models.yaml pins their sha256 (the split files under the model's
// repository, the Diffusers ones under diffusers/).
func Files(o ConvertOptions) []File {
	return []File{
		{o.Repo, "split_files/diffusion_models/" + o.Dit},
		{o.Repo, "split_files/text_encoders/qwen_3_06b_base.safetensors"},
		{o.Diffusers, "vae/config.json"},
		{o.Diffusers, "vae/diffusion_pytorch_model.safetensors"},
		{o.Diffusers, "tokenizer/tokenizer.json"},
		{o.Diffusers, "t5_tokenizer/tokenizer.json"},
	}
}

// Setup is what Prepare makes ready.
type Setup struct {
	// Dir holds the exports; the checkpoint is the repositories' files (RepoCheckpoint of
	// ConvertOptions' Repo and Diffusers).
	Dir string
	// Name, when set, is the model of the definitions whose recipe a build of a Core AI export
	// fills what ConvertOptions leave out from (FromRecipe).
	Name string
	// Slot is a Core AI export's slot (imageslot.Image: AppleSetup): the export models.yaml pins
	// for it is taken, of whatever formats and groups it was made with. "" (options of one's own)
	// names the export as a build does.
	Slot string
	// ConvertOptions are the export's: Backend, the size, the diffusion model's file and the
	// formats (empty: the recipe's for Core AI with Name, else Formats), Group and QChunk. Only is
	// not used.
	ConvertOptions
	Log io.Writer
}

// Formats are the default weight formats of the text and the DiT for a backend: int8 for both on
// Core ML and Core AI (the text's 1.0 GB at fp16 is over a Core ML program's limit, and the DiT is
// as fast at int8 as at fp16 and nearer it than lut8, docs/design/image-apple.md; Core AI ran these, docs/design/apple-coreai.md);
// fp16 on Intel's NPU.
func Formats(backend string) (text, dit string) {
	if backend == "coreml" || backend == "coreai" {
		return "int8", "int8"
	}
	return "fp16", "fp16"
}

// DefaultGroup is the DiT's blocks a program holds when none is asked for: 4, and on Intel's NPU
// as many as keep a program's work near 4 blocks of 512 x 512 (1024 patches). Windows stops a job
// on the NPU that runs past its time limit (TDR, 2 s by default) with ZE_RESULT_ERROR_DEVICE_LOST,
// and a group of 4 blocks at 1024 x 1024 (4096 patches, attention 16 times the work) did on the
// Core Ultra 5 135U (docs/design/image-apple.md): there it is 1.
func DefaultGroup(backend string, width, height int) int {
	g := 4
	if backend != "intel" {
		return g
	}
	patches := (width / 16) * (height / 16)
	for g > 1 && g*patches > 4*1024 {
		g /= 2
	}
	return g
}

// ExportName is the directory Prepare writes the export of o into, in Setup.Dir: what changes
// the programs is in its name.
// An export of several sizes (Core AI) names them with aspect.Tag ("8sizes-HASH"); it is one
// export whatever size is drawn (new-model-checklist.md 11.4).
func ExportName(o ConvertOptions) string {
	return fmt.Sprintf("%s-%s-%s-%s%s-g%d-q%d%s-v%d.%s", strings.TrimSuffix(o.Dit, ".safetensors"), aspect.Tag(o.sizes()),
		o.TextFormat, o.DitFormat, formatForTag(o.FormatFor), o.Group, o.QChunk, intsTag("-r", o.DitRows)+intsTag("-s", o.VaeSplit), exportVersion(o), cmp.Or(o.Backend, "coreml"))
}

// intsTag is the part of ExportName of DitRows ("-r1024_4096") or VaeSplit ("-s5": stages 0 to
// 4, then 5 to 9): "" for none, else prefix and the values joined by "_".
func intsTag(prefix string, vs []int) string {
	if len(vs) == 0 {
		return ""
	}
	parts := make([]string, len(vs))
	for i, v := range vs {
		parts[i] = fmt.Sprint(v)
	}
	return prefix + strings.Join(parts, "_")
}

// formatForNote is the log's note of the rules of FormatFor: "" for none.
func formatForNote(rules []string) string {
	if len(rules) == 0 {
		return ""
	}
	return ", " + strings.Join(rules, " ")
}

// formatForTag is the part of ExportName of the rules of FormatFor: "" for none (the names of
// the exports before them), else "-f" and 8 hex digits of their SHA-256, in their order (the
// last that matches wins, so the order is what they mean).
func formatForTag(rules []string) string {
	if len(rules) == 0 {
		return ""
	}
	h := sha256.Sum256([]byte(strings.Join(rules, "\n")))
	return "-f" + hex.EncodeToString(h[:4])
}

// Prepare makes Anima ready in s.Dir (its checkpoint: RepoCheckpoint), as bonsaiai-chat makes its models ready: it downloads the
// checkpoint files that are missing, converts the export that is missing and returns its
// directory. NAME.done, written last, says an export is whole; one cut off is converted again.
// A Core AI export is the one models.yaml pins for s.Slot; the recipe is read only to convert one
// (none pinned, or the pinned one in no source), which records what it was made with in its
// build.json.
func Prepare(ctx context.Context, s Setup) (string, error) {
	if s.Dit == "" {
		return "", fmt.Errorf("anima: no diffusion model (ConvertOptions.Dit): models.yaml's file of the model names it")
	}
	log := s.Log
	if log == nil {
		log = io.Discard
	}
	name, pinned, err := exportName(ctx, s)
	if err != nil {
		return "", err
	}
	out := filepath.Join(s.Dir, name)
	done := out + ".done"
	if llm.FetchExport(ctx, out, done) { // here, or from the shared layers
		return out, nil
	}
	// converted here: the options a build takes (the recipe's)
	o, err := buildOptions(s)
	if err != nil {
		return "", err
	}
	if pinned {
		// the pinned export is in no source: the one this build makes, when it is here
		out = filepath.Join(s.Dir, ExportName(o))
		if done = out + ".done"; llm.FetchExport(ctx, out, done) {
			return out, nil
		}
	}
	if err := os.MkdirAll(s.Dir, 0o755); err != nil {
		return "", err
	}
	if o.Repo == "" || o.Diffusers == "" {
		return "", fmt.Errorf("anima: no repositories (ConvertOptions.Repo, Diffusers): models.yaml's from and with.diffusers of the model name them")
	}
	var want []chat.File
	for _, f := range Files(o) {
		want = append(want, chat.File{Repo: f.Repo, Name: f.Name})
	}
	if err := chat.FetchFiles(ctx, want, log); err != nil {
		return "", err
	}
	if err := llm.MayConvert(ctx, out); err != nil {
		return "", err
	}
	if err := ctx.Err(); err != nil {
		return "", err
	}
	// an export cut off is written again from nothing
	if err := os.RemoveAll(out); err != nil {
		return "", err
	}
	fmt.Fprintf(log, "converting %s (%s, text %s, DiT %s%s); this takes a minute or two\n", filepath.Base(out), aspect.Tag(o.sizes()), o.TextFormat, o.DitFormat, formatForNote(o.FormatFor))
	t0 := time.Now()
	if err := Convert(RepoCheckpoint(o.Repo, o.Diffusers), out, o, log); err != nil {
		return "", err
	}
	fmt.Fprintf(log, "converted in %.0f s\n", time.Since(t0).Seconds())
	// what is left of the checkpoints read goes back to the OS before the programs load
	debug.FreeOSMemory()
	if err := recordBuild(out, o); err != nil {
		return "", err
	}
	if err := cache.WriteDone(done, out); err != nil {
		return "", err
	}
	// a Core AI export goes in the shared layers that are written (llm.SharedExports)
	llm.ShareExport(ctx, out)
	return out, nil
}
