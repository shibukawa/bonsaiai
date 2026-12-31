package chat

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/airole"
	"github.com/shibukawa/bonsaiai/internal/cache"
	devenv "github.com/shibukawa/bonsaiai/internal/dev"
	"github.com/shibukawa/bonsaiai/internal/ggml"
	"github.com/shibukawa/bonsaiai/internal/llamacpp"
	"github.com/shibukawa/bonsaiai/internal/llm/cohereasr"
	"github.com/shibukawa/bonsaiai/internal/llm/ggmldec"
	"github.com/shibukawa/bonsaiai/internal/recipe"
	shared "github.com/shibukawa/bonsaiai/internal/store"
	"github.com/shibukawa/bonsaiai/internal/tokenizer"
	ggmltools "github.com/shibukawa/bonsaiai/tools/ggml"
)

// GGMLPackKind is the kind of the entry of a model's package for ggml's graphs on the HTP (target
// ggml-hexagon): model.gguf and the checkpoint's tokenizer (ggmlTokenizers), made by llama.cpp's
// converter and llama-quantize
// as its recipe says (qualcomm.ggml), the same for every generation of HTP.
const GGMLPackKind = "ggml-hexagon-package"

// GGMLRecipeOf is model m's qualcomm.ggml: nil when it runs on QNN alone, as on a machine of less
// memory than the recipe's (FLUX.2 klein's 32 GB: its text encoder and DiT on the HTP took 13.7 GB
// of commit charge where QNN's took 3.5).
func GGMLRecipeOf(m Model) *recipe.QualcommGGML {
	rf, err := recipe.Get()
	if err != nil {
		return nil
	}
	g := rf.QualcommGGMLOf(recipeName(m))
	if g != nil && g.Memory > 0 && MachineMemory() < g.Memory {
		return nil
	}
	return g
}

func recipeName(m Model) string {
	if m.Recipe != "" {
		return m.Recipe
	}
	return m.Name
}

// ggmlPlace is the place of m's ggml-hexagon package this machine runs (GGMLRequantHere) and its
// folder here.
func ggmlPlace(m Model) (place, string, *recipe.QualcommGGML, error) {
	return ggmlPlaceFor(m, 0, GGMLRequantHere(m))
}

// ggmlPlaceAt is the place of the recipe's version v of the package (0: the recipe's own), for
// the version before it (ggml.retokenize).
func ggmlPlaceAt(m Model, v int) (place, string, *recipe.QualcommGGML, error) {
	return ggmlPlaceFor(m, v, "")
}

// GGMLRequantHere is the name of the package quantized again (qualcomm.ggml.requant) a machine of
// this memory (MachineMemory) runs in place of m's package: of those whose Below is above it, the
// least; "" for the package itself.
func GGMLRequantHere(m Model) string {
	g := GGMLRecipeOf(m)
	if g == nil {
		return ""
	}
	mem, name, below := MachineMemory(), "", 0
	for _, n := range slices.Sorted(maps.Keys(g.Requant)) {
		if b := g.Requant[n].Below; mem < b && (below == 0 || b < below) {
			name, below = n, b
		}
	}
	return name
}

// GGMLRequants are the names of m's packages quantized again (qualcomm.ggml.requant), sorted:
// the recipe's, whatever this machine's memory (packages are made and checked for every machine).
func GGMLRequants(m Model) []string {
	rf, err := recipe.Get()
	if err != nil {
		return nil
	}
	if g := rf.QualcommGGMLOf(recipeName(m)); g != nil {
		return slices.Sorted(maps.Keys(g.Requant))
	}
	return nil
}

// GGMLExports are the versions of m's ggml-hexagon packages by export: the package itself (chat)
// at the recipe's version, those quantized again (chat-NAME) at theirs. The recipe's, whatever
// this machine's memory; nil when it has no qualcomm.ggml.
func GGMLExports(m Model) map[string]int {
	rf, err := recipe.Get()
	if err != nil {
		return nil
	}
	g := rf.QualcommGGMLOf(recipeName(m))
	if g == nil {
		return nil
	}
	out := map[string]int{ggmlExport(""): g.Version}
	for n, q := range g.Requant {
		out[ggmlExport(n)] = q.Version
	}
	return out
}

// ggmlExport is the export of m's package name quantized again ("" for the package itself).
func ggmlExport(name string) string {
	if name == "" {
		return "chat"
	}
	return "chat-" + name
}

// ggmlPlaceFor is the place of the package's version v (0: the recipe's) or, with name, of its
// package name quantized again (requant.NAME, at its own version), and its folder here.
func ggmlPlaceFor(m Model, v int, name string) (place, string, *recipe.QualcommGGML, error) {
	rf, err := recipe.Get()
	if err != nil {
		return place{}, "", nil, err
	}
	g := rf.QualcommGGMLOf(recipeName(m))
	if g == nil {
		return place{}, "", nil, fmt.Errorf("chat: %s has no qualcomm.ggml in model-recipes.yaml", m.Name)
	}
	if v > 0 {
		gv := *g
		gv.Version = v
		g = &gv
	}
	target, export := cache.GGMLHexagonTarget, ggmlExport(name)
	// the model's files as models.yaml names them, and how the package is made from them
	r := map[string]string{"source": m.Repo}
	addModelFiles(r, m)
	r["kind"], r["target"], r["export"] = GGMLPackKind, target, export
	r["recipe"], r["tools"] = rf.GGMLFingerprint(recipeName(m)), ggmltools.Hash()
	version := g.Version
	if name != "" {
		q, ok := g.Requant[name]
		if !ok {
			return place{}, "", nil, fmt.Errorf("chat: %s has no qualcomm.ggml.requant.%s in model-recipes.yaml", m.Name, name)
		}
		r["recipe"] = rf.GGMLRequantFingerprint(recipeName(m), name, ggmltools.CalibrationHash())
		version = q.Version
	}
	m.Targets = maps.Clone(m.Targets)
	if m.Targets == nil {
		m.Targets = map[string]int{}
	}
	m.Targets[target] = version
	return placeOf(GGMLPackKind, m, target, export, r), filepath.Join(cache.Entries(target), m.Name, export), g, nil
}

// GGMLWant is the entry of m's ggml-hexagon package that got (a package found in a source) would
// be if made now: the package itself (export chat) or one quantized again from it (chat-NAME,
// qualcomm.ggml.requant.NAME), at the recipe's version. false when got is no such package, or the
// recipe has no qualcomm.ggml or no requant of its name.
func GGMLWant(m Model, got shared.Entry) (shared.Entry, bool) {
	if got.Kind != GGMLPackKind {
		return shared.Entry{}, false
	}
	export := got.Recipe["export"]
	name, ok := strings.CutPrefix(export, "chat-")
	if !ok {
		if export != "chat" {
			return shared.Entry{}, false
		}
		name = ""
	}
	p, _, _, err := ggmlPlaceFor(m, 0, name)
	if err != nil {
		return shared.Entry{}, false
	}
	return p.entry, true
}

// GGMLPackageOf is the folder of m's ggml-hexagon package this machine runs (GGMLRequantHere):
// here already, else from the first source that has it (its entry's key the recipe's). It
// reports whether there is one.
func GGMLPackageOf(ctx context.Context, m Model, log io.Writer) (string, bool) {
	return GGMLPackageFor(ctx, m, GGMLRequantHere(m), log)
}

// GGMLPackageFor is GGMLPackageOf of the package name quantized again ("" for the package itself).
func GGMLPackageFor(ctx context.Context, m Model, name string, log io.Writer) (string, bool) {
	p, dir, _, err := ggmlPlaceFor(m, 0, name)
	if err != nil {
		return "", false
	}
	here := func() bool {
		e, err := shared.ReadEntry(dir)
		return err == nil && p.takes(e) && exists(filepath.Join(dir, GGMLFile))
	}
	if here() {
		cache.Touch(dir)
		return dir, true
	}
	label := m.Name + " (for ggml's graphs on the HTP)"
	unlock, err := cache.Lock(ctx, dir, label, log)
	if err != nil {
		return "", false
	}
	defer unlock()
	if here() {
		return dir, true
	}
	os.RemoveAll(dir)
	if !fetchFrom(ctx, p, dir, newLabelLog(log, filepath.Base(dir), label)) {
		return "", false
	}
	return dir, here()
}

// MakeGGMLPackage makes m's ggml-hexagon package here and puts it in the sources written back to:
// the checkpoint converted to a BF16 GGUF by llama.cpp's convert_hf_to_gguf.py at the recipe's
// commit (Qwen3.5's merges off, tools/ggml), quantized by the release's llama-quantize, with the
// checkpoint's tokenizer beside it (ggmlTokenizers).
func MakeGGMLPackage(ctx context.Context, m Model, log io.Writer) (string, error) {
	return MakeGGMLPackageFor(ctx, m, "", log)
}

// MakeGGMLPackageFor is MakeGGMLPackage of the package name quantized again ("" for the package
// itself): made from the package (here, from the sources, or made), its tensors of the recipe's
// requant.NAME quantized again with an importance matrix measured over tools/ggml's calibration
// texts on the HTP (the CPU where there is none).
func MakeGGMLPackageFor(ctx context.Context, m Model, name string, log io.Writer) (string, error) {
	if name != "" {
		return makeGGMLRequant(ctx, m, name, log)
	}
	p, dir, g, err := ggmlPlaceFor(m, 0, "")
	if err != nil {
		return "", err
	}
	if devenv.Value("ggml.retokenize") != "" {
		return retokenizeGGML(ctx, m, p, dir, g, log)
	}
	if _, err := llamacpp.Of(g.Release, g.Commit); err != nil {
		return "", err
	}
	ck := RepoDir(m.Source())
	if fw, ok := ggmlFamilyWriters[m.Family]; ok && (len(fw.fetch) > 0 || fw.pick != nil) {
		// a checkpoint of its own files (MoGe-2's model.pt, EfficientSAM's ONNX encoder), written here
		files := fw.fetch
		if fw.pick != nil {
			files = fw.pick(m)
		}
		for _, f := range files {
			if _, err := fetch(ctx, m.Source(), f, log); err != nil {
				return "", err
			}
		}
		tmp := dir + ".part"
		os.RemoveAll(tmp)
		if err := os.MkdirAll(tmp, 0o755); err != nil {
			return "", err
		}
		fmt.Fprintf(log, "%s: writing the checkpoint as a GGUF (q8_0)\n", m.Name)
		write := fw.write
		if fw.writeFiles != nil {
			write = func(dir, out string) error { return fw.writeFiles(dir, out, files) }
		}
		if err := write(ck, filepath.Join(tmp, GGMLFile)); err != nil {
			return "", err
		}
		return finishGGMLPackage(p, m, tmp, dir, log)
	}
	if _, err := fetch(ctx, m.Source(), "config.json", log); err != nil {
		return "", err
	}
	if _, err := FetchWeights(ctx, m.Source(), log); err != nil {
		return "", err
	}
	for _, f := range append([]string{"vocab.json", "merges.txt"}, checkpointFiles...) {
		if _, err := fetch(ctx, m.Source(), f, io.Discard); err != nil && !NotFound(err) {
			return "", err
		}
	}
	tmp := dir + ".part"
	os.RemoveAll(tmp)
	if err := os.MkdirAll(tmp, 0o755); err != nil {
		return "", err
	}
	// the tools' logs beside the package, not in it
	run := func(what, logName string, name string, args ...string) error {
		logName = dir + "." + logName
		f, err := os.Create(logName)
		if err != nil {
			return err
		}
		defer f.Close()
		fmt.Fprintf(log, "%s: %s\n", m.Name, what)
		c := exec.CommandContext(ctx, name, args...)
		c.Stdout, c.Stderr = f, f
		if err := c.Run(); err != nil {
			return fmt.Errorf("chat: %s: %s: %w (%s)", m.Name, what, err, logName)
		}
		return nil
	}
	// the models llama.cpp's converter does not take: written here, in q8_0 (ggmldec's writers),
	// with the checkpoint's files their loaders read
	raw, _ := os.ReadFile(filepath.Join(ck, "config.json"))
	w, ok := ggmlWriters[modelType(raw)]
	if !ok {
		w, ok = ggmlFamilyWriters[m.Family]
	}
	if ok {
		if g.Quant != "q8_0" || g.Embedding != "" || len(g.Tensors) > 0 {
			return "", fmt.Errorf("chat: %s: a %s package is written in q8_0 alone (its recipe's qualcomm.ggml)", m.Name, modelType(raw))
		}
		for _, f := range w.files {
			if _, err := fetch(ctx, m.Source(), f, io.Discard); err != nil {
				return "", err
			}
		}
		fmt.Fprintf(log, "%s: writing the checkpoint as a GGUF (q8_0)\n", m.Name)
		if err := w.write(ck, filepath.Join(tmp, GGMLFile)); err != nil {
			return "", err
		}
		for _, f := range w.files {
			if err := copyFile(filepath.Join(ck, f), filepath.Join(tmp, f)); err != nil {
				return "", err
			}
		}
		return finishGGMLPackage(p, m, tmp, dir, log)
	}
	tools := cache.Sub("tools", "llama.cpp")
	src, err := llamacpp.Source(ctx, g.Commit, tools, log)
	if err != nil {
		return "", err
	}
	quantize, err := llamacpp.Quantize(ctx, g.Release, tools, log)
	if err != nil {
		return "", err
	}
	py, err := llamacpp.Python(ctx)
	if err != nil {
		return "", err
	}
	scripts, err := ggmltools.Extract(cache.Sub("tools", "ggml"))
	if err != nil {
		return "", err
	}
	bf16 := filepath.Join(tmp, "model-bf16.gguf")
	if err := run("converting the checkpoint to a GGUF (llama.cpp "+g.Release+")", "convert.log",
		py, "-s", "-E", filepath.Join(scripts, "convert_nofuse.py"), src, ck, "--outtype", "bf16", "--outfile", bf16); err != nil {
		return "", err
	}
	var qargs []string
	if g.Embedding != "" {
		qargs = append(qargs, "--token-embedding-type", g.Embedding)
	}
	for _, k := range sortedKeys(g.Tensors) {
		qargs = append(qargs, "--tensor-type", k+"="+g.Tensors[k])
	}
	qargs = append(qargs, bf16, filepath.Join(tmp, GGMLFile), strings.ToUpper(g.Quant))
	if err := run("quantizing it to "+g.Quant, "quantize.log", quantize, qargs...); err != nil {
		return "", err
	}
	if g.QAT != "" {
		fmt.Fprintf(log, "%s: quantizing its %s tensors again onto the grid it was trained on\n", m.Name, g.QAT)
		if _, _, err := refitQ4_0Grid(bf16, filepath.Join(tmp, GGMLFile), log); err != nil {
			return "", err
		}
	}
	os.Remove(bf16)
	files := ggmlTokenizerFiles(ck)
	if m.Kind == KindDecision {
		// what internal/systemone reads beside the model: the checkpoint's config and the d1
		// temperature
		files = append(files, "config.json", "calibration.json")
	}
	for _, f := range files {
		if err := copyFile(filepath.Join(ck, f), filepath.Join(tmp, f)); err != nil {
			return "", err
		}
	}
	if x, ok := ggmlExtras[m.Family]; ok {
		if err := x(ck, tmp, log); err != nil {
			return "", fmt.Errorf("chat: %s: %w", m.Name, err)
		}
	}
	return finishGGMLPackage(p, m, tmp, dir, log)
}

// ggmlExtras write what a family's package holds besides the text model llama.cpp's tools write:
// LFM3-Audio-2B-TTS's depthformer (depth.gguf, ggmldec.WriteDepthformerGGUF), which its speech
// output runs on ggml's graphs beside the text model.
var ggmlExtras = map[string]func(ck, tmp string, log io.Writer) error{
	"lfm3-audio-tts": func(ck, tmp string, log io.Writer) error {
		fmt.Fprintln(log, "writing the depthformer as a GGUF (q8_0)")
		return ggmldec.WriteDepthformerGGUF(ck, filepath.Join(tmp, "depth.gguf"))
	},
}

// ggmlWriter writes a checkpoint as model.gguf, the checkpoint's files a package holds beside it,
// and the files to fetch where the checkpoint has no config.json nor safetensors (MoGe-2's model.pt).
type ggmlWriter struct {
	write func(dir, out string) error
	files []string
	fetch []string
	// pick names the files to fetch by the model (EfficientSAM's encoder of its size), writeFiles
	// writes from them (in place of write)
	pick       func(m Model) []string
	writeFiles func(dir, out string, files []string) error
}

// ggmlWriters write the checkpoints of a config.json's model_type that llama.cpp's converter does
// not take, and name the checkpoint's files the package holds beside model.gguf.
var ggmlWriters = map[string]ggmlWriter{
	ggmldec.WhisperArch: {write: ggmldec.WriteWhisperGGUF, files: []string{"config.json", "generation_config.json", "tokenizer.json"}},
	ggmldec.SiglipArch:  {write: ggmldec.WriteSiglipGGUF, files: []string{"config.json", "tokenizer.json"}},
	ggmldec.CohereArch:  {write: ggmldec.WriteCohereGGUF, files: []string{"config.json", "tokenizer.json"}},
	// PLaMo-Embedding (PlamoBiModel; WritePlamoEmbedGGUF takes no other "plamo")
	"plamo": {write: ggmldec.WritePlamoEmbedGGUF, files: []string{"config.json", "tokenizer.model"}},
}

// ggmlFamilyWriters are ggmlWriters for the checkpoints of a family whose config.json names no
// model_type: Depth Anything 3's backbone (its head stays the export's program).
var ggmlFamilyWriters = map[string]ggmlWriter{
	"da3":  {write: func(dir, out string) error { return ggmldec.WriteDinoGGUF(dir, "model.backbone.pretrained.", out) }, files: []string{"config.json"}},
	"moge": {write: func(dir, out string) error { return ggmldec.WriteMoGeGGUF(filepath.Join(dir, "model.pt"), out) }, fetch: []string{"model.pt"}},
	// FLUX.2 klein's text encoder (Qwen3's layers up to the DiT's last tap) and DiT, from the
	// Diffusers repository's transformer and text_encoder (its VAE stays QNN's programs)
	"flux2-klein": {
		write: ggmldec.WriteFlux2GGUF,
		fetch: []string{"transformer/config.json", "transformer/diffusion_pytorch_model.safetensors", "text_encoder/config.json",
			"text_encoder/model.safetensors.index.json", "text_encoder/model-00001-of-00002.safetensors", "text_encoder/model-00002-of-00002.safetensors"},
	},
	// FLUX.3 klein's text encoder (Qwen3-VL's language model up to the DiT's last tap) and DiT
	"flux3-klein": {
		write: ggmldec.WriteFlux3GGUF,
		fetch: []string{"transformer/config.json", "transformer/diffusion_pytorch_model.safetensors.index.json",
			"transformer/diffusion_pytorch_model-00001-of-00002.safetensors", "transformer/diffusion_pytorch_model-00002-of-00002.safetensors",
			"text_encoder/config.json", "text_encoder/model.safetensors.index.json", "text_encoder/model-00001-of-00002.safetensors",
			"text_encoder/model-00002-of-00002.safetensors"},
	},
	// Ming-Image's DiT (Ling and the rest stay QNN's)
	"ming-image": {
		write: ggmldec.WriteMingGGUF,
		fetch: []string{"transformer/config.json", "transformer/diffusion_pytorch_model.safetensors.index.json",
			"transformer/diffusion_pytorch_model-00001-of-00005.safetensors", "transformer/diffusion_pytorch_model-00002-of-00005.safetensors",
			"transformer/diffusion_pytorch_model-00003-of-00005.safetensors", "transformer/diffusion_pytorch_model-00004-of-00005.safetensors",
			"transformer/diffusion_pytorch_model-00005-of-00005.safetensors"},
	},
	// MOSS-SoundEffect's DiT (a Wan over the audio latents) and text encoder's layers (Qwen3-1.7B)
	"moss-soundeffect": {
		write: ggmldec.WriteWanGGUF,
		fetch: []string{"transformer/config.json", "transformer/diffusion_pytorch_model.safetensors", "text_encoder/config.json",
			"text_encoder/model.safetensors.index.json", "text_encoder/model-00001-of-00002.safetensors", "text_encoder/model-00002-of-00002.safetensors"},
	},
	// Qwen4-35B-A3B: unsloth's GGUF (llama.cpp's converter takes no Qwen4), its experts in Q3_K,
	// read by ranges; the release's compatible tokenizer beside it (its own is tiktoken's)
	"qwen4": {write: ggmldec.WriteQwen4GGUF, fetch: []string{"tokenizer-compat/tokenizer.json"}},
	// Nemotron-Labs-Cascade-3-30B-A3B: bartowski's Q8_0 GGUF, its experts in Q4_0, read by ranges;
	// the release's tokenizer beside it
	"nemotron-cascade3": {write: ggmldec.WriteNemotronHCascade3GGUF, fetch: []string{"tokenizer.json"}},
	// Anima's DiT, from the model's checkpoint of the repository (Anima-Turbo's, Anima-Aesthetic's)
	"anima-turbo": animaWriter,
	"anima":       animaWriter,
	// EfficientSAM's image encoder, from the ONNX file of the model's size its sha256 names
	"efficientsam": {
		pick: func(m Model) []string {
			for f := range m.SHA256 {
				if strings.HasSuffix(f, "_encoder.onnx") {
					return []string{f}
				}
			}
			return nil
		},
		writeFiles: func(dir, out string, files []string) error {
			if len(files) != 1 {
				return fmt.Errorf("chat: no encoder's ONNX file named in models.yaml's sha256")
			}
			return ggmldec.WriteEfficientSAMGGUF(filepath.Join(dir, files[0]), out)
		},
	},
}

// animaWriter writes Anima's DiT from the diffusion model file the definition names (file).
var animaWriter = ggmlWriter{
	pick: func(m Model) []string { return []string{"split_files/diffusion_models/" + m.File} },
	writeFiles: func(dir, out string, files []string) error {
		return ggmldec.WriteAnimaGGUF(filepath.Join(dir, files[0]), out)
	},
}

// finishGGMLPackage moves the package made in tmp to dir, describes it and puts it in the
// sources written back to.
func finishGGMLPackage(p place, m Model, tmp, dir string, log io.Writer) (string, error) {
	if err := binarizeTokenizers(tmp, m); err != nil {
		return "", fmt.Errorf("chat: %s: %w", m.Name, err)
	}
	if err := replaceDir(tmp, dir); err != nil {
		return "", err
	}
	e := p.entry
	e.MadeBy = map[string]string{"host": hostName()}
	if _, err := shared.Describe(dir, e); err != nil {
		return "", err
	}
	if len(shared.Writebacks()) == 0 {
		fmt.Fprintf(log, "%s: no source is written back to (%s ?writeback=true): the package stays here (%s)\n", m.Name, shared.SourceEnv, dir)
		return dir, nil
	}
	putConverted(p, dir, labelLog{log, filepath.Base(dir), m.Name + " (for ggml's graphs on the HTP)"})
	return dir, nil
}

// binarizeTokenizers puts the binary file of the package's tokenizer (tokenizer.tok) in place of
// its text, which the loaders read in its place, mapped, with no parsing at the first start
// either: a tokenizer.json (tokenizer.WriteBinary; Cohere Transcribe's vocabulary,
// cohereasr.WriteVocabBinary), PLaMo's tokenizer.jsonl with its tokenizer_config.json. A
// SentencePiece model (PLaMo-Embedding's tokenizer.model) is binary already and stays.
func binarizeTokenizers(dir string, m Model) error {
	if src := filepath.Join(dir, "tokenizer.json"); exists(src) {
		write := func() error { return tokenizer.WriteBinary(src, "") }
		if m.Family == "cohere-transcribe" {
			write = func() error { return cohereasr.WriteVocabBinary(src, "") }
		}
		if err := write(); err != nil {
			return err
		}
		return os.Remove(src)
	}
	if src := filepath.Join(dir, "tokenizer.jsonl"); exists(src) {
		if err := tokenizer.WriteBinary(src, ""); err != nil {
			return err
		}
		for _, f := range []string{src, filepath.Join(dir, "tokenizer_config.json")} {
			if err := os.Remove(f); err != nil && !os.IsNotExist(err) {
				return err
			}
		}
	}
	return nil
}

// retokenizeGGML makes m's package (place p, folder dir) from the package of the recipe's
// version before (its folder here when that is it, else from the sources): its tokenizer as its
// binary file (binarizeTokenizers), the rest as it is, so that no checkpoint is converted again.
func retokenizeGGML(ctx context.Context, m Model, p place, dir string, g *recipe.QualcommGGML, log io.Writer) (string, error) {
	if g.Version < 2 {
		return "", fmt.Errorf("chat: %s: version %d of its ggml-hexagon package has none before it", m.Name, g.Version)
	}
	old, _, _, err := ggmlPlaceAt(m, g.Version-1)
	if err != nil {
		return "", err
	}
	tmp := dir + ".part"
	os.RemoveAll(tmp)
	if e, err := shared.ReadEntry(dir); err == nil && old.takes(e) {
		// the folder here is the version before: moved, not copied (Qwen4's is 29 GB)
		if err := os.Rename(dir, tmp); err != nil {
			return "", err
		}
		os.Remove(filepath.Join(tmp, shared.EntryFile))
	} else if !fetchFrom(ctx, old, tmp, newLabelLog(log, filepath.Base(dir), m.Name+" (version "+fmt.Sprint(g.Version-1)+")")) {
		return "", fmt.Errorf("chat: %s: version %d of its ggml-hexagon package is neither here nor in the sources", m.Name, g.Version-1)
	}
	fmt.Fprintf(log, "%s: version %d from version %d, its tokenizer as its binary file\n", m.Name, g.Version, g.Version-1)
	return finishGGMLPackage(p, m, tmp, dir, log)
}

func sortedKeys(m map[string]string) []string {
	ks := make([]string, 0, len(m))
	for k := range m {
		ks = append(ks, k)
	}
	slices.Sort(ks)
	return ks
}

// ggmlTokenizers are the tokenizer files a package holds, the first of them in the checkpoint:
// a tokenizer.json, or PLaMo's tokenizer.jsonl with the tokenizer_config.json it is read with.
var ggmlTokenizers = [][]string{{"tokenizer.json"}, {"tokenizer.jsonl", "tokenizer_config.json"}}

// ggmlTokenizerFiles are the tokenizer files of the checkpoint at dir (ggmlTokenizers).
func ggmlTokenizerFiles(dir string) []string {
	for _, fs := range ggmlTokenizers {
		if exists(filepath.Join(dir, fs[0])) {
			return fs
		}
	}
	return ggmlTokenizers[0]
}

// GGMLRecordUsable refuses a role's record (of a model other than a chat model, whose records
// CurrentRecipe checks) when its model is not where its recipe runs it now: QNN's packages where
// it runs on ggml's graphs here (qualcomm.ggml and ggml's libraries found), or ggml's package
// (Files "ggml") where they are not; prepared again, it moves. Records of programs converted by
// hand and AMD's exports are left.
func GGMLRecordUsable(f airole.Files) error {
	name := f.Values["name"]
	if name == "" || f.Path("export") != "" || f.Path("iron") != "" || f.Values[ValueGiven] != "" {
		return nil
	}
	m, ok := Lookup(name)
	if !ok {
		return nil
	}
	onGGML := f.Path("ggml") != ""
	want := GGMLRecipeOf(m) != nil && GGMLHere()
	switch {
	case onGGML && !want:
		return fmt.Errorf("%s was prepared for ggml's graphs, which do not run here now", name)
	case !onGGML && want:
		return fmt.Errorf("%s was prepared for QNN, and its recipe runs it on ggml's graphs here now", name)
	case onGGML:
		return CurrentRecipe(f)
	}
	return nil
}

// modelType is config.json's model_type ("" when it has none).
func modelType(raw []byte) string {
	var c struct {
		ModelType string `json:"model_type"`
	}
	json.Unmarshal(raw, &c)
	return c.ModelType
}

// ggmlRequanters measure an importance matrix of a family's GGUF (texts read through it) and
// write it with its tensors re names quantized again into typ.
var ggmlRequanters = map[string]struct {
	imatrix func(l *ggml.Lib, be ggml.Backend, path string, texts []string, encode func(string) []int32, log io.Writer) (map[string][][]float32, error)
	write   func(src, out string, re *regexp.Regexp, typ ggml.Type, im map[string][][]float32) error
	prompt  func(string) string
}{
	"gpt-oss": {ggmldec.GptOssImatrix, ggmldec.WriteGptOssSmall, ggmldec.GptOssUserPrompt},
}

// ggmlTypes are llama.cpp's names of the types a package is quantized again into.
var ggmlTypes = map[string]ggml.Type{"q2_k": 10}

// makeGGMLRequant makes m's package name quantized again (MakeGGMLPackageFor).
func makeGGMLRequant(ctx context.Context, m Model, name string, log io.Writer) (string, error) {
	p, dir, g, err := ggmlPlaceFor(m, 0, name)
	if err != nil {
		return "", err
	}
	q := g.Requant[name]
	rq, ok := ggmlRequanters[m.Family]
	if !ok {
		return "", fmt.Errorf("chat: %s: no package of family %s is quantized again (qualcomm.ggml.requant)", m.Name, m.Family)
	}
	typ, ok := ggmlTypes[q.Type]
	if !ok {
		return "", fmt.Errorf("chat: %s: requant.%s.type %q", m.Name, name, q.Type)
	}
	re, err := regexp.Compile(q.Tensors)
	if err != nil {
		return "", err
	}
	base, ok := GGMLPackageFor(ctx, m, "", log)
	if !ok {
		if base, err = MakeGGMLPackageFor(ctx, m, "", log); err != nil {
			return "", err
		}
	}
	l, err := ggml.Load("")
	if err != nil {
		return "", err
	}
	device := "HTP0"
	d, err := l.DeviceByName(device)
	if err != nil {
		device = "CPU"
		if d, err = l.DeviceByName(device); err != nil {
			return "", err
		}
	}
	be, err := l.Open(d)
	if err != nil {
		return "", err
	}
	tok, err := tokenizer.Load(filepath.Join(base, ggmlTokenizerFiles(base)[0]))
	if err != nil {
		l.Close(be)
		return "", err
	}
	fmt.Fprintf(log, "%s: measuring an importance matrix on %s\n", m.Name, device)
	im, err := rq.imatrix(l, be, filepath.Join(base, GGMLFile), ggmltools.Calibration(),
		func(s string) []int32 { return tok.Encode(rq.prompt(s)) }, log)
	l.Close(be)
	if err != nil {
		return "", fmt.Errorf("chat: %s: an importance matrix: %w", m.Name, err)
	}
	tmp := dir + ".part"
	os.RemoveAll(tmp)
	if err := os.MkdirAll(tmp, 0o755); err != nil {
		return "", err
	}
	fmt.Fprintf(log, "%s: writing it with %s in %s\n", m.Name, q.Tensors, q.Type)
	if err := rq.write(filepath.Join(base, GGMLFile), filepath.Join(tmp, GGMLFile), re, typ, im); err != nil {
		return "", fmt.Errorf("chat: %s: %w", m.Name, err)
	}
	ents, err := os.ReadDir(base)
	if err != nil {
		return "", err
	}
	for _, e := range ents {
		// the package's other files (its tokenizer) as they are
		if n := e.Name(); !e.IsDir() && n != GGMLFile && n != shared.EntryFile && n != "build.json" {
			if err := copyFile(filepath.Join(base, n), filepath.Join(tmp, n)); err != nil {
				return "", err
			}
		}
	}
	return finishGGMLPackage(p, m, tmp, dir, log)
}
