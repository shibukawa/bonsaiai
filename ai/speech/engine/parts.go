package engine

// The speech roles' parts (airole.Role.Parts): what preparing a transcription or a speech model
// downloads and compiles, found as its Prepare finds it, read and never fetched nor converted.
// Kept out of the packages that convert (internal/transcribe, internal/speech,
// internal/supertonic), which are hashed for the exports' versions (2026-12-01).

import (
	"cmp"
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/airole"
	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/lfm3"
	"github.com/shibukawa/bonsaiai/internal/llm/whisper"
	isp "github.com/shibukawa/bonsaiai/internal/speech"
	"github.com/shibukawa/bonsaiai/internal/supertonic"
	"github.com/shibukawa/bonsaiai/internal/transcribe"
)

// partsTranscribe are the parts of Whisper: on AMD's NPU the export of transcribe.PrepareAMD (and
// Cohere Transcribe's, of its recipe's exporter: transcribe.AMDToolOf), on
// Apple's Neural Engine the Core AI export of its three programs (its name has the checkpoint's
// max_target_positions: not known before its config.json is here, nil then), on the CPU and
// Core ML the packages made here. The checkpoint's files when they are to be converted.
func partsTranscribe(e airole.PrepareEnv) ([]airole.Part, error) {
	m := e.Model
	if len(m.Programs) > 0 {
		return nil, nil // converted by hand: nothing to download
	}
	cpu := e.NPU.CPU(m)
	if e.NPU.AMD() && !cpu {
		return amdParts(e.Ctx, e.Base, transcribe.AMDExportName(e.Base.Name), transcribe.AMDToolOf(e.Base), transcribe.AMDRecipe(e.Base), transcribe.IsIronExport, transcribe.AMDFiles), nil
	}
	backend := e.NPU.Format
	if cpu {
		backend = llm.BackendCoreML
	}
	raw, err := os.ReadFile(filepath.Join(chat.RepoDir(m.Source()), "config.json"))
	if err != nil {
		return nil, nil // the export's name waits for config.json: the definitions' estimate
	}
	wc, err := whisper.ParseConfig(raw)
	if err != nil {
		return nil, nil
	}
	inputs := func() []airole.Part {
		return chat.InputParts(e.Ctx, files(m.Source(), "config.json", "generation_config.json", "tokenizer.json", "model.safetensors"))
	}
	format := m.Settings["format"]
	switch backend {
	case llm.BackendCoreAI:
		if parts := chat.ExportParts(e.Ctx, whisperExport(e.Ctx, transcribe.Setup{Name: m.Name, Dir: e.Dir, Repo: m.Source(), Format: format}, wc.TargetPositions)); parts != nil {
			return parts, nil
		}
		return inputs(), nil
	case llm.BackendCoreML:
		var parts []airole.Part
		built := false
		for _, out := range whisperPackages(e.Dir, format, wc.TargetPositions) {
			pt, here := donePackage(out, cpu)
			built = built || !here
			parts = append(parts, pt)
		}
		if built {
			parts = append(parts, inputs()...)
		}
		return parts, nil
	}
	return nil, nil
}

// whisperExport is the Core AI export transcribe.Prepare looks for in s.Dir with a decoder of
// positions positions (transcribe.ExportStem): the one models.yaml pins, else as a build names it
// (in the definitions' format, else the recipe's, else the architecture's).
func whisperExport(ctx context.Context, s transcribe.Setup, positions int) string {
	export, _ := llm.CoreAIExport(s.Dir, transcribe.ExportStem(ctx, s, positions))
	return export
}

// whisperPackages are the Core ML packages of transcribe.Prepare in dir: the encoder, the cross
// program and the decoder of positions positions, one token a call.
func whisperPackages(dir, format string, positions int) []string {
	var out []string
	for _, a := range []*llm.Arch{whisper.EncoderArch, whisper.CrossArch, whisper.Arch} {
		name := a.Name + a.Rev() + "-" + cmp.Or(format, a.Format)
		if a == whisper.Arch {
			name += fmt.Sprintf("-c%d-q%d", positions, 1)
		}
		out = append(out, filepath.Join(dir, name+llm.ProgramExt(llm.BackendCoreML)))
	}
	return out
}

// donePackage is the part of a Core ML package made here (its NAME.done, cache.WriteDone; the
// speech models' are not in the sources): here, else built here. It compiles at its first load
// unless cpu.
func donePackage(out string, cpu bool) (airole.Part, bool) {
	pt := airole.Part{Name: filepath.Base(out), Of: filepath.Base(out), Compile: !cpu}
	done := strings.TrimSuffix(out, filepath.Ext(out)) + ".done"
	if path, ok := cache.ReadDone(done); ok {
		pt.Here, pt.Bytes = true, llm.ProgramBytes(path)
		return pt, true
	}
	pt.Built = true
	return pt, false
}

// partsSpeak are the parts of a speech model: Supertonic's (partsSupertonic), or LFM3-Audio's:
// on AMD's NPU the export of speech.PrepareAMD, on Apple's Neural Engine its Core AI exports (the
// text model's two programs in one, the depthformer, the codec decoder), on the CPU and Core ML
// its packages. Their weight format is the architecture's for the checkpoint's config.json:
// not known before it is here (nil then). The checkpoint's files when some are to be converted.
func partsSpeak(e airole.PrepareEnv) ([]airole.Part, error) {
	if isSupertonic(e.Model) || isSupertonic(e.Base) {
		return partsSupertonic(e)
	}
	m := e.Model
	if len(m.Programs) > 0 {
		return nil, nil // converted by hand
	}
	cpu := e.NPU.CPU(m)
	if e.NPU.AMD() && !cpu {
		return amdParts(e.Ctx, e.Base, isp.AMDExportName(e.Base.Name), isp.AMDTool, isp.AMDRecipe(e.Base), isp.IsIronExport, isp.AMDFiles), nil
	}
	backend := e.NPU.Format
	if cpu {
		backend = ""
	}
	if backend != llm.BackendCoreAI && backend != "" && backend != llm.BackendCoreML {
		return nil, nil // Intel's: not planned yet
	}
	// the exports models.yaml pins for the parts' slots (speech.Prepare's), else as a build names
	// them from the recipe
	pinned := func(slot string) string {
		if backend != llm.BackendCoreAI {
			return ""
		}
		if n, ok := chat.PinnedExport(e.Base, slot); ok && !strings.Contains(n, "/") {
			return filepath.Join(e.Dir, n)
		}
		return ""
	}
	text, depth, codec := []string{pinned(isp.TextSlot)}, pinned(isp.DepthSlot), pinned(isp.CodecSlot)
	if m.Settings["format"] != "" {
		text = []string{""} // a format of the user's: the text model's export as a build names it
	}
	if text[0] == "" || depth == "" || codec == "" {
		a, tm, err := llm.LoadConfig(filepath.Join(chat.RepoDir(m.Source()), "config.json"), lfm3.Arch.Name)
		if err != nil {
			return nil, nil // the programs' names wait for config.json: the definitions' estimate
		}
		format := cmp.Or(m.Settings["format"], chat.RecipeValue(m.Name, m.Repo, backend, "format"), a.DefaultFormatFor(tm, backend))
		pp, err := isp.ProgramsOf(m.Name, m.Repo, backend, 0)
		if err != nil {
			return nil, err
		}
		bt, bd, bc := speakPrograms(e.Dir, format, a.Rev(), pp, backend)
		if text[0] == "" {
			text = bt
		}
		depth, codec = cmp.Or(depth, bd), cmp.Or(codec, bc)
	}
	var parts []airole.Part
	var checkpoint, codecFiles bool
	for i, out := range append(text, depth, codec) {
		var got []airole.Part
		if backend == llm.BackendCoreAI {
			got = chat.ExportParts(e.Ctx, out)
		} else if pt, here := donePackage(out, cpu); here {
			got = []airole.Part{pt}
		} else {
			parts = append(parts, pt)
		}
		if got != nil {
			parts = append(parts, got...)
			continue
		}
		if i == len(text)+1 {
			codecFiles = true
		} else {
			checkpoint = true
		}
	}
	var in []chat.File
	if checkpoint {
		in = append(in, files(m.Source(), "config.json", "tokenizer.json", "model.safetensors")...)
	}
	if codecFiles {
		in = append(in, files(m.Source(), "audio_tokenizer/config.json", "audio_tokenizer/model.safetensors")...)
	}
	if len(in) > 0 {
		parts = append(parts, chat.InputParts(e.Ctx, in)...)
	}
	return parts, nil
}

// speakPrograms are the programs speech.Prepare makes in dir for backend (Core AI or Core ML),
// the text model's of weight format format, revision rev (lfm3's Arch.Rev) and a KV cache of
// cache: Core AI's text model is one export of its two programs, Core ML's two packages.
func speakPrograms(dir, format, rev string, pp isp.Programs, backend string) (text []string, depth, codec string) {
	ext := llm.ProgramExt(llm.BackendCoreML)
	if backend == llm.BackendCoreAI {
		ext = ".coreai"
	}
	if backend == llm.BackendCoreAI {
		base := strings.TrimSuffix(pp.TextName(rev, format, pp.Seqs[0]), fmt.Sprintf("-q%d", pp.Seqs[0]))
		for _, seq := range pp.Seqs {
			base += fmt.Sprintf("-q%d", seq)
		}
		text = []string{filepath.Join(dir, base+ext)}
	} else {
		for _, seq := range pp.Seqs {
			text = append(text, filepath.Join(dir, pp.TextName(rev, format, seq)+ext))
		}
	}
	depth = filepath.Join(dir, pp.DepthName()+ext)
	codec = filepath.Join(dir, pp.CodecName()+ext)
	return text, depth, codec
}

// partsSupertonic are the parts of Supertonic: the files its host reads (the text's tables, the
// voices), and its graphs where they are read (the CPU runs them; AMD's export not pinned and a
// program converted here are made from them); on AMD's NPU the export of supertonic.PrepareAMD;
// on Apple's Neural Engine and the Hexagon NPU its Core ML packages (supertonic.PackageNames;
// the Hexagon NPU's as a build names them, supertonic.ProgramNames), here or in a source, else
// converted here.
func partsSupertonic(e airole.PrepareEnv) ([]airole.Part, error) {
	m := e.Model
	cpu := e.NPU.CPU(m)
	var all, host, graphs []chat.File
	for _, f := range supertonic.Files() {
		file := chat.File{Repo: m.Source(), Name: f}
		all = append(all, file)
		if filepath.Ext(f) == ".onnx" {
			graphs = append(graphs, file)
		} else {
			host = append(host, file)
		}
	}
	switch {
	case cpu:
		return chat.InputParts(e.Ctx, all), nil
	case e.NPU.AMD():
		// a pinned export holds what the run reads of the repository: no file of it downloaded
		if pinned := chat.AMDPinnedParts(e.Ctx, e.Base, supertonic.AMDExportName(e.Base.Name), supertonic.IsIronExport); pinned != nil {
			return pinned, nil
		}
		return append(chat.InputParts(e.Ctx, all), amdParts(e.Ctx, e.Base, supertonic.AMDExportName(e.Base.Name), supertonic.AMDTool,
			chat.PinnedRecipe(e.Base, supertonic.AMDTool, supertonic.AMDExportVersion), supertonic.IsIronExport, nil)...), nil
	case !llm.AppleFormat(e.NPU.Format) && !llm.HoldsParts(e.NPU.Format):
		return nil, nil
	}
	// Core ML's packages on Core AI too (prepareSupertonic: Core AI's lowering has no 1-D
	// convolution), and on the Hexagon NPU, whose Prepare names them from the recipe's format.
	// The graphs only for a package converted here, or one here of before its table's part file
	// (supertonic.Prepare): their sizes are asked of their repository when no source has them
	names := supertonic.PackageNames(e.Base)
	if !llm.AppleFormat(e.NPU.Format) {
		names = supertonic.ProgramNames(supertonic.Format(e.Base.Name, m.Source(), e.NPU.Format))
	}
	parts := chat.InputParts(e.Ctx, host)
	read := false
	for _, name := range names {
		pkg := filepath.Join(e.Dir, name+llm.ProgramExt(llm.BackendCoreML))
		if got := chat.CoreMLParts(e.Ctx, pkg, false); got != nil {
			parts = append(parts, got...)
			read = read || supertonic.ReadsGraph(pkg)
			continue
		}
		parts = append(parts, airole.Part{Name: filepath.Base(pkg), Of: filepath.Base(pkg), Compile: true, Built: true})
		read = true
	}
	if read {
		parts = append(parts, chat.InputParts(e.Ctx, graphs)...)
	}
	return parts, nil
}

// amdParts are the parts of an export for AMD's NPU named name that a PrepareAMD of tool takes:
// one here (cache.ExportRoots, a directory have takes), else the sources' of recipe (a first
// run's) or one made by hand (ImportKind); else, made here with IRON, the repository's files the
// tool reads (inputs; none when nil).
func amdParts(ctx context.Context, m chat.Model, name, tool string, recipe map[string]string, have func(string) bool, inputs []string) []airole.Part {
	for _, root := range cache.ExportRoots() {
		if d := filepath.Join(root, name); have(d) && !cache.ExportStale(d) {
			return []airole.Part{{Name: name, Of: name, Bytes: llm.PartBytes(d), Here: true}}
		}
	}
	// the one models.yaml pins, by its name and pin: no recipe read
	if parts := chat.AMDPinnedParts(ctx, m, name, have); parts != nil {
		return parts
	}
	if parts := chat.AMDParts(ctx, chat.ExportKind(tool), recipe, filepath.Join(chat.AMDRoot(), name)); parts != nil {
		return parts
	}
	if parts := chat.AMDNamedParts(ctx, m, []string{name}); parts != nil {
		return parts
	}
	return chat.InputParts(ctx, files(m.Repo, inputs...))
}

// files are names of repo's files.
func files(repo string, names ...string) []chat.File {
	var out []chat.File
	for _, n := range names {
		out = append(out, chat.File{Repo: repo, Name: n})
	}
	return out
}
