package engine

// The sound roles' parts (airole.Role.Parts): what preparing a model will download and compile,
// found before it starts by the names each Prepare gives its programs. They read (an entry here
// or in a source, the sizes of a repository's files) and fetch nothing (2026-12-01).

import (
	"cmp"
	"fmt"
	"path/filepath"

	"github.com/shibukawa/bonsaiai/internal/airole"
	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/music"
	"github.com/shibukawa/bonsaiai/internal/notes"
	"github.com/shibukawa/bonsaiai/internal/pitch"
	"github.com/shibukawa/bonsaiai/internal/recipe"
	"github.com/shibukawa/bonsaiai/internal/sfx"
)

// pitchProgram is pitch.Prepare's program name (llm.ProgramPath's NAME) in format.
func pitchProgram(format string) string {
	return fmt.Sprintf("%s-r%d-%s-t%d", pitch.Arch, pitch.Revision, format, pitch.ProgramFrames)
}

// notesProgram is notes.Prepare's program name (llm.ProgramPath's NAME) in format.
func notesProgram(format string) string {
	return fmt.Sprintf("%s-r%d-%s", notes.Arch, notes.Revision, format)
}

// partsPitch are the pitch's parts (convertedParts).
func partsPitch(e airole.PrepareEnv) ([]airole.Part, error) {
	return convertedParts(e, pitch.Arch, pitchProgram, pitch.ModelFile)
}

// partsNotes are the notes' parts (convertedParts).
func partsNotes(e airole.PrepareEnv) ([]airole.Part, error) {
	return convertedParts(e, notes.Arch, notesProgram, notes.ModelFile)
}

// convertedParts are the parts of a converted model (convertedPrepare): the Core ML package the
// CPU interpreter runs (nothing compiled for the NPU), and the program of this machine's NPU
// (Core AI's: compiled at its first load), as pitch.Prepare and notes.Prepare name them
// (llm.ProgramPath of name(format) in the model's directory, the format the recipe's on Core
// AI, by arch's folder). The ONNX file comes too unless a Core ML package of the sources runs
// alone: a program missing is converted from it, and Core AI's programs read the front end from
// it.
func convertedParts(e airole.PrepareEnv, arch string, name func(format string) string, onnxFile string) ([]airole.Part, error) {
	var parts []airole.Part
	missing, onnx := false, false
	add := func(backend string, cpu bool) error {
		format, err := chat.ConvertFormat(e.Ctx, filepath.Join(e.Dir, arch), backend, "fp16")
		if err != nil {
			return err
		}
		program, _, _ := llm.ProgramPath(e.Dir, name(format), backend)
		got := chat.ProgramParts(e.Ctx, program, cpu)
		missing = missing || got == nil
		parts = append(parts, got...)
		return nil
	}
	if err := add(llm.BackendCoreML, true); err != nil {
		return nil, err
	}
	if format, err := programFormat(e.NPU); err == nil && format != llm.BackendCoreML {
		if err := add(format, false); err != nil {
			return nil, err
		}
		onnx = true // the front end's tables are read from the ONNX file (only a Core ML package holds them)
	}
	if missing || onnx {
		in := chat.InputParts(e.Ctx, []chat.File{{Repo: e.Model.Source(), Name: onnxFile}})
		for i := range in {
			in[i].Input = !onnx // read by the run too, not only by the conversion
		}
		parts = append(parts, in...)
	}
	return parts, nil
}

// partsMusic are the parts of a music model (prepareMusic): on Core AI its exports (the
// language model's, SpectroStream's decoder's and encoder's, MusicCoCa's text and music sides'),
// each here or in a source, else the checkpoint's files they are converted from, and the files a
// run reads; on AMD's NPU the export of SpectroStream's decoder (its graph) beside the Core ML
// packages the CPU interpreter runs. The encoder's and MusicCoCa's programs are compiled at their
// first use (a clip continued, a style), not at the load. Intel's: none told.
func partsMusic(e airole.PrepareEnv) ([]airole.Part, error) {
	cpu := e.NPU.CPU(e.Model)
	amd := e.NPU.AMD() && !cpu
	backend := llm.BackendCoreML
	if !cpu && !amd {
		var err error
		if backend, err = programFormat(e.NPU); err != nil {
			return nil, err
		}
	}
	if backend != llm.BackendCoreAI && backend != llm.BackendCoreML {
		return nil, nil
	}
	s := music.Setup{Dir: e.Dir, Repo: e.Model.Source(), Format: e.Model.Settings["format"], Backend: backend, Text: true, AudioStyle: true, Encoder: true}
	format := s.Format
	if backend == llm.BackendCoreAI && format == "" {
		var err error
		if format, err = chat.ConvertString(e.Ctx, filepath.Join(e.Dir, "mrt2"), "format"); err != nil {
			return nil, err
		}
	}
	parts, missing := musicProgramParts(e, music.PlannedPrograms(s, format), backend == llm.BackendCoreAI)
	var files []chat.File
	for _, f := range music.PlannedFiles(s, missing) {
		files = append(files, chat.File{Repo: s.Repo, Name: f})
	}
	in := chat.InputParts(e.Ctx, files)
	for i := range in {
		in[i].Input = missing
	}
	parts = append(parts, in...)
	if amd {
		name := music.AMDExportName(e.Base.Name)
		out := filepath.Join(chat.AMDRoot(), name)
		got := chat.AMDParts(e.Ctx, chat.ExportKind(music.AMDTool), chat.PinnedRecipe(e.Base, music.AMDTool, music.AMDExportVersion), out)
		if got == nil {
			got = chat.AMDNamedParts(e.Ctx, e.Base, []string{name})
		}
		if got == nil {
			// made here with IRON from the checkpoint (already among the files above)
			return parts, nil
		}
		parts = append(parts, got...)
	}
	return parts, nil
}

// musicProgramParts are the parts of the music's programs ps: Core AI's by their exports (each
// once), Core ML's packages here (made here otherwise: Built); missing says one is converted.
func musicProgramParts(e airole.PrepareEnv, ps []music.PlannedProgram, coreai bool) (parts []airole.Part, missing bool) {
	opened := map[string]bool{}
	for _, p := range ps {
		opened[airole.ProgramName(p.Path)] = p.Opened
	}
	seen := map[string]bool{}
	for _, p := range ps {
		if !coreai {
			pt := airole.Part{Name: filepath.Base(p.Path), Of: filepath.Base(p.Path)}
			if llm.ExportDone(p.Path + ".done") {
				pt.Here, pt.Bytes = true, llm.PartBytes(p.Path)
			} else {
				pt.Built, missing = true, true
			}
			parts = append(parts, pt)
			continue
		}
		export := filepath.Dir(p.Path)
		if seen[export] {
			continue
		}
		seen[export] = true
		got := chat.ExportParts(e.Ctx, export)
		if got == nil {
			missing = true
			continue
		}
		for i := range got {
			if o, ok := opened[got[i].Name]; ok && !o {
				got[i].Compile = false // compiled at its first use, not at the load
			}
		}
		parts = append(parts, got...)
	}
	return parts, missing
}

// partsEffect are the parts of a sound effects model (prepareEffect): on Core AI its three
// exports (the text encoder's, the DiT's, the decoder's stages', named by their formats and the
// recipe's rewrites for this Mac's chip), each here or in a source, else the checkpoint it is
// converted from; on AMD's NPU its export of IRON. The Core ML packages of the CPU and Intel's
// programs tell none (the definitions' size stands).
func partsEffect(e airole.PrepareEnv) ([]airole.Part, error) {
	cpu := e.NPU.CPU(e.Model)
	text, dit := sfx.Formats(cmp.Or(e.Base.Machine, chat.MachineMemory()))
	repo := e.Model.Source()
	if e.NPU.AMD() && !cpu {
		text = cmp.Or(e.Model.Settings["text-format"], text)
		name := sfx.AMDExportName(e.Base.Name)
		parts := chat.AMDParts(e.Ctx, chat.ExportKind(sfx.AMDTool), sfx.AMDRecipe(e.Base, sfx.AMDTextFormat(text)), filepath.Join(chat.AMDRoot(), name))
		if parts == nil {
			parts = chat.AMDNamedParts(e.Ctx, e.Base, []string{name})
		}
		if parts == nil {
			// exported here with IRON from the whole checkpoint
			var files []chat.File
			for _, f := range sfx.Files {
				files = append(files, chat.File{Repo: e.Base.Repo, Name: f})
			}
			return chat.InputParts(e.Ctx, files), nil
		}
		return parts, nil
	}
	if cpu || e.NPU.Format != llm.BackendCoreAI {
		return nil, nil
	}
	text, dit = cmp.Or(e.Model.Settings["text-format"], text), cmp.Or(e.Model.Settings["dit-format"], dit)
	rewrites, err := recipe.RewritesFor(e.Base.Name, chat.NPUArch(), true)
	if err != nil {
		return nil, err
	}
	var parts []airole.Part
	for _, x := range effectExports(text, dit, recipe.Suffix(rewrites, sfx.DACOps...)) {
		export, _ := llm.CoreAIExport(e.Dir, x.name)
		if got := chat.ExportParts(e.Ctx, export); got != nil {
			parts = append(parts, got...)
			continue
		}
		var files []chat.File
		for _, f := range x.from {
			files = append(files, chat.File{Repo: repo, Name: f})
		}
		parts = append(parts, chat.InputParts(e.Ctx, files)...)
	}
	return parts, nil
}

// effectExport is a Core AI export of sfx.Prepare (llm.CoreAIExport's NAME) and the checkpoint's
// files it is converted from.
type effectExport struct {
	name string
	from []string
}

// effectExports are sfx.Prepare's three Core AI exports: bonsaiai-text-rREV-TEXT, bonsaiai-dit-rREV-DIT
// and bonsaiai-dac-rDACREV-fp16 with the rewrites' suffix (recipe.Suffix).
func effectExports(text, dit, dacSuffix string) []effectExport {
	return []effectExport{
		{fmt.Sprintf("bonsaiai-text-r%d-%s", sfx.Revision, text), sfx.Files[6:8]},
		{fmt.Sprintf("bonsaiai-dit-r%d-%s", sfx.Revision, dit), sfx.Files[9:10]},
		{fmt.Sprintf("bonsaiai-dac-r%d-fp16%s", sfx.DACRevision, dacSuffix), sfx.Files[11:12]},
	}
}
