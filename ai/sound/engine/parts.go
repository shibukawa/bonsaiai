package engine

// The sound roles' parts (airole.Role.Parts): what preparing a model will download and compile,
// found before it starts by the names each Prepare gives its programs. They read (an entry here
// or in a source, the sizes of a repository's files) and fetch nothing (2026-12-01).

import (
	"cmp"
	"os"
	"path/filepath"

	"github.com/shibukawa/bonsaiai/internal/airole"
	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/music"
	"github.com/shibukawa/bonsaiai/internal/notes"
	"github.com/shibukawa/bonsaiai/internal/pitch"
	"github.com/shibukawa/bonsaiai/internal/sfx"
)

// partsPitch are the pitch's parts (convertedParts).
func partsPitch(e airole.PrepareEnv) ([]airole.Part, error) {
	onnx, err := chat.RepoFile(e.Model, pitch.Role) // models.yaml files: model
	if err != nil {
		return nil, err
	}
	return convertedParts(e, func(backend string) (string, error) {
		return pitch.ProgramStem(e.Ctx, pitch.Setup{Dir: e.Dir, Backend: backend})
	}, onnx, pitch.FrontPart)
}

// partsNotes are the notes' parts (convertedParts).
func partsNotes(e airole.PrepareEnv) ([]airole.Part, error) {
	return convertedParts(e, func(backend string) (string, error) {
		return notes.ProgramStem(e.Ctx, notes.Setup{Dir: e.Dir, Backend: backend})
	}, notes.ModelFile, notes.FrontPart)
}

// convertedParts are the parts of a converted model (convertedPrepare): the Core ML package the
// CPU interpreter runs (nothing compiled for the NPU), and the program of this machine's NPU
// (Core AI's: compiled at its first load), as pitch.Prepare and notes.Prepare name them
// (llm.ProgramPath of stem(backend) in the model's directory: on Core AI the export models.yaml
// pins, else the name in the recipe's format). The ONNX file comes too when a program is missing
// from the sources (it is converted from it), or one here lacks the front end's part file (part:
// made before it held one, it runs with the ONNX file, as Prepare takes it).
func convertedParts(e airole.PrepareEnv, stem func(backend string) (string, error), onnxFile string, part func(program string) string) ([]airole.Part, error) {
	var parts []airole.Part
	missing := false
	add := func(backend string, cpu bool) error {
		name, err := stem(backend)
		if err != nil {
			return err
		}
		program, _, _ := llm.ProgramPath(e.Dir, name, backend)
		got := chat.ProgramParts(e.Ctx, program, cpu)
		missing = missing || got == nil
		if _, err := os.Stat(program); err == nil && llm.HoldsParts(backend) {
			if _, err := os.Stat(part(program)); err != nil {
				missing = true
			}
		}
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
	}
	if missing {
		parts = append(parts, chat.InputParts(e.Ctx, []chat.File{{Repo: e.Model.Source(), Name: onnxFile}})...)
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
	if !cpu && !amd && e.NPU.Format != llm.BackendCoreML {
		var err error
		if backend, err = programFormat(e.NPU); err != nil {
			return nil, err
		}
	}
	if backend == llm.BackendQNN {
		// the package compiled for this machine's HTP (music.TakeQNN), here or in a source; else
		// converted here from the repository's files: none told
		return music.QNNParts(chat.WithModel(e.Ctx, e.Base), e.Base, music.Setup{Dir: e.Dir, Format: e.Model.Settings["format"]}), nil
	}
	if backend != llm.BackendCoreAI && backend != llm.BackendCoreML {
		return nil, nil
	}
	s := music.Setup{Name: e.Model.Name, Dir: e.Dir, Repo: e.Model.Source(), Format: e.Model.Settings["format"], Backend: backend, Text: true, AudioStyle: true, Encoder: true}
	format := func() string { return cmp.Or(s.Format, chat.RecipeValue(s.Name, s.Repo, backend, "format")) }
	parts, missing := musicProgramParts(e, music.PlannedPrograms(e.Ctx, s, format), backend == llm.BackendCoreAI)
	// on AMD's NPU a pinned export (of AMDExportVersion 2 on) holds what the host reads of the
	// repository: its files only when a package is converted here
	var amdPinned []airole.Part
	if amd {
		amdPinned = chat.AMDPinnedParts(e.Ctx, e.Base, music.AMDExportName(e.Base.Name), music.IsIronExport)
	}
	var files []chat.File
	if amdPinned == nil || missing {
		for _, f := range music.PlannedFiles(s, missing) {
			files = append(files, chat.File{Repo: s.Repo, Name: f})
		}
	}
	in := chat.InputParts(e.Ctx, files)
	for i := range in {
		in[i].Input = missing
	}
	parts = append(parts, in...)
	if amd {
		name := music.AMDExportName(e.Base.Name)
		out := filepath.Join(chat.AMDRoot(), name)
		got := amdPinned // models.yaml's pin: no recipe read
		if got == nil {
			got = chat.AMDParts(e.Ctx, chat.ExportKind(music.AMDTool), chat.PinnedRecipe(e.Base, music.AMDTool, music.AMDExportVersion), out)
		}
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
// exports (the text encoder's, the DiT's, the decoder's stages': those models.yaml pins, else
// named by their formats and the recipe's rewrites for this Mac's Neural Engine, sfx.Exports),
// each here or in a source, else the checkpoint it is converted from; on AMD's NPU its export of
// IRON. The Core ML packages of the CPU and Intel's programs tell none (the definitions' size
// stands).
func partsEffect(e airole.PrepareEnv) ([]airole.Part, error) {
	cpu := e.NPU.CPU(e.Model)
	repo := e.Model.Source()
	if e.NPU.AMD() && !cpu {
		name := sfx.AMDExportName(e.Base.Name)
		parts := chat.AMDPinnedParts(e.Ctx, e.Base, name, sfx.IsIronExport) // models.yaml's pin: no recipe read
		if parts == nil {
			parts = chat.AMDParts(e.Ctx, chat.ExportKind(sfx.AMDTool), sfx.AMDRecipe(e.Base, e.Model.Settings["text-format"]), filepath.Join(chat.AMDRoot(), name))
		}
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
	// the exports sfx.Prepare looks for (the settings' formats, else the pins, else the recipe's)
	exports, err := sfx.Exports(e.Ctx, sfx.Setup{Repo: repo, Machine: e.Base.Machine, Backend: llm.BackendCoreAI, Model: e.Base.Name,
		TextFormat: e.Model.Settings["text-format"], DitFormat: e.Model.Settings["dit-format"]}, nil)
	if err != nil {
		return nil, err
	}
	var parts []airole.Part
	for _, part := range []string{sfx.PartText, sfx.PartDit, sfx.PartDAC} {
		export, _ := llm.CoreAIExport(e.Dir, exports[part])
		if got := chat.ExportParts(e.Ctx, export); got != nil {
			parts = append(parts, got...)
			continue
		}
		var files []chat.File
		for _, f := range effectFiles[part] {
			files = append(files, chat.File{Repo: repo, Name: f})
		}
		parts = append(parts, chat.InputParts(e.Ctx, files)...)
	}
	return parts, nil
}

// effectFiles are the checkpoint's files each of sfx.Prepare's Core AI exports (by its part) is
// converted from.
var effectFiles = map[string][]string{
	sfx.PartText: sfx.Files[6:8],
	sfx.PartDit:  sfx.Files[9:10],
	sfx.PartDAC:  sfx.Files[11:12],
}
