package engine

// What preparing a vision model downloads and compiles, before it starts (airole.Role.Parts):
// each role's programs where its Prepare would put them, found here or in a source, else the
// files they are converted from. Read, never fetched nor converted. The names are the packages'
// own, as their Prepare takes them: on Core AI the exports models.yaml pins for their slots
// (chat.CoreAIStem), else as a build names them.

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"

	"github.com/shibukawa/bonsaiai/ai"
	"github.com/shibukawa/bonsaiai/internal/airole"
	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/imagedev"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/onnxrt"
	"github.com/shibukawa/bonsaiai/internal/pose"
	"github.com/shibukawa/bonsaiai/internal/vision/depth"
	"github.com/shibukawa/bonsaiai/internal/vision/detect"
	"github.com/shibukawa/bonsaiai/internal/vision/face"
	"github.com/shibukawa/bonsaiai/internal/vision/ironcnn"
	"github.com/shibukawa/bonsaiai/internal/vision/moge"
	"github.com/shibukawa/bonsaiai/internal/vision/ocr"
	"github.com/shibukawa/bonsaiai/internal/vision/segment"
	"github.com/shibukawa/bonsaiai/internal/vision/siglip"
)

// programParts are the parts of the program at path (llm.ProgramPath's), here or in a source;
// else the program to be converted here (Built, its size not known), compiled at its first load
// unless cpu. built reports the latter: the files it is converted from are then downloaded.
func programParts(ctx context.Context, path string, cpu bool) (parts []airole.Part, built bool) {
	if parts = chat.ProgramParts(ctx, path, cpu); parts != nil {
		return parts, false
	}
	name := airole.ProgramName(path)
	return []airole.Part{{Name: name, Of: name, Compile: !cpu, Built: true}}, true
}

// lazy marks parts as not compiled at the model's first load: programs loaded when a picture
// first takes them (SigLIP 2's towers, PP-OCR's sizes, MoGe-2's), not when the model loads, so
// that a prepare's compile does not wait for them.
func lazy(parts []airole.Part) []airole.Part {
	for i := range parts {
		parts[i].Compile = false
	}
	return parts
}

// amdBuilt is the part of an export for AMD's NPU at dir made here with IRON (no source has it).
func amdBuilt(dir string) airole.Part {
	return airole.Part{Name: filepath.Base(dir), Of: filepath.Base(dir), Built: true}
}

// cpuRoute is imagedev.CPURoute without its log and its setting of the executor's threads: ort,
// ONNX Runtime on the CPU; builtin, bonsaiai's own executor (or interp's interpreter); neither, the NPU.
func cpuRoute(m chat.Model, flag string, interp bool) (ort, builtin bool) {
	if interp {
		return false, true
	}
	device, _, err := chat.ConvertedDevice(m, chat.HereVendor(), flag)
	if err != nil || device != "cpu" {
		return false, false
	}
	if onnxrt.Available() {
		return true, false
	}
	return false, true
}

// parts are the parts of a model of one ONNX file (cnn.prepare's): the export of AMD's NPU, the
// Core ML package the CPU runs in place of the ONNX file, or the NPU's program; the ONNX file
// whenever prepare downloads it.
func (c cnn[T]) parts(e airole.PrepareEnv) ([]airole.Part, error) {
	m := e.Model
	flag, interp := imagedev.DeviceFlag(m), interpreter(m)
	// asked for only where it is among the parts: its size is a request to its repository when
	// no source has it (a machine that takes the program from a source sent two for nothing)
	files := sync.OnceValue(func() []airole.Part { return chat.InputParts(e.Ctx, c.files(m)) })
	if e.NPU.AMD() && !interp {
		if device, _, err := chat.ChooseDevice(e.Base, "amd", flag); err == nil && device == "npu" {
			// imagedev.AMDCNNExport's: from a source, else made with IRON from the ONNX file
			tool := "iron_onnxcnn.py"
			dir := ironcnn.Dir(e.Base.Name)
			parts := chat.AMDPinnedParts(e.Ctx, e.Base, filepath.Base(dir), isDir) // models.yaml's pin: no recipe read
			if parts != nil && c.npuWhole != nil {
				return parts, nil // a pinned export holds what the run reads: no ONNX file
			}
			if parts == nil {
				parts = chat.AMDParts(e.Ctx, chat.ExportKind(tool), chat.PinnedRecipe(e.Base, tool, c.version), dir)
			}
			if parts == nil {
				parts = []airole.Part{amdBuilt(dir)}
			}
			return append(parts, files()...), nil
		}
	}
	ort, builtin := cpuRoute(m, flag, interp)
	if ort && c.programOnly {
		if path, err := c.program(e.Ctx, m, e.Base, llm.BackendCoreML); err == nil {
			if parts := chat.ProgramParts(e.Ctx, path, true); parts != nil {
				return parts, nil
			}
		}
	}
	if ort {
		return files(), nil
	}
	backend := e.NPU.Format
	if interp || builtin {
		backend = llm.BackendCoreML
	}
	if backend == "" {
		return nil, nil
	}
	path, err := c.program(e.Ctx, m, e.Base, backend)
	if err != nil {
		return nil, err
	}
	parts, built := programParts(e.Ctx, path, interp || builtin)
	if built || !c.programOnly {
		parts = append(parts, files()...)
	}
	return parts, nil
}

// detectProgram is where detect.Prepare puts RTMDet's program for backend.
func detectProgram(ctx context.Context, m, base chat.Model, backend string) (string, error) {
	file, err := imagedev.OnlyFile(m, ".onnx")
	if err != nil {
		return "", err
	}
	dir := modelDir(base)
	name, _, err := detect.ProgramStem(ctx, dir, file, backend)
	if err != nil {
		return "", err
	}
	path, _, _ := llm.ProgramPath(dir, name, backend)
	return path, nil
}

// modelDir is chat.ModelDir(m) without marking it used (cache.Touch): parts only reads.
func modelDir(m chat.Model) string { return filepath.Join(chat.ModelsDir(), m.DirName()) }

// detectFiles is RTMDet's ONNX file.
func detectFiles(m chat.Model) []chat.File {
	file, err := imagedev.OnlyFile(m, ".onnx")
	if err != nil {
		return nil
	}
	return []chat.File{{Repo: m.Source(), Name: file}}
}

// poseProgram is where pose.Prepare puts RTMO's program for backend.
func poseProgram(ctx context.Context, m, base chat.Model, backend string) (string, error) {
	dir := modelDir(base)
	name, _, err := pose.ProgramStem(ctx, dir, backend)
	if err != nil {
		return "", err
	}
	path, _, _ := llm.ProgramPath(dir, name, backend)
	return path, nil
}

// poseFiles is RTMO's ONNX file.
func poseFiles(m chat.Model) []chat.File {
	return []chat.File{{Repo: m.Source(), Name: pose.ModelFile}}
}

// depthSizes are the sizes of an export of depth.Prepare (DA3) or moge.Prepare (MoGe-2).
func depthSizes(mg bool) [][2]int {
	if !mg {
		return depth.Sizes
	}
	return moge.Sizes()
}

// depthExport is the export depth.Prepare or moge.Prepare makes of model name for backend: a
// directory of a folder per size (NAME.coreai/504x504), each its own entry of the sources; on
// Core AI the one models.yaml pins the sizes in.
func depthExport(name string, mg bool, backend string) string {
	if mg {
		return moge.ExportDir(chat.ModelsDir(), name, backend)
	}
	return depth.ExportDir(chat.ModelsDir(), name, backend)
}

// partsDepth are DA3's and MoGe-2's parts: each size's programs (Prepare makes them all), here or
// in a source, else the checkpoint they are converted from; on AMD's NPU the export of IRON.
func partsDepth(e airole.PrepareEnv) ([]airole.Part, error) {
	m := e.Model
	if program(m, "export") != "" {
		return nil, nil // the app's export: nothing prepared
	}
	if name := m.Settings[ai.ExportSetting]; name != "" {
		// an export the definitions pin by name (prepareDepth): that one, here or in a source
		if !e.NPU.AMD() {
			return nil, nil
		}
		return chat.AMDNamedParts(e.Ctx, e.Base, []string{name}), nil
	}
	mg := m.Family == "moge"
	if e.NPU.AMD() {
		return chat.AMDNamedParts(e.Ctx, e.Base, chat.AMDPictureNames(e.Base, 0)), nil
	}
	if e.NPU.Format == "" {
		return nil, nil
	}
	ctx := chat.WithModel(e.Ctx, m)
	out := depthExport(e.Base.Name, mg, e.NPU.Format)
	prog := []string{"vit", "head"}
	files := []string{"config.json", "model.safetensors"}
	if mg {
		prog, files = []string{"vit", "dense"}, []string{"model.pt"}
	}
	var parts []airole.Part
	built := false
	for _, sz := range depthSizes(mg) {
		d := filepath.Join(out, fmt.Sprintf("%dx%d", sz[0], sz[1]))
		if p := chat.ExportParts(ctx, d); p != nil {
			parts = append(parts, p...)
			continue
		}
		built = true
		for _, n := range prog {
			name := airole.ProgramName(filepath.Join(d, n+depth.ProgramExt(depth.ExportFormat(e.NPU.Format))))
			parts = append(parts, airole.Part{Name: name, Of: filepath.Base(out) + "/" + filepath.Base(d), Compile: true, Built: true})
		}
	}
	if mg {
		// MoGe-2 loads a size when a picture first takes it (no Warm): its first load is not
		// the model's
		parts = lazy(parts)
	}
	if built || !mg {
		// DA3's Prepare downloads config.json whatever the sizes
		var fs []chat.File
		for _, f := range files {
			if built || f == "config.json" {
				fs = append(fs, chat.File{Repo: m.Repo, Name: f})
			}
		}
		parts = append(parts, chat.InputParts(ctx, fs)...)
	}
	return parts, nil
}

// partsLabel are SigLIP 2's parts: its export (siglip.Prepare's), here or in a source, else the
// checkpoint it is converted from; on AMD's NPU the export of IRON. Its towers load at their
// first use.
func partsLabel(e airole.PrepareEnv) ([]airole.Part, error) {
	m := e.Model
	if program(m, "export") != "" {
		return nil, nil
	}
	format := ""
	switch {
	case interpreter(m):
		format = llm.BackendCoreML
	case !e.NPU.AMD():
		format = e.NPU.Format
	}
	switch {
	case siglip.IsProgramFormat(format):
	case format == "":
		return chat.AMDNamedParts(e.Ctx, e.Base, chat.AMDPictureNames(e.Base, 0)), nil
	default:
		return nil, nil
	}
	ctx := chat.WithModel(e.Ctx, m)
	out := siglip.ExportDir(ctx, chat.ModelsDir(), e.Base.Name, format)
	if parts := chat.ExportParts(ctx, out); parts != nil {
		return lazy(parts), nil
	}
	var files []chat.File
	for _, f := range []string{"config.json", "tokenizer.json", "model.safetensors"} {
		files = append(files, chat.File{Repo: m.Source(), Name: f})
	}
	return chat.InputParts(ctx, files), nil
}

// ocrRepoDir is where ocr keeps the programs of a repository: dir/NAME.
func ocrRepoDir(dir, repo string) string {
	repo, _, _ = strings.Cut(repo, "@")
	return filepath.Join(dir, filepath.Base(repo))
}

// partsOCR are PP-OCR's parts: on the NPU every size's programs, here or in a source, else
// converted, and the repositories' files where the reader is opened from them (ocr.Open: a
// program that holds no settings' part file, Intel's IR, or one converted here); on the CPU the
// Core ML packages made before, else the files. Its programs load when a picture first takes
// their size.
func partsOCR(e airole.PrepareEnv) ([]airole.Part, error) {
	m := e.Model
	s, err := ocrSetup(m, nil)
	if err != nil {
		return nil, err
	}
	ctx := chat.WithModel(e.Ctx, m)
	var files []chat.File
	for _, src := range []ocr.Source{s.Det, s.Rec} {
		for _, f := range []string{ocr.ModelFile, ocr.ConfigFile} {
			files = append(files, chat.File{Repo: src.Repo, Name: f})
		}
	}
	interp := interpreter(m)
	ort, builtin := cpuRoute(m, imagedev.DeviceFlag(m), interp)
	backend := e.NPU.Format
	cpu := ort || builtin || interp
	if cpu {
		backend = llm.BackendCoreML
	} else if backend == "" {
		return nil, nil
	}
	names, shapes := ocr.Shapes()
	var parts []airole.Part
	fromFiles := !llm.HoldsParts(backend)
	for i, n := range names {
		src := s.Det
		if n == "rec" {
			src = s.Rec
		}
		dir := ocrRepoDir(s.Dir, src.Repo)
		stem, _, err := ocr.ProgramStem(ctx, dir, n, backend, shapes[i])
		if err != nil {
			return nil, err
		}
		path, _, _ := llm.ProgramPath(dir, stem, backend)
		if cpu {
			// the CPU's Core ML packages: the reader takes the first detector's and recognizer's
			// (their settings), the others as their pictures come
			if i != 0 && i != len(ocr.Sizes) {
				continue
			}
			p := chat.ProgramParts(ctx, path, true)
			if p == nil {
				return chat.InputParts(ctx, files), nil
			}
			parts = append(parts, p...)
			continue
		}
		p, built := programParts(ctx, path, false)
		if _, err := os.Stat(path); err == nil {
			if _, err := os.Stat(ocr.ConfigPart(path)); err != nil {
				built = true // here, of before its settings' part file: read from the files
			}
		}
		fromFiles = fromFiles || built
		parts = append(parts, lazy(p)...)
	}
	if !cpu && fromFiles {
		parts = append(parts, chat.InputParts(ctx, files)...)
	}
	return parts, nil
}

// partsSegment are EfficientSAM's parts: on AMD's NPU the export of IRON and the ONNX files; on
// Apple's and Intel's NPU the encoder's program (converted at the first load when no source has
// it) and the ONNX files; on the CPU the encoder's Core ML package made before, else the files.
func partsSegment(e airole.PrepareEnv) ([]airole.Part, error) {
	m := e.Model
	s, err := segmentSetup(m, nil)
	if err != nil {
		return nil, err
	}
	ctx := chat.WithModel(e.Ctx, m)
	// asked for only where they are among the parts (cnn.parts)
	files := sync.OnceValue(func() []airole.Part {
		return chat.InputParts(ctx, []chat.File{{Repo: s.Repo, Name: s.Encoder}, {Repo: s.Repo, Name: s.Decoder}})
	})
	flag := imagedev.DeviceFlag(m)
	if e.NPU.AMD() {
		if device, _, err := chat.ChooseDevice(e.Base, "amd", flag); err == nil && device == "npu" {
			tool := "iron_efficientsam.py"
			dir := ironcnn.Dir(e.Base.Name)
			parts := chat.AMDPinnedParts(ctx, e.Base, filepath.Base(dir), isDir) // models.yaml's pin: no recipe read
			if parts != nil {
				return parts, nil // a pinned export holds the decoder: no ONNX file
			}
			if parts == nil {
				parts = chat.AMDParts(ctx, chat.ExportKind(tool), chat.PinnedRecipe(e.Base, tool, segment.ExportVersion), dir)
			}
			if parts == nil {
				parts = []airole.Part{amdBuilt(dir)}
			}
			return append(parts, files()...), nil
		}
	}
	dir := modelDir(e.Base)
	path := func(backend string) (string, error) {
		name, _, err := segment.EncoderName(ctx, backend, s.Encoder, dir)
		if err != nil {
			return "", err
		}
		p, _, _ := llm.ProgramPath(dir, name, backend)
		return p, nil
	}
	if !imagedev.ProgramDevice(m, e.NPU.Vendor, flag) {
		// the CPU: segment.PrepareCPU's package, else ONNX Runtime or the executor on the files
		p, err := path(llm.BackendCoreML)
		if err != nil {
			return nil, err
		}
		if parts := chat.ProgramParts(ctx, p, true); parts != nil {
			return parts, nil
		}
		return files(), nil
	}
	if e.NPU.Format == "" {
		return nil, nil
	}
	p, err := path(e.NPU.Format)
	if err != nil {
		return nil, err
	}
	parts, built := programParts(ctx, p, false)
	if _, err := os.Stat(p); err == nil {
		if _, err := os.Stat(segment.DecoderPart(p)); err != nil {
			built = true // here, of before the decoder's part file: run with the ONNX files
		}
	}
	if !built && llm.HoldsParts(e.NPU.Format) {
		return parts, nil // the program holds the decoder (segment.PrepareProgram): no ONNX file
	}
	return append(parts, files()...), nil
}

// partsFaces are YuNet's parts: on AMD's NPU the export of IRON; on Apple's and Intel's NPU each
// size's program (face.ConvertPrograms) and the ONNX file; on the CPU the Core ML packages made
// before, else the ONNX file (and the packages converted from it for bonsaiai's own executor).
func partsFaces(e airole.PrepareEnv) ([]airole.Part, error) {
	m := e.Model
	if program(m, "export") != "" || program(m, "onnx") != "" {
		return nil, nil // the app's files
	}
	flag := imagedev.DeviceFlag(m)
	device, _, err := chat.ChooseDevice(m, e.NPU.Vendor, flag)
	if err != nil {
		return nil, nil
	}
	if device == "npu" && e.NPU.Vendor != "amd" && !chat.ConvertedNPU(m, e.NPU.Vendor, flag) {
		device = "cpu"
	}
	if device == "npu" && e.NPU.AMD() {
		return chat.AMDNamedParts(e.Ctx, e.Base, chat.AMDPictureNames(e.Base, 0)), nil
	}
	ctx := chat.WithModel(e.Ctx, m)
	onnx, err := chat.RepoFile(m, "model")
	if err != nil {
		return nil, err
	}
	files := sync.OnceValue(func() []airole.Part { return chat.InputParts(ctx, []chat.File{{Repo: m.Source(), Name: onnx}}) })
	dir := modelDir(e.Base)
	programs := func(backend string, cpu bool) (parts []airole.Part, built bool, err error) {
		for _, sz := range face.CPUSizes {
			name, err := face.ProgramStem(ctx, dir, backend, sz[0], sz[1])
			if err != nil {
				return nil, false, err
			}
			path, _, _ := llm.ProgramPath(dir, name, backend)
			p, b := programParts(ctx, path, cpu)
			if _, err := os.Stat(path); err == nil && !face.HoldsShapes(path) {
				b = true // here, of before its outputs' shapes: run with the ONNX file
			}
			parts, built = append(parts, p...), built || b
		}
		return parts, built, nil
	}
	if device == "cpu" {
		parts, built, err := programs(llm.BackendCoreML, true)
		if err != nil {
			return nil, err
		}
		if !built {
			return parts, nil // the packages made before: no ONNX file
		}
		if onnxrt.Available() {
			return files(), nil
		}
		return append(parts, files()...), nil
	}
	if e.NPU.Format == "" {
		return nil, nil
	}
	parts, built, err := programs(e.NPU.Format, false)
	if err != nil {
		return nil, err
	}
	if !built && llm.HoldsParts(e.NPU.Format) {
		return parts, nil // the programs hold their outputs' shapes: no ONNX file
	}
	return append(parts, files()...), nil
}

// isDir reports whether path is a directory (an export of ironcnn's, which holds its graphs).
func isDir(path string) bool {
	fi, err := os.Stat(path)
	return err == nil && fi.IsDir()
}
