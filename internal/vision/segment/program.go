package segment

import (
	"cmp"
	"context"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/console"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/runner"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
	"github.com/shibukawa/bonsaiai/internal/onnx"
)

// ProgramRevision counts the changes to the encoder's program that call for converting it again.
const ProgramRevision = 1

// EncoderProgram is the encoder's ONNX graph g as a program of a Size x Size picture (x, its RGB
// in [0, 1], channels first) to the embedding (1, 256, Grid, Grid): the graph's own resize of
// its input to Size x Size is then the input itself (internal/onnx lowers a Resize to its own
// size as nothing), so the host stretches the picture as the graph does (Resize).
func EncoderProgram(g *onnx.Graph) *onnx.Program {
	var outs []string
	for _, o := range g.Outputs {
		outs = append(outs, o.Name)
	}
	return &onnx.Program{G: g, Inputs: []onnx.ValueInfo{{Name: g.Inputs[0].Name, Shape: []int{1, 3, Size, Size}}}, Outputs: outs}
}

// OpenProgram runs the encoder (its ONNX file) as a program of backend (llm.Options.Backend: Core
// ML packages, or OpenVINO IR for Intel's NPU) on dev, converted into dir unless it is there
// (NAME.done), and loads the decoder's ONNX file for the host. The conversion's progress goes to
// log (nil for none).
func OpenProgram(ctx context.Context, dev *bonsaiai.Device, backend, encoder, decoder, dir string, log io.Writer) (*Model, error) {
	dec, err := onnx.Load(decoder)
	if err != nil {
		return nil, err
	}
	path, err := ConvertEncoder(ctx, backend, encoder, decoder, dir, log)
	if err != nil {
		return nil, err
	}
	p, err := runner.Open(ctx, dev, path)
	if err != nil {
		return nil, fmt.Errorf("segment: %w", err)
	}
	return &Model{dec: dec, prog: p, progName: filepath.Base(path)}, nil
}

// ConvertEncoder converts the encoder (its ONNX file) into a program of backend in dir unless it
// is there (or a shared layer has it), and returns its path: what OpenProgram loads, made with no
// device (bonsaiai-dev models package). A Core ML package and a Core AI program get the decoder's
// part file too (DecoderPart, from the ONNX file decoder; none when decoder is ""), with which the
// CPU or the Neural Engine runs it without the ONNX files (OpenProgramPart).
func ConvertEncoder(ctx context.Context, backend, encoder, decoder, dir string, log io.Writer) (string, error) {
	name, format, err := EncoderName(ctx, backend, filepath.Base(encoder), dir)
	if err != nil {
		return "", err
	}
	path, done, export := llm.ProgramPath(dir, name, backend)
	if decoder != "" {
		llm.DropStaleCoreML(path, done, DecoderPart(path))
	}
	ready := llm.ProgramReady(ctx, dir, name, done, export)
	if !ready && format == "" {
		// a slot pinned to an export not here (fetched above when a source has it): converted
		// here, as a build names it
		stem := encoderStem(encoder)
		if format, err = buildFormat(ctx, backend, stem, dir); err != nil {
			return "", err
		}
		name = programName(stem, format)
		path, done, export = llm.ProgramPath(dir, name, backend)
		ready = llm.ProgramReady(ctx, dir, name, done, export)
	}
	if !ready {
		g, err := onnx.Load(encoder)
		if err != nil {
			return "", err
		}
		if len(g.Inputs) != 1 || len(g.Outputs) != 1 {
			return "", fmt.Errorf("segment: %s has %d inputs and %d outputs, not the encoder's 1 and 1", encoder, len(g.Inputs), len(g.Outputs))
		}
		bar := console.NewBar(cmp.Or[io.Writer](log, io.Discard), "converting "+name)
		if err := llm.StartProgram(ctx, path, export); err != nil {
			bar.Done("failed")
			return "", fmt.Errorf("segment: %w", err)
		}
		if _, err := llm.WritePart(path, EncoderProgram(g), nil, llm.Options{Format: format, Backend: backend}, func(pkg *mlpackage.Package) {
			pkg.Description = fmt.Sprintf("EfficientSAM's image encoder (%s), %dx%d, %s (bonsaiai)", filepath.Base(encoder), Size, Size, format)
		}); err != nil {
			bar.Done("failed")
			return "", fmt.Errorf("segment: %w", err)
		}
		if llm.HoldsParts(backend) && decoder != "" {
			if err := writeDecoderPart(path, decoder); err != nil {
				bar.Done("failed")
				return "", err
			}
		}
		if backend == llm.BackendCoreAI {
			if err := llm.AddBuild(export, func(b *llm.Build) { b.Slot = Slot; b.SetConvert("format", format) }); err != nil {
				bar.Done("failed")
				return "", err
			}
		}
		bar.Done(console.Duration(bar.Elapsed()))
		if err := llm.FinishProgram(ctx, dir, name, done, export); err != nil {
			return "", err
		}
	}
	return path, nil
}

// Slot is the slot of the Core AI export of the encoder's program (chat.Slots).
const Slot = "encoder"

// EncoderName is the name of the encoder's program for backend in dir (ProgramPath's NAME), of the
// encoder's file name in the repository, and its weights' format: on Core AI the export
// models.yaml pins for Slot (chat.CoreAIStem; format "", the export's own), else as a build names
// it, of the recipe's format.
func EncoderName(ctx context.Context, backend, encoderFile, dir string) (name, format string, err error) {
	stem := encoderStem(encoderFile)
	// Core AI: NAME.coreai/model.aimodel; Core ML and Intel: NAME.mlpackage, NAME.xml
	build := func() (string, error) {
		if format, err = buildFormat(ctx, backend, stem, dir); err != nil {
			return "", err
		}
		return programName(stem, format), nil
	}
	if backend != llm.BackendCoreAI {
		name, err = build()
		return name, format, err
	}
	name, err = chat.CoreAIStem(ctx, filepath.Join(dir, stem), Slot, build)
	return name, format, err
}

// encoderStem is the encoder's file name without its extension (efficientsam_ti_encoder).
func encoderStem(encoderFile string) string {
	return strings.TrimSuffix(filepath.Base(encoderFile), filepath.Ext(encoderFile))
}

// programName is the encoder's program of the file of stem in format (ProgramPath's NAME), as a
// build names it.
func programName(stem, format string) string {
	return fmt.Sprintf("%s-r%d-%s-%d", stem, ProgramRevision, format, Size)
}

// buildFormat is the format a build converts the encoder of the file of stem in dir to for
// backend: the recipe's.
func buildFormat(ctx context.Context, backend, stem, dir string) (string, error) {
	return chat.ConvertFormat(ctx, filepath.Join(dir, stem), backend, "fp16")
}

func init() {
	// the Core AI export of EfficientSAM by slot: its encoder's program, as a build names it
	chat.RegisterSlots(chat.KindSegment, func(ctx context.Context, m chat.Model, chip string) (map[string]string, error) {
		var encoder string
		for file := range m.SHA256 {
			if strings.HasSuffix(file, "_encoder.onnx") {
				encoder = file
			}
		}
		if encoder == "" {
			return nil, fmt.Errorf("%s: models.yaml names no *_encoder.onnx in its sha256", m.Name)
		}
		format, err := chat.ConvertFormat(chat.WithModel(ctx, m), "", llm.BackendCoreAI, "fp16")
		if err != nil {
			return nil, err
		}
		return map[string]string{Slot: programName(encoderStem(encoder), format) + ".coreai"}, nil
	})
}

// DecoderPart is the part file (onnx.PartExt) in the encoder's program (a Core ML package, a Core
// AI program): the decoder's whole graph, which the host runs on the encoder's embedding and the
// prompt.
func DecoderPart(program string) string { return filepath.Join(program, "decoder"+onnx.PartExt) }

func hasDecoderPart(program string) bool {
	_, err := os.Stat(DecoderPart(program))
	return err == nil
}

func writeDecoderPart(program, decoder string) error {
	dec, err := onnx.LoadLazy(decoder)
	if err != nil {
		return err
	}
	var in, out []string
	for _, v := range dec.Inputs {
		in = append(in, v.Name)
	}
	for _, v := range dec.Outputs {
		out = append(out, v.Name)
	}
	if err := onnx.WritePart(DecoderPart(program), onnx.Part{Graph: dec.Subgraph(in, out)}); err != nil {
		return fmt.Errorf("segment: %w", err)
	}
	return nil
}

// PrepareCPU makes the encoder's Core ML package with the decoder's part file ready in dir (what
// the CPU runs on bonsaiai's own executor, OpenCPUProgram): PrepareProgram's of Core ML.
func PrepareCPU(ctx context.Context, s Setup, dir string) (string, error) {
	return PrepareProgram(ctx, s, dir, llm.BackendCoreML)
}

// PrepareProgram makes the encoder's program of backend (a Core ML package, a Core AI program)
// with the decoder's part file ready in dir: here or from the shared layers, else converted, the
// ONNX files downloaded for it then. It returns the program's path. A Core ML package of before
// its part file is made again; a Core AI program of before it is an error (OpenProgram runs it
// with the ONNX files).
func PrepareProgram(ctx context.Context, s Setup, dir, backend string) (string, error) {
	if !llm.HoldsParts(backend) {
		return "", fmt.Errorf("segment: a program of %s holds no decoder", backend)
	}
	name, format, err := EncoderName(ctx, backend, s.Encoder, dir)
	if err != nil {
		return "", err
	}
	path, done, export := llm.ProgramPath(dir, name, backend)
	llm.DropStaleCoreML(path, done, DecoderPart(path))
	ready := llm.ProgramReady(ctx, dir, name, done, export)
	if !ready && format == "" {
		// a slot pinned to an export no source has: the one a build names, here
		stem := encoderStem(s.Encoder)
		if format, err = buildFormat(ctx, backend, stem, dir); err != nil {
			return "", err
		}
		name = programName(stem, format)
		path, done, export = llm.ProgramPath(dir, name, backend)
		ready = llm.ProgramReady(ctx, dir, name, done, export)
	}
	if ready {
		if !hasDecoderPart(path) {
			return "", fmt.Errorf("segment: %s holds no decoder (made before it did)", filepath.Base(cmp.Or(export, path)))
		}
		return path, nil
	}
	if err := llm.MayConvert(ctx, path); err != nil {
		return "", err // nothing converted now: the ONNX files are not downloaded either
	}
	enc, dec, err := Fetch(ctx, s)
	if err != nil {
		return "", err
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", err
	}
	return ConvertEncoder(ctx, backend, enc, dec, dir, s.Log)
}

// OpenCPUProgram runs the encoder's Core ML package of PrepareCPU on bonsaiai's own executor (the
// CPU) and the decoder from its part file, mapped: no ONNX file.
func OpenCPUProgram(ctx context.Context, program string) (*Model, error) {
	m, err := OpenProgramPart(ctx, nil, program)
	if m != nil {
		m.cpu = true
	}
	return m, err
}

// OpenProgramPart runs the encoder's program of PrepareProgram on dev (nil: bonsaiai's own
// executor on the CPU) and the decoder on the host from the program's part file, mapped: no ONNX
// file.
func OpenProgramPart(ctx context.Context, dev *bonsaiai.Device, program string) (*Model, error) {
	part, err := onnx.ReadPart(DecoderPart(program))
	if err != nil {
		return nil, fmt.Errorf("segment: %w", err)
	}
	if part.Graph == nil {
		return nil, fmt.Errorf("segment: %s holds no decoder", DecoderPart(program))
	}
	p, err := runner.Open(ctx, dev, program)
	if err != nil {
		return nil, fmt.Errorf("segment: %w", err)
	}
	return &Model{dec: part.Graph, prog: p, progName: filepath.Base(program)}, nil
}
