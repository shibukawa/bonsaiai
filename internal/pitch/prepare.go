package pitch

import (
	"cmp"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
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
)

// Role is the role of the model's ONNX file in models.yaml's files (files: {model: [model.onnx]}),
// whose SHA-256 models.yaml's sha256 pins: the graph whose initializers the code names
// (swift-f0 0.3.0's, commit d1ba77f).
const Role = "model"

// Setup says what Prepare downloads and converts.
type Setup struct {
	// Dir is where the model and its program are kept; Repo is where the model is downloaded
	// from when it is not there (chat.Fetch's OWNER/NAME@REVISION).
	Dir, Repo string
	// Backend is the program's format (llm.Options.Backend): coreai, coreml (what the CPU
	// interpreter runs) or intel.
	Backend string
	Log     io.Writer
	// File is the model's ONNX file in its repository and SHA256 its SHA-256 (models.yaml's
	// files: model and sha256: Of)
	File, SHA256 string
}

// Of is the Setup of model m in dir for backend: its ONNX file and that file's SHA-256 as
// models.yaml gives them, an error when it gives none.
func Of(m chat.Model, dir, backend string, log io.Writer) (Setup, error) {
	file, err := chat.RepoFile(m, Role)
	if err != nil {
		return Setup{}, err
	}
	sum := m.SHA256[file]
	if sum == "" {
		return Setup{}, fmt.Errorf("pitch: models.yaml pins no sha256 of model %s's %s (the graph whose initializers the code names)", m.Name, file)
	}
	return Setup{Dir: dir, Repo: m.Source(), Backend: backend, Log: log, File: file, SHA256: sum}, nil
}

// Prepare downloads the ONNX file (s.File, chat.RepoDir) unless it is there, checks that it is the
// one models.yaml pins (s.SHA256), and converts the CNN's program unless it is: a call of ProgramFrames
// frames (30 s and the context around), in fp16 (the 14K weights are nothing to compress).
// It returns the model's and the program's paths.
func Prepare(ctx context.Context, s Setup) (model, program string, err error) {
	log := cmp.Or[io.Writer](s.Log, io.Discard)
	// Core AI: NAME.coreai/model.aimodel; Core ML and Intel: NAME.mlpackage, NAME.xml
	name, format, err := programStem(ctx, s)
	if err != nil {
		return "", "", err
	}
	program, done, export := llm.ProgramPath(s.Dir, name, s.Backend)
	llm.DropStaleCoreML(program, done, FrontPart(program))
	ready := llm.ProgramReady(ctx, s.Dir, name, done, export)
	if !ready && format == "" {
		// the pinned export is neither here nor in a source: converted here, as a build names it
		if format, err = chat.ConvertFormat(ctx, filepath.Join(s.Dir, Arch), s.Backend, "fp16"); err != nil {
			return "", "", err
		}
		name = ProgramName(format)
		program, done, export = llm.ProgramPath(s.Dir, name, s.Backend)
		ready = llm.ProgramReady(ctx, s.Dir, name, done, export)
	}
	if _, err := os.Stat(FrontPart(program)); ready && err == nil {
		return "", program, nil // a program with its front end's part: no ONNX file
	}
	if !ready {
		if err := llm.MayConvert(ctx, program); err != nil {
			return "", "", err // nothing converted now: the ONNX file is not downloaded either
		}
	}
	if model, err = Fetch(ctx, s); err != nil {
		return "", "", err
	}
	if ready {
		return model, program, nil
	}
	m, err := Load(model)
	if err != nil {
		return "", "", err
	}
	bar := console.NewBar(log, "converting "+name)
	if err := llm.StartProgram(ctx, program, export); err != nil {
		bar.Done("failed")
		return "", "", err
	}
	_, err = llm.WritePart(program, &Program{Frames: ProgramFrames}, m.Weights(), llm.Options{Format: format, Backend: s.Backend}, func(p *mlpackage.Package) {
		p.Description = fmt.Sprintf("SwiftF0's CNN (swift-f0 0.3.0), %d frames a call, %s (bonsaiai)", ProgramFrames, format)
		p.Metadata[llm.MetaArch] = Arch
	})
	if err != nil {
		bar.Done("failed")
		return "", "", err
	}
	if llm.HoldsParts(s.Backend) {
		// the front end's tables beside the program in its package (Core ML's) or its folder (Core
		// AI's): a machine that takes it from the sources needs no ONNX file
		if err := m.writeFrontPart(program); err != nil {
			bar.Done("failed")
			return "", "", err
		}
	}
	bar.Done(console.Duration(bar.Elapsed()))
	return model, program, llm.FinishProgram(ctx, s.Dir, name, done, export)
}

// Slot is the slot of SwiftF0's Core AI export (chat.RegisterSlots): its one program.
const Slot = "model"

// ProgramName is the program (llm.ProgramPath's NAME) in format, as a build names it.
func ProgramName(format string) string {
	return fmt.Sprintf("%s-r%d-%s-t%d", Arch, Revision, format, ProgramFrames)
}

// programStem is the name of s's program (llm.ProgramPath's NAME) and its format: on Core AI the export
// models.yaml pins for Slot (chat.CoreAIStem; format "", the export's own), else as a build names
// it, in the recipe's format.
func programStem(ctx context.Context, s Setup) (name, format string, err error) {
	build := func() (string, error) {
		if format, err = chat.ConvertFormat(ctx, filepath.Join(s.Dir, Arch), s.Backend, "fp16"); err != nil {
			return "", err
		}
		return ProgramName(format), nil
	}
	if s.Backend != llm.BackendCoreAI {
		name, err = build()
		return name, format, err
	}
	name, err = chat.CoreAIStem(ctx, filepath.Join(s.Dir, Arch), Slot, build)
	return name, format, err
}

// ProgramStem is the name of s's program (llm.ProgramPath's NAME) Prepare looks for first: on
// Core AI the export models.yaml pins for Slot, else as a build names it.
func ProgramStem(ctx context.Context, s Setup) (string, error) {
	name, _, err := programStem(ctx, s)
	return name, err
}

func init() {
	// SwiftF0's Core AI export by slot: its one program, as a build names it
	chat.RegisterSlots(chat.KindPitch, func(ctx context.Context, m chat.Model, chip string) (map[string]string, error) {
		format, err := chat.ConvertFormat(chat.WithModel(ctx, m), "", llm.BackendCoreAI, "fp16")
		if err != nil {
			return nil, err
		}
		return map[string]string{Slot: ProgramName(format) + ".coreai"}, nil
	})
}

// Fetch downloads the ONNX file (s.File, chat.RepoDir) unless it is there, checks that it is the
// one models.yaml pins (s.SHA256) and returns its path: all the CPU (OpenCPU) needs.
func Fetch(ctx context.Context, s Setup) (string, error) {
	if s.File == "" || s.SHA256 == "" {
		return "", errors.New("pitch: the model's ONNX file and its SHA-256 are not given (models.yaml files: model and sha256: Of)")
	}
	model, err := chat.Fetch(ctx, s.Repo, s.File, cmp.Or[io.Writer](s.Log, io.Discard))
	if err != nil {
		return "", err
	}
	return model, checkSHA(model, s.SHA256)
}

func checkSHA(path, want string) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return err
	}
	if got := hex.EncodeToString(h.Sum(nil)); got != strings.ToLower(want) {
		return fmt.Errorf("pitch: %s is not the model models.yaml pins (sha256 %s, want %s)", path, got, want)
	}
	return nil
}

// Detector runs SwiftF0 with its program on a device.
type Detector struct {
	*Model
	prog runner.Program
	cpu  *cpuRunner // OpenCPU's, in place of prog
}

// Open loads the model and its program on dev (nil: the CPU interpreter): the front end's tables
// from the program's part file (FrontPart) when it has one, mapped, else from the ONNX file model.
func Open(ctx context.Context, dev *bonsaiai.Device, model, program string) (*Detector, error) {
	m, err := loadFrontPart(program)
	if m == nil && (err == nil || model != "") {
		m, err = Load(model)
	}
	if err != nil {
		return nil, err
	}
	p, err := runner.Open(ctx, dev, program)
	if err != nil {
		return nil, err
	}
	if x, y := p.Inputs()["x"], p.Output(); len(x) != 4 || x[3] != ProgramFrames || len(y) != 3 || y[1] != Bins+1 {
		p.Close()
		return nil, fmt.Errorf("pitch: %s takes %v and gives %v, not a program of %d frames", program, x, y, ProgramFrames)
	}
	return &Detector{Model: m, prog: p}, nil
}

// OnNPU reports whether the program runs all on the NPU.
func (d *Detector) OnNPU() bool { return d.prog != nil && d.prog.OnNPU() }

// Pitch estimates the pitch of 16 kHz samples (Model.Detect) with the program.
func (d *Detector) Pitch(ctx context.Context, x []float32, fmin, fmax float64) (Result, error) {
	if d.cpu != nil {
		return d.Detect(x, fmin, fmax, d.cpu.run)
	}
	return d.Detect(x, fmin, fmax, func(in, mask []float32) ([]float32, error) {
		return d.prog.Run(ctx, map[string][]float32{"x": in, "mask": mask})
	})
}

func (d *Detector) Close() error {
	if d.cpu != nil {
		return d.cpu.s.Close()
	}
	return d.prog.Close()
}
