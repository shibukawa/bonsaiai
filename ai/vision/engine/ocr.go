package engine

import (
	"context"
	"errors"
	"fmt"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/milcpu"
	"image"
	"io"
	"os"
	"strings"
	"time"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/ai/vision"
	"github.com/shibukawa/bonsaiai/ai/vision/internal/bridge"
	"github.com/shibukawa/bonsaiai/internal/airole"
	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/imagedev"
	"github.com/shibukawa/bonsaiai/internal/syncx"
	"github.com/shibukawa/bonsaiai/internal/vision/ocr"
)

func init() {
	r := bridge.Roles["ocr"]
	r.Prepare, r.Parts = prepareOCR, partsOCR
	r.Load = loadOCR
}

// ocrSetup is where the detector and the recognizer of model m come from: the recognizer's
// repository, and the detector's in models.yaml's with (detector), its files' sha256 under
// detector/.
func ocrSetup(m chat.Model, log io.Writer) (ocr.Setup, error) {
	det := m.With["detector"]
	if det == "" {
		return ocr.Setup{}, fmt.Errorf("%s: models.yaml gives no detector (with: {detector: hf:OWNER/NAME})", shown(m.Name))
	}
	detSHA, recSHA := map[string]string{}, map[string]string{}
	for f, d := range m.SHA256 {
		if rest, ok := strings.CutPrefix(f, "detector/"); ok {
			detSHA[rest] = d
		} else {
			recSHA[f] = d
		}
	}
	return ocr.Setup{Dir: chat.ModelsDir(), Det: ocr.Source{Repo: det, SHA256: detSHA}, Rec: ocr.Source{Repo: m.Source(), SHA256: recSHA}, Log: log}, nil
}

func prepareOCR(e airole.PrepareEnv) (f airole.Files, err error) {
	m := e.Model
	s, err := ocrSetup(m, e.Log)
	if err != nil {
		return f, err
	}
	ort, builtin := imagedev.CPURoute(e.Ctx, m, imagedev.DeviceFlag(m), interpreter(m), threads(m), quiet)
	if !ort && !interpreter(m) && !builtin && e.NPU.Format == "" {
		return f, errors.New("this machine's NPU runs neither Core AI programs nor OpenVINO IR (--device cpu runs PP-OCR on the CPU)")
	}
	if !ort && !builtin && !interpreter(m) {
		// the NPU: every size's programs now (the detector's and the recognizer's), taken from
		// the sources or converted on a builder, not at the first picture: a run of a prepared
		// model reaches no source
		s.Backend = e.NPU.Format
		r, err := ocr.Open(e.Ctx, nil, s)
		if err != nil {
			return f, err
		}
		defer r.Close()
		if err := r.PreparePrograms(chat.WithModel(e.Ctx, m)); err != nil {
			return f, err
		}
		f.Set("models", s.Dir)
		return f, nil
	}
	if ort || builtin || interpreter(m) {
		// the CPU: the Core ML packages with their settings' part files made before (bonsaiai-dev
		// models package MODEL/coreml), here or in the shared layers, on bonsaiai's own executor
		// even where ONNX Runtime is, and no ONNX file downloaded
		p := s
		p.Backend, p.Parts = llm.BackendCoreML, true
		if r, err := ocr.Open(e.Ctx, nil, p); err == nil {
			// opened from the first detector's and recognizer's packages: the others now
			if err := allPrograms(e, r); err != nil {
				return f, err
			}
			f.Set("models", s.Dir)
			f.SetValue("prebuilt", "1")
			return f, nil
		}
	}
	// the repositories' files (opening the reader downloads them)
	s.CPU = true
	r, err := ocr.Open(e.Ctx, nil, s)
	if err != nil {
		return f, err
	}
	r.Close()
	// s.Dir is there for the record of the store, which counts a use whose files are missing as
	// not prepared (ONNX Runtime makes no program in it)
	if err := os.MkdirAll(s.Dir, 0o755); err != nil {
		return f, err
	}
	if !ort {
		// the Core ML packages the load opens on the CPU (bonsaiai's own executor, the CPU
		// interpreter), which no source had made before: converted here, of every size
		p := s
		p.CPU, p.Backend = false, llm.BackendCoreML
		r, err := ocr.Open(e.Ctx, nil, p)
		if err != nil {
			return f, err
		}
		if err := allPrograms(e, r); err != nil {
			return f, err
		}
	}
	f.Set("models", s.Dir)
	return f, nil
}

// allPrograms makes the CPU's programs of every size r takes (the detector's sizes, the
// recognizer's widths) ready now, as the NPU's above, not as a picture first takes each, and
// closes r: a run reaches no source and converts nothing on a machine that is no builder
// (ai.RunContext), so a size left to its first picture would fail there. They are taken from
// the sources; one they lack is converted here by a builder, and is the error elsewhere.
func allPrograms(e airole.PrepareEnv, r *ocr.Reader) error {
	defer r.Close()
	return r.PreparePrograms(e.Ctx)
}

func loadOCR(ctx context.Context, f airole.Files, e airole.LoadEnv) (io.Closer, error) {
	m := e.Def
	s, err := ocrSetup(m, e.Log)
	if err != nil {
		return nil, err
	}
	n, interp := threads(m), interpreter(m)
	ort, builtin := imagedev.CPURoute(ctx, named(m), imagedev.DeviceFlag(m), interp, n, logf(e.Log))
	if f.Values["prebuilt"] == "1" && ort {
		// prepared from the prebuilt Core ML packages, no ONNX file: bonsaiai's own executor
		ort, builtin = false, true
		milcpu.Threads = max(1, n)
	}
	cpu := interp || builtin
	var (
		dev      *bonsaiai.Device
		closeDev = func() {}
	)
	if !ort {
		if dev, s.Backend, closeDev, err = imagedev.OpenProgramDevice(ctx, cpu, e.Cache, e.NPU.Device, "PP-OCR"); err != nil {
			return nil, err
		}
	}
	s.Dir, s.CPU, s.Threads = f.Path("models"), ort, n
	r, err := ocr.Open(ctx, dev, s)
	if err != nil {
		closeDev()
		return nil, err
	}
	r.Logf = logf(e.Log)
	t := &textReader{r: r, closeDev: closeDev, name: e.Model, device: "cpu"}
	t.model, _ = chat.Lookup(e.Model)
	switch {
	case ort:
		t.where = fmt.Sprintf("on the CPU (ONNX Runtime, %d threads)", n)
	case interp:
		t.where = imagedev.Placement(true, false)
	case builtin:
		t.where = "on the CPU (bonsaiai's own executor)"
	default:
		t.device, t.where = "npu", "on the NPU"
	}
	return bridge.Wrap["ocr"](t), nil
}

// textReader is an OCR model of the engine (vision.TextReader's). It runs one request at a time;
// others wait, told who is using it (bonsaiaid's clients that share it).
type textReader struct {
	turn          syncx.Turn
	r             *ocr.Reader
	closeDev      func()
	name          string
	model         chat.Model // its programs are made at the first picture, from its recipe (chat.WithModel)
	device, where string
}

func (t *textReader) Model() string  { return t.name }
func (t *textReader) Device() string { return t.device }
func (t *textReader) Where() string  { return t.where }

func (t *textReader) Read(ctx context.Context, img image.Image, o vision.OCROptions) (*vision.Text, error) {
	unlock, err := t.turn.LockFor(ctx, t.name, "reading text")
	if err != nil {
		return nil, err
	}
	defer unlock()
	if s := o.Size; s != [2]int{} && (s[0] <= 0 || s[1] <= 0 || s[0]%32 != 0 || s[1]%32 != 0) {
		return nil, fmt.Errorf("vision: the detector's size %dx%d is not of multiples of 32", s[0], s[1])
	}
	t.r.MinScore, t.r.Size = o.MinScore, o.Size
	t0 := time.Now()
	lines, err := t.r.Read(chat.WithModel(ctx, t.model), img)
	if err != nil {
		return nil, err
	}
	b := img.Bounds()
	W, H := t.r.Choose(b.Dx(), b.Dy())
	tm := t.r.Times
	out := &vision.Text{Lines: []vision.TextLine{}, Size: [2]int{W, H}, Took: time.Since(t0), Resize: tm.Resize, Detect: tm.Detect, Boxes: tm.Boxes,
		Crop: tm.Crop, Recognize: tm.Recognize, Decode: tm.Decode, Calls: t.r.Calls}
	x0, y0 := float64(b.Min.X), float64(b.Min.Y)
	for _, l := range lines {
		tl := vision.TextLine{Text: l.Text, Score: float64(l.Score)}
		for i, c := range l.Box {
			tl.Box[i] = vision.Point{X: float64(c[0]) + x0, Y: float64(c[1]) + y0}
		}
		out.Lines = append(out.Lines, tl)
	}
	return out, nil
}

func (t *textReader) Close() error {
	unlock, _ := t.turn.Lock(context.Background(), "", "closing", nil) // after the call running
	defer unlock()
	err := t.r.Close()
	t.closeDev()
	return err
}
