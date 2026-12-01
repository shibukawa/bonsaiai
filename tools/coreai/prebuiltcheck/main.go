//go:build darwin

// Command prebuiltcheck checks, on a Mac of a Neural Engine architecture, the prebuilt programs
// the sources hold for it of the models that are not image generators nor chat models (pictures,
// sounds and music): each model is run once compiled on the device and once from the prebuilt
// programs, each in a new bonsaiaid of a name and a signing identity of its own (an empty Core AI
// cache, and aned's cache of no earlier run), on the same inputs, and the outputs and the load
// times are compared (compare: numbers a prebuilt program and the device's compile round apart
// are close; noise changes what is found). A model the device fails to compile is deviceFails:
// its prebuilt programs are run all the same, and no mark is written.
//
// The prebuilt programs made on another Mac (bonsaiai-dev models package --packed MODEL... /coreai-ARCH)
// go in the sources marked pending (bonsaiai-dev prebuild -mark pending -put): a Mac takes no
// program of a failed mark, so none runs them before they are checked here. This marks them ok
// here alone for the run from them, and with -put writes the result in the sources: ok, else
// wrongResults (outputs not those of the device's compile) or slowerThanDevice (loaded more than
// twice as slow), for the whole model (docs/prebuilt-reuse.md 5).
//
//	go run ./tools/coreai/prebuiltcheck [-arch h13g] [-models YuNet,RTMDet-tiny] [-put]
//
// It needs the sources of the environment (BONSAIAI_MODEL_SOURCE, written back to for -put) and
// writes a report in its work folder (report.md).
package main

import (
	"bufio"
	"encoding/binary"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"image"
	_ "image/png"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"syscall"
	"time"

	"github.com/shibukawa/bonsaiai/internal/backend/coreai"
)

// test is a model's run: its command (an app and its arguments: {in} the inputs' folder, {out}
// the run's output folder) and how its outputs are compared.
type test struct {
	model string
	app   string // bonsaiai-image or bonsaiai-audio
	args  []string
}

var tests = []test{
	{"YuNet", "bonsaiai-image", []string{"face-detect", "-m", "YuNet", "--score", "0.5", "{in}/person.png", "{in}/dog.png"}},
	{"RTMDet-tiny", "bonsaiai-image", []string{"detect", "-m", "RTMDet-tiny", "{in}/dog.png", "{in}/person.png"}},
	{"RTMDet-s", "bonsaiai-image", []string{"detect", "-m", "RTMDet-s", "{in}/dog.png", "{in}/person.png"}},
	{"RTMDet-m", "bonsaiai-image", []string{"detect", "-m", "RTMDet-m", "{in}/dog.png", "{in}/person.png"}},
	{"RTMO-s", "bonsaiai-image", []string{"pose", "-m", "RTMO-s", "{in}/person.png"}},
	{"EfficientSAM-Ti", "bonsaiai-image", []string{"segment", "-m", "EfficientSAM-Ti", "-p", "250,300", "-o", "{out}", "{in}/dog.png"}},
	{"EfficientSAM-S", "bonsaiai-image", []string{"segment", "-m", "EfficientSAM-S", "-p", "250,300", "-o", "{out}", "{in}/dog.png"}},
	{"PP-OCRv6-small", "bonsaiai-image", []string{"ocr", "-m", "PP-OCRv6-small", "{in}/text.png"}},
	{"DA3-SMALL", "bonsaiai-image", []string{"depth", "-m", "DA3-SMALL", "--raw", "-o", "{out}", "{in}/dog.png"}},
	{"DA3-BASE", "bonsaiai-image", []string{"depth", "-m", "DA3-BASE", "--raw", "-o", "{out}", "{in}/dog.png"}},
	{"DA3METRIC-LARGE", "bonsaiai-image", []string{"depth", "-m", "DA3METRIC-LARGE", "--raw", "-o", "{out}", "{in}/dog.png"}},
	{"DA3MONO-LARGE", "bonsaiai-image", []string{"depth", "-m", "DA3MONO-LARGE", "--raw", "-o", "{out}", "{in}/dog.png"}},
	{"moge-2-vits", "bonsaiai-image", []string{"depth", "-m", "moge-2-vits", "--raw", "-o", "{out}", "{in}/dog.png"}},
	{"moge-2-vitb", "bonsaiai-image", []string{"depth", "-m", "moge-2-vitb", "--raw", "-o", "{out}", "{in}/dog.png"}},
	{"moge-2-vitl", "bonsaiai-image", []string{"depth", "-m", "moge-2-vitl", "--raw", "-o", "{out}", "{in}/dog.png"}},
	{"siglip2-base-patch16-224", "bonsaiai-image", []string{"label", "-m", "siglip2-base-patch16-224", "--no-cache", "--top", "0", "-l", "dog,cat,bird,person,bench,tree,car", "{in}/dog.png", "{in}/person.png"}},
	{"siglip2-large-patch16-256", "bonsaiai-image", []string{"label", "-m", "siglip2-large-patch16-256", "--no-cache", "--top", "0", "-l", "dog,cat,bird,person,bench,tree,car", "{in}/dog.png", "{in}/person.png"}},
	{"whisper-large-v3-turbo", "bonsaiai-audio", []string{"transcribe", "-m", "whisper-large-v3-turbo", "{in}/fox.wav", "{in}/ja.wav"}},
	{"swift-f0", "bonsaiai-audio", []string{"pitch", "-m", "swift-f0", "{in}/fox.wav"}},
	{"basic-pitch", "bonsaiai-audio", []string{"notes", "-m", "basic-pitch", "{in}/fox.wav"}},
	{"magenta-realtime-2-small", "bonsaiai-audio", []string{"generate", "-m", "magenta-realtime-2-small", "--seed", "1", "--duration", "6s", "-o", "{out}/out.wav", "jazz piano"}},
	{"MOSS-SoundEffect-v2.0", "bonsaiai-audio", []string{"generate", "-m", "MOSS-SoundEffect-v2.0", "--seed", "1", "--duration", "3s", "-o", "{out}/out.wav", "a dog barking twice"}},
	{"MOSS-SoundEffect-v2.0-lut8", "bonsaiai-audio", []string{"generate", "-m", "MOSS-SoundEffect-v2.0-lut8", "--seed", "1", "--duration", "3s", "-o", "{out}/out.wav", "a dog barking twice"}},
}

// result is a model's check.
type result struct {
	model        string
	exports      []string // its exports holding prebuilt programs for the architecture
	status       string   // ok, wrongResults, slowerThanDevice, or why it was not checked
	devS, pbS    float64  // the runs' seconds (to the end of the run, not the put queue)
	diff, detail string
}

func main() {
	arch := flag.String("arch", "", "the Neural Engine's architecture (default: this Mac's)")
	models := flag.String("models", "", "the models to check, comma separated (default: all of them)")
	put := flag.Bool("put", false, "write the results in the sources written back to (bonsaiai-dev prebuild -mark STATUS -put)")
	work := flag.String("work", "", "the work folder (default: prebuiltcheck-ARCH in the user's cache)")
	keep := flag.Bool("keep-caches", false, "keep the Core AI caches of the runs' bonsaiaid (each run's own name)")
	slower := flag.Float64("slower", 2, "a prebuilt load this many times the device's compile is slowerThanDevice")
	flag.Parse()
	if *arch == "" {
		*arch = coreai.Arch()
	}
	if *arch == "" {
		fail(errors.New("no Neural Engine architecture known here: give -arch"))
	}
	root, err := moduleRoot()
	if err != nil {
		fail(err)
	}
	if *work == "" {
		c, _ := os.UserCacheDir()
		*work = filepath.Join(c, "prebuiltcheck-"+*arch)
	}
	w := &checker{root: root, work: *work, arch: *arch, keep: *keep, slower: *slower}
	if err := w.setup(); err != nil {
		fail(err)
	}
	var want []string
	if *models != "" {
		want = strings.Split(*models, ",")
	}
	var results []result
	for _, t := range tests {
		if len(want) > 0 && !slices.Contains(want, t.model) {
			continue
		}
		r := w.check(t)
		fmt.Printf("%-28s %-18s device %6.1fs  prebuilt %6.1fs  %s\n", r.model, r.status, r.devS, r.pbS, r.detail)
		if *put && len(r.exports) > 0 && (r.status == "ok" || r.status == "wrongResults" || r.status == "slowerThanDevice") {
			if err := w.mark(r.status, t.model, r.exports, true); err != nil {
				fmt.Fprintf(os.Stderr, "%s: %v\n", t.model, err)
			}
		}
		results = append(results, r)
	}
	if err := w.report(results); err != nil {
		fail(err)
	}
	fmt.Printf("\nreport: %s\n", filepath.Join(w.work, "report.md"))
}

func fail(err error) {
	fmt.Fprintln(os.Stderr, "prebuiltcheck:", err)
	os.Exit(1)
}

type checker struct {
	root, work, arch string
	keep             bool
	slower           float64
	bin, in          string
	runs             int
}

// setup builds the commands of this checkout and makes the inputs.
func (w *checker) setup() error {
	w.bin, w.in = filepath.Join(w.work, "bin"), filepath.Join(w.work, "in")
	for _, d := range []string{w.bin, w.in} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			return err
		}
	}
	for _, c := range []string{"bonsaiaid", "bonsaiai-image", "bonsaiai-audio", "bonsaiai-dev"} {
		cmd := exec.Command("go", "build", "-o", filepath.Join(w.bin, c), "./cmd/"+c)
		cmd.Dir, cmd.Stdout, cmd.Stderr = w.root, os.Stderr, os.Stderr
		if err := cmd.Run(); err != nil {
			return fmt.Errorf("building %s: %w", c, err)
		}
	}
	for _, f := range []string{"dog.png", "person.png", "text.png"} {
		b, err := os.ReadFile(filepath.Join(w.root, "tools/coreai/prebuiltcheck/testdata", f))
		if err != nil {
			return err
		}
		if err := os.WriteFile(filepath.Join(w.in, f), b, 0o644); err != nil {
			return err
		}
	}
	// speech for the audio models: macOS's voices (Samantha reads it word for word for Whisper)
	for _, s := range []struct{ name, voice, text string }{
		{"fox", "Samantha", "The quick brown fox jumps over the lazy dog."},
		{"ja", "Kyoko", "今日は良い天気ですね。散歩に行きましょう。"},
	} {
		aiff := filepath.Join(w.in, s.name+".aiff")
		if err := exec.Command("say", "-v", s.voice, "-r", "150", "-o", aiff, s.text).Run(); err != nil {
			return fmt.Errorf("say: %w", err)
		}
		if err := exec.Command("afconvert", "-f", "WAVE", "-d", "LEI16@16000", aiff, filepath.Join(w.in, s.name+".wav")).Run(); err != nil {
			return fmt.Errorf("afconvert: %w", err)
		}
	}
	return nil
}

// check checks the model of t.
func (w *checker) check(t test) result {
	r := result{model: t.model}
	dev, devErr := w.run(t, "dev")
	r.devS = dev.seconds
	// the prebuilt programs of the model's exports (fetched from the sources), marked ok here
	if err := w.dev("models", "fetch", "--no-checkpoint", t.model+"/coreai-"+w.arch); err != nil {
		r.status, r.detail = "error", "fetching the prebuilt programs: "+err.Error()
		return r
	}
	if r.exports = w.exportsOf(t.model); len(r.exports) == 0 {
		r.status, r.detail = "none", "no prebuilt program for "+w.arch+" in the sources (left to the device, or not made)"
		return r
	}
	if err := w.mark("ok", t.model, r.exports, false); err != nil {
		r.status, r.detail = "error", "marking ok here: "+err.Error()
		return r
	}
	pb, err := w.run(t, "pb")
	r.pbS = pb.seconds
	if devErr != nil {
		// nothing to compare with: said, and no mark written (deviceFails)
		what := "the prebuilt programs run"
		if err != nil {
			what = "from the prebuilt programs too: " + err.Error()
		}
		r.status, r.detail = "deviceFails", "compiled on the device: "+devErr.Error()+"; "+what
		return r
	}
	if err != nil {
		r.status, r.detail = "wrongResults", "from the prebuilt programs: "+err.Error()
		return r
	}
	if !strings.Contains(pb.daemon, "prebuilt programs ("+w.arch+")") {
		r.status, r.detail = "error", "the run did not take the prebuilt programs (see its bonsaiaid log)"
		return r
	}
	if bad := w.failedMarks(r.exports); bad != "" {
		r.status, r.detail = "wrongResults", "the device failed a program: "+bad
		return r
	}
	same, d := compare(dev, pb)
	if d != "" && !same {
		r.status, r.diff, r.detail = "wrongResults", d, "outputs differ: "+d
		return r
	}
	outputs := "the same outputs"
	if d != "" {
		outputs = "close outputs (" + d + ")"
	}
	if r.pbS > w.slower*r.devS && r.pbS-r.devS > 10 {
		r.status, r.detail = "slowerThanDevice", fmt.Sprintf("%s, loaded %.1f times as slow", outputs, r.pbS/r.devS)
		return r
	}
	r.status, r.detail = "ok", outputs
	return r
}

// outcome is a run's: its standard output, its output folder, its seconds and its bonsaiaid's log.
type outcome struct {
	stdout, out, daemon string
	seconds             float64
}

// run runs t in a new bonsaiaid (mode pb: from the prebuilt programs; dev: compiled on the device,
// BONSAIAI_COREAI_PREBUILT=off), named and signed anew.
func (w *checker) run(t test, mode string) (o outcome, err error) {
	w.runs++
	name := fmt.Sprintf("bonsaiaid-pbc%d%s%d", time.Now().Unix()%100000, mode, w.runs)
	exe := filepath.Join(w.work, "d", name)
	o = outcome{out: filepath.Join(w.work, "out", t.model, mode)}
	os.RemoveAll(o.out)
	for _, d := range []string{filepath.Dir(exe), o.out} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			return o, err
		}
	}
	b, err := os.ReadFile(filepath.Join(w.bin, "bonsaiaid"))
	if err != nil {
		return o, err
	}
	if err := os.WriteFile(exe, b, 0o755); err != nil {
		return o, err
	}
	if err := exec.Command("codesign", "-f", "-s", "-", "-i", name, exe).Run(); err != nil {
		return o, fmt.Errorf("codesign: %w", err)
	}
	if !w.keep {
		defer removeCaches(name)
	}
	env := os.Environ()
	// the runs read the sources without writing back (the marks go with -put alone)
	for i, e := range env {
		if v, ok := strings.CutPrefix(e, "BONSAIAI_MODEL_SOURCE="); ok {
			env[i] = "BONSAIAI_MODEL_SOURCE=" + strings.Replace(strings.Replace(v, "writeback=true&", "", 1), "?writeback=true", "", 1)
		}
	}
	if mode == "dev" {
		env = append(env, "BONSAIAI_COREAI_PREBUILT=off")
	}
	sock := filepath.Join(w.work, "s-"+name+".sock")
	os.Remove(sock)
	var dlog strings.Builder
	d := exec.Command(exe, "serve", "--socket", sock, "--idle", "60m")
	d.Env, d.Stdout, d.Stderr = env, &dlog, &dlog
	if err := d.Start(); err != nil {
		return o, err
	}
	defer func() {
		d.Process.Signal(syscall.SIGTERM)
		d.Wait()
		o.daemon = dlog.String()
	}()
	for i := 0; i < 200; i++ {
		if _, err := os.Stat(sock); err == nil {
			break
		}
		time.Sleep(100 * time.Millisecond)
	}
	var args []string
	for _, a := range t.args {
		args = append(args, strings.NewReplacer("{in}", w.in, "{out}", o.out).Replace(a))
	}
	c := exec.Command(filepath.Join(w.bin, t.app), args...)
	c.Env = append(env, "BONSAIAI_DAEMON_SOCKET="+sock, "BONSAIAI_DAEMON=on")
	var stdout strings.Builder
	c.Stdout = &stdout
	stderr, _ := c.StderrPipe()
	t0 := time.Now()
	if err := c.Start(); err != nil {
		return o, err
	}
	// a command ends by waiting for the put queue (other processes' work too): interrupted then
	var errLines []string
	ended := time.Duration(0)
	sc := bufio.NewScanner(stderr)
	sc.Buffer(make([]byte, 1<<20), 1<<20)
	for sc.Scan() {
		line := sc.Text()
		if strings.Contains(line, "before ending") {
			ended = time.Since(t0)
			c.Process.Signal(os.Interrupt)
			continue
		}
		errLines = append(errLines, line)
	}
	err = c.Wait()
	if ended == 0 {
		ended = time.Since(t0)
	} else {
		err = nil
	}
	o.stdout, o.seconds = strings.ReplaceAll(stdout.String(), o.out, "{out}"), ended.Seconds()
	os.WriteFile(filepath.Join(o.out, "..", mode+".stderr"), []byte(strings.Join(errLines, "\n")), 0o644)
	os.WriteFile(filepath.Join(o.out, "..", mode+".stdout"), []byte(o.stdout), 0o644)
	if err != nil {
		tail := errLines[max(0, len(errLines)-3):]
		return o, fmt.Errorf("%v: %s", err, strings.Join(tail, " / "))
	}
	return o, nil
}

// removeCaches removes the Core AI caches of the bonsaiaid named name (every OS build's).
func removeCaches(name string) {
	c, err := os.UserCacheDir()
	if err != nil {
		return
	}
	dirs, _ := filepath.Glob(filepath.Join(c, "coreai-cache", "*", name))
	for _, d := range dirs {
		os.RemoveAll(d)
	}
}

// dev runs bonsaiai-dev of this checkout in its folder (the definitions and recipes it embeds).
func (w *checker) dev(args ...string) error {
	c := exec.Command(filepath.Join(w.bin, "bonsaiai-dev"), args...)
	c.Dir = w.root
	var out strings.Builder
	c.Stdout, c.Stderr = &out, &out
	if err := c.Run(); err != nil {
		s := out.String()
		return fmt.Errorf("%v: %s", err, s[max(0, len(s)-400):])
	}
	return nil
}

// exportsOf are the exports of model that hold packed prebuilt programs for the architecture
// (their build.json names the model).
func (w *checker) exportsOf(model string) []string {
	c, _ := os.UserCacheDir()
	recs, _ := filepath.Glob(filepath.Join(c, "bonsaiai", "models", "*", "*.coreai.prebuilt", w.arch, coreai.RecordFile))
	var out []string
	for _, r := range recs {
		b, err := os.ReadFile(r)
		if err != nil {
			continue
		}
		var rec struct {
			Model string `json:"model"`
		}
		if json.Unmarshal(b, &rec) != nil || rec.Model != model {
			continue
		}
		bundle := filepath.Dir(filepath.Dir(r))
		export := strings.TrimSuffix(bundle, ".prebuilt")
		if progs, _ := filepath.Glob(filepath.Join(filepath.Dir(r), "*.aimodelc")); len(progs) > 0 {
			out = append(out, export)
		}
	}
	slices.Sort(out)
	return out
}

// mark writes status of the exports' prebuilt programs for the architecture (bonsaiai-dev prebuild
// -mark), and with put puts them in the sources.
func (w *checker) mark(status, model string, exports []string, put bool) error {
	args := []string{"prebuild", "-mark", status, "-arch", w.arch, "-model", model}
	if status != "ok" {
		args = append(args, "-function", "main")
	}
	if put {
		args = append(args, "-put")
	}
	return w.dev(append(args, exports...)...)
}

// failedMarks are the programs of the exports whose records the run marked failed.
func (w *checker) failedMarks(exports []string) string {
	var bad []string
	for _, e := range exports {
		rec, err := coreai.ReadRecord(coreai.PackedRoot(e, w.arch))
		if err != nil || rec == nil {
			continue
		}
		for name, p := range rec.Programs {
			if p.Device != nil && p.Device.Bad() {
				bad = append(bad, filepath.Base(e)+"/"+name+": "+p.Device.Status)
			}
		}
	}
	slices.Sort(bad)
	return strings.Join(bad, ", ")
}

// compare compares the outputs of two runs: same reports whether they agree, d says how they
// differ ("" when byte for byte). The standard output line by line, each read as JSON when it is
// (else as fields between commas and spaces): the same structure and strings, and numbers
// within 2 % of the larger or 0.01 (a prebuilt program and the device's compile may round fp16
// apart; noise changes the objects found, their labels or their count). The files of the output
// folder: depth (.f32) and sound (.wav) to a cosine of 0.999, masks (*mask*.png) to an IoU of
// 0.98, other pictures to a PSNR of 40 dB (cutouts, which their masks make, left out), the
// others byte for byte.
func compare(a, b outcome) (same bool, d string) {
	var notes []string
	if a.stdout != b.stdout {
		ok, what := closeText(a.stdout, b.stdout)
		if !ok {
			return false, "the standard output: " + what
		}
		notes = append(notes, "the standard output: "+what)
	}
	files, _ := filepath.Glob(filepath.Join(a.out, "*"))
	for _, f := range files {
		g := filepath.Join(b.out, filepath.Base(f))
		var ok bool
		var what string
		name := strings.ToLower(filepath.Base(f))
		switch {
		case strings.HasSuffix(name, ".f32"):
			cos := cosine(f32s(f), f32s(g))
			ok, what = cos >= 0.999, fmt.Sprintf("cosine %.5f", cos)
		case strings.HasSuffix(name, ".wav"):
			cos := cosine(wavs(f), wavs(g))
			ok, what = cos >= 0.999, fmt.Sprintf("cosine %.5f", cos)
		case strings.Contains(name, "cutout"):
			continue
		case strings.Contains(name, "mask") && strings.HasSuffix(name, ".png"):
			iou := maskIoU(f, g)
			ok, what = iou >= 0.98, fmt.Sprintf("IoU %.4f", iou)
		case strings.HasSuffix(name, ".png"):
			p := psnr(f, g)
			ok, what = p >= 40, fmt.Sprintf("PSNR %.1f dB", p)
		default:
			x, _ := os.ReadFile(f)
			y, _ := os.ReadFile(g)
			ok, what = string(x) == string(y), "bytes"
		}
		if !ok {
			return false, filepath.Base(f) + " (" + what + ")"
		}
		if what != "bytes" && !strings.Contains(what, "Inf") && what != "cosine 1.00000" && what != "IoU 1.0000" {
			notes = append(notes, filepath.Base(f)+" "+what)
		}
	}
	return true, strings.Join(notes, "; ")
}

// closeText compares two outputs line by line (closeValue), and says the largest difference.
func closeText(a, b string) (bool, string) {
	la, lb := strings.Split(strings.TrimSpace(a), "\n"), strings.Split(strings.TrimSpace(b), "\n")
	if len(la) != len(lb) {
		return false, fmt.Sprintf("%d lines against %d", len(la), len(lb))
	}
	worst := diff{}
	for i := range la {
		var x, y any
		if json.Unmarshal([]byte(la[i]), &x) != nil || json.Unmarshal([]byte(lb[i]), &y) != nil {
			x, y = fields(la[i]), fields(lb[i])
		}
		d := diff{}
		if why := closeValue(x, y, fmt.Sprintf("line %d", i+1), &d); why != "" {
			return false, why
		}
		if d.rel > worst.rel {
			worst = d
		}
	}
	return true, fmt.Sprintf("numbers within %.2f %% (%s: %v against %v)", 100*worst.rel, worst.at, worst.a, worst.b)
}

// diff is the largest difference of numbers found: relative to the larger, where, and the two.
type diff struct {
	rel  float64
	at   string
	a, b float64
}

// fields are a line's fields between commas and spaces, numbers where they read as ones.
func fields(line string) any {
	var out []any
	for _, f := range strings.FieldsFunc(line, func(r rune) bool { return r == ',' || r == ' ' || r == '\t' }) {
		var v float64
		if _, err := fmt.Sscan(f, &v); err == nil && strings.Trim(f, "0123456789.-+eE") == "" {
			out = append(out, v)
		} else {
			out = append(out, f)
		}
	}
	return out
}

// closeValue says why x and y (JSON values) are not the same but for close numbers, "" when they
// are; d gets the largest difference of numbers.
func closeValue(x, y any, at string, d *diff) string {
	switch xv := x.(type) {
	case float64:
		yv, ok := y.(float64)
		if !ok {
			return fmt.Sprintf("%s: %v against %v", at, x, y)
		}
		delta, big := math.Abs(xv-yv), math.Max(math.Abs(xv), math.Abs(yv))
		if delta > 0.02*big && delta > 0.01 {
			return fmt.Sprintf("%s: %v against %v", at, xv, yv)
		}
		if big > 0 && delta/big > d.rel {
			*d = diff{rel: delta / big, at: at, a: xv, b: yv}
		}
	case []any:
		yv, ok := y.([]any)
		if !ok || len(xv) != len(yv) {
			return fmt.Sprintf("%s: %d items against %s", at, len(xv), count(y))
		}
		for i := range xv {
			if why := closeValue(xv[i], yv[i], fmt.Sprintf("%s[%d]", at, i), d); why != "" {
				return why
			}
		}
	case map[string]any:
		yv, ok := y.(map[string]any)
		if !ok || len(xv) != len(yv) {
			return fmt.Sprintf("%s: other keys", at)
		}
		for k, v := range xv {
			w, ok := yv[k]
			if !ok {
				return fmt.Sprintf("%s: no %s", at, k)
			}
			if why := closeValue(v, w, at+"."+k, d); why != "" {
				return why
			}
		}
	default:
		if fmt.Sprint(x) != fmt.Sprint(y) {
			return fmt.Sprintf("%s: %q against %q", at, fmt.Sprint(x), fmt.Sprint(y))
		}
	}
	return ""
}

func count(v any) string {
	if a, ok := v.([]any); ok {
		return fmt.Sprint(len(a))
	}
	return fmt.Sprintf("%v", v)
}

// maskIoU is the intersection over union of two masks (pixels over half white).
func maskIoU(a, b string) float64 {
	x, y := loadPNG(a), loadPNG(b)
	if x == nil || y == nil || x.Bounds() != y.Bounds() {
		return 0
	}
	var in, un int
	r := x.Bounds()
	for j := r.Min.Y; j < r.Max.Y; j++ {
		for i := r.Min.X; i < r.Max.X; i++ {
			p, _, _, _ := x.At(i, j).RGBA()
			q, _, _, _ := y.At(i, j).RGBA()
			pa, qa := p > 0x7fff, q > 0x7fff
			if pa && qa {
				in++
			}
			if pa || qa {
				un++
			}
		}
	}
	if un == 0 {
		return 1
	}
	return float64(in) / float64(un)
}

func loadPNG(p string) image.Image {
	f, err := os.Open(p)
	if err != nil {
		return nil
	}
	defer f.Close()
	img, _, _ := image.Decode(f)
	return img
}

func f32s(path string) []float64 {
	b, _ := os.ReadFile(path)
	out := make([]float64, len(b)/4)
	for i := range out {
		v := float64(math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:])))
		if math.IsNaN(v) || math.IsInf(v, 0) {
			v = 0 // the sky's depth (infinite) on both
		}
		out[i] = v
	}
	return out
}

func wavs(path string) []float64 {
	b, _ := os.ReadFile(path)
	for i := 12; i+8 <= len(b); {
		n := int(binary.LittleEndian.Uint32(b[i+4:]))
		if string(b[i:i+4]) == "data" {
			d := b[i+8 : min(i+8+n, len(b))]
			out := make([]float64, len(d)/2)
			for k := range out {
				out[k] = float64(int16(binary.LittleEndian.Uint16(d[2*k:])))
			}
			return out
		}
		i += 8 + n + n%2
	}
	return nil
}

func cosine(a, b []float64) float64 {
	if len(a) != len(b) || len(a) == 0 {
		return 0
	}
	var dot, na, nb float64
	for i := range a {
		dot, na, nb = dot+a[i]*b[i], na+a[i]*a[i], nb+b[i]*b[i]
	}
	if na == 0 && nb == 0 {
		return 1
	}
	return dot / math.Sqrt(na*nb)
}

func psnr(a, b string) float64 {
	x, y := loadPNG(a), loadPNG(b)
	if x == nil || y == nil || x.Bounds() != y.Bounds() {
		return 0
	}
	var se float64
	n := 0
	r := x.Bounds()
	for j := r.Min.Y; j < r.Max.Y; j++ {
		for i := r.Min.X; i < r.Max.X; i++ {
			r1, g1, b1, _ := x.At(i, j).RGBA()
			r2, g2, b2, _ := y.At(i, j).RGBA()
			for _, d := range []float64{float64(r1>>8) - float64(r2>>8), float64(g1>>8) - float64(g2>>8), float64(b1>>8) - float64(b2>>8)} {
				se += d * d
			}
			n += 3
		}
	}
	if se == 0 {
		return math.Inf(1)
	}
	return 10 * math.Log10(255*255/(se/float64(n)))
}

// report writes report.md: the results and the machine.
func (w *checker) report(rs []result) error {
	var b strings.Builder
	host, _ := os.Hostname()
	chip, _ := exec.Command("sysctl", "-n", "machdep.cpu.brand_string").Output()
	fmt.Fprintf(&b, "# prebuilt programs for %s, %s\n\n%s (%s)\n\n| model | result | device (s) | prebuilt (s) | detail |\n|---|---|---|---|---|\n",
		w.arch, time.Now().Format("2006-01-02"), strings.TrimSpace(string(chip)), host)
	for _, r := range rs {
		fmt.Fprintf(&b, "| %s | %s | %.1f | %.1f | %s |\n", r.model, r.status, r.devS, r.pbS, strings.ReplaceAll(r.detail, "|", "/"))
	}
	return os.WriteFile(filepath.Join(w.work, "report.md"), []byte(b.String()), 0o644)
}

func moduleRoot() (string, error) {
	out, err := exec.Command("go", "env", "GOMOD").Output()
	mod := strings.TrimSpace(string(out))
	if err != nil || mod == "" || mod == os.DevNull {
		return "", errors.New("run it in a checkout of bonsaiai (go env GOMOD names none)")
	}
	return filepath.Dir(mod), nil
}
