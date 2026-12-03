package anima

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"image/color"
	"io"
	"os"
	"path/filepath"
	"sync"
	"time"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/console"
	devenv "github.com/shibukawa/bonsaiai/internal/dev"
	"github.com/shibukawa/bonsaiai/internal/imagegen/anima/mil"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/runner"
	"github.com/shibukawa/bonsaiai/internal/ovcpu"
	"github.com/shibukawa/bonsaiai/internal/types"
)

// ProgramKind is the kind of manifest.json of an export of bonsaiai-image convert.
const ProgramKind = "anima-programs"

// ProgramManifest is manifest.json of an export of bonsaiai-image convert: the programs (Core ML
// packages, or OpenVINO IR .xml) by part, relative to the export's directory.
type ProgramManifest struct {
	Kind    string `json:"kind"`
	Backend string `json:"backend"` // coreml, coreai or intel
	Width   int    `json:"width"`
	Height  int    `json:"height"`
	// Formats are the weight formats of the parts (text, dit), as bonsaiai-dev convert's -format.
	Formats map[string]string `json:"formats"`
	// FormatFor are the rules that gave some tensors another format (ConvertOptions.FormatFor).
	FormatFor []string `json:"format_for,omitempty"`
	Text      string   `json:"text"`
	Time      string   `json:"time"`
	// TimeRows is the rows the time part takes (mil.TimeRows); 0 in earlier exports, which
	// took 1.
	TimeRows int `json:"time_rows,omitempty"`
	// Patch is the patch embedding of exports before it moved into the first group of blocks
	// (which then takes the patches); empty in later exports.
	Patch  string   `json:"patch,omitempty"`
	Blocks []string `json:"blocks"` // the DiT's groups of blocks, in order
	Final  string   `json:"final"`
	Vae    []string `json:"vae"` // the VAE's stages, in order
	// Dit is the diffusion model's file the export was made from (ConvertOptions.Dit); empty
	// in earlier exports, which were all of Anima-Turbo.
	Dit string `json:"dit,omitempty"`
	// Sizes are the parts of each size of an export of several (Core AI: a program with a
	// function each, SizeFunction); empty in an export of one size, Width x Height. Blocks, Final
	// and Vae are Width x Height's, one of them.
	Sizes []SizeParts `json:"sizes,omitempty"`
	// Rows, when not 0, is the rows the DiT's programs of Width x Height take (mil.BlocksRows:
	// the patches, then rows the host fills with zeros, the RoPE's tables and the attention's
	// mask inputs); 0: the patches, the tables inside the programs.
	Rows int `json:"rows,omitempty"`
}

// SizeParts are the parts of one size of an export of several: each NAME.aimodel#FUNCTION.
type SizeParts struct {
	Width  int      `json:"width"`
	Height int      `json:"height"`
	Blocks []string `json:"blocks"`
	Final  string   `json:"final"`
	Vae    []string `json:"vae"`
	Rows   int      `json:"rows,omitempty"` // as ProgramManifest.Rows
}

// SizeList is what the export draws: Sizes, else Width x Height.
func (m *ProgramManifest) SizeList() [][2]int {
	if len(m.Sizes) == 0 {
		return [][2]int{{m.Width, m.Height}}
	}
	out := make([][2]int, len(m.Sizes))
	for i, s := range m.Sizes {
		out[i] = [2]int{s.Width, s.Height}
	}
	return out
}

// At makes m the parts of w x h, one of SizeList (0 x 0: m's own).
func (m *ProgramManifest) At(w, h int) error {
	if w == 0 || w == m.Width && h == m.Height {
		return nil
	}
	for _, s := range m.Sizes {
		if s.Width == w && s.Height == h {
			m.Blocks, m.Final, m.Vae, m.Rows = s.Blocks, s.Final, s.Vae, s.Rows
			m.Width, m.Height = w, h
			return nil
		}
	}
	return fmt.Errorf("the export holds %v, not %dx%d", m.SizeList(), w, h)
}

// IsProgramExport reports whether dir holds an export of bonsaiai-image convert.
func IsProgramExport(dir string) bool {
	m, err := ReadProgramManifest(dir)
	return err == nil && m.Kind == ProgramKind
}

// ReadProgramManifest reads dir/manifest.json of an export of bonsaiai-image convert.
func ReadProgramManifest(dir string) (*ProgramManifest, error) {
	b, err := os.ReadFile(filepath.Join(dir, "manifest.json"))
	if err != nil {
		return nil, err
	}
	var m ProgramManifest
	if err := json.Unmarshal(b, &m); err != nil {
		return nil, err
	}
	if m.Kind != ProgramKind {
		return nil, fmt.Errorf("anima: %s is not an export of bonsaiai-image convert", dir)
	}
	return &m, nil
}

// WriteProgramManifest writes m as dir/manifest.json.
func WriteProgramManifest(dir string, m *ProgramManifest) error {
	m.Kind = ProgramKind
	b, err := json.MarshalIndent(m, "", " ")
	if err != nil {
		return err
	}
	return os.WriteFile(filepath.Join(dir, "manifest.json"), append(b, '\n'), 0o644)
}

// progEngine runs the programs of internal/imagegen/anima/mil, each a runner.Program (on the
// Neural Engine or Intel's NPU, or the CPU interpreter): they take and give float32.
//
// The programs stay loaded while they fit. When one does not load for want of the memory graphs
// are loaded into (Intel's NPU: ERROR_OUT_OF_HOST_MEMORY at about 4.6 GB of Anima's fp16 on a
// Core Ultra 5 135U), others are closed until it does (get): first the text encoder, which runs
// once a prompt, then the DiT's groups the most recently used first, so that of groups that run
// in the same order every step, those that fit stay and one place takes the others in turn. On
// Core AI the DiT's groups are not held at all (swap).
type progEngine struct {
	dit                     DitConfig
	textP, time, patch, fin *slot
	blocks                  []*slot
	// vae is the VAE's stages; each is loaded only while it runs (at 1024 x 1024 their
	// working memory is a few GB, as AMD's stages, docs/design/amd.md)
	vae      []string
	open     func(ctx context.Context, name string, show bool) (runner.Program, error)
	log      io.Writer
	textRows int
	// checkpoint is the diffusion model of the export (ProgramManifest.Dit).
	checkpoint string
	// timeRows is the rows the time part takes (mil.TimeRows; 1 in earlier exports).
	timeRows int

	tick     int64 // counts the uses, for slot.used
	unloaded int   // programs closed for memory, to tell once

	// swap loads each group of the DiT's blocks for its turn in a step and closes it after
	// (ring), rather than holding the seven: on Core AI (runner.Swap), where a group loads from
	// the cache in a fraction of a second. The text encoder is then closed after each prompt
	// too. On an M1 at 1024 x 1024 the Neural Engine holds 0.57 to 0.84 GiB in place of 2.53, a
	// step takes 5.7 s in place of 5.6 and a picture as long (docs/design/image-apple.md).
	swap bool
	ring *runner.Ring

	// rows, when not 0, is the rows the DiT's programs take (ProgramManifest.Rows): npatch of
	// the picture's patches, then zeros; cos, sin and mask are their inputs (mil.BlocksRows)
	rows, npatch   int
	cos, sin, mask []float32
	// behindLoads: the programs load in the background (behind), and a Reopen takes them over
	behindLoads bool
	// vaeSlots are the VAE's programs held, with behindLoads; none: each loaded as it runs.
	// vaeLater are those that load once the first step is through (velocity): loaded beside
	// it, a load's work on the NPU took the first step 3.4 -> 4.4 s
	vaeSlots, vaeLater []*slot
	bg                 context.Context // the context the loads in the background take

	// stagesAhead loads the VAE's next stage while one runs and closes each in the background,
	// at most two held (aheadStages).
	stagesAhead bool
	closing     sync.WaitGroup
}

// aheadStages are the device backends whose VAE stages load ahead and close in the background
// (progEngine.stagesAhead), which their files add (backends.go).
var aheadStages = map[string]bool{}

// handOver gives the programs e holds, by name, for a Reopen of a size that runs some of them,
// and holds none after (its loads under way end first); nil unless its DiT's groups load in the
// background (behind), where a load is a second or more.
func (e *progEngine) handOver() map[string]runner.Program {
	if !e.behindLoads {
		return nil
	}
	out := map[string]runner.Program{}
	for _, s := range e.slots() {
		if s == nil {
			continue
		}
		if s.ready != nil {
			<-s.ready
			s.ready = nil
		}
		if s.p != nil {
			out[s.name] = s.p
			s.p = nil
		}
	}
	return out
}

// rowsInputs makes the inputs of the DiT over rows rows for a picture of w x h: its patches'
// RoPE tables, zeros past them, and the mask that takes the keys past them out.
func (e *progEngine) rowsInputs(w, h, rows int) error {
	gh, gw := mil.Grid(w, h)
	n := gh * gw
	if n > rows {
		return fmt.Errorf("anima: %dx%d has %d patches, more than the DiT's %d rows", w, h, n, rows)
	}
	cos, sin := mil.RopeValues(gh, gw)
	d := len(cos) / n
	e.rows, e.npatch = rows, n
	e.cos = append(cos, make([]float32, (rows-n)*d)...)
	e.sin = append(sin, make([]float32, (rows-n)*d)...)
	e.mask = make([]float32, rows)
	for i := n; i < rows; i++ {
		e.mask[i] = -1e4
	}
	return nil
}

// behind are the program formats whose DiT groups load in the background (loadBehind), which
// their files add (backends.go).
var behind = map[string]bool{}

// behindLoads is the most loads loadBehind runs at once: four of Anima's groups at 1024 x 1024
// read back together in 0.6 of the time of one after the other on the Hexagon NPU, and a first
// run compiles them, which takes the memory of each.
const behindLoads = 3

// loadBehind starts loading the slots in the background, in order, behindLoads at a time, once
// the loads after end; get waits for each.
func (e *progEngine) loadBehind(ctx context.Context, slots []*slot, after []chan struct{}) {
	sem := make(chan struct{}, behindLoads)
	for _, s := range slots {
		s.ready = make(chan struct{})
	}
	go func() {
		for _, c := range after {
			<-c
		}
		for _, s := range slots {
			sem <- struct{}{}
			go func(s *slot) {
				defer func() { <-sem }()
				s.p, s.err = e.open(ctx, s.name, true)
				close(s.ready)
			}(s)
		}
	}()
}

// closedLater is a program whose Close frees it in the background (progEngine.stagesAhead).
type closedLater struct {
	runner.Program
	wg *sync.WaitGroup
}

func (p closedLater) Close() error {
	p.wg.Add(1)
	go func() {
		defer p.wg.Done()
		p.Program.Close()
	}()
	return nil
}

// slot is a program that may be closed for memory and loaded again.
type slot struct {
	name  string
	kind  slotKind
	p     runner.Program
	used  int64 // e.tick at its last use
	shown bool  // its loading was shown
	// ready, when not nil, is closed when the load started in the background (loadBehind) ends:
	// p, or err
	ready chan struct{}
	err   error
}

type slotKind int

const (
	slotSmall slotKind = iota // the time, the patch and the final layer: kept
	slotText                  // closed first: it runs once a prompt
	slotBlock                 // a group of the DiT's blocks
	slotStage                 // a stage of the VAE, closed after it runs
)

// get returns s's program, loading it when it is not loaded. A load that fails for memory closes
// another program (victim) and tries again.
func (e *progEngine) get(ctx context.Context, s *slot) (runner.Program, error) {
	e.tick++
	s.used = e.tick
	if s.ready != nil { // loading in the background
		<-s.ready
		s.ready = nil
		if s.err != nil {
			return nil, s.err
		}
	}
	if s.p != nil {
		return s.p, nil
	}
	for retried := false; ; retried = true {
		p, err := e.open(ctx, s.name, !s.shown)
		s.shown = true
		if err == nil {
			if retried && e.log != nil {
				fmt.Fprintf(e.log, "  %s loaded after making room\n", s.name)
			}
			s.p = p
			return p, nil
		}
		if !types.IsOutOfMemory(err) {
			return nil, err
		}
		v := e.victim(s)
		if v == nil {
			return nil, fmt.Errorf("%w (no other program loaded to make room)", err)
		}
		if e.log != nil {
			fmt.Fprintf(e.log, "  %s unloaded for %s (loaded again when it runs)\n", v.name, s.name)
		}
		e.unloaded++
		v.p.Close()
		v.p = nil
	}
}

// victim is the loaded program to close to make room for s: the text encoder, else the DiT's
// group used last, else the small part used last; nil when none is loaded.
func (e *progEngine) victim(s *slot) *slot {
	var best *slot
	rank := func(k slotKind) int {
		switch k {
		case slotText:
			return 2
		case slotBlock:
			return 1
		}
		return 0
	}
	for _, c := range e.slots() {
		if c == s || c.p == nil || c.kind == slotStage {
			continue
		}
		if best == nil || rank(c.kind) > rank(best.kind) || (rank(c.kind) == rank(best.kind) && c.used > best.used) {
			best = c
		}
	}
	return best
}

func (e *progEngine) slots() []*slot {
	out := []*slot{e.textP, e.time, e.fin}
	if e.patch != nil {
		out = append(out, e.patch)
	}
	return append(append(out, e.blocks...), e.vaeSlots...)
}

// run gets s's program and runs it.
func (e *progEngine) run(ctx context.Context, s *slot, in map[string][]float32) ([]float32, error) {
	p, err := e.get(ctx, s)
	if err != nil {
		return nil, err
	}
	return p.Run(ctx, in)
}

const (
	progRows   = 512
	progHidden = 1024
)

func openPrograms(ctx context.Context, dev *bonsaiai.Device, dir string, w, h int, log io.Writer, reuse map[string]runner.Program) (*progEngine, DitConfig, TextConfig, error) {
	defer func() { // what was not taken (Reopen) is freed in the background
		for _, p := range reuse {
			go p.Close()
		}
	}()
	m, err := ReadProgramManifest(dir)
	var dc DitConfig
	tc := TextConfig{Rows: progRows, Hidden: progHidden, T5Vocab: 32128, QwenVocab: 151936}
	if err == nil {
		err = m.At(w, h)
	}
	if err != nil {
		return nil, dc, tc, err
	}
	dc = DitConfig{Width: m.Width, Height: m.Height, Hidden: 2048, Layers: 28, TextDim: progHidden, TextTokens: progRows,
		LatentChannels: 16, Patch: 2, VAEScale: 8, Group: 28 / max(1, len(m.Blocks))}
	e := &progEngine{dit: dc, textRows: progRows, log: log, checkpoint: m.Dit,
		stagesAhead: dev != nil && aheadStages[dev.Info().Backend]}
	if m.Rows > 0 {
		if err := e.rowsInputs(m.Width, m.Height, m.Rows); err != nil {
			return nil, dc, tc, err
		}
	}
	swap := runner.Swap(dev)
	// the programs in the order they load, for "[3/19]"
	total := 3 + len(m.Blocks) + len(m.Vae)
	if m.Patch != "" {
		total++
	}
	where := "the CPU interpreter"
	if dev != nil {
		where = llm.DeviceName(dev)
	}
	if log != nil {
		fmt.Fprintf(log, "loading %d programs onto %s", total, where)
		if dev != nil {
			fmt.Fprint(log, " (the first time, each is compiled for it: minutes at 1024 x 1024)")
		}
		fmt.Fprintln(log)
	}
	loaded := 0
	var loadedMu sync.Mutex
	open := func(ctx context.Context, name string, show bool) (runner.Program, error) {
		var bar *console.Bar
		if show && log != nil {
			loadedMu.Lock()
			loaded++
			loadedMu.Unlock()
			bar = console.NewLoadBar(log, fmt.Sprintf("  [%2d/%d] %s", loaded, total, name), llm.PartBytes(filepath.Join(dir, name)))
		}
		p, err := openProgram(ctx, dev, dir, m.Backend, name)
		if bar != nil {
			switch {
			case types.IsOutOfMemory(err):
				bar.Failed("does not fit in the NPU's memory beside the others: making room")
			case err != nil:
				bar.Failed("failed")
			case p.OnNPU():
				bar.Done(console.Duration(bar.Elapsed()) + ", all on the NPU")
			default:
				bar.Done(console.Duration(bar.Elapsed()) + ", " + where)
			}
		}
		return p, err
	}
	fail := func(err error) (*progEngine, DitConfig, TextConfig, error) {
		e.close()
		return nil, dc, tc, err
	}
	e.open = open
	e.textP = &slot{name: m.Text, kind: slotText}
	e.time = &slot{name: m.Time, kind: slotSmall}
	e.fin = &slot{name: m.Final, kind: slotSmall}
	if m.Patch != "" {
		e.patch = &slot{name: m.Patch, kind: slotSmall}
	}
	e.timeRows = max(1, m.TimeRows)
	for _, name := range m.Blocks {
		e.blocks = append(e.blocks, &slot{name: name, kind: slotBlock})
	}
	if behind[llm.ProgramBackend(m.Backend)] && dev != nil && !swap {
		// the DiT's groups in the background from now, each step waiting for its group (get); the
		// text encoder, the time and the final layer beside them; the VAE's stages as they run.
		// The loads are bound by the driver's making of the contexts (all of them in about 9 s
		// at 1024 x 1024 in int8, whatever their order: the text encoder first and the DiT's
		// groups behind it took as long)
		// the VAE's programs held too, loaded once the first step is through (vaeLater), while
		// the steps run: the VAE of 1024 x 1024 then took 0.9 s, not 2.9 with their loads and
		// frees; the step the loads run beside takes about 0.6 s more, a picture 35-36 -> 34 s,
		// the memory at its most 5.0 -> 5.6 GB
		for _, name := range m.Vae {
			e.vaeSlots = append(e.vaeSlots, &slot{name: name, kind: slotStage})
		}
		for _, s := range e.slots() { // the programs of the export open already (Reopen)
			if p, ok := reuse[s.name]; ok {
				s.p, s.shown = p, true
				delete(reuse, s.name)
			}
		}
		var behindSlots []*slot
		for _, s := range e.blocks {
			if s.p == nil {
				behindSlots = append(behindSlots, s)
			}
		}
		e.behindLoads = true
		e.bg = context.WithoutCancel(ctx)
		e.loadBehind(e.bg, behindSlots, nil)
		for _, s := range e.vaeSlots {
			if s.p == nil {
				e.vaeLater = append(e.vaeLater, s)
			}
		}
		for _, s := range []*slot{e.textP, e.time, e.fin} {
			if _, err := e.get(ctx, s); err != nil {
				return fail(err)
			}
		}
		e.vae = m.Vae
		return e, dc, tc, nil
	}
	// everything is loaded now (and compiled into the cache the first time), so that a program
	// that does not run on the NPU fails here and not after the denoising; one that does not fit
	// beside the others closes some of them (get)
	for _, s := range e.slots() {
		p, err := e.get(ctx, s)
		if err != nil {
			return fail(err)
		}
		if swap && s.kind == slotBlock { // checked; the steps load it for its turn
			p.Close()
			s.p = nil
		}
	}
	if swap {
		e.swapGroups(runner.Ahead(dev))
	}
	if e.unloaded > 0 && log != nil {
		fmt.Fprintf(log, "  not all the programs fit on the NPU at once: %d were unloaded and load again as they run (an int8 export, --dit-format int8 --text-format int8, needs half the memory)\n", e.unloaded)
	}
	// the stages too; decode loads them again
	for _, name := range m.Vae {
		s := &slot{name: name, kind: slotStage}
		p, err := e.get(ctx, s)
		if err != nil {
			return fail(err)
		}
		p.Close()
	}
	e.vae = m.Vae
	return e, dc, tc, nil
}

// openProgram loads one program of an export onto dev (with the CPU interpreter when dev is nil;
// an Intel export then runs on OpenVINO's CPU plugin) and fails unless it is all on the NPU.
func openProgram(ctx context.Context, dev *bonsaiai.Device, dir, backend, name string) (runner.Program, error) {
	if name == "" {
		return nil, errors.New("anima: the manifest misses a part")
	}
	if dev == nil && backend == "intel" {
		// for checking: OpenVINO's CPU plugin through tools/ov/run_ir.py
		py := ovcpu.Python()
		if py == "" {
			return nil, errors.New("anima: an Intel export runs without the NPU on OpenVINO's CPU, which needs BONSAIAI_OV_PYTHON")
		}
		return &ovProgram{py: py, xml: filepath.Join(dir, name), precision: devenv.Value("ov.precision")}, nil
	}
	p, err := runner.Open(ctx, dev, filepath.Join(dir, name))
	if err != nil {
		return nil, fmt.Errorf("%s: %w", name, err)
	}
	if dev != nil && !p.OnNPU() {
		p.Close()
		return nil, fmt.Errorf("%s does not run on the NPU alone", name)
	}
	return p, nil
}

// swapGroups makes the steps load each group of the DiT's blocks for its turn and close it after
// (swap), with ahead the next one while a group runs. The groups are not loaded when it is called.
func (e *progEngine) swapGroups(ahead bool) {
	names := make([]string, len(e.blocks))
	for i, b := range e.blocks {
		names[i] = b.name
	}
	e.swap = true
	e.ring = runner.NewRing(names, ahead, func(ctx context.Context, name string) (runner.Program, error) {
		return e.open(ctx, name, false)
	})
}

func (e *progEngine) close() error {
	if e.stagesAhead {
		// freed in the background, all at once: the Hexagon NPU took about 0.6 s to free each of
		// the DiT's groups, 4 s after the picture before bonsaiai-image's request ended
		go e.closeNow()
		return nil
	}
	return e.closeNow()
}

func (e *progEngine) closeNow() error {
	defer e.closing.Wait() // the stages closed in the background
	var errs []error
	for _, s := range e.slots() { // loads under way end first
		if s != nil && s.ready != nil {
			<-s.ready
			s.ready = nil
		}
	}
	if e.ring != nil { // the group loading for a step that did not come
		errs = append(errs, e.ring.Close())
	}
	var mu sync.Mutex
	var wg sync.WaitGroup
	for _, s := range e.slots() {
		if s != nil && s.p != nil {
			p := s.p
			s.p = nil
			if !e.stagesAhead {
				errs = append(errs, p.Close())
				continue
			}
			wg.Add(1)
			go func() {
				defer wg.Done()
				err := p.Close()
				mu.Lock()
				errs = append(errs, err)
				mu.Unlock()
			}()
		}
	}
	wg.Wait()
	return errors.Join(errs...)
}

// bias is the additive attention mask of n valid rows of rows: 0, then -10000.
func bias(n, rows int) []float32 {
	b := make([]float32, rows)
	for i := n; i < rows; i++ {
		b[i] = -1e4
	}
	return b
}

func (e *progEngine) text(ctx context.Context, qx, tx []float32, nq, nt int) ([]float32, error) {
	y, err := e.run(ctx, e.textP, map[string][]float32{"qx": qx, "tx": tx, "qbias": bias(nq, e.textRows), "tbias": bias(nt, e.textRows)})
	if (e.swap || e.stagesAhead) && e.textP.p != nil { // it runs once a prompt: not held beside the DiT
		p := e.textP.p
		e.textP.p = nil
		if e.stagesAhead {
			p = closedLater{p, &e.closing} // freed while the DiT runs
		}
		p.Close()
	}
	return y, err
}

func (e *progEngine) velocity(ctx context.Context, patches, tproj []float32, conds [][]float32) ([][]float32, error) {
	// the step's sinusoid in row 0, zeros in the rest; its embedding is row 0 of the output
	tx := make([]float32, e.timeRows*len(tproj))
	copy(tx, tproj)
	t, err := e.run(ctx, e.time, map[string][]float32{"x": tx})
	if err != nil {
		return nil, fmt.Errorf("time: %w", err)
	}
	t = t[:len(t)/e.timeRows]
	x := patches    // the first group embeds them
	if e.rows > 0 { // the DiT over fixed rows: the patches, then zeros
		x = make([]float32, e.rows*len(patches)/e.npatch)
		copy(x, patches)
	}
	if e.patch != nil {
		if x, err = e.run(ctx, e.patch, map[string][]float32{"x": patches}); err != nil {
			return nil, fmt.Errorf("patch: %w", err)
		}
	}
	// each group runs every conditioning before the next group: a group a program that is
	// loaded again when the NPU's memory is short (Intel) loads once a step
	xs := make([][]float32, len(conds))
	for k := range xs {
		xs[k] = x
	}
	for i, b := range e.blocks {
		var p runner.Program
		if e.swap {
			p, err = e.ring.Take(ctx, i)
		} else {
			p, err = e.get(ctx, b)
		}
		if err != nil {
			return nil, fmt.Errorf("blocks group %d: %w", i, err)
		}
		for k, cond := range conds {
			in := map[string][]float32{"x": xs[k], "t": t, "ctx": cond}
			if e.rows > 0 {
				in["cos"], in["sin"], in["mask"] = e.cos, e.sin, e.mask
			}
			if xs[k], err = p.Run(ctx, in); err != nil {
				break
			}
		}
		if e.swap {
			p.Close()
		}
		if err != nil {
			return nil, fmt.Errorf("blocks group %d: %w", i, err)
		}
	}
	if len(e.vaeLater) > 0 { // the first step is through: the VAE's programs load behind the others
		var after []chan struct{}
		for _, b := range e.blocks {
			if b.ready != nil {
				after = append(after, b.ready)
			}
		}
		e.loadBehind(e.bg, e.vaeLater, after)
		e.vaeLater = nil
	}
	for k := range xs {
		if xs[k], err = e.run(ctx, e.fin, map[string][]float32{"x": xs[k], "t": t}); err != nil {
			return nil, err
		}
		if e.rows > 0 {
			xs[k] = xs[k][:len(xs[k])*e.npatch/e.rows]
		}
	}
	return xs, nil
}

func (e *progEngine) hasVAE() bool { return len(e.vae) > 0 }

// decode runs the VAE's stages, each loaded while it runs; the last gives the image (1, 3, h, w).
func (e *progEngine) decode(ctx context.Context, latents []float32, stage StageFunc) (*image.RGBA, error) {
	if e.ring != nil { // the group loaded for a step that did not come: not held beside the VAE
		if err := e.ring.Close(); err != nil {
			return nil, err
		}
	}
	x := latents
	if len(e.vaeSlots) > 0 { // held (loaded behind the DiT)
		t0 := time.Now()
		for i, s := range e.vaeSlots {
			p, err := e.get(ctx, s)
			if err != nil {
				return nil, fmt.Errorf("anima: vae stage %d: %w", i, err)
			}
			if x, err = p.Run(ctx, map[string][]float32{"x": x}); err != nil {
				return nil, fmt.Errorf("anima: vae stage %d: %w", i, err)
			}
			if stage != nil {
				stage(i, len(e.vaeSlots), time.Since(t0))
			}
			t0 = time.Now()
		}
		return e.pixels(x)
	}
	open := func(ctx context.Context, name string) (runner.Program, error) {
		// the stage before the one running is freed first: the HTP held the one running and the
		// one loading, not a third (with it the load failed, "Failed to find available PD", and
		// the stage was compiled again, 18 s)
		e.closing.Wait()
		p, err := e.get(ctx, &slot{name: name, kind: slotStage, shown: true})
		if err != nil || !e.stagesAhead {
			return p, err
		}
		return closedLater{p, &e.closing}, nil
	}
	t0 := time.Now()
	err := runner.InTurn(ctx, e.vae, e.stagesAhead, open, func(i int, p runner.Program) error {
		var err error
		if x, err = p.Run(ctx, map[string][]float32{"x": x}); err != nil {
			return fmt.Errorf("anima: vae stage %d: %w", i, err)
		}
		if stage != nil {
			stage(i, len(e.vae), time.Since(t0))
		}
		t0 = time.Now()
		return nil
	})
	if err != nil {
		return nil, err
	}
	return e.pixels(x)
}

// pixels is the picture of the VAE's last output x (1, 3, h, w).
func (e *progEngine) pixels(x []float32) (*image.RGBA, error) {
	W, H := e.dit.Width, e.dit.Height
	if len(x) != 3*W*H {
		return nil, fmt.Errorf("anima: vae: %d values for a %dx%d image", len(x), W, H)
	}
	img := image.NewRGBA(image.Rect(0, 0, W, H))
	for y := 0; y < H; y++ {
		for xx := 0; xx < W; xx++ {
			i := y*W + xx
			img.SetRGBA(xx, y, color.RGBA{pixel(x[i]), pixel(x[W*H+i]), pixel(x[2*W*H+i]), 255})
		}
	}
	return img, nil
}

// ovProgram runs an IR on OpenVINO's CPU plugin (ovcpu), each call a Python process: for checking
// an Intel export on a machine without Intel's NPU. precision is the plugin's (f32, or f16).
type ovProgram struct {
	py, xml, precision string
}

func (p *ovProgram) Inputs() map[string][]int    { return nil }
func (p *ovProgram) Output() []int               { return nil }
func (p *ovProgram) Metadata() map[string]string { return nil }
func (p *ovProgram) OnNPU() bool                 { return false }
func (p *ovProgram) Close() error                { return nil }

func (p *ovProgram) Run(ctx context.Context, in map[string][]float32) ([]float32, error) {
	res, err := ovcpu.Run(p.py, p.xml, in, ovcpu.Options{Precision: p.precision})
	if err != nil {
		return nil, err
	}
	y, ok := res["y"]
	if !ok {
		return nil, fmt.Errorf("anima: %s gave no y", p.xml)
	}
	return y, nil
}
