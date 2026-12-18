package chat

import (
	"context"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/chatwire"
	devenv "github.com/shibukawa/bonsaiai/internal/dev"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/decode"
	"github.com/shibukawa/bonsaiai/internal/llm/flmdec"
	"github.com/shibukawa/bonsaiai/internal/tokenizer"
)

// flmSession is the sequence of a dense Qwen3.5-4B on AMD FastFlowLM's Qwen3.5-4B overlays
// (internal/llm/flmdec's F35: a recipe of tools/amd/flm_prepare.py), its state the device's: the
// attention layers' keys and values by position, the Gated DeltaNet layers' convolution rows and
// recurrent states after the positions run. A mark holds the position and those states (F35.State);
// going back to it puts them back (the keys and values past it are never read). Powered by FastFlowLM (https://github.com/ROCm/FastFlowLM).
type flmSession struct {
	m       flmLM
	context int
	// step is the last decode step's time, pass the shortest prompt pass's: a few tokens run as
	// decode steps when they cost less than a pass
	step, pass time.Duration
	check      time.Duration // the last check of drafts' time
	// the drafter's: whether the last drafts were its, its last block's time, and this answer's
	// checks of its drafts and the tokens they gave (off: its drafts do not pay in this answer)
	drafted       bool
	draftT        time.Duration
	cycles        int     // its checks since the gate last judged from scratch
	rate          float64 // the tokens its checks gave (the mean of the first, then decayed)
	pause, pauseN int     // drafting chances left to the lookup and decode steps, and the next pause's
	drafter       bool
	drafterFailed error
	// media: the model reads images' and clips' rows for their negative ids (ggml's graphs with
	// encoders, loadGGMLEncoders)
	media     bool
	badChecks int // checks dropped for logits that are not numbers
}

// flmLM is a dense Qwen3.5 on AMD FastFlowLM's overlays (flmdec's F35).
type flmLM interface {
	Pos() int
	Reset()
	Step(ctx context.Context, token int32) ([]float32, error)
	Prompt(ctx context.Context, tokens []int32) ([]float32, error)
	PromptRows() int
	VocabSize() int
	RowBytes() int
	ExportRows(from, to int) ([]byte, error)
	ImportRows(from int, rows []byte) error
	State() ([]byte, error)
	SetState(pos int, st []byte) error
	// the check of drafts: up to CheckRows tokens in one pass (Check), the logits after each
	// (CheckRow), a prefix kept (Commit)
	CanCheck() bool
	CheckRows() int
	Check(ctx context.Context, toks []int32) error
	CheckRow(i int) []float32
	Commit(n int) error
	// the DFlash2 drafter (UseDrafter): 7 drafts after the next token
	CanDraft() bool
	Draft(ctx context.Context, anchor int32) ([]int32, error)
}

var (
	_ flmLM        = (*flmdec.F35)(nil)
	_ session      = (*flmSession)(nil)
	_ tokenSession = (*flmSession)(nil)
	_ rowSource    = (*flmSession)(nil)
)

func (s *flmSession) Q() int { return s.m.PromptRows() }

// Qs: a check of the next token and drafts when the verify overlay is loaded (BONSAIAI_DEV=flm.drafts=0:
// none).
func (s *flmSession) Qs() []int {
	if s.m.CanCheck() && !devenv.IsOff("flm.drafts") {
		return []int{s.m.CheckRows(), s.Q()}
	}
	return []int{1, s.Q()}
}
func (s *flmSession) Cache() int    { return s.context }
func (s *flmSession) Pos() int      { return s.m.Pos() }
func (s *flmSession) Reset()        { s.m.Reset() }
func (s *flmSession) RowBytes() int { return s.m.RowBytes() }

// RowFormat is the rows' format for the prompt store (a position's keys and values in bf16).
func (s *flmSession) RowFormat() (string, int) { return "bf16", 0 }

const flmState = "flm-state"

// Mark is the position and the recurrent states there.
func (s *flmSession) Mark() *decode.Mark {
	if s.m.Pos() == 0 {
		return decode.NewMark(0, nil)
	}
	st, err := s.m.State()
	if err != nil {
		return decode.NewMark(0, nil)
	}
	return decode.NewMark(s.m.Pos(), map[string][]byte{flmState: st})
}

// Save copies the keys and values of the whole sequence and its mark.
func (s *flmSession) Save() *decode.Mark {
	rows, err := s.m.ExportRows(0, s.m.Pos())
	if err != nil {
		return nil
	}
	m := s.Mark()
	bufs := map[string][]byte{savedRows: rows}
	if st, ok := m.Bufs()[flmState]; ok {
		bufs[flmState] = st
	}
	return decode.NewMark(m.Pos(), bufs)
}

// Rewind goes back to a mark of this sequence, or brings back a saved one.
func (s *flmSession) Rewind(m *decode.Mark) {
	if err := s.restore(m); err != nil {
		s.m.Reset() // the next prompt is read from the start
	}
}

func (s *flmSession) restore(m *decode.Mark) error {
	if rows, ok := m.Bufs()[savedRows]; ok {
		if err := s.m.ImportRows(0, rows); err != nil {
			return err
		}
	}
	if m.Pos() == 0 {
		s.m.Reset()
		return nil
	}
	st, ok := m.Bufs()[flmState]
	if !ok {
		return fmt.Errorf("chat: a mark at %d without the recurrent states", m.Pos())
	}
	return s.m.SetState(m.Pos(), st)
}

func (s *flmSession) ExportRows(from, to int) ([]byte, error) { return s.m.ExportRows(from, to) }

// Resume brings an empty sequence to a point of the prompt store: the rows before the mark and
// its states.
func (s *flmSession) Resume(rows []byte, m *decode.Mark) error {
	rb := s.m.RowBytes()
	if rb == 0 || len(rows) != m.Pos()*rb {
		return fmt.Errorf("chat: %d bytes of rows for a mark at %d (%d a row)", len(rows), m.Pos(), rb)
	}
	if err := s.m.ImportRows(0, rows); err != nil {
		return err
	}
	return s.restore(m)
}

func (s *flmSession) Step([][]float32) ([]float32, error) {
	return nil, errors.New("chat: the overlay's model reads token ids, not embeddings")
}

func (s *flmSession) Speculate([][]float32, func(func(int) []float32) int) ([]float32, int, error) {
	return nil, 0, errors.New("chat: the overlay's model reads token ids, not embeddings")
}

func (s *flmSession) Migrate(decode.Program) error {
	return errors.New("chat: the overlay's model has one cache")
}
func (s *flmSession) Add(decode.Program) error {
	return errors.New("chat: the overlay's model has one cache")
}

// SpeculateTokens checks toks (the next token, then drafts) in one pass of the verify overlay
// (F35.Check) and keeps the rows accept says; a token alone, or where no check fits (the verify
// overlay not loaded, the position past the attention's replay), runs decode steps, one for each
// row accept reads.
func (s *flmSession) SpeculateTokens(toks []int32, accept func(row func(i int) []float32) int) ([]float32, int, error) {
	if len(toks) == 0 {
		return nil, 0, errors.New("chat: no tokens to check")
	}
	if s.m.Pos()+len(toks) > s.context {
		return nil, 0, fmt.Errorf("%w: %d tokens past %d, the cache holds %d", ErrContext, len(toks), s.m.Pos(), s.context)
	}
	ctx := context.Background()
	if len(toks) > 1 && len(toks) <= s.m.CheckRows() && s.m.CanCheck() && s.m.Pos()+s.m.CheckRows() <= s.context {
		logits, kept, ok, err := s.checkTokens(ctx, toks, accept)
		if err != nil || ok {
			return logits, kept, err
		}
		// the check's rows were not numbers: the tokens run as decode steps below
	}
	s.drafted = false
	var rows [][]float32
	var err error
	row := func(i int) []float32 {
		for len(rows) <= i && err == nil {
			var l []float32
			if l, err = s.m.Step(ctx, toks[len(rows)]); err == nil {
				if notNumbers(l) {
					err = fmt.Errorf("%w at position %d", chatwire.ErrState, s.m.Pos())
					break
				}
				rows = append(rows, l)
			}
		}
		if err != nil {
			return make([]float32, s.m.VocabSize())
		}
		return rows[i]
	}
	kept := accept(row)
	if err != nil {
		return nil, 0, err
	}
	if kept != len(rows) {
		return nil, 0, fmt.Errorf("chat: %d rows kept of %d run", kept, len(rows))
	}
	return rows[kept-1], kept, nil
}

// checkTokens checks toks in one pass of the verify overlay (F35.Check) and commits the rows
// accept keeps. ok is false, and nothing committed, when a row of the check is not numbers: NaN
// rows came now and then after checks of drafts (2026-12-16) and, kept, made every later token
// "!"; the caller runs the tokens as decode steps instead.
func (s *flmSession) checkTokens(ctx context.Context, toks []int32, accept func(row func(i int) []float32) int) (logits []float32, kept int, ok bool, err error) {
	t0 := time.Now()
	if err := s.m.Check(ctx, toks); err != nil {
		return nil, 0, false, err
	}
	rows := make([][]float32, len(toks))
	row := func(i int) []float32 {
		if rows[i] == nil {
			rows[i] = s.m.CheckRow(i)
		}
		return rows[i]
	}
	for i := range toks {
		if notNumbers(row(i)) {
			s.badChecks++
			fmt.Fprintf(os.Stderr, "chat: a check of drafts at %d gave logits that are not numbers (row %d); the tokens run as decode steps\n", s.m.Pos(), i)
			if d, ok := s.m.(interface{ Discard() error }); ok { // F35's (ggml's models have no checks' rows to drop)
				return nil, 0, false, d.Discard()
			}
			return nil, 0, false, nil
		}
	}
	kept = accept(row)
	if kept < 1 || kept > len(toks) {
		return nil, 0, false, fmt.Errorf("chat: %d rows kept of %d checked", kept, len(toks))
	}
	if err := s.m.Commit(kept); err != nil {
		return nil, 0, false, err
	}
	s.check = time.Since(t0)
	if s.drafted {
		s.drafted = false
		s.judge(kept)
	}
	return row(kept - 1), kept, true, nil
}

// The drafter's gate: a check of its drafts costs about two decode steps (a block on the draft
// overlay and the check of 8 rows), so where its blocks give fewer tokens than that (prose, an
// answer's first sentences) it is paused for a while, then tried again; its context stays whole
// meanwhile (decode steps keep the taps). flmDraftWarm checks are seen before a judgement (8:
// FastFlowLM's QWEN35_FALLBACK_CYCLES), flmDraftMin is the tokens a check must give at least
// (QWEN35_FALLBACK_MIN), a pause starts at flmDraftPause chances and doubles while the drafter
// keeps losing, up to flmDraftPauseMax.
const (
	flmDraftWarm     = 8
	flmDraftMin      = 2.0
	flmDraftAlpha    = 1.0 / 8
	flmDraftPause    = 32
	flmDraftPauseMax = 256
	flmDraftClear    = 1.5
)

// draft guesses the tokens after seq (its last the next token): the prompt's lookup where it
// matches dflashLookupMatch tokens or more, else the DFlash2 drafter's block unless it is paused
// (then none: a decode step).
func (s *flmSession) draft(seq []int32, k int) []int32 {
	s.drafted = false
	if d, match := lookupDraft(seq, k); len(d) > 0 && match >= dflashLookupMatch {
		return d
	}
	if s.pause > 0 {
		s.pause--
		return nil
	}
	if s.drafterFailed != nil || !s.m.CanDraft() {
		return nil
	}
	t0 := time.Now()
	d, err := s.m.Draft(context.Background(), seq[len(seq)-1])
	if err != nil {
		s.drafterFailed = err
		fmt.Fprintf(os.Stderr, "chat: the drafter failed (%v): decoding without its drafts\n", err)
		return nil
	}
	s.draftT = time.Since(t0)
	s.drafted = true
	return d[:min(k, len(d))]
}

// judge takes a check of the drafter's drafts that kept tokens (the next and the drafts kept) and
// pauses the drafter where its checks give fewer tokens than they cost in decode steps
// (BONSAIAI_DEV=dflash.gate=0: never).
func (s *flmSession) judge(tokens int) {
	s.cycles++
	if s.cycles <= flmDraftWarm {
		s.rate += (float64(tokens) - s.rate) / float64(s.cycles)
	} else {
		s.rate += (float64(tokens) - s.rate) * flmDraftAlpha
	}
	// a clear loss is judged after half the checks (a Japanese answer's blocks: 1.1 tokens a check)
	if (s.cycles < flmDraftWarm && (s.cycles < flmDraftWarm/2 || s.rate >= flmDraftClear)) || devenv.IsOff("dflash.gate") {
		return
	}
	step := s.step
	if step <= 0 { // no decode step measured yet: FastFlowLM's on the 4B
		step = time.Duration((49 + 1.26*float64(s.m.Pos())/1000) * float64(time.Millisecond))
	}
	cost := float64(s.check+s.draftT) / float64(step)
	if s.rate >= max(flmDraftMin, cost) {
		s.pauseN = 0
		return
	}
	if s.pauseN == 0 {
		s.pauseN = flmDraftPause
	} else {
		s.pauseN = min(2*s.pauseN, flmDraftPauseMax)
	}
	s.pause, s.cycles, s.rate = s.pauseN, 0, 0
}

// checkCost is what a check of drafts costs in decode steps, as last measured (a check's cost
// grows with the position faster than a step's: the attention reads the keys once per two rows);
// before both were: FastFlowLM's on the 4B, 93 + 7.95 ms against 49 + 1.26 ms per 1000 positions
// (a check with its drafter's) less the drafter's.
func (s *flmSession) checkCost() float64 {
	if s.check > 0 && s.step > 0 {
		return float64(s.check) / float64(s.step)
	}
	k := float64(s.m.Pos()) / 1000
	return (78 + 7.95*k) / (49 + 1.26*k)
}

// StepTokens runs one token as a decode step, more on the prefill overlay's passes (a few as
// decode steps where those cost less).
func (s *flmSession) StepTokens(toks []int32) ([]float32, error) {
	if s.m.Pos()+len(toks) > s.context {
		return nil, fmt.Errorf("%w: %d tokens past %d, the cache holds %d", ErrContext, len(toks), s.m.Pos(), s.context)
	}
	if !s.media && slices.ContainsFunc(toks, func(t int32) bool { return t < 0 }) {
		return nil, errors.New("chat: the overlay's model reads no images")
	}
	ctx := context.Background()
	t0 := time.Now()
	var logits []float32
	var err error
	switch {
	case len(toks) == 1:
		logits, err = s.m.Step(ctx, toks[0])
		s.step = time.Since(t0)
	case s.step > 0 && s.pass > 0 && time.Duration(len(toks))*s.step < s.pass:
		for _, t := range toks {
			if logits, err = s.m.Step(ctx, t); err != nil {
				break
			}
		}
	default:
		// a prompt: a new answer, the drafter is tried again (its next pause as long as the last's:
		// a conversation's answers are alike)
		s.cycles, s.rate, s.pause = 0, 0, 0
		logits, err = s.m.Prompt(ctx, toks)
		if d := time.Since(t0); s.pass == 0 || d < s.pass {
			s.pass = d
		}
	}
	if err == nil && notNumbers(logits) {
		// the state is lost: the engine resets the session on the error
		err = fmt.Errorf("%w at position %d", chatwire.ErrState, s.m.Pos())
	}
	return logits, err
}

// notNumbers reports whether logits hold a NaN or an infinity.
func notNumbers(logits []float32) bool {
	for _, x := range logits {
		if x != x || x > math.MaxFloat32 || x < -math.MaxFloat32 {
			return true
		}
	}
	return false
}

// flmModel is what the engine closes of the overlays' model.
type flmModel struct{ m *flmdec.F35 }

func (f *flmModel) Close() { f.m.Close() }

// loadFLM35 loads a dense Qwen3.5-4B's export for AMD FastFlowLM's Qwen3.5-4B overlays
// (flmdec.F35File) at c.IRON.
func loadFLM35(ctx context.Context, c Config, ex flmdec.F35Export) (*Engine, error) {
	logf := func(format string, args ...any) {
		if c.Log != nil {
			fmt.Fprintf(c.Log, format+"\n", args...)
		}
	}
	name := c.Name
	if name == "" {
		name = strings.TrimSuffix(filepath.Base(c.IRON), ".amd-npu2")
	}
	logf("loading %s onto AMD's NPU (AMD FastFlowLM's Qwen3.5-4B overlays)", shortPath(c.IRON))
	if err := llm.LockNPU(ctx); err != nil {
		return nil, err
	}
	dev, err := bonsaiai.Open(ctx, bonsaiai.WithVendor(bonsaiai.VendorAMD))
	if err != nil {
		return nil, err
	}
	m, err := flmdec.OpenF35(ctx, dev, c.IRON, 0)
	if err != nil {
		dev.Close()
		return nil, err
	}
	fm := &flmModel{m: m}
	e := &Engine{Stops: map[int32]bool{}, emb: map[int32][]float32{}, nextID: -1, log: c.Log, dev: dev,
		idle: c.Idle, devName: llm.DeviceName(dev), flm: fm}
	e.Name = name
	arch := "qwen35"
	if qwen36Template(c.IRON) {
		arch = "qwen36"
	}
	if e.Template, err = TemplateFor(arch); err != nil {
		e.Close()
		return nil, err
	}
	tok := c.Tokenizer
	if tok == "" {
		tok = filepath.Join(c.IRON, "tokenizer.json")
	}
	if e.Tok, err = tokenizer.Load(tok); err != nil {
		e.Close()
		return nil, err
	}
	for _, t := range e.Template.Stops() {
		if id, ok := e.Tok.ID(t); ok {
			e.Stops[id] = true
		}
	}
	e.turnStart = -1
	if id, ok := e.Tok.ID("<|im_start|>"); ok {
		e.turnStart = id
	}
	e.turnEnd = -1
	if ids := e.Tok.Encode("\n"); len(ids) == 1 {
		e.turnEnd = ids[0]
	}
	e.markTurns = true // its recurrent states go back only to marks
	e.sess = &flmSession{m: fm.m, context: ex.Context}
	if c.PromptDir != "" {
		var sizes []int64
		files, _ := filepath.Glob(filepath.Join(c.IRON, "f35*.bin"))
		for _, f := range files {
			if fi, err := os.Stat(f); err == nil {
				sizes = append(sizes, fi.Size())
			}
		}
		slices.Sort(sizes)
		dir := filepath.Join(c.PromptDir, storeKey(name, []string{filepath.Join(c.IRON, flmdec.F35File)}, sizes))
		if e.store, err = openStore(dir); err != nil {
			logf("prompt store: %v (prompts will not be kept)", err)
			e.store = nil
		} else {
			logf("prompt store: %s, %d prompts kept", dir, len(e.store.entries))
		}
	}
	if fm.m.VerErr != nil {
		logf("no check of drafts: %v", fm.m.VerErr)
	}
	if d := e.Draft(); d > 0 {
		fs := e.sess.(*flmSession)
		how := ""
		// the export's drafter (draft/), or the one BONSAIAI_DEV=flm.drafter=DIR names (=0: none)
		switch dir := devenv.Value("flm.drafter"); {
		case fm.m.DraftErr != nil:
			logf("no DFlash2 drafter: %v", fm.m.DraftErr)
		case dir != "" && dir != "0" && !fm.m.HasDrafter():
			if err := fm.m.UseDrafter(dir); err != nil {
				logf("no DFlash2 drafter: %v", err)
			}
		}
		if fm.m.HasDrafter() && devenv.Value("flm.drafter") != "0" {
			fs.drafter = true
			how = " (the DFlash2 drafter's blocks, or the prompt's)"
		}
		if fs.drafter {
			e.drafter = fs.draft
		} else {
			// drafts from the prompt and the answer, only those that pay: a check costs more than a step
			e.drafter = LookupDraft
			e.policy = newDraftPolicy()
			e.policy.cost = fs.checkCost
		}
		logf("ready: context %d tokens, up to %d tokens per call, drafts of %d checked per call%s (Powered by FastFlowLM)", e.Context(), e.sess.Q(), d, how)
	} else {
		logf("ready: context %d tokens, up to %d tokens per call (Powered by FastFlowLM)", e.Context(), e.sess.Q())
	}
	return e, nil
}
