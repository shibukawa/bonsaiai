package chat

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"time"

	devenv "github.com/shibukawa/bonsaiai/internal/dev"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/decode"
	"github.com/shibukawa/bonsaiai/internal/llm/experts"
	"github.com/shibukawa/bonsaiai/internal/llm/iron"
	"github.com/shibukawa/bonsaiai/internal/tokenizer"
	"github.com/shibukawa/bonsaiai/internal/vecops"
)

// ironSession is the sequence of a model IRON compiled for AMD's NPU (internal/llm/iron). The
// model embeds the tokens itself and its state is its KV caches, written by position, and for a
// model with recurrent layers (LFM3's short convolutions) their states, a slot per prompt-chunk
// boundary: a mark holds the slot its position reads (iron.Model.StateAt), so going back to it
// is setting the position and writing that slot back. The rows of the positions
// (iron.Model.ExportRows) and a mark's slot are the whole sequence, which Save copies and the
// prompt store keeps. Models with ring caches are not loaded.
type ironSession struct {
	m   *iron.Model
	pos int
	// media finds the image or clip of a negative id (Engine.media); placed is the first id of
	// the media whose soft tokens each tower last left on the device, by placeholder token.
	media  func(t int32) (*encoded, int, bool)
	placed map[int32]int32
	// step is the last decode step's time and chunk the shortest prompt chunk's: a few tokens
	// run as decode steps when they cost less than a chunk (Qwen3.6's chunk takes 2.2 s however
	// short, a step 0.17 s), once both have been seen.
	step, chunk time.Duration
	// the MTP layer's drafts (mtpDraft): the positions of the last call whose streams it left for
	// the MTP layer (rows 0 .. n-1 from start; n 0: none), and its own position 0 (-1: not begun)
	mtpStart, mtpN, mtpBase int
	mtpOff                  bool    // an error turned it off
	mtpMin                  float64 // the least probability of its guess a draft is checked at
	mtpVocab                []int32 // the tokens of its logits (the export's draft-vocab.json), nil: all
}

var _ session = (*ironSession)(nil)

func (s *ironSession) Q() int { return s.m.Manifest.Config.PrefillChunk }

// Qs: the check of drafts' rows first when the export has it (iron_export_lm.py --verify), so
// that a generation checks that many less one drafts a call (Engine.Draft); else the decode
// step's 1. BONSAIAI_DEV=iron.drafts=0 leaves the check unused.
func (s *ironSession) Qs() []int {
	if r := s.m.VerifyRows(); r > 1 && !devenv.IsOff("iron.drafts") {
		return []int{r, s.Q()}
	}
	return []int{1, s.Q()}
}
func (s *ironSession) Cache() int {
	return s.m.Manifest.Config.MaxSeqLen
}
func (s *ironSession) Pos() int { return s.pos }

// Stateless: an export whose state is the KV caches written by position (Restartable) goes back
// to any position.
func (s *ironSession) Stateless() bool { return s.m.Manifest.Restartable }

// RewindPoint: a restartable export goes back to n itself. One with recurrent states goes back
// to the last prompt-chunk boundary at or before n without a mark taken there: a call ends
// within the chunk it starts in, and the boundary's slot holds the state after the positions
// before it until they are run again (iron.Model.StateAt), so the sequence in the cache has it.
// Its prompt calls are a chunk each, so going back to the boundary reads in as many calls as
// going back to a mark inside the chunk would.
// boundaryChunk is the prompt chunk whose boundaries a model with recurrent states goes back to
// by itself (RewindPoint), 0 for none: its states' slots must be the prompt calls' chunks.
func (s *ironSession) boundaryChunk() int {
	c := s.m.Manifest.Config.PrefillChunk
	if c <= 0 || s.m.Manifest.Restartable || len(s.m.Manifest.Checkpoints) == 0 {
		return 0
	}
	for _, cp := range s.m.Manifest.Checkpoints {
		if cp.Chunk != c {
			return 0 // slots of another size than the prompt calls'
		}
	}
	return c
}

func (s *ironSession) RewindPoint(n int) *decode.Mark {
	if n <= 0 || n > s.pos {
		return nil
	}
	if s.Stateless() {
		return decode.NewMark(n, nil)
	}
	c := s.boundaryChunk()
	if c == 0 || n < c {
		return nil
	}
	b := n / c * c
	state, err := s.m.StateAt(b)
	if err != nil {
		return nil
	}
	return decode.NewMark(b, map[string][]byte{savedState: state})
}
func (s *ironSession) Reset() { s.pos, s.mtpN, s.mtpBase = 0, 0, -1 }

// savedRows is the key of a saved sequence's rows in its mark's buffers, savedState that of the
// recurrent states' slot at its position.
const (
	savedRows  = "iron-rows"
	savedState = "iron-state"
)

// Mark is the position, with the recurrent states' slot there for a model that has them.
func (s *ironSession) Mark() *decode.Mark {
	if len(s.m.Manifest.Checkpoints) == 0 {
		return decode.NewMark(s.pos, nil)
	}
	state, err := s.m.StateAt(s.pos)
	if err != nil {
		return decode.NewMark(0, nil) // a mark at the start, which needs no state
	}
	return decode.NewMark(s.pos, map[string][]byte{savedState: state})
}

// Save copies the rows of the whole sequence (18 KiB a token for Gemma 4 E2B) and its mark.
func (s *ironSession) Save() *decode.Mark {
	rows, err := s.m.ExportRows(0, s.pos)
	if err != nil {
		return nil
	}
	m := s.Mark()
	bufs := map[string][]byte{savedRows: rows}
	if st, ok := m.Bufs()[savedState]; ok {
		bufs[savedState] = st
	}
	return decode.NewMark(m.Pos(), bufs)
}

// Rewind goes back to a mark of this sequence, or brings back a saved one.
func (s *ironSession) Rewind(m *decode.Mark) {
	s.mtpN = 0 // the MTP layer's rows are of the calls before
	if err := s.restore(m); err != nil {
		s.pos = 0 // the next prompt is read from the start
		return
	}
	s.pos = m.Pos()
}

// restore writes back what a mark holds: the rows of a saved sequence, the recurrent states'
// slot of a model with them. A mark of such a model past the start without its slot is refused.
func (s *ironSession) restore(m *decode.Mark) error {
	if rows, ok := m.Bufs()[savedRows]; ok {
		if err := s.m.ImportRows(0, rows); err != nil {
			return err
		}
	}
	if len(s.m.Manifest.Checkpoints) == 0 || m.Pos() == 0 {
		return nil
	}
	state, ok := m.Bufs()[savedState]
	if !ok {
		return fmt.Errorf("chat: a mark at %d without the recurrent states", m.Pos())
	}
	return s.m.SetStateAt(m.Pos(), state)
}

func (s *ironSession) RowBytes() int { return s.m.RowBytes() }

func (s *ironSession) RowFormat() (string, int) { return s.m.RowFormat() }

func (s *ironSession) ExportRows(from, to int) ([]byte, error) {
	if to > s.pos {
		return nil, fmt.Errorf("chat: rows to %d of a sequence of %d", to, s.pos)
	}
	return s.m.ExportRows(from, to)
}

var _ rowSource = (*ironSession)(nil)

func (s *ironSession) Migrate(decode.Program) error {
	return errors.New("chat: an IRON model has one cache")
}
func (s *ironSession) Add(decode.Program) error {
	return errors.New("chat: an IRON model has one cache")
}

// Resume brings an empty sequence to a point of the prompt store: the rows of the positions
// before the mark.
func (s *ironSession) Resume(rows []byte, m *decode.Mark) error {
	s.mtpN = 0
	rb := s.m.RowBytes()
	if rb == 0 || len(rows) != m.Pos()*rb {
		return fmt.Errorf("chat: %d bytes of rows for a mark at %d (%d a row)", len(rows), m.Pos(), rb)
	}
	if err := s.m.ImportRows(0, rows); err != nil {
		return err
	}
	if err := s.restore(m); err != nil {
		return err
	}
	s.pos = m.Pos()
	return nil
}

func (s *ironSession) Step([][]float32) ([]float32, error) {
	return nil, errors.New("chat: an IRON model reads token ids, not embeddings")
}

func (s *ironSession) Speculate([][]float32, func(func(int) []float32) int) ([]float32, int, error) {
	return nil, 0, errors.New("chat: an IRON model reads token ids, not embeddings")
}

// SpeculateTokens checks toks (the next token, then drafts) in one call of the version checking
// drafts (iron.Model.Verify), padded to its rows with the last token (rows past the drafts are
// never read, and Keep drops their states), and keeps the rows accept says. A token without
// drafts, or a check that would cross a prompt-chunk boundary (the recurrent states' slot is a
// chunk's), runs decode steps instead, one for each row accept reads.
func (s *ironSession) SpeculateTokens(toks []int32, accept func(row func(i int) []float32) int) ([]float32, int, error) {
	ctx := context.Background()
	R := s.m.VerifyRows()
	C := s.m.Manifest.Config.PrefillChunk
	if len(toks) == 0 || len(toks) > R {
		return nil, 0, fmt.Errorf("chat: %d tokens to check, a check takes 1 to %d", len(toks), R)
	}
	if s.pos+R > s.Cache() {
		return nil, 0, fmt.Errorf("%w: %d tokens past %d, the cache holds %d", ErrContext, R, s.pos, s.Cache())
	}
	if slices.ContainsFunc(toks, func(t int32) bool { return t < 0 }) {
		return nil, 0, errors.New("chat: drafts of an image's soft tokens")
	}
	// a token without drafts, or a check that would cross a prompt-chunk boundary: decode steps.
	// (Qwen4's check of 2 rows costs 1.5 steps: a draft-less call on it would only be slower.)
	if len(toks) == 1 || len(s.m.Manifest.Checkpoints) > 0 && s.pos%C+R > C {
		var rows [][]float32
		var err error
		row := func(i int) []float32 {
			for len(rows) <= i && err == nil {
				var l []float32
				if l, err = s.m.Step(ctx, toks[len(rows)], s.pos+len(rows)); err == nil {
					rows = append(rows, l)
				}
			}
			if err != nil {
				return make([]float32, s.m.Manifest.Config.VocabSize)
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
		s.mtpStart, s.mtpN = s.pos+kept-1, 1 // the last step's row
		s.pos += kept
		return rows[kept-1], kept, nil
	}
	ids := slices.Clone(toks)
	for len(ids) < R {
		ids = append(ids, toks[len(toks)-1])
	}
	logits, err := s.m.Verify(ctx, ids, s.pos)
	if err != nil {
		return nil, 0, err
	}
	kept := accept(func(i int) []float32 { return logits[i] })
	if kept < 1 || kept > len(toks) {
		return nil, 0, fmt.Errorf("chat: %d rows kept of %d checked", kept, len(toks))
	}
	if err := s.m.Keep(s.pos, kept); err != nil {
		return nil, 0, err
	}
	s.mtpStart, s.mtpN = s.pos, kept // the check's rows' streams, for the MTP layer
	s.pos += kept
	return logits[kept-1], kept, nil
}

// StepTokens runs one token on the decode step, more on the prompt chunk; a piece holding an
// image's or a clip's soft tokens (negative ids) runs on the placed prompt chunk.
func (s *ironSession) StepTokens(toks []int32) ([]float32, error) {
	if s.pos+len(toks) > s.Cache() {
		return nil, fmt.Errorf("%w: %d tokens past %d, the cache holds %d", ErrContext, len(toks), s.pos, s.Cache())
	}
	if slices.ContainsFunc(toks, func(t int32) bool { return t < 0 }) {
		return s.stepMedia(toks)
	}
	var logits []float32
	var err error
	t0 := time.Now()
	switch {
	case len(toks) == 1:
		logits, err = s.m.Step(context.Background(), toks[0], s.pos)
		s.step = time.Since(t0)
	case s.step > 0 && s.chunk > 0 && time.Duration(len(toks))*s.step < s.chunk:
		for i, t := range toks {
			if logits, err = s.m.Step(context.Background(), t, s.pos+i); err != nil {
				break
			}
		}
	default:
		logits, err = s.m.Prompt(context.Background(), toks, s.pos)
		if d := time.Since(t0); s.chunk == 0 || d < s.chunk {
			s.chunk = d
		}
	}
	if err != nil {
		return nil, err
	}
	s.pos += len(toks)
	s.mtpStart, s.mtpN = s.pos-1, 1 // a decode step's row, or a prompt chunk's last
	return logits, nil
}

// HiddenBuffer is the state of an export whose head writes its final norm's output, the last
// row's of each call (tools/amd/iron_lfm3.py --speech-hidden): LFM3-Audio's and LFM3-Omni's,
// whose depth decoder reads it for their speech.
const HiddenBuffer = "bonsaiai_hidden"

// Hidden is the final hidden state the last call left (HiddenBuffer), nil when the export writes
// none. Every version writes it at the same place of the scratch: the decode step's is read.
func (s *ironSession) Hidden() []float32 {
	p, ok := s.m.Buffers("decode")[HiddenBuffer]
	if !ok {
		return nil
	}
	b, _, err := s.m.Buffer("decode", HiddenBuffer)
	if err != nil || len(b) < int(p.Bytes) {
		return nil
	}
	h := make([]float32, p.Bytes/2)
	vecops.BF16ToF32(h, b[:p.Bytes])
	return h
}

// StepRow runs the decode step on a row of the model's width in place of a token's embedding
// (iron.Model.StepRow: an export with the embeddings on the host): the speech's frame fed back.
func (s *ironSession) StepRow(row []float32) ([]float32, error) {
	if s.pos+1 > s.Cache() {
		return nil, fmt.Errorf("%w: a row past %d, the cache holds %d", ErrContext, s.pos, s.Cache())
	}
	b := make([]byte, 2*len(row))
	for i, x := range row {
		// bf16 to the nearest even (a NaN stays one)
		bits := math.Float32bits(x)
		h := uint16((bits + 0x7fff + (bits>>16)&1) >> 16)
		if bits&0x7fffffff > 0x7f800000 {
			h = uint16(bits>>16) | 0x40
		}
		b[2*i], b[2*i+1] = byte(h), byte(h>>8)
	}
	logits, err := s.m.StepRow(context.Background(), b, s.pos)
	if err != nil {
		return nil, err
	}
	s.pos++
	s.mtpStart, s.mtpN = s.pos-1, 1
	return logits, nil
}

// mtpMinProb is the MTP layer's least probability of its guess for a draft to be checked: none
// by default. Qwen4 at its default temperature (a 200-token answer, Japanese prose / Go code): none
// 6.3 / 7.4 tokens/s, 0.5 5.8 / 7.0, 0.75 5.6 / 6.8. The probability told the drafts kept little
// better (64 % of those checked, 65 % at 0.5), and a step left out of a check runs the decode step,
// whose runs the check's (62 MB of control code) put out of the device heap.
const mtpMinProb = 0.0

// mtpDraft guesses the token after seq (the tokens fed and the one just picked) with the MTP layer
// (iron.Model.MTP) on the last call's rows, the prompt's guess where that agrees with it and goes
// further (LookupDraft). Its positions are its own from the first it read (mtpBase), begun again
// where the session went back before them.
func (s *ironSession) mtpDraft(seq []int32, k int) []int32 {
	look := LookupDraft(seq, k)
	n, start := s.mtpN, s.mtpStart
	s.mtpN = 0
	R := s.m.MTPRows()
	if s.mtpOff || k < 1 || n < 1 || n > R || len(seq) != start+n+1 || start+n != s.pos {
		return look
	}
	if s.mtpBase < 0 || start < s.mtpBase || start-s.mtpBase+R > s.m.MTPCache() {
		s.mtpBase = start
	}
	ids := slices.Clone(seq[start+1 : start+n+1])
	for len(ids) < R {
		ids = append(ids, ids[len(ids)-1])
	}
	rows, err := s.m.MTP(context.Background(), ids, start-s.mtpBase)
	if err != nil {
		s.mtpOff = true
		return look
	}
	row := rows[n-1]
	i := argmax(row)
	d := i
	if s.mtpVocab != nil {
		if int(i) >= len(s.mtpVocab) {
			s.mtpOff = true
			return look
		}
		d = s.mtpVocab[i]
	}
	if len(look) > 1 && look[0] == d {
		return look
	}
	// a check costs about 1.6 decode steps (Qwen4): a draft pays when it is kept more often than
	// about 0.6; BONSAIAI_DEV=iron.mtp.min leaves out those the MTP layer gives less (mtpMinProb)
	if p := topProb(row, i); p < s.mtpMin {
		return look
	}
	return []int32{d}
}

// topProb is the softmax probability of logits[i].
func topProb(logits []float32, i int32) float64 {
	top := float64(logits[i])
	var sum float64
	for _, v := range logits {
		sum += math.Exp(float64(v) - top)
	}
	return 1 / sum
}

// mediaPiece is the first piece of toks that the placed prompt chunk runs at once: up to a second
// image or a second clip, or up to the same one again (an image sent twice; a video's still frames,
// the same picture), whose soft tokens are not the next rows of the run before them; the image
// and the clip of the piece, and the row each starts at. A placed chunk reads each placeholder's
// rows from before on, one after another, so a piece must hold one run of each.
func mediaPiece(toks []int32, media func(int32) (*encoded, int, bool)) (n int, cur [2]*encoded, from [2]int, err error) {
	var next [2]int // the row the run of each goes on with
	for n < len(toks) {
		t := toks[n]
		if t < 0 {
			im, r, ok := media(t)
			if !ok {
				return 0, cur, from, fmt.Errorf("%w: an image of the prompt is no longer kept; send the request again", ErrImage)
			}
			k := 0
			if im.audio {
				k = 1
			}
			switch {
			case cur[k] == nil:
				cur[k], from[k], next[k] = im, r, r+1
			case cur[k] == im && r == next[k]:
				next[k]++
			default:
				return n, cur, from, nil
			}
		}
		n++
	}
	return n, cur, from, nil
}

// stepMedia runs tokens holding soft tokens, in pieces of at most one image and one clip: each
// tower leaves one media's soft tokens on the device at a time, and a placed chunk reads the
// run of each from before, its place in the media's run (IRON's Merge).
func (s *ironSession) stepMedia(toks []int32) ([]float32, error) {
	mm := s.m.Manifest.Multimodal
	if mm == nil || s.media == nil {
		return nil, fmt.Errorf("%w: this model reads no images", ErrImage)
	}
	var logits []float32
	for len(toks) > 0 {
		n, cur, from, err := mediaPiece(toks, s.media)
		if err != nil {
			return nil, err
		}
		ids := make([]int32, n)
		for i, t := range toks[:n] {
			ids[i] = t
			if t < 0 {
				if im, _, _ := s.media(t); im.audio {
					ids[i] = mm.AudioToken
				} else {
					ids[i] = mm.ImageToken
				}
			}
		}
		for k, im := range cur {
			if im == nil {
				continue
			}
			token := mm.ImageToken
			if im.audio {
				token = mm.AudioToken
			}
			if s.placed[token] == im.first {
				continue
			}
			var err error
			if im.audio {
				_, err = s.m.RunAudio(context.Background(), im.clip)
			} else {
				_, err = s.m.RunVision(context.Background(), im.img)
			}
			if err != nil {
				return nil, err
			}
			s.placed[token] = im.first
			_ = k
		}
		before := make([]int32, len(mm.Placeholders))
		for i, p := range mm.Placeholders {
			switch {
			case p == mm.ImageToken && cur[0] != nil:
				before[i] = int32(from[0])
			case p == mm.AudioToken && cur[1] != nil:
				before[i] = int32(from[1])
			}
		}
		if logits, err = s.m.PromptPlaced(context.Background(), ids, s.pos, before); err != nil {
			return nil, err
		}
		s.pos += n
		toks = toks[n:]
	}
	return logits, nil
}

// archOf is the chat format of an IRON model by its class.
func archOf(model string) (string, error) {
	switch model {
	case "Gemma4":
		return "gemma4", nil
	case "Lfm3", "Lfm3Vl", "Lfm3Audio", "Lfm3Omni":
		return "lfm3", nil
	case "Plamo3":
		return "plamo3", nil
	case "Qwen35", "Qwen35Moe":
		return "qwen35", nil
	case "Qwen4Moe":
		return "qwen4moe", nil
	case "GptOss":
		return "gptoss", nil
	case "Qwen3":
		return "qwen3", nil
	case "Qwen2":
		return "qwen2", nil
	}
	return "", fmt.Errorf("chat: no chat format for the IRON model %s", model)
}

// qwen36Template reports whether an export's chat_template.jinja is Qwen3.6's (it has
// preserve_thinking), which the model's class does not tell from Qwen3.5's.
func qwen36Template(dir string) bool {
	b, err := os.ReadFile(filepath.Join(dir, "chat_template.jinja"))
	return err == nil && bytes.Contains(b, []byte("preserve_thinking"))
}

// loadIRON loads a model IRON compiled for AMD's NPU (Config.IRON).
func loadIRON(ctx context.Context, c Config) (*Engine, error) {
	logf := func(format string, args ...any) {
		if c.Log != nil {
			fmt.Fprintf(c.Log, format+"\n", args...)
		}
	}
	name := c.Name
	if name == "" {
		name, _, _ = strings.Cut(filepath.Base(c.IRON), ".amd-npu") // .amd-npu2, .amd-npu1
	}
	logf("loading %s onto AMD's NPU", shortPath(c.IRON))
	if err := llm.LockNPU(ctx); err != nil { // one process's chat model on the NPU at a time
		return nil, err
	}
	dev, err := bonsaiai.Open(ctx, bonsaiai.WithVendor(bonsaiai.VendorAMD))
	if err != nil {
		return nil, err
	}
	iron.ShareExport(c.IRON, func(f string, a ...any) { logf("  "+f, a...) })
	m, err := iron.Open(ctx, dev, c.IRON, func(f string, a ...any) { logf("  "+f, a...) })
	if err != nil {
		dev.Close()
		return nil, err
	}
	if !m.Resumable() {
		m.Close()
		dev.Close()
		return nil, fmt.Errorf("chat: %s has ring caches (or is an export from before recurrent states were listed), which the chat engine cannot go back in; export it again, with a prompt chunk that keeps every cache whole (a chunk of 1024 or more at 4096 tokens)", c.IRON)
	}
	e := &Engine{Stops: map[int32]bool{}, emb: map[int32][]float32{}, nextID: -1, log: c.Log, dev: dev, ir: m,
		idle: c.Idle, devName: llm.DeviceName(dev)}
	e.Name = name
	fail := func(err error) (*Engine, error) {
		e.Close()
		return nil, err
	}
	// rows the host computes from the tokens (Qwen4's n-gram embedding): its table, and the
	// sequence's tokens for those the model has not run itself (a prompt restored from the store)
	if err := OpenIronContextRows(m, c.IRON); err != nil {
		return fail(err)
	}
	m.History = func() []int32 { return e.cur.fed }
	// the sparse attention's keys and values on the host (Qwen4): models.yaml's kv (the variant's,
	// or BONSAIAI_DEV's kv=), else by the machine's memory: bf16 from 48 GB, int8 from 24, int4 below
	m.KVFormat = ironKV(kvFormat(c.KV))
	// the marks' recurrent states in bf16 where the keys and values are rounded too (under 48 GB)
	m.StateBF16 = m.KVFormat != iron.KVBF16
	// the decode steps on AMD FastFlowLM's overlay where the export holds its files (its experts
	// in the overlay's units: model-recipes.yaml's finish flm). Powered by FastFlowLM
	// (https://github.com/ROCm/FastFlowLM).
	if ok, err := m.OpenFLM(ctx); err != nil {
		return fail(err)
	} else if ok {
		logf("  decode steps on AMD FastFlowLM's overlay")
	}
	// a mixture of experts with fewer places than experts: the core experts and this
	// application's most used in them first (experts.Placement, as the Mac's wired experts)
	if err := m.PlaceExperts(c.Experts); err != nil {
		return fail(err)
	}
	// the experts a mixture of experts runs, counted as the host's experts count them
	// (experts.Placement.Usage, BONSAIAI_DEV=moe.usage=FILE): the same files and tools
	if L, E := m.ExpertsShape(); L > 0 {
		dbg, _ := experts.DebugOpt("usage")
		for _, p := range []string{c.Experts.Usage, dbg} {
			if p != "" {
				e.irUsageTo = append(e.irUsageTo, p)
			}
		}
		if len(e.irUsageTo) > 0 {
			e.irUsage = experts.NewUsage(L, E)
			if err := m.CountExperts(e.irUsage); err != nil {
				return fail(err)
			}
		}
	}
	arch, err := archOf(m.Manifest.Model)
	if err != nil {
		return fail(err)
	}
	if arch == "qwen35" && qwen36Template(c.IRON) {
		arch = "qwen36"
	}
	if e.Template, err = TemplateFor(arch); err != nil {
		return fail(err)
	}
	tok := c.Tokenizer
	if tok == "" {
		tok = filepath.Join(c.IRON, "tokenizer.json")
		if !tokenizer.Exists(tok) {
			if jsonl := filepath.Join(c.IRON, "tokenizer.jsonl"); tokenizer.Exists(jsonl) { // PLaMo's
				tok = jsonl
			}
		}
	}
	if e.Tok, err = tokenizer.Load(tok); err != nil {
		return fail(err)
	}
	for _, t := range e.Template.Stops() {
		if id, ok := e.Tok.ID(t); ok {
			e.Stops[id] = true
		}
	}
	e.turnStart = -1
	for _, t := range []string{"<|im_start|>", "<start_of_turn>", "<|start|>"} {
		if id, ok := e.Tok.ID(t); ok {
			e.turnStart = id
			break
		}
	}
	e.turnEnd = -1
	if ids := e.Tok.Encode("\n"); len(ids) == 1 {
		e.turnEnd = ids[0]
	}
	e.markTurns = len(m.Manifest.Checkpoints) > 0 && !m.Manifest.Restartable
	e.sess = &ironSession{m: m, media: e.media, placed: map[int32]int32{}}
	if c.PromptDir != "" {
		var sizes []int64
		for _, b := range m.Manifest.Banks {
			sizes = append(sizes, int64(b.Bytes))
		}
		slices.Sort(sizes)
		dir := filepath.Join(c.PromptDir, storeKey(name, []string{filepath.Join(c.IRON, "manifest.json")}, sizes))
		if e.store, err = openStore(dir); err != nil {
			logf("prompt store: %v (prompts will not be kept)", err)
			e.store = nil
		} else {
			logf("prompt store: %s, %d prompts kept", dir, len(e.store.entries))
		}
	}
	if d := e.Draft(); d > 0 {
		// the export checks drafts (iron_export_lm.py --verify): from the prompt and the answer
		// and only the drafts that pay: this check costs more than a decode step
		e.drafter = LookupDraft
		e.policy = newDraftPolicy()
		how := ""
		if s, ok := e.sess.(*ironSession); ok && m.MTPRows() > 0 && !devenv.IsOff("iron.mtp") {
			// the MTP layer's draft every call (BONSAIAI_DEV=iron.mtp=0: the prompt's alone)
			s.mtpBase, s.mtpMin = -1, mtpMinProb
			if b, err := os.ReadFile(filepath.Join(c.IRON, draftVocabFile)); err == nil {
				// its head on a part of the vocabulary (tools/amd/iron_qwen4.py's draft_vocab)
				if err := json.Unmarshal(b, &s.mtpVocab); err != nil {
					e.Close()
					return nil, fmt.Errorf("chat: %s: %w", draftVocabFile, err)
				}
			}
			if v, err := strconv.ParseFloat(devenv.Value("iron.mtp.min"), 64); err == nil {
				s.mtpMin = v
			}
			e.drafter, e.policy = s.mtpDraft, nil
			how = " (the multi-token prediction layer's, or the prompt's)"
		}
		logf("ready: context %d tokens, up to %d tokens per call, drafts of %d checked per call%s", e.Context(), e.sess.Q(), d, how)
	} else {
		logf("ready: context %d tokens, up to %d tokens per call", e.Context(), e.sess.Q())
	}
	e.touch() // released after Config.Idle even when no request comes
	return e, nil
}

// irMultimodal is the multimodal settings of an IRON model with towers, or nil.
func (e *Engine) irMultimodal() *iron.Multimodal {
	if e.ir == nil || !(e.ir.HasVision() || e.ir.HasAudio()) {
		return nil
	}
	return e.ir.Manifest.Multimodal
}

// shortPath is path with the home directory written ~ (for the logs).
func shortPath(path string) string {
	home, err := os.UserHomeDir()
	if err != nil || home == "" {
		return path
	}
	if rel, err := filepath.Rel(home, path); err == nil && rel != "." && !strings.HasPrefix(rel, "..") {
		return filepath.Join("~", rel)
	}
	return path
}

// ironKV is an IRON export's format of the sparse attention's keys and values for f (Config.KV):
// f16 is the device's bf16; none (KVChunks) the machine's memory's (iron.KVFormatFor).
func ironKV(f decode.KVFormat) iron.KVFormat {
	switch f {
	case decode.KVF16:
		return iron.KVBF16
	case decode.KVInt8:
		return iron.KVInt8
	case decode.KVInt4:
		return iron.KVInt4
	}
	return iron.KVFormatFor(MachineMemory())
}
