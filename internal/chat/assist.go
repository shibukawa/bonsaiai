package chat

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"path/filepath"
	"slices"
	"sync"
	"time"

	bonsaiai "github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/llm/chain"
	"github.com/shibukawa/bonsaiai/internal/llm/decode"
	"github.com/shibukawa/bonsaiai/internal/llm/dflash2"
	g4arch "github.com/shibukawa/bonsaiai/internal/llm/gemma4"
	"github.com/shibukawa/bonsaiai/internal/safetensors"
)

// An assistant drafts with Gemma 4's multi-token prediction drafter (internal/llm/gemma4's
// Assistant, google/gemma-4-E2B-it-assistant): a step of its program reads the target's
// embedding of a token beside a hidden state, attends over the target's keys and values of its
// source layers (the last sliding and full layers before the target's shared ones), and gives
// the next token from its centroids and the next hidden state. A round's first step reads the
// token just picked beside the target's final hidden state after the one before it (the target's
// h, Arch param hidden-out); the steps after it the draft before and the step's own hidden state,
// at the same position (transformers' SinglePositionMultiTokenCandidateGenerator).
//
// The target's keys and values are copied into the program's inputs as the target writes them
// (decode.Session.CacheRow): the sliding layer's at position mod its window, the full layer's at
// position mod the program's cache (assistCache: a longer conversation is seen by its last
// positions). Its export holds the program, the drafter's config.json (drafterConfigFile) and
// assistantFile.

// assistantFile is the drafter's embedding table (bf16, its tied output layer, which scores the
// tokens of the clusters) and its clusters' tokens (masked_embedding.token_ordering, int64) in its
// export.
const assistantFile = "assistant.safetensors"

// assistCache is the positions of the target's full layer the program sees, the last of them: a
// step 0.72 ms over 2048, 1.43 over 8192, off the Neural Engine at 16384 (M3, gemma4's
// TestBenchAssistant); in the chat a step took 1.12-1.26 ms over 8192. As the DFlash2 drafters'
// ring, 2048: only the drafts of a longer conversation see less of it.
const assistCache = 2048

type assistDrafter struct {
	e  *Engine
	a  *g4arch.Assistant
	tc *g4arch.Config // the target's
	ch *chain.Chain
	p  decode.Program
	f  *safetensors.File

	embed []byte  // the drafter's embedding table, bf16 vocab x hidden
	order []int64 // the clusters' tokens, num_centroids x vocab/num_centroids

	// the target's final hidden state after position hAt (h of hidden-out), the first step's
	h   []float32
	hAt int
	// slots: by layer type, the position each slot of the program's keys and values holds (-1
	// none); copied: the positions copied, [0, copied)
	slots  map[string][]int
	copied int
	scale  float32 // the target's embedding scale, sqrt(hidden)
	fail   bool
	stats  struct {
		Rounds, Steps int
		Time          time.Duration
		// the program's runs (Run), the host's picks of a token (Pick), the copies of the
		// target's keys and values (Sync)
		Run, Pick, Sync time.Duration
	}
}

// loadAssist opens the assistant whose program (in its export) is prog for e, whose model is
// Gemma 4.
func loadAssist(ctx context.Context, e *Engine, prog string) (*assistDrafter, error) {
	dir := filepath.Dir(prog)
	s, err := loadDFlashConfig(filepath.Join(dir, drafterConfigFile))
	if err != nil {
		return nil, err
	}
	if s.a4 == nil {
		return nil, fmt.Errorf("chat: %s is not a Gemma 4 assistant's export", dir)
	}
	tc, ok := e.model.(*g4arch.Config)
	if !ok {
		return nil, fmt.Errorf("chat: a Gemma 4 assistant drafts for Gemma 4, not %T", e.model)
	}
	if tc.HiddenSize != s.a4.BackboneHidden {
		return nil, fmt.Errorf("chat: the assistant's backbone is %d wide, the model %d", s.a4.BackboneHidden, tc.HiddenSize)
	}
	d := &assistDrafter{e: e, a: s.a4, tc: tc, hAt: -1, scale: float32(math.Sqrt(float64(tc.HiddenSize))), slots: map[string][]int{}}
	if d.f, err = safetensors.Open(filepath.Join(dir, assistantFile)); err != nil {
		return nil, err
	}
	if err := d.f.MapFile(); err != nil {
		d.close()
		return nil, err
	}
	if d.embed, err = d.f.Map(s.a4.Embedding()); err != nil {
		d.close()
		return nil, err
	}
	raw, err := d.f.Map("masked_embedding.token_ordering")
	if err != nil {
		d.close()
		return nil, err
	}
	v, h := s.a4.Text.VocabSize, s.a4.Text.HiddenSize
	if len(d.embed) != 2*v*h || len(raw) != 8*v {
		d.close()
		return nil, fmt.Errorf("chat: %s: the embedding table and token_ordering are not of %d tokens", assistantFile, v)
	}
	d.order = make([]int64, v)
	for i := range d.order {
		d.order[i] = int64(binary.LittleEndian.Uint64(raw[8*i:]))
	}
	if d.ch, err = chain.Open(ctx, e.dev, prog); err != nil {
		d.close()
		return nil, err
	}
	if !d.ch.OnNPU() {
		e.logf("the Gemma 4 assistant's program is NOT all on the NPU")
	}
	d.p = d.ch.Program(context.WithoutCancel(ctx))
	if x := d.p.InShape["x"]; len(x) != 3 || x[2] != 2*s.a4.BackboneHidden {
		d.close()
		return nil, fmt.Errorf("chat: the assistant's program takes x %v", x)
	}
	for _, lt := range g4arch.AssistantTypes {
		sh := d.p.InShape[g4arch.SharedInput("k", lt)]
		if len(sh) != 4 {
			d.close()
			return nil, fmt.Errorf("chat: the assistant's program takes no %s", g4arch.SharedInput("k", lt))
		}
		d.slots[lt] = slices.Repeat([]int{-1}, sh[2])
	}
	return d, nil
}

func (d *assistDrafter) close() {
	if d.ch != nil {
		d.ch.Close()
		d.ch = nil
	}
	if d.f != nil {
		d.f.Close()
		d.f = nil
	}
}

// record takes the target's final hidden states of the tokens fed[pos0:] a call just kept (h of
// hidden-out): the last one's is the next round's first input.
func (d *assistDrafter) record(fed []int32, pos0 int, rows [][]float32) {
	if len(rows) == 0 || len(fed) == 0 {
		d.hAt = -1
		return
	}
	d.h, d.hAt = rows[len(rows)-1], len(fed)-1
}

// draft guesses up to k tokens after seq (the tokens fed and the one just picked), or gives the
// prompt's when they agree with the assistant's first and go further, as the MTP layer's does.
func (d *assistDrafter) draft(seq []int32, k int) []int32 {
	look := LookupDraft(seq, k)
	last := len(seq) - 1
	if d.fail || k <= 0 || d.hAt != last-1 {
		return look
	}
	t0 := time.Now()
	drafts, err := d.guess(seq, k)
	d.stats.Time += time.Since(t0)
	if err != nil {
		d.fail = true
		d.e.logf("the Gemma 4 assistant is off: %v", err)
		return look
	}
	if len(look) > len(drafts) && (len(drafts) == 0 || look[0] == drafts[0]) {
		return look
	}
	return drafts
}

// guess copies the target's new keys and values and runs k steps from seq's last token.
func (d *assistDrafter) guess(seq []int32, k int) ([]int32, error) {
	ds, ok := d.e.sess.(*decode.Session)
	if !ok {
		return nil, fmt.Errorf("the target's session holds no keys and values to read")
	}
	pos := len(seq) - 1 // the token just picked: the target has positions [0, pos)
	t0 := time.Now()
	if err := d.sync(ds, pos); err != nil {
		return nil, err
	}
	d.stats.Sync += time.Since(t0)
	for name, v := range d.a.Rope(pos) {
		bonsaiai.EncodeF16(d.p.In[name], v)
	}
	for _, lt := range g4arch.AssistantTypes {
		seen := make([]bool, len(d.slots[lt]))
		win := len(seen) - 1
		if lt == "sliding_attention" {
			win = d.tc.SlidingWindow // transformers' sees positions pos-window to pos
		}
		for i, p := range d.slots[lt] {
			seen[i] = p >= 0 && p < pos && p >= pos-win
		}
		bonsaiai.EncodeF16(d.p.In["mask_"+lt], g4arch.AssistantMask(seen))
	}
	d.stats.Rounds++
	tok, h := seq[pos], d.h
	x := make([]float32, 2*d.a.BackboneHidden)
	var drafts []int32
	for range k {
		row, err := d.e.tokenRow(tok)
		if err != nil {
			return nil, err
		}
		for i := range d.a.BackboneHidden {
			x[i] = row[i] * d.scale
		}
		copy(x[d.a.BackboneHidden:], h)
		bonsaiai.EncodeF16(d.p.In["x"], x)
		t1 := time.Now()
		if err := d.p.Run(); err != nil {
			return nil, err
		}
		t2 := time.Now()
		d.stats.Run += t2.Sub(t1)
		d.stats.Steps++
		tok = d.token()
		d.stats.Pick += time.Since(t2)
		drafts = append(drafts, tok)
		next := make([]float32, d.a.BackboneHidden)
		bonsaiai.DecodeF16(next, d.p.Out["h"])
		h = next
	}
	return drafts, nil
}

// sync copies the target's keys and values of the positions it holds before pos into the
// program's inputs: those not copied yet, and again those the target wrote anew (a check's
// refused drafts, a conversation that went back).
func (d *assistDrafter) sync(ds *decode.Session, pos int) error {
	d.copied = min(d.copied, pos)
	for _, lt := range g4arch.AssistantTypes {
		slots := d.slots[lt]
		for i, p := range slots {
			if p >= d.copied {
				slots[i] = -1
			}
		}
		src := d.tc.SourceLayer(lt)
		if src < 0 {
			return fmt.Errorf("the target has no %s layer to share", lt)
		}
		ring := len(slots) - 1
		from := max(d.copied, pos-ring)
		for kv, kind := range []string{"k", "v"} {
			name := fmt.Sprintf("kv_%s_%d", kind, src)
			heads, hd, ok := ds.CacheShape(name)
			if !ok {
				return fmt.Errorf("the target's session has no %s", name)
			}
			in := d.p.In[g4arch.SharedInput(kind, lt)]
			for p := from; p < pos; p++ {
				slot := p % ring
				for h := range heads {
					off := 2 * ((h * len(slots)) + slot) * hd
					if !ds.CacheRow(name, p, h, in[off:off+2*hd]) {
						return fmt.Errorf("the target holds no %s at %d", name, p)
					}
				}
				if kv == 0 {
					slots[slot] = p
				}
			}
		}
	}
	d.copied = pos
	return nil
}

// token is a step's draft: the best of the tokens of the centroid_intermediate_top_k best
// clusters (y) scored by the final norm's output hn against the drafter's embedding table
// (Gemma4AssistantMaskedEmbedder), the clusters scored on assistPickers goroutines (one took
// 1.5-2.3 ms a step for the 4096 tokens of E2B's).
func (d *assistDrafter) token() int32 {
	a := d.a
	n := a.Text.HiddenSize
	y := make([]float32, a.Centroids)
	bonsaiai.DecodeF16(y, d.p.Out["y"])
	hn := make([]float32, n)
	bonsaiai.DecodeF16(hn, d.p.Out["hn"])
	clusters, _ := dflash2.TopK(y, a.CentroidTopK)
	per := a.Text.VocabSize / a.Centroids
	type pick struct {
		tok   int32
		score float32
	}
	picks := make([]pick, assistPickers)
	var wg sync.WaitGroup
	for w := range assistPickers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			best := pick{score: float32(math.Inf(-1))}
			for ci := w; ci < len(clusters); ci += assistPickers {
				c := int(clusters[ci])
				for _, t := range d.order[c*per : (c+1)*per] {
					if s := bf16Dot(hn, d.embed[2*int(t)*n:2*(int(t)+1)*n]); s > best.score {
						best = pick{int32(t), s}
					}
				}
			}
			picks[w] = best
		}()
	}
	wg.Wait()
	best := picks[0]
	for _, p := range picks[1:] {
		if p.score > best.score {
			best = p
		}
	}
	return best.tok
}

// assistPickers is the goroutines that score a step's tokens.
const assistPickers = 4

// bf16Dot is the dot product of x and a row of bf16 values (len(x) of them, a multiple of 4).
func bf16Dot(x []float32, row []byte) float32 {
	row = row[:2*len(x)]
	var s0, s1, s2, s3 float32
	for j := 0; j+3 < len(x); j += 4 {
		b := row[2*j : 2*j+8]
		s0 += x[j] * math.Float32frombits(uint32(b[0])<<16|uint32(b[1])<<24)
		s1 += x[j+1] * math.Float32frombits(uint32(b[2])<<16|uint32(b[3])<<24)
		s2 += x[j+2] * math.Float32frombits(uint32(b[4])<<16|uint32(b[5])<<24)
		s3 += x[j+3] * math.Float32frombits(uint32(b[6])<<16|uint32(b[7])<<24)
	}
	return (s0 + s1) + (s2 + s3)
}

// isAssistExport reports whether prog is the program of a Gemma 4 assistant's export (its
// drafterConfigFile's model_type).
func isAssistExport(prog string) bool {
	s, err := loadDFlashConfig(filepath.Join(filepath.Dir(prog), drafterConfigFile))
	return err == nil && s.a4 != nil
}
