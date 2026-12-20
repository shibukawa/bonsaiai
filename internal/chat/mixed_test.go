package chat

import (
	"context"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/decode"
	"github.com/shibukawa/bonsaiai/internal/llm/lfm3"
)

// rowed is a session that reads rows and tells a hidden state (an export of --speech-hidden).
type rowed struct {
	*decode.Session
	hidden []float32
	rows   int
}

func (r *rowed) Hidden() []float32 { return r.hidden }
func (r *rowed) StepRow(row []float32) ([]float32, error) {
	r.rows++
	return r.Session.Step([][]float32{row})
}

// voice gives frames of codes 0, 1, 2... and ends the speech after eosAfter frames (0: never).
type voice struct {
	n, eosAfter int
	width       int
	sawHidden   bool
}

func (v *voice) Frame(ctx context.Context, h []float32, hist [][]int32, rng *rand.Rand) ([]int32, bool, error) {
	v.sawHidden = v.sawHidden || len(h) > 0
	if v.eosAfter > 0 && len(hist) == v.eosAfter {
		return []int32{99}, true, nil
	}
	v.n++
	return []int32{int32(v.n)}, false, nil
}
func (v *voice) Feedback(codes []int32) ([]float32, error) { return make([]float32, v.width), nil }
func (v *voice) EOSFrame() []int32                         { return []int32{99} }

func mixedEngine(t *testing.T) (*Engine, *rowed) {
	cfg, err := lfm3.ParseConfig([]byte(tinyLFM3))
	if err != nil {
		t.Fatal(err)
	}
	w := llm.NewSynthetic(cfg)
	sess, err := decode.New(cpuProgram(t, cfg, w, 1, 80), cfg)
	if err != nil {
		t.Fatal(err)
	}
	rs := &rowed{Session: sess, hidden: make([]float32, cfg.HiddenSize)}
	return &Engine{sess: rs, w: w, model: cfg, emb: map[int32][]float32{}, Stops: map[int32]bool{}}, rs
}

// A spoken answer writes blocks of 6 text tokens and 12 frames in turn, each frame read by the
// model as a row, which the cache's tokens mark as no token.
func TestGenerateMixedBlocks(t *testing.T) {
	e, rs := mixedEngine(t)
	mt := MixedTokens{Start: 7, TextEnd: -2, Text: 6, Audio: 12}
	v := &voice{width: e.model.(*lfm3.Config).HiddenSize}
	prompt := []int32{3, 1, 4, 1, 5, mt.Start}
	var got [][]int32
	var text []int32
	st, err := e.GenerateMixed(context.Background(), Request{Prompt: prompt, MaxTokens: 30}, v, mt,
		func(gen []int32) (bool, error) { text = slices.Clone(gen); return false, nil },
		func(codes []int32) error { got = append(got, codes); return nil })
	if err != nil {
		t.Fatal(err)
	}
	if st.Finish != "length" || st.Generated != 12 || st.Frames != 18 || len(got) != 18 || len(text) != 12 || rs.rows != 18 || !v.sawHidden {
		t.Fatalf("%+v, %d frames, %d text tokens, %d rows", st, len(got), len(text), rs.rows)
	}
	fed := e.cur.fed[len(prompt):]
	want := slices.Concat(text[:6], slices.Repeat([]int32{frameFed}, 12), text[6:12], slices.Repeat([]int32{frameFed}, 6))
	if !slices.Equal(fed, want[:len(fed)]) || len(fed) < 29 {
		t.Errorf("the cache has %v", fed)
	}
}

// The end of audio ends the speech: its frame is read, not spoken, and the answer goes on in text;
// a prompt not ending with the marker is refused.
func TestGenerateMixedEnd(t *testing.T) {
	e, _ := mixedEngine(t)
	mt := MixedTokens{Start: 7, TextEnd: -2, Text: 6, Audio: 12}
	v := &voice{width: e.model.(*lfm3.Config).HiddenSize, eosAfter: 3}
	var frames int
	st, err := e.GenerateMixed(context.Background(), Request{Prompt: []int32{3, 1, mt.Start}, MaxTokens: 20}, v, mt,
		func(gen []int32) (bool, error) { return false, nil },
		func(codes []int32) error { frames++; return nil })
	if err != nil {
		t.Fatal(err)
	}
	// 6 text, 3 frames and the end frame, then text to the limit: 20 slots of 3 frames
	if frames != 3 || st.Frames != 3 || st.Generated != 17 {
		t.Errorf("%+v, %d frames", st, frames)
	}
	if _, err := e.GenerateMixed(context.Background(), Request{Prompt: []int32{3, 1}}, v, mt, nil, nil); err == nil {
		t.Error("a prompt without <|mixed_start|> was answered")
	}
}
