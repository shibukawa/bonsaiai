package flux2klein

import (
	"context"
	"fmt"
	"slices"
	"sync"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/llm/runner"
)

// The edits of the Hexagon NPU's export at each size are those whose patches and references' the
// largest set of the DiT's rows holds: at 1024 x 1024 one reference of its size or up to four of
// half its sides, at 880 x 1168 (an odd number of patches a side, no half) one of its size, at
// 512 x 512 every mix of up to four.
func TestQNNEdits(t *testing.T) {
	rows := []int{4096, 8192}
	for _, c := range []struct {
		w, h int
		want string
	}{
		{1024, 1024, "[[2] [2 2] [2 2 2] [2 2 2 2] [1]]"},
		{880, 1168, "[[1]]"},
		{768, 1344, "[[2] [2 2] [2 2 2] [2 2 2 2] [1]]"},
	} {
		if got := fmt.Sprint(QNNEdits(c.w, c.h, rows)); got != c.want {
			t.Errorf("%dx%d: %s, want %s", c.w, c.h, got, c.want)
		}
	}
	if n := len(QNNEdits(512, 512, rows)); n != 14 {
		t.Errorf("512x512: %d edits, want every mix of up to four (14)", n)
	}
	if r := rowsFor(rows, 4096+1024*3); r != 8192 {
		t.Errorf("rowsFor: %d", r)
	}
}

// fakeRows is a group of the DiT over fixed rows that records its inputs and gives y.
type fakeRows struct {
	in  map[string][]int
	out []int
	got map[string][]float32
	y   []float32
	runner.Program
}

func (f *fakeRows) Inputs() map[string][]int { return f.in }
func (f *fakeRows) Output() []int            { return f.out }
func (f *fakeRows) Run(_ context.Context, in map[string][]float32) ([]float32, error) {
	f.got = in
	return f.y, nil
}

// rowsProgram puts the picture's rows over the program's fixed rows (zeros past the image
// stream's, before the text's; their keys masked) and gives the last group's velocity of the
// picture's patches alone.
func TestRowsProgram(t *testing.T) {
	const rows, text, D, L, E = 6, 2, 2, 3, 4
	e := &progEngine{m: &ProgramManifest{Dit: Config{Width: 32, Height: 32, TextRows: text, Latent: L, Hidden: E}}}
	n := 5 // the picture's 4 patches and a reference's 1
	seq := func(k, base int) []float32 {
		v := make([]float32, k)
		for i := range v {
			v[i] = float32(base + i)
		}
		return v
	}
	cos := seq((n+text)*D, 1)
	first := &fakeRows{in: map[string][]int{"x": {1, rows, L}, "ctx": {1, text, E}, "cos": {1, rows + text, 1, D}, "mask": {1, 1, 1, rows + text}},
		out: []int{1, rows + text, E}, y: seq((rows+text)*E, 100)}
	p, err := newRowsProgram(first, e)
	if err != nil {
		t.Fatal(err)
	}
	y, err := p.Run(context.Background(), map[string][]float32{"x": seq(n*L, 1), "cos": cos, "sin": cos, "ctx": seq(text*E, 0)})
	if err != nil {
		t.Fatal(err)
	}
	if len(y) != (rows+text)*E {
		t.Errorf("the first group gives %d values, want the fixed rows' %d", len(y), (rows+text)*E)
	}
	wantCos := append(append(append([]float32{}, cos[:n*D]...), 0, 0), cos[n*D:]...)
	if !slices.Equal(first.got["cos"], wantCos) {
		t.Errorf("cos %v, want %v", first.got["cos"], wantCos)
	}
	if want := []float32{0, 0, 0, 0, 0, -1e4, 0, 0}; !slices.Equal(first.got["mask"], want) {
		t.Errorf("mask %v, want %v", first.got["mask"], want)
	}
	if x := first.got["x"]; len(x) != rows*L || x[n*L-1] != float32(n*L) || x[n*L] != 0 {
		t.Errorf("patches %v", x)
	}
	last := &fakeRows{in: map[string][]int{"x": {1, rows + text, E}, "cos": {1, rows + text, 1, D}, "mask": {1, 1, 1, rows + text}},
		out: []int{1, rows, L}, y: seq(rows*L, 0)}
	if p, err = newRowsProgram(last, e); err != nil {
		t.Fatal(err)
	}
	v, err := p.Run(context.Background(), map[string][]float32{"x": y, "cos": cos, "sin": cos})
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(v, seq(4*L, 0)) {
		t.Errorf("the velocity %v, want the picture's 4 patches'", v)
	}
	if !slices.Equal(last.got["x"], y) {
		t.Error("the residual streams over the fixed rows were not passed as they are")
	}
}

// countedProgram counts its closes.
type countedProgram struct {
	runner.Program
	name   string
	closes *map[string]int
	mu     *sync.Mutex
}

func (c countedProgram) Inputs() map[string][]int { return nil }
func (c countedProgram) Close() error {
	c.mu.Lock()
	(*c.closes)[c.name]++
	c.mu.Unlock()
	return nil
}

// The Hexagon NPU's loader holds the DiT's groups and the decoder's programs, one family at a
// time: the prompt's first program starts loading the steps' groups and the decoder's first
// program, a stage of the decoder drops the DiT's groups, the next prompt the decoder's, and
// closing the engine every program, each closed once.
func TestHeldLoader(t *testing.T) {
	m := &ProgramManifest{TextGroups: []TextProgram{{Name: "text_0.mlpackage"}},
		Doubles: []Group{{Name: "dit_double_0_r4096.mlpackage"}}, Singles: []Group{{Name: "dit_single_0_r4096.mlpackage"}},
		Vae: []string{"vae_s0_5_1024x1024.mlpackage", "vae_s5_10_1024x1024.mlpackage"}}
	var mu sync.Mutex
	opens, closes := map[string]int{}, map[string]int{}
	l := newHeldLoader(&progEngine{m: m, logf: func(string, ...any) {}})
	l.opener = func(_ context.Context, name string) (runner.Program, error) {
		mu.Lock()
		opens[name]++
		mu.Unlock()
		return countedProgram{name: name, closes: &closes, mu: &mu}, nil
	}
	ctx := context.Background()
	use := func(name string) {
		t.Helper()
		p, err := l.open(ctx, name)
		if err != nil {
			t.Fatal(err)
		}
		p.Close()
	}
	for picture := 0; picture < 2; picture++ {
		use("text_0.mlpackage")
		use("dit_double_0_r4096.mlpackage")
		use("dit_single_0_r4096.mlpackage")
		use("dit_double_0_r4096.mlpackage") // the next step: held
		use(m.Vae[0])
		use(m.Vae[1])
	}
	if err := l.release(); err != nil {
		t.Fatal(err)
	}
	mu.Lock()
	defer mu.Unlock()
	for name, n := range opens {
		if closes[name] != n {
			t.Errorf("%s opened %d times, closed %d", name, n, closes[name])
		}
	}
	if opens["text_0.mlpackage"] != 2 || opens["dit_double_0_r4096.mlpackage"] != 2 || opens[m.Vae[1]] != 2 {
		t.Errorf("opens %v: the DiT's groups and the decoder's programs once a picture", opens)
	}
}

// With references encoded before the prompt (their encoder's first program), the prompt's first
// program preloads the groups of their edit's rows, not the text to image's.
func TestHeldLoaderEdit(t *testing.T) {
	m := &ProgramManifest{Dit: Config{Width: 1024, Height: 1024}, TextGroups: []TextProgram{{Name: "text_0.mlpackage"}},
		Doubles: []Group{{Name: "dit_double_0_r4096.mlpackage"}}, Vae: []string{"vae_s0_5_1024x1024.mlpackage"}}
	edit := &EditSize{Width: 1024, Height: 1024, Steps: []EditStep{{Refs: []int{1}, Doubles: []Group{{Name: "dit_double_0_r8192.mlpackage"}}}}}
	var mu sync.Mutex
	opens, closes := map[string]int{}, map[string]int{}
	l := newHeldLoader(&progEngine{m: m, edit: edit, logf: func(string, ...any) {}})
	l.opener = func(_ context.Context, name string) (runner.Program, error) {
		mu.Lock()
		opens[name]++
		mu.Unlock()
		return countedProgram{name: name, closes: &closes, mu: &mu}, nil
	}
	ctx := context.Background()
	for _, name := range []string{"vae_enc_s0_7_1024x1024.mlpackage", "text_0.mlpackage", "dit_double_0_r8192.mlpackage", m.Vae[0]} {
		p, err := l.open(ctx, name)
		if err != nil {
			t.Fatal(err)
		}
		p.Close()
	}
	if err := l.release(); err != nil {
		t.Fatal(err)
	}
	mu.Lock()
	defer mu.Unlock()
	if opens["dit_double_0_r4096.mlpackage"] != 0 || opens["dit_double_0_r8192.mlpackage"] != 1 {
		t.Errorf("opens %v: the edit's groups alone, once", opens)
	}
}
